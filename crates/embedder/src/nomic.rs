use async_trait::async_trait;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use code_grapher_core::{CodeGrapherError, Embedder, Result};
use serde_json;
use std::sync::Arc;
use tokenizers::Tokenizer;
use tracing::debug;

use crate::model_loader::{EmbeddingModelConfig, EmbeddingModelLoader};

/// Nomic CodeRankEmbed embedder using Candle with Metal acceleration
///
/// This embedder uses the Nomic CodeRankEmbed model, a 137M parameter model
/// specifically trained for code search. It produces 768-dimensional embeddings
/// with an 8192 token context window.
///
/// Key features:
/// - 768 dimensions (2x BGE-small)
/// - 8192 token context (16x BGE-small)
/// - Code-specific training for better semantic understanding
/// - Metal acceleration on Apple Silicon
pub struct NomicEmbedder {
    model: Arc<BertModel>,
    tokenizer: Arc<Tokenizer>,
    device: Device,
    max_length: usize,
    batch_size: usize,
    hidden_size: usize, // Store dimension from config
}

impl NomicEmbedder {
    /// Create a new Nomic embedder with default configuration
    pub async fn new() -> Result<Self> {
        Self::with_batch_size(32).await
    }

    /// Create a new embedder with custom batch size
    pub async fn with_batch_size(batch_size: usize) -> Result<Self> {
        debug!("Initializing Nomic CodeRankEmbed embedder");

        // Use CPU for stability as Metal layer-norm implementation is missing in candle v0.8
        // Upgrading candle is blocked by lancedb dependency conflicts.
        debug!(
            "Using CPU device for embedding (Metal disabled due to missing kernels in candle v0.8)"
        );
        let device = Device::Cpu;

        debug!("Using device: {:?}", device);

        // Download model files
        let config = EmbeddingModelConfig::nomic_coderank();
        let loader = EmbeddingModelLoader::new().map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create model loader: {}", e))
        })?;

        let (model_path, tokenizer_path, config_path) = loader.download(&config).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to download model: {}", e))
        })?;

        // Load tokenizer
        debug!("Loading tokenizer from: {:?}", tokenizer_path);
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to load tokenizer: {}", e))
        })?;

        // Load BERT model config (all-MiniLM-L6-v2 uses standard BERT config)
        let bert_config: BertConfig =
            serde_json::from_str(&std::fs::read_to_string(&config_path).map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to read config: {}", e))
            })?)
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to parse BERT config: {}", e))
            })?;

        debug!(
            "Model config: hidden_size={}, num_layers={}",
            bert_config.hidden_size, bert_config.num_hidden_layers
        );

        // Load model weights from safetensors
        debug!("Loading model weights from: {:?}", model_path);
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[model_path], DType::F32, &device).map_err(
                |e| CodeGrapherError::EmbeddingError(format!("Failed to load safetensors: {}", e)),
            )?
        };

        let model = BertModel::load(vb, &bert_config).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create BERT model: {}", e))
        })?;

        debug!("Nomic CodeRankEmbed model loaded successfully");

        let hidden_size = bert_config.hidden_size;
        let max_length = bert_config.max_position_embeddings;

        Ok(Self {
            model: Arc::new(model),
            tokenizer: Arc::new(tokenizer),
            device,
            max_length,
            batch_size,
            hidden_size,
        })
    }

    /// Embed a single text (internal implementation)
    fn embed_single(&self, text: &str) -> Result<Vec<f32>> {
        // Tokenize
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Tokenization failed: {}", e)))?;

        let tokens = encoding.get_ids();
        let attention_mask = encoding.get_attention_mask();

        // Truncate to max_length if needed
        let tokens = if tokens.len() > self.max_length {
            &tokens[..self.max_length]
        } else {
            tokens
        };
        let attention_mask = if attention_mask.len() > self.max_length {
            &attention_mask[..self.max_length]
        } else {
            attention_mask
        };

        // Convert to tensors
        let token_ids = Tensor::new(tokens, &self.device).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create token tensor: {}", e))
        })?;

        let attention_mask = Tensor::new(attention_mask, &self.device).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create attention mask: {}", e))
        })?;

        // Add batch dimension
        let token_ids = token_ids.unsqueeze(0).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to unsqueeze token_ids: {}", e))
        })?;

        let attention_mask = attention_mask.unsqueeze(0).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to unsqueeze attention_mask: {}", e))
        })?;

        // Create token type IDs (all zeros for single sequence)
        let token_type_ids = Tensor::zeros_like(&token_ids).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create token type IDs: {}", e))
        })?;

        // Forward pass
        let output = self
            .model
            .forward(&token_ids, &attention_mask, Some(&token_type_ids))
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Model forward pass failed: {}", e))
            })?;

        // Mean pooling with attention mask
        let embedding = self.mean_pool(&output, &attention_mask)?;

        // Normalize
        let embedding = self.normalize(&embedding)?;

        // Convert to Vec<f32>
        let embedding = embedding.to_vec1::<f32>().map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to convert to vec: {}", e))
        })?;

        Ok(embedding)
    }

    /// Mean pooling with attention mask
    fn mean_pool(&self, embeddings: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        // embeddings: [batch_size, seq_len, hidden_size]
        // attention_mask: [batch_size, seq_len]

        // Expand attention mask to match embeddings shape
        let attention_mask = attention_mask
            .unsqueeze(2)
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to unsqueeze mask: {}", e))
            })?
            .expand(embeddings.shape())
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to expand mask: {}", e)))?
            .to_dtype(DType::F32)
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to convert mask dtype: {}", e))
            })?;

        // Multiply embeddings by attention mask
        let masked_embeddings = embeddings.mul(&attention_mask).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to mask embeddings: {}", e))
        })?;

        // Sum over sequence dimension
        let sum_embeddings = masked_embeddings.sum(1).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to sum embeddings: {}", e))
        })?;

        // Sum attention mask over sequence dimension
        let sum_mask = attention_mask
            .sum(1)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to sum mask: {}", e)))?;

        // Clamp to avoid division by zero
        let sum_mask = sum_mask.clamp(1e-9, f64::MAX).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to clamp mask: {}", e))
        })?;

        // Divide by sum of mask
        let pooled = sum_embeddings
            .div(&sum_mask)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to divide: {}", e)))?;

        // Remove batch dimension
        let pooled = pooled
            .squeeze(0)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to squeeze: {}", e)))?;

        Ok(pooled)
    }

    /// L2 normalize embedding
    fn normalize(&self, embedding: &Tensor) -> Result<Tensor> {
        // Compute L2 norm
        let norm = embedding
            .sqr()
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to square: {}", e)))?
            .sum_all()
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to sum: {}", e)))?
            .sqrt()
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to sqrt: {}", e)))?;

        // Extract scalar value to avoid broadcasting issues
        let norm_val = norm.to_scalar::<f32>().map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to get norm scalar: {}", e))
        })?;

        // Divide by scalar
        let normalized = (embedding / (norm_val as f64))
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to normalize: {}", e)))?;

        Ok(normalized)
    }

    /// Embed a batch of texts (internal implementation)
    fn embed_batch_internal(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        debug!("Embedding batch of {} texts", texts.len());

        let mut embeddings = Vec::with_capacity(texts.len());

        // Process in batches to manage memory
        for chunk in texts.chunks(self.batch_size) {
            for text in chunk {
                let embedding = self.embed_single(text)?;
                embeddings.push(embedding);
            }
        }

        Ok(embeddings)
    }
}

#[async_trait]
impl Embedder for NomicEmbedder {
    fn dimension(&self) -> usize {
        self.hidden_size
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_single(text)
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.embed_batch_internal(texts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    #[ignore] // Requires model download
    async fn test_nomic_embedder_creation() {
        let embedder = NomicEmbedder::new().await;
        assert!(embedder.is_ok());

        if let Ok(embedder) = embedder {
            assert_eq!(embedder.dimension(), 768);
        }
    }

    #[tokio::test]
    #[ignore] // Requires model download
    async fn test_embed_single() {
        let embedder = NomicEmbedder::new().await.unwrap();

        let code = "def calculate_fibonacci(n: int) -> int:\n    if n <= 1:\n        return n\n    return calculate_fibonacci(n-1) + calculate_fibonacci(n-2)";
        let embedding = embedder.embed(code).await.unwrap();

        assert_eq!(embedding.len(), 768);

        // Check that embedding is normalized
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }

    #[tokio::test]
    #[ignore] // Requires model download
    async fn test_embed_batch() {
        let embedder = NomicEmbedder::new().await.unwrap();

        let texts = vec![
            "def add(a, b): return a + b".to_string(),
            "class Calculator: pass".to_string(),
            "import numpy as np".to_string(),
        ];

        let embeddings = embedder.embed_batch(&texts).await.unwrap();

        assert_eq!(embeddings.len(), 3);
        for embedding in embeddings {
            assert_eq!(embedding.len(), 768);
        }
    }
}
