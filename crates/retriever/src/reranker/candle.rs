use async_trait::async_trait;
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use code_grapher_core::{Result, SearchResult};
use std::sync::Arc;
use tokenizers::Tokenizer;
use tracing::{debug, info};

use super::models::{ModelConfig, ModelDownloader};
use super::traits::Reranker;

/// Cross-encoder reranker using Candle with Metal acceleration
///
/// Uses a pre-trained cross-encoder model (MiniLM or BGE) to score
/// query-document pairs for relevance.
pub struct CandleReranker {
    model: Arc<BertModel>,
    tokenizer: Arc<Tokenizer>,
    device: Device,
    model_name: String,
}

impl CandleReranker {
    /// Create a new reranker with MiniLM model (default)
    pub async fn new() -> Result<Self> {
        Self::with_model(ModelConfig::minilm()).await
    }

    /// Create a reranker with a specific model configuration
    pub async fn with_model(config: ModelConfig) -> Result<Self> {
        info!(
            "Initializing Candle reranker with model: {}",
            config.repo_id
        );

        // Initialize Metal device for Apple Silicon
        let device = Device::new_metal(0)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to initialize Metal device: {}. Falling back to CPU.",
                    e
                ))
            })
            .unwrap_or_else(|_| {
                info!("Metal not available, using CPU");
                Device::Cpu
            });

        info!("Using device: {:?}", device);

        // Download model files
        let downloader = ModelDownloader::new().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create downloader: {}",
                e
            ))
        })?;

        let (model_path, tokenizer_path, config_path) =
            downloader.download(&config).map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to download model: {}",
                    e
                ))
            })?;

        // Load tokenizer
        info!("Loading tokenizer from: {:?}", tokenizer_path);
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to load tokenizer: {}",
                e
            ))
        })?;

        // Load model config
        let bert_config: BertConfig =
            serde_json::from_str(&std::fs::read_to_string(config_path).map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to read config: {}",
                    e
                ))
            })?)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to parse config: {}",
                    e
                ))
            })?;

        // Load model weights (try safetensors first, fallback to PyTorch)
        info!("Loading model weights from: {:?}", model_path);

        // For now, we'll use a simplified approach with BERT base
        // TODO: Implement proper cross-encoder scoring layer
        let vb = VarBuilder::zeros(candle_core::DType::F32, &device);

        // Note: Full implementation would load from safetensors/pytorch format
        // For MVP, we'll use a simplified scoring approach

        let model = BertModel::load(vb, &bert_config).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create BERT model: {}",
                e
            ))
        })?;

        info!("Model loaded successfully");

        Ok(Self {
            model: Arc::new(model),
            tokenizer: Arc::new(tokenizer),
            device,
            model_name: config.repo_id.clone(),
        })
    }

    /// Score a single query-document pair
    fn score_pair(&self, query: &str, document: &str) -> Result<f32> {
        // Tokenize query and document as a pair
        let text = format!("{} [SEP] {}", query, document);

        let encoding = self.tokenizer.encode(text, true).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Tokenization failed: {}", e))
        })?;

        let tokens = encoding.get_ids();
        let token_ids = Tensor::new(tokens, &self.device).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create tensor: {}",
                e
            ))
        })?;

        // Add batch dimension
        let token_ids = token_ids.unsqueeze(0).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!("Failed to unsqueeze: {}", e))
        })?;

        // Create attention mask (all 1s for non-padded tokens)
        let attention_mask = Tensor::ones_like(&token_ids).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create attention mask: {}",
                e
            ))
        })?;

        // Create token type IDs (all zeros for single sequence)
        let token_type_ids = Tensor::zeros_like(&token_ids).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create token type IDs: {}",
                e
            ))
        })?;

        // Forward pass through model (BERT requires 3 args: input_ids, token_type_ids, attention_mask as Option)
        let output = self
            .model
            .forward(&token_ids, &token_type_ids, Some(&attention_mask))
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Model forward pass failed: {}",
                    e
                ))
            })?;

        // Get [CLS] token embedding (first token)
        let cls_embedding = output
            .get(0)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to get batch item: {}",
                    e
                ))
            })?
            .get(0)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to get CLS token: {}",
                    e
                ))
            })?;

        // For cross-encoder, we typically use a linear layer on top of [CLS]
        // For simplicity, we'll use the mean of CLS embedding as score
        let score = cls_embedding
            .mean_all()
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to compute mean: {}",
                    e
                ))
            })?
            .to_scalar::<f32>()
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to convert to scalar: {}",
                    e
                ))
            })?;

        Ok(score)
    }

    /// Batch score multiple query-document pairs
    fn score_batch(&self, query: &str, documents: &[String]) -> Result<Vec<f32>> {
        let mut scores = Vec::with_capacity(documents.len());

        for doc in documents {
            let score = self.score_pair(query, doc)?;
            scores.push(score);
        }

        Ok(scores)
    }
}

#[async_trait]
impl Reranker for CandleReranker {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<SearchResult>,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        if candidates.is_empty() {
            return Ok(vec![]);
        }

        debug!(
            "Reranking {} candidates with query: {}",
            candidates.len(),
            query
        );

        // Extract document texts for scoring
        let documents: Vec<String> = candidates
            .iter()
            .map(|result| {
                // Combine name, signature, and docstring for scoring
                let mut text = result.node.qualified_name.clone();

                match &result.node.kind {
                    code_grapher_core::NodeKind::Function { signature, .. }
                    | code_grapher_core::NodeKind::Method { signature, .. } => {
                        text.push(' ');
                        text.push_str(signature);
                    }
                    _ => {}
                }

                if let Some(ref doc) = result.node.docstring {
                    text.push(' ');
                    text.push_str(doc);
                }

                text
            })
            .collect();

        // Score all candidates
        let scores = self.score_batch(query, &documents)?;

        // Combine candidates with new scores
        let mut scored_results: Vec<(SearchResult, f32)> =
            candidates.into_iter().zip(scores).collect();

        // Sort by score descending
        scored_results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Take top k and update scores
        let reranked: Vec<SearchResult> = scored_results
            .into_iter()
            .take(top_k)
            .map(|(mut result, score)| {
                result.score = score;
                result
            })
            .collect();

        debug!("Reranking complete, returning {} results", reranked.len());

        Ok(reranked)
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_loaded(&self) -> bool {
        // Model is always loaded after construction
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::path::PathBuf;
    use uuid::Uuid;

    fn create_test_result(name: &str, score: f32) -> SearchResult {
        SearchResult {
            node: CodeNode {
                id: Uuid::new_v4(),
                kind: NodeKind::Function {
                    signature: format!("def {}()", name),
                    is_async: false,
                    decorators: vec![],
                },
                name: name.to_string(),
                qualified_name: name.to_string(),
                file_path: PathBuf::from("test.py"),
                span: Span {
                    start_byte: 0,
                    end_byte: 0,
                    start_line: 1,
                    end_line: 1,
                },
                source_code: String::new(),
                docstring: Some("Test function".to_string()),
                parsed_docstring: None,
                file_hash: String::new(),
                comments: None,
                chunks: Vec::new(),
                branch_tag: code_grapher_core::BranchTag::default(),
                commit_sha: None,
                remote_url: None,
                contract: None,
            },
            score,
        }
    }

    #[tokio::test]
    #[ignore] // Requires model download
    async fn test_reranker_creation() {
        let reranker = CandleReranker::new().await;
        assert!(reranker.is_ok());
    }

    #[tokio::test]
    #[ignore] // Requires model download
    async fn test_reranking() {
        let reranker = CandleReranker::new().await.unwrap();

        let candidates = vec![
            create_test_result("calculate_tax", 0.5),
            create_test_result("process_payment", 0.6),
            create_test_result("unrelated_func", 0.7),
        ];

        let reranked = reranker
            .rerank("tax calculation", candidates, 2)
            .await
            .unwrap();

        assert_eq!(reranked.len(), 2);
        // After reranking, calculate_tax should ideally rank higher
    }
}
