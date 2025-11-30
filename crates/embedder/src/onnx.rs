/// ONNX Runtime-based embedding generation with hardware optimization
///
/// Supports multiple embedding models via ONNX format with CoreML acceleration
/// on Apple Silicon (5-10x speedup vs CPU) and CPU fallback on other platforms.

use async_trait::async_trait;
use code_grapher_core::{CodeGrapherError, Embedder, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;
use tracing::{debug, info, warn};

use crate::profiles::EmbedderConfig;

/// ONNX Runtime embedder with hardware acceleration
pub struct OnnxEmbedder {
    session: Arc<Mutex<Session>>,
    tokenizer: Arc<Tokenizer>,
    config: EmbedderConfig,
}

impl OnnxEmbedder {
    /// Create a new embedder from model and tokenizer paths
    ///
    /// # Arguments
    /// * `model_path` - Path to ONNX model file (e.g., model.onnx)
    /// * `tokenizer_path` - Path to tokenizer.json
    /// * `config` - Model configuration (dimensions, max_length, etc.)
    pub fn new(
        model_path: &Path,
        tokenizer_path: &Path,
        config: EmbedderConfig,
    ) -> Result<Self> {
        debug!("Initializing ONNX embedder: {}", config.model_id);
        debug!("Model path: {:?}", model_path);
        debug!("Tokenizer path: {:?}", tokenizer_path);

        // Load tokenizer
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to load tokenizer: {}", e))
        })?;

        // Initialize ONNX Runtime session with hardware optimization
        let session = Self::create_session(model_path)?;

        debug!("Embedder initialized successfully ({} dims)", config.dimensions);

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokenizer: Arc::new(tokenizer),
            config,
        })
    }

    /// Create ONNX Runtime session with optimal execution provider
    /// On macOS: tries CoreML (Neural Engine + GPU) first, falls back to CPU
    /// On other platforms: uses CPU
    #[cfg(target_os = "macos")]
    fn create_session(model_path: &Path) -> Result<Session> {
        use ort::execution_providers::coreml::CoreMLComputeUnits;
        use ort::execution_providers::{CoreMLExecutionProvider, ExecutionProvider};

        let mut builder = Session::builder()
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create session builder: {}", e))
            })?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!(
                    "Failed to set optimization level: {}",
                    e
                ))
            })?;

        // Try CoreML with Neural Engine + CPU (best performance on Apple Silicon)
        let coreml = CoreMLExecutionProvider::default();
        let coreml_available = coreml.is_available().unwrap_or(false);

        if coreml_available {
            debug!("CoreML execution provider is available, attempting registration");

            // Configure CoreML for optimal performance:
            // - CPUAndNeuralEngine: uses ANE for supported ops, CPU for others
            // - with_subgraphs(true): enables CoreML on control flow subgraphs
            let coreml_configured = CoreMLExecutionProvider::default()
                .with_compute_units(CoreMLComputeUnits::CPUAndNeuralEngine)
                .with_subgraphs(true);

            match coreml_configured.register(&mut builder) {
                Ok(_) => {
                    info!("CoreML execution provider registered (Neural Engine + CPU)");
                }
                Err(e) => {
                    warn!("CoreML registration failed: {}, falling back to CPU", e);
                }
            }
        } else {
            debug!("CoreML not available, using CPU execution provider");
        }

        builder.commit_from_file(model_path).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to load model: {}", e))
        })
    }

    /// Create session for non-macOS platforms (CPU only)
    #[cfg(not(target_os = "macos"))]
    fn create_session(model_path: &Path) -> Result<Session> {
        debug!("Using CPU execution provider");
        Session::builder()
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create session builder: {}", e))
            })?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!(
                    "Failed to set optimization level: {}",
                    e
                ))
            })?
            .commit_from_file(model_path)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to load model: {}", e)))
    }

    /// Tokenize text into input tensors
    fn tokenize(&self, text: &str) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>)> {
        let encoding = self.tokenizer
            .encode(text, true)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Tokenization failed: {}", e)))?;

        let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        let attention_mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&m| m as i64).collect();
        let token_type_ids: Vec<i64> = encoding.get_type_ids().iter().map(|&t| t as i64).collect();

        Ok((input_ids, attention_mask, token_type_ids))
    }

    /// Run inference on tokenized input (ORT 2.0 allows immutable session.run())
    fn run_inference(&self, input_ids: &[i64], attention_mask: &[i64], token_type_ids: &[i64]) -> Result<Vec<f32>> {
        use ndarray::Array2;
        use ort::value::Value;

        let seq_len = input_ids.len();

        // Create ndarray tensors (ORT 2.0 uses ndarray views)
        let input_ids_array = Array2::from_shape_vec(
            (1, seq_len),
            input_ids.to_vec()
        ).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create input_ids array: {}", e))
        })?;

        let attention_mask_array = Array2::from_shape_vec(
            (1, seq_len),
            attention_mask.to_vec()
        ).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create attention_mask array: {}", e))
        })?;

        let token_type_ids_array = Array2::from_shape_vec(
            (1, seq_len),
            token_type_ids.to_vec()
        ).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create token_type_ids array: {}", e))
        })?;

        // Create ORT values from owned ndarray (ORT 2.0 requires owned data, not views)
        let input_ids_value = Value::from_array(input_ids_array).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create input_ids value: {}", e))
        })?;

        let attention_mask_value = Value::from_array(attention_mask_array).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create attention_mask value: {}", e))
        })?;

        let token_type_ids_value = Value::from_array(token_type_ids_array).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create token_type_ids value: {}", e))
        })?;

        // Run inference and extract data within mutex scope
        let (shape_usize, data_owned) = {
            let mut session = self.session.lock()
                .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to lock session: {}", e)))?;

            let outputs = session.run(ort::inputs![
                "input_ids" => input_ids_value,
                "attention_mask" => attention_mask_value,
                "token_type_ids" => token_type_ids_value,
            ])
                .map_err(|e| CodeGrapherError::EmbeddingError(format!("Inference failed: {}", e)))?;

            // Extract embeddings from output (ORT 2.0 API)
            // Try common output names: last_hidden_state, sentence_embedding, or first output
            let output_value = outputs
                .get("last_hidden_state")
                .or_else(|| outputs.get("sentence_embedding"))
                .or_else(|| {
                    // outputs.iter() returns Iterator<Item=(key, ValueRef)>
                    // We need to get the &Value from the SessionOutputs
                    if let Some((name, _)) = outputs.iter().next() {
                        outputs.get(name)
                    } else {
                        None
                    }
                })
                .ok_or_else(|| CodeGrapherError::EmbeddingError("No output tensor found".to_string()))?;

            // Extract tensor data (use try_extract_tensor in ORT 2.0)
            // Returns (&Shape, &[f32]) tuple
            let (shape, data) = output_value.try_extract_tensor::<f32>()
                .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to extract tensor: {}", e)))?;

            // Convert shape from &[i64] to Vec<usize> and clone data
            let shape_usize: Vec<usize> = shape.as_ref().iter().map(|&x| x as usize).collect();
            let data_owned: Vec<f32> = data.to_vec();

            (shape_usize, data_owned)
        };

        // Mean pooling over sequence dimension (now using owned data)
        let embedding = self.mean_pool_raw(&shape_usize, &data_owned, attention_mask)?;

        // Normalize if configured
        if self.config.normalize {
            Ok(Self::normalize_vec(embedding))
        } else {
            Ok(embedding)
        }
    }

    /// Mean pooling with attention mask (for raw tensor data from ORT)
    fn mean_pool_raw(&self, shape: &[usize], data: &[f32], attention_mask: &[i64]) -> Result<Vec<f32>> {
        // Shape is [batch_size, seq_len, hidden_size]
        if shape.len() != 3 {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Expected 3D tensor, got {}D", shape.len()
            )));
        }

        let batch_size = shape[0];
        let seq_len = shape[1];
        let hidden_size = shape[2];

        if batch_size != 1 {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Expected batch size 1, got {}", batch_size
            )));
        }

        let mut pooled = vec![0.0f32; hidden_size];
        let mut sum_mask = 0.0f32;

        for i in 0..seq_len {
            let mask = attention_mask[i] as f32;
            sum_mask += mask;

            for j in 0..hidden_size {
                // Data is laid out as [batch, seq, hidden]
                let idx = i * hidden_size + j;
                pooled[j] += data[idx] * mask;
            }
        }

        if sum_mask > 0.0 {
            for val in pooled.iter_mut() {
                *val /= sum_mask;
            }
        }

        Ok(pooled)
    }

    /// Normalize vector to unit length
    fn normalize_vec(mut vec: Vec<f32>) -> Vec<f32> {
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in vec.iter_mut() {
                *val /= norm;
            }
        }
        vec
    }
}

#[async_trait]
impl Embedder for OnnxEmbedder {
    fn dimension(&self) -> usize {
        self.config.dimensions
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        debug!("Embedding text (length: {})", text.len());

        // Tokenize
        let (input_ids, attention_mask, token_type_ids) = self.tokenize(text)?;

        // Truncate if needed
        let max_len = self.config.max_length.min(input_ids.len());
        let input_ids = &input_ids[..max_len];
        let attention_mask = &attention_mask[..max_len];
        let token_type_ids = &token_type_ids[..max_len];

        // Run inference (ORT 2.0 session.run() is immutable, no unsafe casting needed)
        self.run_inference(input_ids, attention_mask, token_type_ids)
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        debug!("Embedding batch of {} texts", texts.len());

        let mut embeddings = Vec::with_capacity(texts.len());

        for text in texts {
            let embedding = self.embed(text).await?;
            embeddings.push(embedding);
        }

        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize() {
        let vec = vec![3.0, 4.0, 0.0];
        let normalized = OnnxEmbedder::normalize_vec(vec);

        let norm: f32 = normalized.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        assert!((normalized[0] - 0.6).abs() < 1e-5);
        assert!((normalized[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn test_config() {
        use code_grapher_core::HardwareProfile;
        use crate::profiles::HardwareProfileExt;

        let pro_config = HardwareProfile::Pro.embedder_config();
        assert_eq!(pro_config.dimensions, 1024);
        assert_eq!(pro_config.max_length, 8192);

        let air_config = HardwareProfile::Air.embedder_config();
        assert_eq!(air_config.dimensions, 384);
        assert_eq!(air_config.max_length, 512);
    }
}
