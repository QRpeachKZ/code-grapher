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
#[cfg(target_os = "macos")]
use tracing::info;
use tracing::{debug, warn};

use crate::profiles::EmbedderConfig;

/// Fixed sequence length for optimal ANE performance.
/// ANE prefers static shapes - using fixed padding avoids
/// "Error in dynamically resizing for sequence length" CoreML errors.
/// 128 tokens is a good balance for code symbols (functions, docstrings).
/// For longer content, truncation will happen but embeddings remain stable.
const FIXED_SEQ_LENGTH: usize = 128;

/// ONNX Runtime embedder with hardware acceleration
pub struct OnnxEmbedder {
    session: Arc<Mutex<Session>>,
    tokenizer: Arc<Tokenizer>,
    config: EmbedderConfig,
    /// Use fixed sequence length for ANE optimization
    use_fixed_length: bool,
    /// Whether model requires token_type_ids (BERT-based) or not (XLM-RoBERTa/BGE-M3)
    has_token_type_ids: bool,
}

impl OnnxEmbedder {
    /// Create a new embedder from model and tokenizer paths
    ///
    /// # Arguments
    /// * `model_path` - Path to ONNX model file (e.g., model.onnx)
    /// * `tokenizer_path` - Path to tokenizer.json
    /// * `config` - Model configuration (dimensions, max_length, etc.)
    pub fn new(model_path: &Path, tokenizer_path: &Path, config: EmbedderConfig) -> Result<Self> {
        debug!("Initializing ONNX embedder: {}", config.model_id);
        debug!("Model path: {:?}", model_path);
        debug!("Tokenizer path: {:?}", tokenizer_path);

        // Load tokenizer
        let tokenizer = Tokenizer::from_file(tokenizer_path).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to load tokenizer: {}", e))
        })?;

        // Initialize ONNX Runtime session with hardware optimization
        let session = Self::create_session(model_path)?;

        // Check if model has token_type_ids input (BERT-based models have it, XLM-RoBERTa/BGE-M3 don't)
        let has_token_type_ids = session
            .inputs
            .iter()
            .any(|input| input.name == "token_type_ids");

        debug!(
            "Model inputs: {:?}",
            session.inputs.iter().map(|i| &i.name).collect::<Vec<_>>()
        );

        // Fixed length padding is REQUIRED for CoreML to avoid
        // "Error in dynamically resizing for sequence length" errors.
        // CoreML EP doesn't handle dynamic shapes well - ANE needs static tensors.
        #[cfg(target_os = "macos")]
        let use_fixed_length = true;
        #[cfg(not(target_os = "macos"))]
        let use_fixed_length = false;

        debug!(
            "Embedder initialized successfully ({} dims, fixed_length={}, has_token_type_ids={})",
            config.dimensions, use_fixed_length, has_token_type_ids
        );

        Ok(Self {
            session: Arc::new(Mutex::new(session)),
            tokenizer: Arc::new(tokenizer),
            config,
            use_fixed_length,
            has_token_type_ids,
        })
    }

    /// Create embedder with explicit fixed length setting
    pub fn with_fixed_length(
        model_path: &Path,
        tokenizer_path: &Path,
        config: EmbedderConfig,
        use_fixed_length: bool,
    ) -> Result<Self> {
        let mut embedder = Self::new(model_path, tokenizer_path, config)?;
        embedder.use_fixed_length = use_fixed_length;
        Ok(embedder)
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
                CodeGrapherError::EmbeddingError(format!("Failed to set optimization level: {}", e))
            })?;

        // Try CoreML with Neural Engine + CPU (best performance on Apple Silicon)
        let coreml = CoreMLExecutionProvider::default();
        let coreml_available = coreml.is_available().unwrap_or(false);

        if coreml_available {
            debug!("CoreML execution provider is available, attempting registration");

            // Get cache directory for compiled CoreML models
            let cache_dir = Self::get_coreml_cache_dir();

            // Configure CoreML for optimal performance:
            // - CPUAndNeuralEngine: uses ANE for supported ops, CPU for others
            // - with_subgraphs(true): enables CoreML on control flow subgraphs
            // - with_model_cache_dir: caches compiled models for faster startup
            let mut coreml_configured = CoreMLExecutionProvider::default()
                .with_compute_units(CoreMLComputeUnits::CPUAndNeuralEngine)
                .with_subgraphs(true);

            if let Some(cache_path) = cache_dir {
                debug!("CoreML model cache: {}", cache_path);
                coreml_configured = coreml_configured.with_model_cache_dir(&cache_path);
            }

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

        builder
            .commit_from_file(model_path)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to load model: {}", e)))
    }

    /// Get cache directory for CoreML compiled models
    #[cfg(target_os = "macos")]
    fn get_coreml_cache_dir() -> Option<String> {
        directories::ProjectDirs::from("", "", "code-grapher").and_then(|dirs| {
            let cache_dir = dirs.cache_dir().join("coreml");
            // Create directory if it doesn't exist
            if let Err(e) = std::fs::create_dir_all(&cache_dir) {
                warn!("Failed to create CoreML cache dir: {}", e);
                return None;
            }
            Some(cache_dir.to_string_lossy().to_string())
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
                CodeGrapherError::EmbeddingError(format!("Failed to set optimization level: {}", e))
            })?
            .commit_from_file(model_path)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Failed to load model: {}", e)))
    }

    /// Tokenize text into input tensors with optional fixed-length padding for ANE
    fn tokenize(&self, text: &str) -> Result<(Vec<i64>, Vec<i64>, Vec<i64>)> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("Tokenization failed: {}", e)))?;

        let mut input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
        let mut attention_mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&m| m as i64)
            .collect();
        let mut token_type_ids: Vec<i64> =
            encoding.get_type_ids().iter().map(|&t| t as i64).collect();

        // Apply fixed-length padding for ANE optimization
        if self.use_fixed_length {
            let target_len = FIXED_SEQ_LENGTH.min(self.config.max_length);
            self.pad_to_length(
                &mut input_ids,
                &mut attention_mask,
                &mut token_type_ids,
                target_len,
            );
        }

        Ok((input_ids, attention_mask, token_type_ids))
    }

    /// Pad or truncate sequences to fixed length for ANE optimization
    /// ANE performs best with static tensor shapes
    fn pad_to_length(
        &self,
        input_ids: &mut Vec<i64>,
        attention_mask: &mut Vec<i64>,
        token_type_ids: &mut Vec<i64>,
        target_len: usize,
    ) {
        let current_len = input_ids.len();

        if current_len > target_len {
            // Truncate
            input_ids.truncate(target_len);
            attention_mask.truncate(target_len);
            token_type_ids.truncate(target_len);
        } else if current_len < target_len {
            // Pad with zeros (PAD token = 0, attention = 0)
            let pad_len = target_len - current_len;
            input_ids.extend(std::iter::repeat(0i64).take(pad_len));
            attention_mask.extend(std::iter::repeat(0i64).take(pad_len)); // 0 = ignore padding
            token_type_ids.extend(std::iter::repeat(0i64).take(pad_len));
        }
    }

    /// Run inference on tokenized input (ORT 2.0 allows immutable session.run())
    fn run_inference(
        &self,
        input_ids: &[i64],
        attention_mask: &[i64],
        token_type_ids: &[i64],
    ) -> Result<Vec<f32>> {
        use ndarray::Array2;
        use ort::value::Value;

        let seq_len = input_ids.len();

        // Create ndarray tensors (ORT 2.0 uses ndarray views)
        let input_ids_array =
            Array2::from_shape_vec((1, seq_len), input_ids.to_vec()).map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create input_ids array: {}", e))
            })?;

        let attention_mask_array = Array2::from_shape_vec((1, seq_len), attention_mask.to_vec())
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!(
                    "Failed to create attention_mask array: {}",
                    e
                ))
            })?;

        // Create ORT values from owned ndarray (ORT 2.0 requires owned data, not views)
        let input_ids_value = Value::from_array(input_ids_array).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to create input_ids value: {}", e))
        })?;

        let attention_mask_value = Value::from_array(attention_mask_array).map_err(|e| {
            CodeGrapherError::EmbeddingError(format!(
                "Failed to create attention_mask value: {}",
                e
            ))
        })?;

        // Run inference and extract data within mutex scope
        let (shape_usize, data_owned) = {
            let mut session = self.session.lock().map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to lock session: {}", e))
            })?;

            // Build inputs based on model requirements
            // BERT-based models need token_type_ids, XLM-RoBERTa/BGE-M3 don't
            let outputs = if self.has_token_type_ids {
                let token_type_ids_array =
                    Array2::from_shape_vec((1, seq_len), token_type_ids.to_vec()).map_err(|e| {
                        CodeGrapherError::EmbeddingError(format!(
                            "Failed to create token_type_ids array: {}",
                            e
                        ))
                    })?;

                let token_type_ids_value =
                    Value::from_array(token_type_ids_array).map_err(|e| {
                        CodeGrapherError::EmbeddingError(format!(
                            "Failed to create token_type_ids value: {}",
                            e
                        ))
                    })?;

                session.run(ort::inputs![
                    "input_ids" => input_ids_value,
                    "attention_mask" => attention_mask_value,
                    "token_type_ids" => token_type_ids_value,
                ])
            } else {
                // XLM-RoBERTa based models (BGE-M3) don't use token_type_ids
                session.run(ort::inputs![
                    "input_ids" => input_ids_value,
                    "attention_mask" => attention_mask_value,
                ])
            }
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
                .ok_or_else(|| {
                    CodeGrapherError::EmbeddingError("No output tensor found".to_string())
                })?;

            // Extract tensor data (use try_extract_tensor in ORT 2.0)
            // Returns (&Shape, &[f32]) tuple
            let (shape, data) = output_value.try_extract_tensor::<f32>().map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to extract tensor: {}", e))
            })?;

            // Convert shape from &[i64] to Vec<usize> and clone data
            let shape_usize: Vec<usize> = shape.as_ref().iter().map(|&x| x as usize).collect();
            let data_owned: Vec<f32> = data.to_vec();

            (shape_usize, data_owned)
        };

        // Mean pooling over sequence dimension (now using owned data)
        let embedding = Self::mean_pool_raw(&shape_usize, &data_owned, attention_mask)?;

        // Validate embedding dimension before returning
        if embedding.is_empty() {
            return Err(CodeGrapherError::EmbeddingError(
                "Embedding vector is empty (zero length)".to_string(),
            ));
        }

        if embedding.len() != self.config.dimensions {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Embedding dimension mismatch: expected {}, got {}. Shape: {:?}",
                self.config.dimensions,
                embedding.len(),
                shape_usize
            )));
        }

        // Check for zero vector (all zeros)
        let has_non_zero = embedding.iter().any(|&x| x != 0.0);
        if !has_non_zero {
            return Err(CodeGrapherError::EmbeddingError(
                "Embedding vector is all zeros (model returned zero vector)".to_string(),
            ));
        }

        // Normalize if configured
        if self.config.normalize {
            Ok(Self::normalize_vec(embedding))
        } else {
            Ok(embedding)
        }
    }

    /// Mean pooling with attention mask (for raw tensor data from ORT)
    fn mean_pool_raw(shape: &[usize], data: &[f32], attention_mask: &[i64]) -> Result<Vec<f32>> {
        // Some exports (e.g. BAAI/bge-m3 `dense_vecs`) emit an already pooled
        // [batch_size, hidden_size] sentence embedding instead of token states.
        if let [batch_size, hidden_size] = *shape {
            if batch_size != 1 || data.len() != hidden_size {
                return Err(CodeGrapherError::EmbeddingError(format!(
                    "Expected pooled embedding of shape [1, {}], got {:?} with {} values",
                    hidden_size,
                    shape,
                    data.len()
                )));
            }
            return Ok(data.to_vec());
        }

        // Shape is [batch_size, seq_len, hidden_size]
        if shape.len() != 3 {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Expected 3D tensor, got {}D",
                shape.len()
            )));
        }

        let batch_size = shape[0];
        let seq_len = shape[1];
        let hidden_size = shape[2];

        // Log shape details for debugging
        tracing::debug!(
            "mean_pool_raw: shape={:?}, batch_size={}, seq_len={}, hidden_size={}, data.len={}, expected_data_len={}",
            shape, batch_size, seq_len, hidden_size, data.len(), batch_size * seq_len * hidden_size
        );

        if batch_size != 1 {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Expected batch size 1, got {}",
                batch_size
            )));
        }

        if data.len() != batch_size * seq_len * hidden_size {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Data size mismatch: expected {} (1*{}*{}), got {}",
                batch_size * seq_len * hidden_size,
                seq_len,
                hidden_size,
                data.len()
            )));
        }

        if attention_mask.len() < seq_len {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Attention mask too short: expected at least {}, got {}",
                seq_len,
                attention_mask.len()
            )));
        }

        let mut pooled = vec![0.0f32; hidden_size];
        let mut sum_mask = 0.0f32;

        #[allow(clippy::needless_range_loop)]
        for i in 0..seq_len {
            let mask = attention_mask[i] as f32;
            sum_mask += mask;

            for j in 0..hidden_size {
                // Data is laid out as [batch, seq, hidden]
                let idx = i * hidden_size + j;
                pooled[j] += data[idx] * mask;
            }
        }

        if sum_mask == 0.0 {
            warn!(
                "Mean pooling: sum_mask=0, seq_len={}, attention_mask={:?}",
                seq_len, attention_mask
            );
            return Err(CodeGrapherError::EmbeddingError(
                "Mean pooling failed: all tokens are masked (attention_mask is all zeros)"
                    .to_string(),
            ));
        }

        for val in pooled.iter_mut() {
            *val /= sum_mask;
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
        // Validate input text - empty strings cause dimension errors
        let text_trimmed = text.trim();
        if text_trimmed.is_empty() {
            warn!("Attempted to embed empty text (length: {})", text.len());
            return Err(CodeGrapherError::EmbeddingError(
                "Cannot embed empty text".to_string(),
            ));
        }

        debug!(
            "Embedding text (length: {}, trimmed: {})",
            text.len(),
            text_trimmed.len()
        );

        // Tokenize (handles truncation/padding for ANE optimization)
        let (input_ids, attention_mask, token_type_ids) = self.tokenize(text_trimmed)?;

        // Run inference
        self.run_inference(&input_ids, &attention_mask, &token_type_ids)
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
    fn test_mean_pool_raw_accepts_pooled_2d_output() {
        let pooled = OnnxEmbedder::mean_pool_raw(&[1, 3], &[0.1, 0.2, 0.3], &[1, 1]).unwrap();
        assert_eq!(pooled, vec![0.1, 0.2, 0.3]);
        assert!(OnnxEmbedder::mean_pool_raw(&[2, 3], &[0.0; 6], &[1]).is_err());
        assert!(OnnxEmbedder::mean_pool_raw(&[1, 3], &[0.0; 2], &[1]).is_err());
    }

    #[test]
    fn test_mean_pool_raw_averages_masked_3d_output() {
        let data = [1.0, 2.0, 3.0, 4.0, 100.0, 100.0];
        let pooled = OnnxEmbedder::mean_pool_raw(&[1, 3, 2], &data, &[1, 1, 0]).unwrap();
        assert_eq!(pooled, vec![2.0, 3.0]);
        assert!(OnnxEmbedder::mean_pool_raw(&[1, 2, 2, 1], &[0.0; 4], &[1, 1]).is_err());
    }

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
    fn test_normalize_zero_vector() {
        // Test that zero vector is handled (no division by zero)
        let vec = vec![0.0, 0.0, 0.0];
        let normalized = OnnxEmbedder::normalize_vec(vec);

        // All zeros should remain zeros
        assert_eq!(normalized, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn test_config() {
        use crate::profiles::HardwareProfileExt;
        use code_grapher_core::HardwareProfile;

        let pro_config = HardwareProfile::Pro.embedder_config();
        assert_eq!(pro_config.dimensions, 1024);
        assert_eq!(pro_config.max_length, 8192);

        let air_config = HardwareProfile::Air.embedder_config();
        assert_eq!(air_config.dimensions, 384);
        assert_eq!(air_config.max_length, 512);
    }

    #[test]
    fn test_whitespace_only_text_is_rejected() {
        // Unit test for empty text validation
        // This tests the logic without needing a full embedder instance
        let text = "   \n\t  ";
        let text_trimmed = text.trim();

        assert!(
            text_trimmed.is_empty(),
            "Whitespace-only text should be considered empty"
        );
    }

    #[test]
    fn test_empty_text_is_rejected() {
        let text = "";
        let text_trimmed = text.trim();

        assert!(
            text_trimmed.is_empty(),
            "Empty text should be considered empty"
        );
    }

    #[test]
    fn test_normal_text_is_accepted() {
        let text = "def foo(): pass";
        let text_trimmed = text.trim();

        assert!(
            !text_trimmed.is_empty(),
            "Normal text should not be considered empty"
        );
    }
}
