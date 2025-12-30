use anyhow::{Context, Result};
use hf_hub::{api::sync::Api, Repo, RepoType};
use std::path::{Path, PathBuf};
use tracing::debug;

/// Model quantization type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelQuantization {
    /// Full precision (FP32) - largest, slowest, most accurate
    FP32,
    /// Half precision (FP16) - 50% smaller, 2x faster on GPU/ANE
    FP16,
    /// 4-bit quantization - 75% smaller, 4x faster, minimal quality loss
    Q4,
    /// 4-bit quantization with FP16 activations - best balance for inference
    Q4F16,
    /// Dynamic INT8 quantization - 75% smaller, 3x faster, ~99% quality retention
    /// Recommended for CoreML to avoid ANE tensor size limits
    INT8,
}

impl ModelQuantization {
    /// Get the file suffix for this quantization type
    pub fn file_suffix(&self) -> &'static str {
        match self {
            ModelQuantization::FP32 => "",
            ModelQuantization::FP16 => "_fp16",
            ModelQuantization::Q4 => "_q4",
            ModelQuantization::Q4F16 => "_q4f16",
            ModelQuantization::INT8 => "_quantized",
        }
    }

    /// Get the relative size compared to FP32
    pub fn relative_size(&self) -> f32 {
        match self {
            ModelQuantization::FP32 => 1.0,
            ModelQuantization::FP16 => 0.5,
            ModelQuantization::Q4 => 0.25,
            ModelQuantization::Q4F16 => 0.27,
            ModelQuantization::INT8 => 0.25,
        }
    }

    /// Parse from string (e.g., "int8", "fp16", "q4")
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "fp32" | "float32" | "full" => Ok(ModelQuantization::FP32),
            "fp16" | "float16" | "half" => Ok(ModelQuantization::FP16),
            "q4" | "int4" => Ok(ModelQuantization::Q4),
            "q4f16" | "q4_f16" => Ok(ModelQuantization::Q4F16),
            "int8" | "quantized" | "dynamic" => Ok(ModelQuantization::INT8),
            _ => Err(anyhow::anyhow!(
                "Unknown quantization type: {}. Available: fp32, fp16, q4, q4f16, int8",
                s
            )),
        }
    }

    /// Convert to string representation
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelQuantization::FP32 => "fp32",
            ModelQuantization::FP16 => "fp16",
            ModelQuantization::Q4 => "q4",
            ModelQuantization::Q4F16 => "q4f16",
            ModelQuantization::INT8 => "int8",
        }
    }
}

impl Default for ModelQuantization {
    fn default() -> Self {
        // Default to FP16 on macOS for CoreML compatibility
        // Note: INT8 ONNX models are NOT compatible with CoreML EP
        // (CoreML doesn't support DynamicQuantize/QLinearMatMul operators)
        #[cfg(target_os = "macos")]
        return ModelQuantization::FP16;

        #[cfg(not(target_os = "macos"))]
        return ModelQuantization::FP32;
    }
}

/// Configuration for embedding models
#[derive(Debug, Clone)]
pub struct EmbeddingModelConfig {
    pub repo_id: String,
    pub model_file: String, // safetensors or gguf
    pub tokenizer_file: String,
    pub config_file: String,
}

impl EmbeddingModelConfig {
    /// BGE-small-en-v1.5 (33M params, 384 dims, general-purpose)
    /// Uses ONNX format with CoreML acceleration on Apple Silicon
    ///
    /// Supports multiple quantization levels from official onnx-community repo
    pub fn bge_small(quantization: ModelQuantization) -> Self {
        let suffix = quantization.file_suffix();
        Self {
            repo_id: "onnx-community/bge-small-en-v1.5-ONNX".to_string(),
            model_file: format!("onnx/model{}.onnx", suffix),
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }

    /// Nomic CodeRankEmbed replacement (safetensors for Candle)
    /// Using BAAI/bge-base-en-v1.5 (768 dims, standard BERT)
    pub fn nomic_coderank() -> Self {
        Self {
            repo_id: "BAAI/bge-base-en-v1.5".to_string(),
            model_file: "model.safetensors".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }

    /// BGE-base-en-v1.5 ONNX version for CoreML acceleration
    /// 768 dims, same as nomic-coderank but with ONNX format
    pub fn bge_base_onnx() -> Self {
        Self {
            repo_id: "BAAI/bge-base-en-v1.5".to_string(),
            model_file: "onnx/model.onnx".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }

    /// BGE-M3 multilingual model (1024 dims, 8192 max tokens) - FP32
    /// Full precision ONNX (~2.2GB) from BAAI repo
    /// Supports dense, sparse (lexical), and ColBERT embeddings
    pub fn bge_m3() -> Self {
        Self {
            repo_id: "BAAI/bge-m3".to_string(),
            model_file: "onnx/model.onnx".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }

    /// BGE-M3 with FP16 quantization for optimal ANE performance
    /// ~1.13GB model size from Xenova/bge-m3 repo (optimized for transformers.js)
    /// Recommended for Apple Silicon with CoreML
    pub fn bge_m3_fp16() -> Self {
        Self {
            repo_id: "Xenova/bge-m3".to_string(),
            model_file: "onnx/model_fp16.onnx".to_string(),
            tokenizer_file: "tokenizer.json".to_string(), // in root, not onnx/
            config_file: "config.json".to_string(),
        }
    }
}

/// Download and cache embedding model files from HuggingFace Hub
pub struct EmbeddingModelLoader {
    cache_dir: PathBuf,
    api: Api,
}

impl EmbeddingModelLoader {
    /// Create a new model loader
    pub fn new() -> Result<Self> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .context("Failed to get project directories")?;

        let cache_dir = dirs.data_dir().join("models").join("embeddings");
        std::fs::create_dir_all(&cache_dir)
            .context("Failed to create embeddings cache directory")?;

        let api = Api::new().context("Failed to initialize HuggingFace API")?;

        Ok(Self { cache_dir, api })
    }

    /// Download model files if not already cached
    ///
    /// Returns paths to: (model_file, tokenizer_file, config_file)
    pub fn download(&self, config: &EmbeddingModelConfig) -> Result<(PathBuf, PathBuf, PathBuf)> {
        debug!("Loading embedding model: {}", config.repo_id);
        debug!("Model file: {}", config.model_file);

        let repo = self
            .api
            .repo(Repo::new(config.repo_id.clone(), RepoType::Model));

        // Download model file
        debug!("Downloading model file: {}", config.model_file);
        let model_path = repo
            .get(&config.model_file)
            .with_context(|| format!("Failed to download model file: {}", config.model_file))?;

        // Download external data file if it exists (for models with separated weights)
        // ONNX models from onnx-community often use external data files (model.onnx_data)
        let data_file = format!("{}_data", config.model_file);
        debug!("Checking for external data file: {}", data_file);
        if let Ok(_data_path) = repo.get(&data_file) {
            debug!("Downloaded external data file: {}", data_file);
        } else {
            debug!("No external data file found (model weights are embedded)");
        }

        // Download tokenizer (with retry logic for potential hf-hub issues)
        debug!("Downloading tokenizer: {}", config.tokenizer_file);
        let tokenizer_path = match repo.get(&config.tokenizer_file) {
            Ok(path) => path,
            Err(e) => {
                // Fallback: try to get from cache or download directly
                debug!("hf-hub failed to get tokenizer: {}. Checking cache...", e);

                let cache_path = std::path::PathBuf::from(format!(
                    "{}/.cache/huggingface/hub/models--{}/snapshots",
                    std::env::var("HOME").unwrap_or_default(),
                    config.repo_id.replace("/", "--")
                ));

                let mut cached_file = None;
                if cache_path.exists() {
                    if let Ok(entries) = std::fs::read_dir(&cache_path) {
                        for entry in entries.filter_map(|e| e.ok()) {
                            let f = entry.path().join(&config.tokenizer_file);
                            if f.exists() {
                                debug!("Found tokenizer in cache: {:?}", f);
                                cached_file = Some(f);
                                break;
                            }
                        }
                    }
                }

                if let Some(f) = cached_file {
                    f
                } else {
                    // Fallback 2: Try curling it directly
                    let fallback_path = self
                        .cache_dir
                        .join(config.repo_id.replace("/", "_"))
                        .join(&config.tokenizer_file);

                    if let Some(parent) = fallback_path.parent() {
                        std::fs::create_dir_all(parent).ok();
                    }

                    let url = format!(
                        "https://huggingface.co/{}/resolve/main/{}",
                        config.repo_id, config.tokenizer_file
                    );
                    debug!("Attempting fallback download via curl: {}", url);

                    let status = std::process::Command::new("curl")
                        .arg("-L")
                        .arg("-o")
                        .arg(&fallback_path)
                        .arg(&url)
                        .arg("-s")
                        .status();

                    if let Ok(status) = status {
                        if status.success() && fallback_path.exists() {
                            debug!("Fallback download successful: {:?}", fallback_path);
                            fallback_path
                        } else {
                            return Err(anyhow::anyhow!(
                                "Failed to download tokenizer: {} - {}",
                                config.tokenizer_file,
                                e
                            ));
                        }
                    } else {
                        return Err(anyhow::anyhow!(
                            "Failed to execute curl for tokenizer: {}",
                            e
                        ));
                    }
                }
            }
        };

        // Download config
        debug!("Downloading config: {}", config.config_file);
        let config_path = match repo.get(&config.config_file) {
            Ok(path) => path,
            Err(e) => {
                debug!("hf-hub failed to get config: {}. Checking cache...", e);
                // Fallback 2: Try curling it directly
                let fallback_path = self
                    .cache_dir
                    .join(config.repo_id.replace("/", "_"))
                    .join(&config.config_file);

                if let Some(parent) = fallback_path.parent() {
                    std::fs::create_dir_all(parent).ok();
                }

                let url = format!(
                    "https://huggingface.co/{}/resolve/main/{}",
                    config.repo_id, config.config_file
                );
                debug!("Attempting fallback download via curl: {}", url);

                let status = std::process::Command::new("curl")
                    .arg("-L")
                    .arg("-o")
                    .arg(&fallback_path)
                    .arg(&url)
                    .arg("-s")
                    .status();

                if let Ok(status) = status {
                    if status.success() && fallback_path.exists() {
                        debug!("Fallback download successful: {:?}", fallback_path);
                        fallback_path
                    } else {
                        return Err(anyhow::anyhow!(
                            "Failed to download config: {} - {}",
                            config.config_file,
                            e
                        ));
                    }
                } else {
                    return Err(anyhow::anyhow!("Failed to execute curl for config: {}", e));
                }
            }
        };

        debug!("Model files loaded successfully");

        Ok((model_path, tokenizer_path, config_path))
    }

    /// Get the cache directory path
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Check if a model is already cached
    pub fn is_cached(&self, config: &EmbeddingModelConfig) -> bool {
        let repo = self
            .api
            .repo(Repo::new(config.repo_id.clone(), RepoType::Model));

        // Try to get paths without downloading (they'll be cached locally by hf-hub)
        let model_exists = repo.get(&config.model_file).is_ok();
        let tokenizer_exists = repo.get(&config.tokenizer_file).is_ok();
        let config_exists = repo.get(&config.config_file).is_ok();

        model_exists && tokenizer_exists && config_exists
    }
}

impl Default for EmbeddingModelLoader {
    fn default() -> Self {
        Self::new().expect("Failed to create embedding model loader")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantization_from_str() {
        assert_eq!(
            ModelQuantization::from_str("fp32").unwrap(),
            ModelQuantization::FP32
        );
        assert_eq!(
            ModelQuantization::from_str("fp16").unwrap(),
            ModelQuantization::FP16
        );
        assert_eq!(
            ModelQuantization::from_str("int8").unwrap(),
            ModelQuantization::INT8
        );
        assert_eq!(
            ModelQuantization::from_str("q4").unwrap(),
            ModelQuantization::Q4
        );
        assert_eq!(
            ModelQuantization::from_str("q4f16").unwrap(),
            ModelQuantization::Q4F16
        );
    }

    #[test]
    fn test_quantization_file_suffix() {
        assert_eq!(ModelQuantization::FP32.file_suffix(), "");
        assert_eq!(ModelQuantization::FP16.file_suffix(), "_fp16");
        assert_eq!(ModelQuantization::INT8.file_suffix(), "_quantized");
        assert_eq!(ModelQuantization::Q4.file_suffix(), "_q4");
        assert_eq!(ModelQuantization::Q4F16.file_suffix(), "_q4f16");
    }

    #[test]
    fn test_bge_small_config() {
        let config = EmbeddingModelConfig::bge_small(ModelQuantization::FP32);
        assert_eq!(config.repo_id, "onnx-community/bge-small-en-v1.5-ONNX");
        assert_eq!(config.model_file, "onnx/model.onnx");

        let config_fp16 = EmbeddingModelConfig::bge_small(ModelQuantization::FP16);
        assert_eq!(config_fp16.model_file, "onnx/model_fp16.onnx");

        let config_int8 = EmbeddingModelConfig::bge_small(ModelQuantization::INT8);
        assert_eq!(config_int8.model_file, "onnx/model_quantized.onnx");
    }

    #[test]
    fn test_nomic_coderank_config() {
        let config = EmbeddingModelConfig::nomic_coderank();
        assert_eq!(config.repo_id, "BAAI/bge-base-en-v1.5");
        assert_eq!(config.model_file, "model.safetensors");
    }

    #[test]
    fn test_bge_m3_config() {
        let config = EmbeddingModelConfig::bge_m3();
        assert_eq!(config.repo_id, "BAAI/bge-m3");
        assert_eq!(config.model_file, "onnx/model.onnx");
    }

    #[test]
    fn test_bge_m3_fp16_config() {
        let config = EmbeddingModelConfig::bge_m3_fp16();
        // FP16 version from Xenova repo (optimized for transformers.js)
        assert_eq!(config.repo_id, "Xenova/bge-m3");
        assert_eq!(config.model_file, "onnx/model_fp16.onnx");
    }

    #[test]
    fn test_loader_creation() {
        let loader = EmbeddingModelLoader::new();
        assert!(loader.is_ok());
    }

    #[test]
    fn test_quantization_default() {
        let default = ModelQuantization::default();
        // Default to FP16 on macOS for CoreML compatibility
        // (INT8 ONNX models are NOT compatible with CoreML EP)
        #[cfg(target_os = "macos")]
        assert_eq!(default, ModelQuantization::FP16);
        #[cfg(not(target_os = "macos"))]
        assert_eq!(default, ModelQuantization::FP32);
    }

    #[test]
    fn test_quantization_relative_size() {
        assert_eq!(ModelQuantization::FP32.relative_size(), 1.0);
        assert_eq!(ModelQuantization::FP16.relative_size(), 0.5);
        assert_eq!(ModelQuantization::INT8.relative_size(), 0.25);
    }
}
