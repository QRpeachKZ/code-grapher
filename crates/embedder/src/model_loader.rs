use anyhow::{Context, Result};
use hf_hub::{api::sync::Api, Repo, RepoType};
use std::path::{Path, PathBuf};
use tracing::debug;

/// Configuration for embedding models
#[derive(Debug, Clone)]
pub struct EmbeddingModelConfig {
    pub repo_id: String,
    pub model_file: String,  // safetensors or gguf
    pub tokenizer_file: String,
    pub config_file: String,
}

impl EmbeddingModelConfig {
    /// BGE-small-en-v1.5 (33M params, 384 dims, general-purpose)
    /// Uses ONNX format with CoreML acceleration on Apple Silicon
    pub fn bge_small() -> Self {
        Self {
            repo_id: "BAAI/bge-small-en-v1.5".to_string(),
            model_file: "onnx/model.onnx".to_string(), // ONNX version in onnx/ subfolder
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }

    /// Nomic CodeRankEmbed replacement
    /// Using BAAI/bge-base-en-v1.5 (768 dims, standard BERT)
    pub fn nomic_coderank() -> Self {
        Self {
            repo_id: "BAAI/bge-base-en-v1.5".to_string(),
            model_file: "model.safetensors".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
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

        let repo = self.api.repo(Repo::new(
            config.repo_id.clone(),
            RepoType::Model,
        ));

        // Download model file
        debug!("Downloading model file: {}", config.model_file);
        let model_path = repo
            .get(&config.model_file)
            .with_context(|| format!("Failed to download model file: {}", config.model_file))?;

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
                    let fallback_path = self.cache_dir
                        .join(config.repo_id.replace("/", "_"))
                        .join(&config.tokenizer_file);
                    
                    if let Some(parent) = fallback_path.parent() {
                        std::fs::create_dir_all(parent).ok();
                    }

                    let url = format!("https://huggingface.co/{}/resolve/main/{}", config.repo_id, config.tokenizer_file);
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
                            return Err(anyhow::anyhow!("Failed to download tokenizer: {} - {}", config.tokenizer_file, e));
                        }
                    } else {
                        return Err(anyhow::anyhow!("Failed to execute curl for tokenizer: {}", e));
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
                let fallback_path = self.cache_dir
                    .join(config.repo_id.replace("/", "_"))
                    .join(&config.config_file);
                
                if let Some(parent) = fallback_path.parent() {
                    std::fs::create_dir_all(parent).ok();
                }

                let url = format!("https://huggingface.co/{}/resolve/main/{}", config.repo_id, config.config_file);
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
                         return Err(anyhow::anyhow!("Failed to download config: {} - {}", config.config_file, e));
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
        let repo = self.api.repo(Repo::new(
            config.repo_id.clone(),
            RepoType::Model,
        ));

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
    fn test_bge_small_config() {
        let config = EmbeddingModelConfig::bge_small();
        assert_eq!(config.repo_id, "BAAI/bge-small-en-v1.5");
        assert_eq!(config.model_file, "model.onnx");
    }

    #[test]
    fn test_nomic_coderank_config() {
        let config = EmbeddingModelConfig::nomic_coderank();
        assert_eq!(config.repo_id, "BAAI/bge-base-en-v1.5");
        assert_eq!(config.model_file, "model.safetensors");
    }

    #[test]
    fn test_loader_creation() {
        let loader = EmbeddingModelLoader::new();
        assert!(loader.is_ok());
    }
}
