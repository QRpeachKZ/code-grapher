use anyhow::{Context, Result};
use hf_hub::{api::sync::Api, Repo, RepoType};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// Configuration for reranking models
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub repo_id: String,
    pub model_file: String,
    pub tokenizer_file: String,
    pub config_file: String,
}

impl ModelConfig {
    /// MiniLM cross-encoder (22M params, fast, good for code)
    pub fn minilm() -> Self {
        Self {
            repo_id: "cross-encoder/ms-marco-MiniLM-L-6-v2".to_string(),
            model_file: "pytorch_model.bin".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }

    /// BGE reranker v2-m3 (568M params, multilingual, higher quality)
    pub fn bge_reranker_m3() -> Self {
        Self {
            repo_id: "BAAI/bge-reranker-v2-m3".to_string(),
            model_file: "pytorch_model.bin".to_string(),
            tokenizer_file: "tokenizer.json".to_string(),
            config_file: "config.json".to_string(),
        }
    }
}

/// Download and cache model files from HuggingFace Hub
pub struct ModelDownloader {
    cache_dir: PathBuf,
    api: Api,
}

impl ModelDownloader {
    /// Create a new model downloader
    pub fn new() -> Result<Self> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .context("Failed to get project directories")?;

        let cache_dir = dirs.data_dir().join("models");
        std::fs::create_dir_all(&cache_dir)
            .context("Failed to create models cache directory")?;

        let api = Api::new().context("Failed to initialize HuggingFace API")?;

        Ok(Self { cache_dir, api })
    }

    /// Download model files if not already cached
    ///
    /// Returns paths to: (model_file, tokenizer_file, config_file)
    pub fn download(&self, config: &ModelConfig) -> Result<(PathBuf, PathBuf, PathBuf)> {
        info!("Checking model cache for: {}", config.repo_id);

        let repo = self.api.repo(Repo::new(
            config.repo_id.clone(),
            RepoType::Model,
        ));

        // Download model file
        info!("Downloading model file: {}", config.model_file);
        let model_path = repo
            .get(&config.model_file)
            .with_context(|| format!("Failed to download model file: {}", config.model_file))?;

        // Download tokenizer
        info!("Downloading tokenizer: {}", config.tokenizer_file);
        let tokenizer_path = repo
            .get(&config.tokenizer_file)
            .with_context(|| format!("Failed to download tokenizer: {}", config.tokenizer_file))?;

        // Download config
        info!("Downloading config: {}", config.config_file);
        let config_path = repo
            .get(&config.config_file)
            .with_context(|| format!("Failed to download config: {}", config.config_file))?;

        info!("Model files cached successfully");

        Ok((model_path, tokenizer_path, config_path))
    }

    /// Get the cache directory path
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Check if a model is already cached
    pub fn is_cached(&self, config: &ModelConfig) -> bool {
        // HuggingFace Hub uses its own cache, so we just check if files are accessible
        let repo = self.api.repo(Repo::new(
            config.repo_id.clone(),
            RepoType::Model,
        ));

        // Try to get paths without downloading
        let model_exists = repo.get(&config.model_file).is_ok();
        let tokenizer_exists = repo.get(&config.tokenizer_file).is_ok();
        let config_exists = repo.get(&config.config_file).is_ok();

        model_exists && tokenizer_exists && config_exists
    }
}

impl Default for ModelDownloader {
    fn default() -> Self {
        Self::new().expect("Failed to create model downloader")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_config_minilm() {
        let config = ModelConfig::minilm();
        assert_eq!(config.repo_id, "cross-encoder/ms-marco-MiniLM-L-6-v2");
        assert_eq!(config.model_file, "pytorch_model.bin");
    }

    #[test]
    fn test_model_config_bge() {
        let config = ModelConfig::bge_reranker_m3();
        assert_eq!(config.repo_id, "BAAI/bge-reranker-v2-m3");
    }

    #[test]
    fn test_downloader_creation() {
        let downloader = ModelDownloader::new();
        assert!(downloader.is_ok());
    }
}
