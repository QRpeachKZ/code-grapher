/// Model download and caching from HuggingFace Hub
///
/// Downloads ONNX models and tokenizers, with caching in ~/.cache/huggingface/
use code_grapher_core::{CodeGrapherError, HardwareProfile, Result};
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

use crate::profiles::{EmbedderConfig, HardwareProfileExt};

/// Model downloader for HuggingFace models
pub struct ModelDownloader {
    cache_dir: PathBuf,
}

impl ModelDownloader {
    /// Create a new downloader with default cache directory
    pub fn new() -> Result<Self> {
        let cache_dir = Self::default_cache_dir()?;
        fs::create_dir_all(&cache_dir).map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to create cache dir: {}", e))
        })?;

        Ok(Self { cache_dir })
    }

    /// Get default HuggingFace cache directory
    fn default_cache_dir() -> Result<PathBuf> {
        let home = dirs::home_dir().ok_or_else(|| {
            CodeGrapherError::ConfigError("Could not determine home directory".to_string())
        })?;

        Ok(home.join(".cache").join("huggingface").join("hub"))
    }

    /// Download model and tokenizer for a given configuration
    ///
    /// Returns paths: (model_path, tokenizer_path)
    pub async fn download(&self, config: &EmbedderConfig) -> Result<(PathBuf, PathBuf)> {
        info!("Downloading model: {}", config.model_id);

        let model_dir = self.get_model_dir(&config.model_id);
        fs::create_dir_all(&model_dir).map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to create model dir: {}", e))
        })?;

        // Download model file (ONNX)
        let model_path = self
            .download_file(
                &config.model_id,
                "onnx/model.onnx",
                &model_dir.join("model.onnx"),
            )
            .await?;

        // Download tokenizer
        let tokenizer_path = self
            .download_file(
                &config.model_id,
                "tokenizer.json",
                &model_dir.join("tokenizer.json"),
            )
            .await?;

        info!("Model downloaded successfully to: {:?}", model_dir);

        Ok((model_path, tokenizer_path))
    }

    /// Get local directory for a model
    fn get_model_dir(&self, model_id: &str) -> PathBuf {
        // Convert "org/model" to "models--org--model"
        let sanitized = model_id.replace('/', "--");
        self.cache_dir.join(format!("models--{}", sanitized))
    }

    /// Download a single file from HuggingFace Hub
    async fn download_file(
        &self,
        model_id: &str,
        file_name: &str,
        dest_path: &Path,
    ) -> Result<PathBuf> {
        // Check if file already exists
        if dest_path.exists() {
            debug!("File already cached: {:?}", dest_path);
            return Ok(dest_path.to_path_buf());
        }

        info!("Downloading: {} from {}", file_name, model_id);

        // Construct HuggingFace Hub URL
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            model_id, file_name
        );

        // Download file
        let response = reqwest::get(&url).await.map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to download {}: {}", file_name, e))
        })?;

        if !response.status().is_success() {
            return Err(CodeGrapherError::StorageError(format!(
                "Failed to download {}: HTTP {}",
                file_name,
                response.status()
            )));
        }

        let bytes = response.bytes().await.map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to read response: {}", e))
        })?;

        // Write to file
        fs::write(dest_path, &bytes)
            .map_err(|e| CodeGrapherError::StorageError(format!("Failed to write file: {}", e)))?;

        info!("Downloaded {} ({} bytes)", file_name, bytes.len());

        Ok(dest_path.to_path_buf())
    }

    /// Check if model is already downloaded
    pub fn is_model_cached(&self, config: &EmbedderConfig) -> bool {
        let model_dir = self.get_model_dir(&config.model_id);
        let model_path = model_dir.join("model.onnx");
        let tokenizer_path = model_dir.join("tokenizer.json");

        model_path.exists() && tokenizer_path.exists()
    }

    /// Get paths for a cached model (doesn't download)
    pub fn get_model_paths(&self, config: &EmbedderConfig) -> Result<(PathBuf, PathBuf)> {
        let model_dir = self.get_model_dir(&config.model_id);
        let model_path = model_dir.join("model.onnx");
        let tokenizer_path = model_dir.join("tokenizer.json");

        if !model_path.exists() || !tokenizer_path.exists() {
            return Err(CodeGrapherError::StorageError(format!(
                "Model not cached: {}. Run 'code-grapher models download' first.",
                config.model_id
            )));
        }

        Ok((model_path, tokenizer_path))
    }

    /// Download all models for a hardware profile
    pub async fn download_for_profile(&self, profile: HardwareProfile) -> Result<()> {
        info!("Downloading models for profile: {}", profile);

        let embedder_config = profile.embedder_config();
        let reranker_config = profile.reranker_config();

        // Download embedder
        info!("Downloading embedder: {}", embedder_config.model_id);
        self.download(&embedder_config).await?;

        // Download reranker if enabled
        if reranker_config.enabled {
            info!("Downloading reranker: {}", reranker_config.model_id);
            // Reranker uses same download structure
            let reranker_embedder_config = EmbedderConfig {
                model_id: reranker_config.model_id.clone(),
                dimensions: 1,
                max_length: reranker_config.max_length,
                normalize: false,
                task_type: None,
            };
            self.download(&reranker_embedder_config).await?;
        }

        info!("All models downloaded for {} profile", profile);

        Ok(())
    }

    /// Get cache size in bytes
    pub fn cache_size(&self) -> Result<u64> {
        let mut total = 0;

        if self.cache_dir.exists() {
            for entry in fs::read_dir(&self.cache_dir).map_err(|e| {
                CodeGrapherError::StorageError(format!("Failed to read cache dir: {}", e))
            })? {
                let entry = entry.map_err(|e| {
                    CodeGrapherError::StorageError(format!("Failed to read entry: {}", e))
                })?;

                if entry.path().is_file() {
                    if let Ok(metadata) = entry.metadata() {
                        total += metadata.len();
                    }
                }
            }
        }

        Ok(total)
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
    fn test_model_dir_sanitization() {
        let downloader = ModelDownloader::new().unwrap();
        let model_dir = downloader.get_model_dir("jinaai/jina-embeddings-v3");

        assert!(model_dir
            .to_string_lossy()
            .contains("jinaai--jina-embeddings-v3"));
    }

    #[test]
    fn test_cache_dir() {
        let cache_dir = ModelDownloader::default_cache_dir().unwrap();
        assert!(cache_dir.to_string_lossy().contains(".cache"));
        assert!(cache_dir.to_string_lossy().contains("huggingface"));
    }
}
