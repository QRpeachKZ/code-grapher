pub mod onnx;
pub mod nomic;
pub mod tokenizer;
pub mod model_loader;
pub mod profiles;
pub mod download;

pub use onnx::OnnxEmbedder;
pub use nomic::NomicEmbedder;
pub use tokenizer::CodeTokenizer;
pub use model_loader::{EmbeddingModelConfig, EmbeddingModelLoader};
pub use profiles::{EmbedderConfig, RerankerConfig, ModelInfo, HardwareProfileExt};
pub use download::ModelDownloader;

use code_grapher_core::{Embedder, Result, CodeGrapherError};
use std::sync::Arc;

/// Embedding model type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingModel {
    /// BGE-small-en-v1.5 (33M params, 384 dims) - legacy ONNX
    BgeSmall,
    /// Nomic CodeRankEmbed (137M params, 768 dims) - code-specific
    NomicCodeRank,
}

impl EmbeddingModel {
    /// Get the embedding dimension for this model
    pub fn dimension(&self) -> usize {
        match self {
            EmbeddingModel::BgeSmall => 384,
            EmbeddingModel::NomicCodeRank => 768,
        }
    }

    /// Parse from string
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "bge-small" | "bge" => Ok(EmbeddingModel::BgeSmall),
            "nomic-coderank" | "nomic" | "coderank" => Ok(EmbeddingModel::NomicCodeRank),
            _ => Err(CodeGrapherError::ConfigError(
                format!("Unknown embedding model: {}", s)
            )),
        }
    }

    /// Convert to string
    pub fn as_str(&self) -> &'static str {
        match self {
            EmbeddingModel::BgeSmall => "bge-small",
            EmbeddingModel::NomicCodeRank => "nomic-coderank",
        }
    }
}

impl Default for EmbeddingModel {
    fn default() -> Self {
        // Use Nomic by default for better code understanding
        EmbeddingModel::NomicCodeRank
    }
}

/// Create an embedder instance based on model type
pub async fn create_embedder(model: EmbeddingModel) -> Result<Arc<dyn Embedder>> {
    match model {
        EmbeddingModel::BgeSmall => {
            let config = EmbeddingModelConfig::bge_small();
            let loader = EmbeddingModelLoader::new().map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create model loader: {}", e))
            })?;

            let (model_path, tokenizer_path, _config_path) = loader.download(&config).map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to download model: {}", e))
            })?;

            let embedder_config = EmbedderConfig {
                model_id: config.repo_id.clone(),
                dimensions: model.dimension(),
                max_length: 512,
                normalize: true,
                task_type: None,
            };

            let embedder = OnnxEmbedder::new(&model_path, &tokenizer_path, embedder_config)?;
            Ok(Arc::new(embedder))
        }
        EmbeddingModel::NomicCodeRank => {
            let embedder = NomicEmbedder::new().await?;
            Ok(Arc::new(embedder))
        }
    }
}
