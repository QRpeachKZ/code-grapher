pub mod http;
pub mod profiles;
pub mod tokenizer;

#[cfg(feature = "local")]
pub mod download;
#[cfg(feature = "local")]
pub mod model_loader;
#[cfg(feature = "local")]
pub mod nomic;
#[cfg(feature = "local")]
pub mod onnx;

pub use http::HttpEmbedder;
pub use profiles::{EmbedderConfig, HardwareProfileExt, ModelInfo, RerankerConfig};
pub use tokenizer::CodeTokenizer;

#[cfg(feature = "local")]
pub use download::ModelDownloader;
#[cfg(feature = "local")]
pub use model_loader::{EmbeddingModelConfig, EmbeddingModelLoader, ModelQuantization};
#[cfg(feature = "local")]
pub use nomic::NomicEmbedder;
#[cfg(feature = "local")]
pub use onnx::OnnxEmbedder;

use code_grapher_core::{CodeGrapherError, Embedder, Result};
use std::sync::Arc;
use tracing::info;

/// Embedding model type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingModel {
    /// BGE-small-en-v1.5 (33M params, 384 dims) - ONNX with CoreML
    BgeSmall,
    /// BGE-base-en-v1.5 (110M params, 768 dims) - ONNX with CoreML
    /// Recommended for Apple Silicon - 2x faster than Candle
    BgeBase,
    /// BGE-M3 multilingual (568M params, 1024 dims, 8192 max tokens) - ONNX with CoreML
    /// Best quality, supports dense + sparse + ColBERT embeddings
    /// Recommended for Pro machines with 16GB+ RAM
    BgeM3,
    /// Nomic CodeRankEmbed via Candle (768 dims) - CPU only
    /// Fallback when CoreML is not available
    NomicCodeRank,
}

impl EmbeddingModel {
    /// Get the embedding dimension for this model
    pub fn dimension(&self) -> usize {
        match self {
            EmbeddingModel::BgeSmall => 384,
            EmbeddingModel::BgeBase => 768,
            EmbeddingModel::BgeM3 => 1024,
            EmbeddingModel::NomicCodeRank => 768,
        }
    }

    /// Get the maximum sequence length for this model
    pub fn max_sequence_length(&self) -> usize {
        match self {
            EmbeddingModel::BgeSmall => 512,
            EmbeddingModel::BgeBase => 512,
            EmbeddingModel::BgeM3 => 8192,
            EmbeddingModel::NomicCodeRank => 512,
        }
    }

    /// Parse from string
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "bge-small" => Ok(EmbeddingModel::BgeSmall),
            "bge-base" | "bge" => Ok(EmbeddingModel::BgeBase),
            "bge-m3" | "m3" => Ok(EmbeddingModel::BgeM3),
            "nomic-coderank" | "nomic" | "coderank" => Ok(EmbeddingModel::NomicCodeRank),
            _ => Err(CodeGrapherError::ConfigError(
                format!("Unknown embedding model: {}. Available: bge-small, bge-base, bge-m3, nomic-coderank", s)
            )),
        }
    }

    /// Convert to string
    pub fn as_str(&self) -> &'static str {
        match self {
            EmbeddingModel::BgeSmall => "bge-small",
            EmbeddingModel::BgeBase => "bge-base",
            EmbeddingModel::BgeM3 => "bge-m3",
            EmbeddingModel::NomicCodeRank => "nomic-coderank",
        }
    }

    /// Check if this model uses ONNX (and thus can use CoreML)
    pub fn uses_onnx(&self) -> bool {
        matches!(
            self,
            EmbeddingModel::BgeSmall | EmbeddingModel::BgeBase | EmbeddingModel::BgeM3
        )
    }

    /// Check if this model supports sparse (lexical) embeddings
    pub fn supports_sparse(&self) -> bool {
        matches!(self, EmbeddingModel::BgeM3)
    }

    /// Check if this model supports ColBERT embeddings
    pub fn supports_colbert(&self) -> bool {
        matches!(self, EmbeddingModel::BgeM3)
    }
}

impl Default for EmbeddingModel {
    fn default() -> Self {
        // Use BGE-small by default on macOS for CoreML acceleration
        // It's the fastest option (24s vs 46s for nomic-coderank)
        // With INT8 quantization, it avoids ANE tensor size limits
        #[cfg(target_os = "macos")]
        return EmbeddingModel::BgeSmall;

        // Use Nomic on other platforms (better quality, 768 dims)
        #[cfg(not(target_os = "macos"))]
        return EmbeddingModel::NomicCodeRank;
    }
}

/// Create an embedder instance based on model type (requires "local" feature)
///
/// On macOS, uses INT8 quantization by default for CoreML compatibility.
/// This avoids ANE tensor size limits (16384 elements) and provides:
/// - 75% smaller model size (33MB vs 133MB for bge-small)
/// - 3x faster inference
/// - ~99% quality retention
#[cfg(feature = "local")]
pub async fn create_embedder(model: EmbeddingModel) -> Result<Arc<dyn Embedder>> {
    create_embedder_with_quantization(model, None).await
}

/// Create an embedder with explicit quantization setting (requires "local" feature)
#[cfg(feature = "local")]
pub async fn create_embedder_with_quantization(
    model: EmbeddingModel,
    quantization: Option<ModelQuantization>,
) -> Result<Arc<dyn Embedder>> {
    match model {
        EmbeddingModel::BgeSmall => {
            // Default to FP16 on macOS for CoreML compatibility
            // Note: INT8 quantized ONNX models are NOT compatible with CoreML EP
            // (CoreML doesn't support DynamicQuantize/QLinearMatMul operators)
            let quant = quantization.unwrap_or_else(|| {
                #[cfg(target_os = "macos")]
                return ModelQuantization::FP16;
                #[cfg(not(target_os = "macos"))]
                return ModelQuantization::FP32;
            });

            info!(
                "Loading BGE-small with {} quantization ({:.0}% of original size)",
                quant.as_str(),
                quant.relative_size() * 100.0
            );

            let config = EmbeddingModelConfig::bge_small(quant);
            create_onnx_embedder(config, model.dimension(), model.max_sequence_length()).await
        }
        EmbeddingModel::BgeBase => {
            // Default to FP16 for balance between speed and size
            let quant = quantization.unwrap_or(ModelQuantization::FP16);
            info!("Loading BGE-base with {} quantization", quant.as_str());

            let config = if quant == ModelQuantization::FP32 {
                EmbeddingModelConfig::bge_base_onnx()
            } else {
                // Note: bge-base doesn't have quantized versions in official repo yet
                // Fall back to FP32 for now
                info!("Note: BGE-base quantized versions not available, using FP32");
                EmbeddingModelConfig::bge_base_onnx()
            };
            create_onnx_embedder(config, model.dimension(), model.max_sequence_length()).await
        }
        EmbeddingModel::BgeM3 => {
            // Use FP16 version for better ANE performance on Apple Silicon
            #[cfg(target_os = "macos")]
            let use_fp16 =
                quantization.unwrap_or(ModelQuantization::FP16) == ModelQuantization::FP16;

            #[cfg(target_os = "macos")]
            let config = if use_fp16 {
                info!("Loading BGE-M3 with FP16 quantization for optimal ANE performance");
                EmbeddingModelConfig::bge_m3_fp16()
            } else {
                info!("Loading BGE-M3 with FP32 (full precision)");
                EmbeddingModelConfig::bge_m3()
            };

            #[cfg(not(target_os = "macos"))]
            let config = {
                info!("Loading BGE-M3 with FP32 (CPU mode)");
                EmbeddingModelConfig::bge_m3()
            };

            create_onnx_embedder(config, model.dimension(), model.max_sequence_length()).await
        }
        EmbeddingModel::NomicCodeRank => {
            info!("Loading Nomic CodeRank embedder (Candle-based)");
            let embedder = NomicEmbedder::new().await?;
            Ok(Arc::new(embedder))
        }
    }
}

/// Helper to create ONNX embedder with common setup
#[cfg(feature = "local")]
async fn create_onnx_embedder(
    config: EmbeddingModelConfig,
    dimensions: usize,
    max_length: usize,
) -> Result<Arc<dyn Embedder>> {
    let loader = EmbeddingModelLoader::new().map_err(|e| {
        CodeGrapherError::EmbeddingError(format!("Failed to create model loader: {}", e))
    })?;

    let (model_path, tokenizer_path, _config_path) = loader.download(&config).map_err(|e| {
        CodeGrapherError::EmbeddingError(format!("Failed to download model: {}", e))
    })?;

    let embedder_config = EmbedderConfig {
        model_id: config.repo_id.clone(),
        dimensions,
        max_length,
        normalize: true,
        task_type: None,
    };

    let embedder = OnnxEmbedder::new(&model_path, &tokenizer_path, embedder_config)?;
    Ok(Arc::new(embedder))
}

/// Create an embedder from EmbeddingConfig with backend support
///
/// Supports both local (ONNX/Candle) and HTTP backends.
/// If HTTP backend is configured but unavailable, falls back to local if possible.
/// Note: Local backends require the "local" feature to be enabled.
pub async fn create_embedder_from_config(
    config: &code_grapher_core::EmbeddingConfig,
) -> Result<Arc<dyn Embedder>> {
    use code_grapher_core::ModelBackend;

    let backend = config.effective_backend();

    match backend {
        ModelBackend::Http {
            url,
            model,
            api_key,
            timeout_secs,
        } => {
            let resolved_key = api_key.as_ref().map(|k| code_grapher_core::resolve_env_var(k));
            let dimension = config.expected_dimension();

            info!(
                "Creating HTTP embedder: url={}, model={:?}, dimension={}",
                url,
                model,
                dimension
            );

            let embedder = HttpEmbedder::new(url, model, resolved_key, dimension, timeout_secs)?;

            // Health check
            match embedder.health_check().await {
                Ok(true) => {
                    info!("HTTP embedder health check passed");
                    Ok(Arc::new(embedder))
                }
                Ok(false) => {
                    tracing::warn!(
                        "HTTP embedder health check failed, service may be unavailable"
                    );
                    // Return embedder anyway, let actual requests fail if service is down
                    Ok(Arc::new(embedder))
                }
                Err(e) => {
                    tracing::warn!("HTTP embedder health check error: {}", e);
                    Ok(Arc::new(embedder))
                }
            }
        }
        #[cfg(feature = "local")]
        ModelBackend::Local { model, .. } => {
            let embedding_model = EmbeddingModel::from_str(&model)?;
            create_embedder(embedding_model).await
        }
        #[cfg(not(feature = "local"))]
        ModelBackend::Local { .. } => {
            Err(CodeGrapherError::ConfigError(
                "Local embedding backend requires the 'local' feature. Use HTTP backend for Docker deployments.".to_string()
            ))
        }
    }
}

/// Create an embedder with fallback to secondary config if primary fails
///
/// Useful for scenarios where HTTP backend may be unavailable and local fallback is needed.
///
/// # Example
/// ```ignore
/// let primary = EmbeddingConfig::with_http("http://localhost:8080/embed");
/// let fallback = EmbeddingConfig::default(); // Local BGE model
/// let embedder = create_embedder_with_fallback(&primary, &fallback).await?;
/// ```
pub async fn create_embedder_with_fallback(
    primary_config: &code_grapher_core::EmbeddingConfig,
    fallback_config: &code_grapher_core::EmbeddingConfig,
) -> Result<Arc<dyn Embedder>> {
    match create_embedder_from_config(primary_config).await {
        Ok(embedder) => {
            // For HTTP embedder, do an actual embed test to verify it works
            if primary_config.is_http() {
                match embedder.embed("test").await {
                    Ok(_) => {
                        info!("Primary HTTP embedder verified successfully");
                        Ok(embedder)
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Primary HTTP embedder failed verification: {}, trying fallback",
                            e
                        );
                        create_embedder_from_config(fallback_config).await
                    }
                }
            } else {
                Ok(embedder)
            }
        }
        Err(e) => {
            tracing::warn!("Primary embedder creation failed: {}, trying fallback", e);
            create_embedder_from_config(fallback_config).await
        }
    }
}
