#[cfg(feature = "local")]
pub mod candle;
pub mod http;
pub mod mock;
#[cfg(feature = "local")]
pub mod models;
pub mod traits;

#[cfg(feature = "local")]
pub use candle::CandleReranker;
pub use http::HttpReranker;
pub use mock::MockReranker;
#[cfg(feature = "local")]
pub use models::{ModelConfig, ModelDownloader};
pub use traits::Reranker;

use code_grapher_core::{resolve_env_var, ModelBackend, RerankerConfig, Result};
use std::sync::Arc;
use tracing::info;

#[cfg(not(feature = "local"))]
use code_grapher_core::CodeGrapherError;

/// Create a reranker based on configuration
///
/// Supports both local (Candle) and HTTP backends.
/// Returns None if reranking is disabled.
/// Note: Local backend requires the "local" feature.
pub async fn create_reranker(
    config: &RerankerConfig,
) -> Result<Option<Arc<dyn Reranker + Send + Sync>>> {
    if !config.enabled {
        info!("Reranking is disabled");
        return Ok(None);
    }

    match &config.backend {
        #[cfg(feature = "local")]
        ModelBackend::Local { model, .. } => {
            info!("Creating local Candle reranker with model: {}", model);

            let model_config = match model.to_lowercase().as_str() {
                s if s.contains("minilm") => ModelConfig::minilm(),
                s if s.contains("bge-reranker") || s.contains("bge_reranker") => {
                    ModelConfig::bge_reranker_m3()
                }
                _ => {
                    // Default to MiniLM for unknown models
                    info!("Unknown model '{}', defaulting to MiniLM", model);
                    ModelConfig::minilm()
                }
            };

            let reranker = CandleReranker::with_model(model_config).await?;
            Ok(Some(Arc::new(reranker)))
        }
        #[cfg(not(feature = "local"))]
        ModelBackend::Local { .. } => {
            Err(CodeGrapherError::ConfigError(
                "Local reranker backend requires the 'local' feature. Use HTTP backend for Docker deployments.".to_string()
            ))
        }
        ModelBackend::Http {
            url,
            model,
            api_key,
            timeout_secs,
        } => {
            let resolved_key = api_key.as_ref().map(|k| resolve_env_var(k));

            info!(
                "Creating HTTP reranker: url={}, model={:?}",
                url,
                model
            );

            let reranker = HttpReranker::new(
                url.clone(),
                model.clone(),
                resolved_key,
                *timeout_secs,
            )?;

            // Health check
            match reranker.health_check().await {
                Ok(true) => info!("HTTP reranker health check passed"),
                Ok(false) => {
                    tracing::warn!("HTTP reranker health check failed, service may be unavailable")
                }
                Err(e) => tracing::warn!("HTTP reranker health check error: {}", e),
            }

            Ok(Some(Arc::new(reranker)))
        }
    }
}

/// Create a reranker with fallback to local if HTTP is unavailable
pub async fn create_reranker_with_fallback(
    primary_config: &RerankerConfig,
    fallback_config: &RerankerConfig,
) -> Result<Option<Arc<dyn Reranker + Send + Sync>>> {
    match create_reranker(primary_config).await {
        Ok(reranker) => Ok(reranker),
        Err(e) => {
            tracing::warn!("Primary reranker failed: {}, trying fallback", e);
            create_reranker(fallback_config).await
        }
    }
}
