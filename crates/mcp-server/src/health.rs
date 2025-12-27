//! Health check endpoints for Docker and Kubernetes probes.
//!
//! Provides two endpoints:
//! - `/health` - Liveness probe (always returns ok if the service is running)
//! - `/ready` - Readiness probe (checks all dependencies: Qdrant, embedding, reranker)

use axum::{http::StatusCode, routing::get, Json, Router};
use code_grapher_core::config::AppConfig;
use serde::Serialize;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

/// Health check response
#[derive(Debug, Clone, Serialize)]
pub struct HealthResponse {
    /// Overall status: "ok" or "degraded"
    pub status: String,
    /// Application version from Cargo.toml
    pub version: String,
    /// Detailed component health (only in readiness response)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub details: Option<HealthDetails>,
}

/// Detailed health status for all components
#[derive(Debug, Clone, Serialize)]
pub struct HealthDetails {
    /// Qdrant vector database health
    pub qdrant: ComponentHealth,
    /// Embedding service health
    pub embedding: ComponentHealth,
    /// Reranker service health
    pub reranker: ComponentHealth,
}

/// Individual component health status
#[derive(Debug, Clone, Serialize)]
pub struct ComponentHealth {
    /// Status: "healthy", "unhealthy", or "degraded"
    pub status: String,
    /// Optional message with details
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Response latency in milliseconds
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
}

impl ComponentHealth {
    /// Create a healthy component status
    pub fn healthy(latency_ms: Option<u64>) -> Self {
        Self {
            status: "healthy".to_string(),
            message: None,
            latency_ms,
        }
    }

    /// Create a healthy component status with message
    pub fn healthy_with_message(message: impl Into<String>) -> Self {
        Self {
            status: "healthy".to_string(),
            message: Some(message.into()),
            latency_ms: None,
        }
    }

    /// Create an unhealthy component status
    pub fn unhealthy(message: impl Into<String>, latency_ms: Option<u64>) -> Self {
        Self {
            status: "unhealthy".to_string(),
            message: Some(message.into()),
            latency_ms,
        }
    }

    /// Create a degraded component status
    pub fn degraded(message: impl Into<String>, latency_ms: Option<u64>) -> Self {
        Self {
            status: "degraded".to_string(),
            message: Some(message.into()),
            latency_ms,
        }
    }

    /// Check if this component is healthy
    pub fn is_healthy(&self) -> bool {
        self.status == "healthy"
    }
}

/// Cache entry for health check results
struct CacheEntry {
    instant: Instant,
    details: HealthDetails,
}

/// Health checker that caches results to avoid frequent dependency checks
pub struct HealthChecker {
    config: Arc<AppConfig>,
    /// Cache to avoid checking more often than every 5 seconds
    cache: RwLock<Option<CacheEntry>>,
    /// HTTP client for health checks
    client: reqwest::Client,
    /// Cache TTL in seconds
    cache_ttl_secs: u64,
}

impl HealthChecker {
    /// Create a new health checker with the given configuration
    pub fn new(config: Arc<AppConfig>) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_default();

        Self {
            config,
            cache: RwLock::new(None),
            client,
            cache_ttl_secs: 5,
        }
    }

    /// Create a health checker with custom cache TTL (for testing)
    #[cfg(test)]
    pub fn with_cache_ttl(config: Arc<AppConfig>, cache_ttl_secs: u64) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap_or_default();

        Self {
            config,
            cache: RwLock::new(None),
            client,
            cache_ttl_secs,
        }
    }

    /// Liveness probe - quick check that the service is running
    ///
    /// Always returns OK status. Use this for Kubernetes liveness probes.
    pub async fn liveness(&self) -> HealthResponse {
        HealthResponse {
            status: "ok".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            details: None,
        }
    }

    /// Readiness probe - full check of all dependencies
    ///
    /// Checks Qdrant, embedding service, and reranker.
    /// Results are cached for 5 seconds to avoid overloading dependencies.
    pub async fn readiness(&self) -> (StatusCode, HealthResponse) {
        // Check cache first
        {
            let cache = self.cache.read().await;
            if let Some(entry) = cache.as_ref() {
                if entry.instant.elapsed().as_secs() < self.cache_ttl_secs {
                    return self.build_response(&entry.details);
                }
            }
        }

        // Perform health checks
        let details = self.check_all_components().await;

        // Update cache
        {
            let mut cache = self.cache.write().await;
            *cache = Some(CacheEntry {
                instant: Instant::now(),
                details: details.clone(),
            });
        }

        self.build_response(&details)
    }

    /// Build HTTP response from health details
    fn build_response(&self, details: &HealthDetails) -> (StatusCode, HealthResponse) {
        let all_healthy = details.qdrant.is_healthy() && details.embedding.is_healthy();

        let status_code = if all_healthy {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };

        let response = HealthResponse {
            status: if all_healthy { "ok" } else { "degraded" }.to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            details: Some(details.clone()),
        };

        (status_code, response)
    }

    /// Check all components in parallel
    async fn check_all_components(&self) -> HealthDetails {
        let (qdrant, embedding, reranker) = tokio::join!(
            self.check_qdrant(),
            self.check_embedding(),
            self.check_reranker(),
        );

        HealthDetails {
            qdrant,
            embedding,
            reranker,
        }
    }

    /// Check Qdrant health by calling /collections endpoint
    async fn check_qdrant(&self) -> ComponentHealth {
        let start = Instant::now();

        // Qdrant REST API uses port 6333, gRPC uses 6334
        // Try to normalize URL for REST API health check
        let base_url = self.config.storage.qdrant.url.replace(":6334", ":6333");
        let url = format!("{}/collections", base_url);

        match self.client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                ComponentHealth::healthy(Some(start.elapsed().as_millis() as u64))
            }
            Ok(resp) => ComponentHealth::unhealthy(
                format!("HTTP {}", resp.status()),
                Some(start.elapsed().as_millis() as u64),
            ),
            Err(e) => ComponentHealth::unhealthy(e.to_string(), None),
        }
    }

    /// Check embedding service health
    async fn check_embedding(&self) -> ComponentHealth {
        use code_grapher_core::config::ModelBackend;

        match &self.config.embedding.backend {
            Some(ModelBackend::Http { url, .. }) => {
                let start = Instant::now();

                // Try /health endpoint first, then fall back to base URL
                let health_url = if url.ends_with("/embed") {
                    url.replace("/embed", "/health")
                } else {
                    format!("{}/health", url.trim_end_matches('/'))
                };

                match self.client.get(&health_url).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        ComponentHealth::healthy(Some(start.elapsed().as_millis() as u64))
                    }
                    Ok(_) | Err(_) => {
                        // Health endpoint might not exist, try base connection
                        ComponentHealth::degraded(
                            "Health endpoint not available, service may still work",
                            Some(start.elapsed().as_millis() as u64),
                        )
                    }
                }
            }
            Some(ModelBackend::Local { model, .. }) => {
                ComponentHealth::healthy_with_message(format!("Local mode ({})", model))
            }
            None => ComponentHealth::healthy_with_message("Local mode (default)"),
        }
    }

    /// Check reranker service health
    async fn check_reranker(&self) -> ComponentHealth {
        use code_grapher_core::config::ModelBackend;

        if !self.config.reranker.enabled {
            return ComponentHealth::healthy_with_message("Disabled");
        }

        match &self.config.reranker.backend {
            ModelBackend::Http { url, .. } => {
                let start = Instant::now();

                // Try /health endpoint
                let health_url = if url.ends_with("/rerank") {
                    url.replace("/rerank", "/health")
                } else {
                    format!("{}/health", url.trim_end_matches('/'))
                };

                match self.client.get(&health_url).send().await {
                    Ok(resp) if resp.status().is_success() => {
                        ComponentHealth::healthy(Some(start.elapsed().as_millis() as u64))
                    }
                    Ok(_) | Err(_) => ComponentHealth::degraded(
                        "Health endpoint not available, service may still work",
                        Some(start.elapsed().as_millis() as u64),
                    ),
                }
            }
            ModelBackend::Local { model, .. } => {
                ComponentHealth::healthy_with_message(format!("Local mode ({})", model))
            }
        }
    }
}

/// Create an Axum router for health endpoints
///
/// # Endpoints
/// - `GET /health` - Liveness probe (always 200 OK if running)
/// - `GET /ready` - Readiness probe (checks all dependencies)
///
/// # Example
/// ```ignore
/// let config = Arc::new(AppConfig::default());
/// let checker = Arc::new(HealthChecker::new(config));
/// let router = health_router(checker);
/// ```
pub fn health_router(checker: Arc<HealthChecker>) -> Router {
    let checker_liveness = checker.clone();
    let checker_readiness = checker;

    Router::new()
        .route(
            "/health",
            get(move || {
                let checker = checker_liveness.clone();
                async move { Json(checker.liveness().await) }
            }),
        )
        .route(
            "/ready",
            get(move || {
                let checker = checker_readiness.clone();
                async move {
                    let (status, response) = checker.readiness().await;
                    (status, Json(response))
                }
            }),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::config::{ModelBackend, VectorBackend};

    fn create_test_config() -> AppConfig {
        let mut config = AppConfig::default();
        config.storage.backend = VectorBackend::Qdrant;
        config.storage.qdrant.url = "http://localhost:6334".to_string();
        config
    }

    #[tokio::test]
    async fn test_liveness_always_ok() {
        let config = Arc::new(create_test_config());
        let checker = HealthChecker::new(config);

        let response = checker.liveness().await;
        assert_eq!(response.status, "ok");
        assert!(!response.version.is_empty());
        assert!(response.details.is_none());
    }

    #[test]
    fn test_component_health_healthy() {
        let health = ComponentHealth::healthy(Some(10));
        assert!(health.is_healthy());
        assert_eq!(health.status, "healthy");
        assert_eq!(health.latency_ms, Some(10));
    }

    #[test]
    fn test_component_health_unhealthy() {
        let health = ComponentHealth::unhealthy("Connection refused", Some(5));
        assert!(!health.is_healthy());
        assert_eq!(health.status, "unhealthy");
        assert_eq!(health.message, Some("Connection refused".to_string()));
    }

    #[test]
    fn test_component_health_degraded() {
        let health = ComponentHealth::degraded("Slow response", Some(1000));
        assert!(!health.is_healthy());
        assert_eq!(health.status, "degraded");
    }

    #[test]
    fn test_component_health_with_message() {
        let health = ComponentHealth::healthy_with_message("Local mode");
        assert!(health.is_healthy());
        assert_eq!(health.message, Some("Local mode".to_string()));
        assert!(health.latency_ms.is_none());
    }

    #[test]
    fn test_health_response_serialization() {
        let response = HealthResponse {
            status: "ok".to_string(),
            version: "0.1.0".to_string(),
            details: None,
        };

        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("\"status\":\"ok\""));
        assert!(json.contains("\"version\":\"0.1.0\""));
        assert!(!json.contains("details")); // skip_serializing_if works
    }

    #[test]
    fn test_health_response_with_details() {
        let response = HealthResponse {
            status: "degraded".to_string(),
            version: "0.1.0".to_string(),
            details: Some(HealthDetails {
                qdrant: ComponentHealth::healthy(Some(5)),
                embedding: ComponentHealth::unhealthy("timeout", None),
                reranker: ComponentHealth::healthy_with_message("Disabled"),
            }),
        };

        let json = serde_json::to_string(&response).unwrap();
        assert!(json.contains("\"qdrant\""));
        assert!(json.contains("\"embedding\""));
        assert!(json.contains("\"reranker\""));
    }

    #[tokio::test]
    async fn test_check_embedding_local_mode() {
        let mut config = create_test_config();
        config.embedding.backend = Some(ModelBackend::Local {
            model: "bge-small".to_string(),
            device: "cpu".to_string(),
        });

        let checker = HealthChecker::new(Arc::new(config));
        let health = checker.check_embedding().await;

        assert!(health.is_healthy());
        assert!(health.message.unwrap().contains("Local mode"));
    }

    #[tokio::test]
    async fn test_check_reranker_disabled() {
        let mut config = create_test_config();
        config.reranker.enabled = false;

        let checker = HealthChecker::new(Arc::new(config));
        let health = checker.check_reranker().await;

        assert!(health.is_healthy());
        assert_eq!(health.message, Some("Disabled".to_string()));
    }

    #[tokio::test]
    async fn test_check_reranker_local_mode() {
        let mut config = create_test_config();
        config.reranker.enabled = true;
        config.reranker.backend = ModelBackend::Local {
            model: "bge-reranker-m3".to_string(),
            device: "cpu".to_string(),
        };

        let checker = HealthChecker::new(Arc::new(config));
        let health = checker.check_reranker().await;

        assert!(health.is_healthy());
        assert!(health.message.unwrap().contains("Local mode"));
    }

    #[tokio::test]
    async fn test_build_response_all_healthy() {
        let config = Arc::new(create_test_config());
        let checker = HealthChecker::new(config);

        let details = HealthDetails {
            qdrant: ComponentHealth::healthy(Some(5)),
            embedding: ComponentHealth::healthy(Some(10)),
            reranker: ComponentHealth::healthy(Some(15)),
        };

        let (status, response) = checker.build_response(&details);
        assert_eq!(status, StatusCode::OK);
        assert_eq!(response.status, "ok");
    }

    #[tokio::test]
    async fn test_build_response_unhealthy() {
        let config = Arc::new(create_test_config());
        let checker = HealthChecker::new(config);

        let details = HealthDetails {
            qdrant: ComponentHealth::unhealthy("connection refused", None),
            embedding: ComponentHealth::healthy(Some(10)),
            reranker: ComponentHealth::healthy(Some(15)),
        };

        let (status, response) = checker.build_response(&details);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.status, "degraded");
    }

    #[tokio::test]
    async fn test_cache_works() {
        let config = Arc::new(create_test_config());
        let checker = HealthChecker::with_cache_ttl(config, 10); // 10 second TTL

        // First call should populate cache
        let (status1, _) = checker.readiness().await;

        // Second call should use cache (no actual HTTP requests)
        let (status2, _) = checker.readiness().await;

        // Both should return the same status (from cache)
        assert_eq!(status1, status2);
    }
}
