//! HTTP Embedder compatible with OpenAI API and TEI (Text Embeddings Inference)
//!
//! Supports two API formats:
//! - OpenAI Embeddings API (POST /v1/embeddings or /embeddings)
//! - TEI (Hugging Face Text Embeddings Inference)

use async_trait::async_trait;
use code_grapher_core::{CodeGrapherError, Embedder, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tracing::{debug, warn};

/// HTTP Embedder that calls external embedding API
///
/// Compatible with:
/// - OpenAI Embeddings API (<https://api.openai.com/v1/embeddings>)
/// - TEI (Text Embeddings Inference) from HuggingFace
/// - Any OpenAI-compatible embedding service
pub struct HttpEmbedder {
    client: Client,
    url: String,
    model: Option<String>,
    api_key: Option<String>,
    dimension: usize,
}

/// OpenAI-compatible request format
#[derive(Serialize)]
struct EmbeddingRequest {
    input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
}

/// OpenAI-compatible response format
#[derive(Deserialize)]
struct OpenAIResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
    index: usize,
}

/// API response - supports both OpenAI and TEI formats
#[derive(Deserialize)]
#[serde(untagged)]
#[allow(clippy::upper_case_acronyms)]
enum ApiResponse {
    /// OpenAI format: { "data": [{ "embedding": [...], "index": 0 }] }
    OpenAI(OpenAIResponse),
    /// TEI format: [[...], [...]]
    Tei(Vec<Vec<f32>>),
}

impl HttpEmbedder {
    /// Create a new HTTP embedder
    ///
    /// # Arguments
    /// * `url` - API endpoint URL (e.g., "http://localhost:8080/embed")
    /// * `model` - Model name for API (optional, some APIs require it)
    /// * `api_key` - Bearer token for authorization (optional)
    /// * `dimension` - Expected embedding dimension for validation
    /// * `timeout_secs` - Request timeout in seconds
    pub fn new(
        url: String,
        model: Option<String>,
        api_key: Option<String>,
        dimension: usize,
        timeout_secs: u64,
    ) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create HTTP client: {}", e))
            })?;

        Ok(Self {
            client,
            url,
            model,
            api_key,
            dimension,
        })
    }

    /// Create from config
    pub fn from_config(
        url: String,
        model: Option<String>,
        api_key: Option<String>,
        dimension: usize,
    ) -> Result<Self> {
        Self::new(url, model, api_key, dimension, 30)
    }

    /// Check if the embedding server is reachable
    pub async fn health_check(&self) -> Result<bool> {
        // Try common health endpoints
        let base_url = self
            .url
            .trim_end_matches("/embed")
            .trim_end_matches("/embeddings")
            .trim_end_matches("/v1/embeddings");

        let health_endpoints = [format!("{}/health", base_url), format!("{}/", base_url)];

        for endpoint in health_endpoints {
            match self.client.get(&endpoint).send().await {
                Ok(resp) if resp.status().is_success() => {
                    debug!("Health check passed for {}", endpoint);
                    return Ok(true);
                }
                Ok(resp) => {
                    debug!("Health check returned {} for {}", resp.status(), endpoint);
                }
                Err(e) => {
                    debug!("Health check failed for {}: {}", endpoint, e);
                }
            }
        }

        // If no health endpoint works, try a minimal embedding request
        match self.embed("test").await {
            Ok(_) => Ok(true),
            Err(_) => Ok(false),
        }
    }

    /// Get the configured URL
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Get the configured model name
    pub fn model(&self) -> Option<&str> {
        self.model.as_deref()
    }
}

#[async_trait]
impl Embedder for HttpEmbedder {
    fn dimension(&self) -> usize {
        self.dimension
    }

    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let embeddings = self.embed_batch(&[text.to_string()]).await?;
        embeddings
            .into_iter()
            .next()
            .ok_or_else(|| CodeGrapherError::EmbeddingError("Empty response from API".into()))
    }

    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let request = EmbeddingRequest {
            input: texts.to_vec(),
            model: self.model.clone(),
        };

        let mut req_builder = self.client.post(&self.url).json(&request);

        // Add Bearer token if configured
        if let Some(ref key) = self.api_key {
            req_builder = req_builder.header("Authorization", format!("Bearer {}", key));
        }

        debug!(
            "Sending embedding request to {} for {} texts",
            self.url,
            texts.len()
        );

        let response = req_builder
            .send()
            .await
            .map_err(|e| CodeGrapherError::EmbeddingError(format!("HTTP request failed: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(CodeGrapherError::EmbeddingError(format!(
                "API error {}: {}",
                status, body
            )));
        }

        let api_response: ApiResponse = response.json().await.map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to parse response: {}", e))
        })?;

        let embeddings = match api_response {
            ApiResponse::OpenAI(resp) => {
                // Sort by index to ensure correct ordering
                let mut sorted: Vec<_> = resp.data.into_iter().collect();
                sorted.sort_by_key(|d| d.index);
                sorted.into_iter().map(|d| d.embedding).collect()
            }
            ApiResponse::Tei(embeddings) => embeddings,
        };

        // Validate dimensions
        for (i, emb) in embeddings.iter().enumerate() {
            if emb.len() != self.dimension {
                warn!(
                    "Dimension mismatch at index {}: expected {}, got {}",
                    i,
                    self.dimension,
                    emb.len()
                );
                return Err(CodeGrapherError::EmbeddingError(format!(
                    "Dimension mismatch: expected {}, got {}",
                    self.dimension,
                    emb.len()
                )));
            }
        }

        // Validate we got the expected number of embeddings
        if embeddings.len() != texts.len() {
            return Err(CodeGrapherError::EmbeddingError(format!(
                "Expected {} embeddings, got {}",
                texts.len(),
                embeddings.len()
            )));
        }

        debug!("Received {} embeddings from API", embeddings.len());
        Ok(embeddings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_http_embedder_creation() {
        let embedder = HttpEmbedder::new(
            "http://localhost:8080/embed".to_string(),
            Some("bge-m3".to_string()),
            Some("test-api-key".to_string()),
            1024,
            30,
        );
        assert!(embedder.is_ok());
        let embedder = embedder.unwrap();
        assert_eq!(embedder.dimension(), 1024);
        assert_eq!(embedder.url(), "http://localhost:8080/embed");
        assert_eq!(embedder.model(), Some("bge-m3"));
    }

    #[test]
    fn test_http_embedder_from_config() {
        let embedder =
            HttpEmbedder::from_config("http://localhost:8080/embed".to_string(), None, None, 384);
        assert!(embedder.is_ok());
        let embedder = embedder.unwrap();
        assert_eq!(embedder.dimension(), 384);
        assert_eq!(embedder.model(), None);
    }

    #[test]
    fn test_embedding_request_serialization() {
        let request = EmbeddingRequest {
            input: vec!["hello".to_string(), "world".to_string()],
            model: Some("text-embedding-ada-002".to_string()),
        };
        let json = serde_json::to_string(&request).unwrap();
        assert!(json.contains("\"input\":[\"hello\",\"world\"]"));
        assert!(json.contains("\"model\":\"text-embedding-ada-002\""));
    }

    #[test]
    fn test_embedding_request_no_model() {
        let request = EmbeddingRequest {
            input: vec!["test".to_string()],
            model: None,
        };
        let json = serde_json::to_string(&request).unwrap();
        assert!(!json.contains("model"));
    }

    #[test]
    fn test_openai_response_parsing() {
        let json = r#"{
            "data": [
                {"embedding": [0.1, 0.2, 0.3], "index": 0},
                {"embedding": [0.4, 0.5, 0.6], "index": 1}
            ]
        }"#;
        let response: ApiResponse = serde_json::from_str(json).unwrap();
        match response {
            ApiResponse::OpenAI(resp) => {
                assert_eq!(resp.data.len(), 2);
                assert_eq!(resp.data[0].index, 0);
                assert_eq!(resp.data[0].embedding, vec![0.1, 0.2, 0.3]);
            }
            _ => panic!("Expected OpenAI response"),
        }
    }

    #[test]
    fn test_tei_response_parsing() {
        let json = r#"[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]"#;
        let response: ApiResponse = serde_json::from_str(json).unwrap();
        match response {
            ApiResponse::Tei(embeddings) => {
                assert_eq!(embeddings.len(), 2);
                assert_eq!(embeddings[0], vec![0.1, 0.2, 0.3]);
            }
            _ => panic!("Expected TEI response"),
        }
    }
}
