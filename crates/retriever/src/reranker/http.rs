//! HTTP-based reranker compatible with TEI and Cohere API
//!
//! Supports:
//! - HuggingFace Text Embeddings Inference (TEI) rerank endpoint
//! - Cohere Rerank API format
//! - Bearer token authentication

use async_trait::async_trait;
use code_grapher_core::{CodeGrapherError, NodeKind, Result, SearchResult};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tracing::{debug, warn};

use super::traits::Reranker;

/// HTTP Reranker compatible with TEI and Cohere API
pub struct HttpReranker {
    client: Client,
    url: String,
    model: Option<String>,
    api_key: Option<String>,
    model_name: String,
}

/// TEI/Cohere rerank request format
#[derive(Serialize)]
struct RerankRequest {
    query: String,
    #[serde(rename = "texts")]
    documents: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_n: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    return_documents: Option<bool>,
}

/// Cohere-style rerank response
#[derive(Deserialize)]
struct RerankResponse {
    results: Vec<RerankResult>,
}

#[derive(Deserialize)]
struct RerankResult {
    index: usize,
    #[serde(alias = "relevance_score")]
    score: f32,
}

/// TEI simple response (array of score objects or array of floats)
#[derive(Deserialize)]
#[serde(untagged)]
enum ApiRerankResponse {
    /// Cohere/structured format: { results: [...] }
    Structured(RerankResponse),
    /// TEI array of objects: [{ index, score }, ...]
    TeiArray(Vec<TeiScoreItem>),
    /// Simple scores array: [0.9, 0.8, ...]
    Scores(Vec<f32>),
}

#[derive(Deserialize)]
struct TeiScoreItem {
    index: usize,
    score: f32,
}

impl HttpReranker {
    /// Create a new HTTP reranker
    ///
    /// # Arguments
    /// * `url` - Endpoint URL (e.g., "http://localhost:8080/rerank")
    /// * `model` - Optional model name for APIs that require it
    /// * `api_key` - Optional Bearer token for authentication
    /// * `timeout_secs` - Request timeout in seconds
    pub fn new(
        url: String,
        model: Option<String>,
        api_key: Option<String>,
        timeout_secs: u64,
    ) -> Result<Self> {
        let client = Client::builder()
            .timeout(Duration::from_secs(timeout_secs))
            .build()
            .map_err(|e| {
                CodeGrapherError::RerankingError(format!("Failed to create HTTP client: {}", e))
            })?;

        let model_name = model.clone().unwrap_or_else(|| "http-reranker".to_string());

        Ok(Self {
            client,
            url,
            model,
            api_key,
            model_name,
        })
    }

    /// Create a new HTTP reranker with default timeout (60s)
    pub fn with_defaults(url: String) -> Result<Self> {
        Self::new(url, None, None, 60)
    }

    /// Extract text from SearchResult for scoring
    fn extract_document_text(result: &SearchResult) -> String {
        let mut text = result.node.qualified_name.clone();

        // Add signature if available
        match &result.node.kind {
            NodeKind::Function { signature, .. } | NodeKind::Method { signature, .. } => {
                text.push(' ');
                text.push_str(signature);
            }
            _ => {}
        }

        // Add docstring if available
        if let Some(ref doc) = result.node.docstring {
            text.push(' ');
            text.push_str(doc);
        }

        // Add source code excerpt (first 500 chars)
        if !result.node.source_code.is_empty() {
            text.push(' ');
            let excerpt: String = result.node.source_code.chars().take(500).collect();
            text.push_str(&excerpt);
        }

        text
    }

    /// Perform HTTP rerank request
    async fn rerank_documents(
        &self,
        query: &str,
        documents: &[String],
        top_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        if documents.is_empty() {
            return Ok(vec![]);
        }

        let request = RerankRequest {
            query: query.to_string(),
            documents: documents.to_vec(),
            model: self.model.clone(),
            top_n: Some(top_k),
            return_documents: Some(false),
        };

        let mut req_builder = self.client.post(&self.url).json(&request);

        // Add Bearer token if configured
        if let Some(ref key) = self.api_key {
            req_builder = req_builder.header("Authorization", format!("Bearer {}", key));
        }

        debug!(
            "Sending rerank request to {} with {} documents",
            self.url,
            documents.len()
        );

        let response = req_builder.send().await.map_err(|e| {
            CodeGrapherError::RerankingError(format!("HTTP rerank request failed: {}", e))
        })?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(CodeGrapherError::RerankingError(format!(
                "Rerank API error {}: {}",
                status, body
            )));
        }

        let api_response: ApiRerankResponse = response.json().await.map_err(|e| {
            CodeGrapherError::RerankingError(format!("Failed to parse rerank response: {}", e))
        })?;

        let mut results: Vec<(usize, f32)> = match api_response {
            ApiRerankResponse::Structured(resp) => resp
                .results
                .into_iter()
                .map(|r| (r.index, r.score))
                .collect(),
            ApiRerankResponse::TeiArray(items) => {
                items.into_iter().map(|r| (r.index, r.score)).collect()
            }
            ApiRerankResponse::Scores(scores) => scores.into_iter().enumerate().collect(),
        };

        // Sort by score descending
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Truncate to top_k
        results.truncate(top_k);

        debug!("Rerank returned {} results", results.len());

        Ok(results)
    }

    /// Health check - try to reach the server
    pub async fn health_check(&self) -> Result<bool> {
        // Try /health endpoint first
        let health_url = if self.url.ends_with("/rerank") {
            self.url.replace("/rerank", "/health")
        } else {
            format!("{}/health", self.url.trim_end_matches('/'))
        };

        match self.client.get(&health_url).send().await {
            Ok(resp) => Ok(resp.status().is_success()),
            Err(e) => {
                warn!("Health check failed: {}", e);
                Ok(false)
            }
        }
    }
}

#[async_trait]
impl Reranker for HttpReranker {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<SearchResult>,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        if candidates.is_empty() {
            return Ok(vec![]);
        }

        debug!(
            "HTTP reranking {} candidates for query: {}",
            candidates.len(),
            query
        );

        // Extract document texts for scoring
        let documents: Vec<String> = candidates.iter().map(Self::extract_document_text).collect();

        // Get rerank scores
        let ranked_indices = self.rerank_documents(query, &documents, top_k).await?;

        // Reorder candidates by score
        let mut result = Vec::with_capacity(ranked_indices.len());
        for (index, score) in ranked_indices {
            if index < candidates.len() {
                let mut search_result = candidates[index].clone();
                search_result.score = score;
                result.push(search_result);
            }
        }

        debug!("HTTP rerank complete, returning {} results", result.len());

        Ok(result)
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn is_loaded(&self) -> bool {
        // HTTP reranker is always "loaded" - actual availability checked via health_check
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, Span};
    use std::path::PathBuf;
    use uuid::Uuid;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn create_test_result(name: &str, score: f32) -> SearchResult {
        SearchResult {
            node: CodeNode {
                id: Uuid::new_v4(),
                kind: NodeKind::Function {
                    signature: format!("def {}()", name),
                    is_async: false,
                    decorators: vec![],
                },
                name: name.to_string(),
                qualified_name: name.to_string(),
                file_path: PathBuf::from("test.py"),
                span: Span {
                    start_byte: 0,
                    end_byte: 0,
                    start_line: 1,
                    end_line: 1,
                },
                source_code: String::new(),
                docstring: Some("Test function".to_string()),
                parsed_docstring: None,
                file_hash: String::new(),
                comments: None,
                chunks: Vec::new(),
                branch_tag: code_grapher_core::BranchTag::default(),
                commit_sha: None,
                remote_url: None,
                contract: None,
            },
            score,
        }
    }

    #[tokio::test]
    async fn test_http_reranker_cohere_format() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/rerank"))
            .and(header("Authorization", "Bearer test-token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "results": [
                    {"index": 1, "relevance_score": 0.95},
                    {"index": 0, "relevance_score": 0.75}
                ]
            })))
            .mount(&mock_server)
            .await;

        let reranker = HttpReranker::new(
            format!("{}/rerank", mock_server.uri()),
            None,
            Some("test-token".to_string()),
            30,
        )
        .unwrap();

        let candidates = vec![
            create_test_result("func_a", 0.5),
            create_test_result("func_b", 0.6),
        ];

        let result = reranker.rerank("test query", candidates, 10).await.unwrap();

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].node.name, "func_b"); // Higher score first
        assert!((result[0].score - 0.95).abs() < 0.001);
    }

    #[tokio::test]
    async fn test_http_reranker_tei_array_format() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
                {"index": 0, "score": 0.9},
                {"index": 1, "score": 0.7}
            ])))
            .mount(&mock_server)
            .await;

        let reranker =
            HttpReranker::with_defaults(format!("{}/rerank", mock_server.uri())).unwrap();

        let candidates = vec![
            create_test_result("func_a", 0.5),
            create_test_result("func_b", 0.6),
        ];

        let result = reranker.rerank("test query", candidates, 10).await.unwrap();

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].node.name, "func_a"); // index 0 has higher score
    }

    #[tokio::test]
    async fn test_http_reranker_scores_format() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(vec![0.3, 0.9, 0.5]))
            .mount(&mock_server)
            .await;

        let reranker =
            HttpReranker::with_defaults(format!("{}/rerank", mock_server.uri())).unwrap();

        let candidates = vec![
            create_test_result("func_a", 0.5),
            create_test_result("func_b", 0.5),
            create_test_result("func_c", 0.5),
        ];

        let result = reranker.rerank("test query", candidates, 2).await.unwrap();

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].node.name, "func_b"); // index 1 has highest score (0.9)
        assert_eq!(result[1].node.name, "func_c"); // index 2 has second highest (0.5)
    }

    #[tokio::test]
    async fn test_http_reranker_empty_candidates() {
        let reranker =
            HttpReranker::with_defaults("http://localhost:9999/rerank".to_string()).unwrap();

        let result = reranker.rerank("test query", vec![], 10).await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn test_http_reranker_api_error() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/rerank"))
            .respond_with(ResponseTemplate::new(500).set_body_string("Internal Server Error"))
            .mount(&mock_server)
            .await;

        let reranker =
            HttpReranker::with_defaults(format!("{}/rerank", mock_server.uri())).unwrap();

        let candidates = vec![create_test_result("func_a", 0.5)];

        let result = reranker.rerank("test query", candidates, 10).await;
        assert!(result.is_err());
    }

    #[test]
    fn test_extract_document_text() {
        let result = create_test_result("my_function", 0.5);
        let text = HttpReranker::extract_document_text(&result);

        assert!(text.contains("my_function"));
        assert!(text.contains("def my_function()"));
        assert!(text.contains("Test function"));
    }

    #[test]
    fn test_model_name() {
        let reranker = HttpReranker::new(
            "http://localhost:8080/rerank".to_string(),
            Some("bge-reranker-v2-m3".to_string()),
            None,
            30,
        )
        .unwrap();

        assert_eq!(reranker.model_name(), "bge-reranker-v2-m3");
    }

    #[test]
    fn test_is_loaded() {
        let reranker =
            HttpReranker::with_defaults("http://localhost:8080/rerank".to_string()).unwrap();

        assert!(reranker.is_loaded());
    }
}
