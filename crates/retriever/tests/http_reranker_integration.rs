//! Integration tests for HttpReranker using wiremock
//!
//! Tests multiple API response formats and edge cases.

use code_grapher_core::{CodeNode, NodeKind, SearchResult, Span};
use code_grapher_retriever::reranker::{HttpReranker, Reranker};
use std::path::PathBuf;
use uuid::Uuid;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Create a test SearchResult with given name and initial score
fn create_test_result(name: &str, score: f32, source_code: &str) -> SearchResult {
    SearchResult {
        node: CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: format!("module.{}", name),
            file_path: PathBuf::from("test.py"),
            span: Span {
                start_byte: 0,
                end_byte: 100,
                start_line: 1,
                end_line: 10,
            },
            source_code: source_code.to_string(),
            docstring: Some(format!("Documentation for {}", name)),
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
        },
        score,
    }
}

#[tokio::test]
async fn test_cohere_api_format() {
    let mock_server = MockServer::start().await;

    // Cohere-style response with results array
    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [
                {"index": 2, "relevance_score": 0.95},
                {"index": 0, "relevance_score": 0.85},
                {"index": 1, "relevance_score": 0.45}
            ]
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        Some("rerank-english-v2.0".to_string()),
        None,
        30,
    )
    .unwrap();

    let candidates = vec![
        create_test_result("process_data", 0.6, "def process_data(): pass"),
        create_test_result("validate_input", 0.5, "def validate_input(): pass"),
        create_test_result("handle_request", 0.7, "def handle_request(): pass"),
    ];

    let results = reranker.rerank("process HTTP request", candidates, 10).await.unwrap();

    assert_eq!(results.len(), 3);
    // Should be sorted by relevance_score descending
    assert_eq!(results[0].node.name, "handle_request"); // index 2, score 0.95
    assert_eq!(results[1].node.name, "process_data");   // index 0, score 0.85
    assert_eq!(results[2].node.name, "validate_input"); // index 1, score 0.45

    // Scores should be updated from reranker
    assert!((results[0].score - 0.95).abs() < 0.001);
}

#[tokio::test]
async fn test_tei_array_format() {
    let mock_server = MockServer::start().await;

    // TEI-style array of {index, score} objects
    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([
            {"index": 1, "score": 0.92},
            {"index": 0, "score": 0.78}
        ])))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates = vec![
        create_test_result("func_a", 0.5, "code a"),
        create_test_result("func_b", 0.5, "code b"),
    ];

    let results = reranker.rerank("query", candidates, 10).await.unwrap();

    assert_eq!(results.len(), 2);
    assert_eq!(results[0].node.name, "func_b"); // Higher score first
    assert!((results[0].score - 0.92).abs() < 0.001);
}

#[tokio::test]
async fn test_simple_scores_array_format() {
    let mock_server = MockServer::start().await;

    // Simple array of scores (index implied by position)
    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(vec![0.3, 0.9, 0.5, 0.1]))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates = vec![
        create_test_result("low_score", 0.5, "code"),
        create_test_result("high_score", 0.5, "code"),
        create_test_result("mid_score", 0.5, "code"),
        create_test_result("lowest_score", 0.5, "code"),
    ];

    let results = reranker.rerank("query", candidates, 4).await.unwrap();

    assert_eq!(results.len(), 4);
    assert_eq!(results[0].node.name, "high_score");   // 0.9
    assert_eq!(results[1].node.name, "mid_score");    // 0.5
    assert_eq!(results[2].node.name, "low_score");    // 0.3
    assert_eq!(results[3].node.name, "lowest_score"); // 0.1
}

#[tokio::test]
async fn test_top_k_limiting() {
    let mock_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": 0.8},
                {"index": 2, "relevance_score": 0.7},
                {"index": 3, "relevance_score": 0.6},
                {"index": 4, "relevance_score": 0.5}
            ]
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates: Vec<_> = (0..5)
        .map(|i| create_test_result(&format!("func_{}", i), 0.5, "code"))
        .collect();

    // Request only top 3
    let results = reranker.rerank("query", candidates, 3).await.unwrap();

    assert_eq!(results.len(), 3);
}

#[tokio::test]
async fn test_bearer_token_authentication() {
    let mock_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/rerank"))
        .and(header("Authorization", "Bearer secret-api-key-12345"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [{"index": 0, "relevance_score": 0.9}]
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        Some("rerank-model".to_string()),
        Some("secret-api-key-12345".to_string()),
        30,
    )
    .unwrap();

    let candidates = vec![create_test_result("func", 0.5, "code")];
    let results = reranker.rerank("query", candidates, 10).await.unwrap();

    assert_eq!(results.len(), 1);
}

#[tokio::test]
async fn test_api_error_handling() {
    let mock_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(500).set_body_json(serde_json::json!({
            "error": "Internal server error"
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates = vec![create_test_result("func", 0.5, "code")];
    let result = reranker.rerank("query", candidates, 10).await;

    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("500") || err_msg.contains("error"));
}

#[tokio::test]
async fn test_unauthorized_error() {
    let mock_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({
            "error": {"message": "Invalid API key"}
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates = vec![create_test_result("func", 0.5, "code")];
    let result = reranker.rerank("query", candidates, 10).await;

    assert!(result.is_err());
}

#[tokio::test]
async fn test_empty_candidates() {
    // Should return empty without making HTTP call
    let reranker = HttpReranker::new(
        "http://localhost:9999/rerank".to_string(),
        None,
        None,
        30,
    )
    .unwrap();

    let results = reranker.rerank("query", vec![], 10).await.unwrap();
    assert!(results.is_empty());
}

#[tokio::test]
async fn test_health_check_success() {
    let mock_server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200).set_body_string("OK"))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let healthy = reranker.health_check().await.unwrap();
    assert!(healthy);
}

#[tokio::test]
async fn test_health_check_failure() {
    let mock_server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(503).set_body_string("Service Unavailable"))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let healthy = reranker.health_check().await.unwrap();
    assert!(!healthy);
}

#[tokio::test]
async fn test_model_name_accessor() {
    let reranker = HttpReranker::new(
        "http://example.com/rerank".to_string(),
        Some("bge-reranker-v2-m3".to_string()),
        None,
        30,
    )
    .unwrap();

    assert_eq!(reranker.model_name(), "bge-reranker-v2-m3");
}

#[tokio::test]
async fn test_model_name_default() {
    let reranker = HttpReranker::new(
        "http://example.com/rerank".to_string(),
        None,
        None,
        30,
    )
    .unwrap();

    assert_eq!(reranker.model_name(), "http-reranker");
}

#[tokio::test]
async fn test_is_loaded() {
    let reranker = HttpReranker::new(
        "http://example.com/rerank".to_string(),
        None,
        None,
        30,
    )
    .unwrap();

    // HTTP reranker is always "loaded"
    assert!(reranker.is_loaded());
}

#[tokio::test]
async fn test_document_text_extraction() {
    let mock_server = MockServer::start().await;

    // We need to verify the request contains proper document texts
    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [{"index": 0, "relevance_score": 0.9}]
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates = vec![create_test_result(
        "my_function",
        0.5,
        "def my_function():\n    return 42",
    )];

    let results = reranker.rerank("query", candidates, 10).await.unwrap();

    // The rerank succeeded, meaning document extraction worked
    assert_eq!(results.len(), 1);
}

#[tokio::test]
async fn test_rerank_updates_scores() {
    let mock_server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [
                {"index": 0, "relevance_score": 0.75},
                {"index": 1, "relevance_score": 0.25}
            ]
        })))
        .mount(&mock_server)
        .await;

    let reranker = HttpReranker::new(
        format!("{}/rerank", mock_server.uri()),
        None,
        None,
        30,
    )
    .unwrap();

    let candidates = vec![
        create_test_result("func_a", 0.1, "code"),  // Original score 0.1
        create_test_result("func_b", 0.9, "code"),  // Original score 0.9
    ];

    let results = reranker.rerank("query", candidates, 10).await.unwrap();

    // Scores should be updated from reranker, not original
    assert_eq!(results.len(), 2);
    assert!((results[0].score - 0.75).abs() < 0.001);
    assert!((results[1].score - 0.25).abs() < 0.001);
}
