//! Integration tests for HttpEmbedder using wiremock
//!
//! Tests both OpenAI and TEI API response formats.

use code_grapher_core::Embedder;
use code_grapher_embedder::HttpEmbedder;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Generate a fake embedding vector of given dimension
fn fake_embedding(dimension: usize, seed: f32) -> Vec<f32> {
    (0..dimension).map(|i| (i as f32 * 0.001 + seed) % 1.0).collect()
}

#[tokio::test]
async fn test_openai_format_single_text() {
    let mock_server = MockServer::start().await;

    let embedding = fake_embedding(384, 0.1);
    let response = serde_json::json!({
        "data": [{
            "embedding": embedding,
            "index": 0
        }],
        "model": "text-embedding-ada-002",
        "usage": {
            "prompt_tokens": 5,
            "total_tokens": 5
        }
    });

    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/v1/embeddings", mock_server.uri()),
        Some("text-embedding-ada-002".to_string()),
        None,
        384,
        30,
    )
    .unwrap();

    let result = embedder.embed("hello world").await.unwrap();
    assert_eq!(result.len(), 384);
    assert_eq!(result, embedding);
}

#[tokio::test]
async fn test_openai_format_batch() {
    let mock_server = MockServer::start().await;

    let emb1 = fake_embedding(1024, 0.1);
    let emb2 = fake_embedding(1024, 0.2);
    let emb3 = fake_embedding(1024, 0.3);

    let response = serde_json::json!({
        "data": [
            { "embedding": emb1, "index": 0 },
            { "embedding": emb2, "index": 1 },
            { "embedding": emb3, "index": 2 }
        ]
    });

    Mock::given(method("POST"))
        .and(path("/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/embed", mock_server.uri()),
        None,
        None,
        1024,
        30,
    )
    .unwrap();

    let texts = vec![
        "first text".to_string(),
        "second text".to_string(),
        "third text".to_string(),
    ];
    let results = embedder.embed_batch(&texts).await.unwrap();

    assert_eq!(results.len(), 3);
    assert_eq!(results[0], emb1);
    assert_eq!(results[1], emb2);
    assert_eq!(results[2], emb3);
}

#[tokio::test]
async fn test_openai_format_batch_unordered_response() {
    // OpenAI API may return embeddings in different order than input
    let mock_server = MockServer::start().await;

    let emb0 = fake_embedding(768, 0.0);
    let emb1 = fake_embedding(768, 0.1);
    let emb2 = fake_embedding(768, 0.2);

    // Response with reversed order
    let response = serde_json::json!({
        "data": [
            { "embedding": emb2.clone(), "index": 2 },
            { "embedding": emb0.clone(), "index": 0 },
            { "embedding": emb1.clone(), "index": 1 }
        ]
    });

    Mock::given(method("POST"))
        .and(path("/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/embeddings", mock_server.uri()),
        None,
        None,
        768,
        30,
    )
    .unwrap();

    let texts = vec![
        "text 0".to_string(),
        "text 1".to_string(),
        "text 2".to_string(),
    ];
    let results = embedder.embed_batch(&texts).await.unwrap();

    // Should be sorted by index
    assert_eq!(results[0], emb0);
    assert_eq!(results[1], emb1);
    assert_eq!(results[2], emb2);
}

#[tokio::test]
async fn test_tei_format() {
    // TEI returns flat array of arrays
    let mock_server = MockServer::start().await;

    let emb1 = fake_embedding(384, 0.5);
    let emb2 = fake_embedding(384, 0.6);

    let response = serde_json::json!([emb1, emb2]);

    Mock::given(method("POST"))
        .and(path("/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/embed", mock_server.uri()),
        None,
        None,
        384,
        30,
    )
    .unwrap();

    let texts = vec!["first".to_string(), "second".to_string()];
    let results = embedder.embed_batch(&texts).await.unwrap();

    assert_eq!(results.len(), 2);
    assert_eq!(results[0], emb1);
    assert_eq!(results[1], emb2);
}

#[tokio::test]
async fn test_bearer_token_auth() {
    let mock_server = MockServer::start().await;

    let embedding = fake_embedding(768, 0.1);
    let response = serde_json::json!({
        "data": [{ "embedding": embedding, "index": 0 }]
    });

    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(header("Authorization", "Bearer test-secret-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/v1/embeddings", mock_server.uri()),
        Some("text-embedding-3-small".to_string()),
        Some("test-secret-key".to_string()),
        768,
        30,
    )
    .unwrap();

    let result = embedder.embed("test with auth").await.unwrap();
    assert_eq!(result.len(), 768);
}

#[tokio::test]
async fn test_api_error_response() {
    let mock_server = MockServer::start().await;

    let error_response = serde_json::json!({
        "error": {
            "message": "Invalid API key",
            "type": "invalid_request_error"
        }
    });

    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(401).set_body_json(&error_response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/v1/embeddings", mock_server.uri()),
        None,
        None,
        384,
        30,
    )
    .unwrap();

    let result = embedder.embed("test").await;
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("401") || err_msg.contains("API error"));
}

#[tokio::test]
async fn test_dimension_mismatch() {
    let mock_server = MockServer::start().await;

    // Return 384-dim embedding but expect 1024
    let embedding = fake_embedding(384, 0.1);
    let response = serde_json::json!({
        "data": [{ "embedding": embedding, "index": 0 }]
    });

    Mock::given(method("POST"))
        .and(path("/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/embed", mock_server.uri()),
        None,
        None,
        1024, // Expect 1024 but API returns 384
        30,
    )
    .unwrap();

    let result = embedder.embed("test").await;
    assert!(result.is_err());
    let err_msg = result.unwrap_err().to_string();
    assert!(err_msg.contains("Dimension mismatch"));
}

#[tokio::test]
async fn test_empty_batch() {
    let embedder = HttpEmbedder::new(
        "http://localhost:9999/embed".to_string(),
        None,
        None,
        384,
        30,
    )
    .unwrap();

    // Empty batch should return empty vec without making HTTP call
    let result = embedder.embed_batch(&[]).await.unwrap();
    assert!(result.is_empty());
}

#[tokio::test]
async fn test_health_check_success() {
    let mock_server = MockServer::start().await;

    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200).set_body_string("OK"))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/embed", mock_server.uri()),
        None,
        None,
        384,
        30,
    )
    .unwrap();

    let healthy = embedder.health_check().await.unwrap();
    assert!(healthy);
}

#[tokio::test]
async fn test_health_check_fallback_to_embed() {
    let mock_server = MockServer::start().await;

    // No /health endpoint, but /embed works
    let embedding = fake_embedding(384, 0.1);
    let response = serde_json::json!({
        "data": [{ "embedding": embedding, "index": 0 }]
    });

    Mock::given(method("POST"))
        .and(path("/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(&response))
        .mount(&mock_server)
        .await;

    let embedder = HttpEmbedder::new(
        format!("{}/embed", mock_server.uri()),
        None,
        None,
        384,
        30,
    )
    .unwrap();

    let healthy = embedder.health_check().await.unwrap();
    assert!(healthy);
}

#[tokio::test]
async fn test_dimension_accessor() {
    let embedder = HttpEmbedder::new(
        "http://example.com/embed".to_string(),
        None,
        None,
        1024,
        30,
    )
    .unwrap();

    assert_eq!(embedder.dimension(), 1024);
}

#[tokio::test]
async fn test_model_accessor() {
    let embedder = HttpEmbedder::new(
        "http://example.com/embed".to_string(),
        Some("bge-m3".to_string()),
        None,
        1024,
        30,
    )
    .unwrap();

    assert_eq!(embedder.model(), Some("bge-m3"));
}
