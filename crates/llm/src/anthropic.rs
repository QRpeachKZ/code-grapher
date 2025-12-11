//! Anthropic Claude API client for code description generation.

use crate::prompt::{DescriptionPrompt, SYSTEM_PROMPT};
use async_trait::async_trait;
use backon::{ExponentialBuilder, Retryable};
use code_grapher_core::{CodeChunk, CodeGrapherError, DescriptionGenerator, LLMConfig, Result};
use governor::{Quota, RateLimiter};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, warn};

/// Anthropic API client for generating code descriptions
pub struct AnthropicGenerator {
    client: Client,
    config: LLMConfig,
    rate_limiter: Arc<
        RateLimiter<
            governor::state::NotKeyed,
            governor::state::InMemoryState,
            governor::clock::DefaultClock,
        >,
    >,
}

#[derive(Debug, Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    system: String,
    messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Debug, Deserialize)]
struct AnthropicResponse {
    content: Vec<ContentBlock>,
}

#[derive(Debug, Deserialize)]
struct ContentBlock {
    text: String,
}

impl AnthropicGenerator {
    /// Create a new Anthropic generator with the given configuration
    pub fn new(config: LLMConfig) -> Result<Self> {
        let api_key = config.get_api_key().ok_or_else(|| {
            CodeGrapherError::ConfigError(
                "Anthropic API key is required. Set ANTHROPIC_API_KEY environment variable."
                    .to_string(),
            )
        })?;

        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .default_headers({
                let mut headers = reqwest::header::HeaderMap::new();
                headers.insert(
                    "x-api-key",
                    api_key.parse().map_err(|_| {
                        CodeGrapherError::ConfigError("Invalid API key format".to_string())
                    })?,
                );
                headers.insert(
                    "anthropic-version",
                    "2023-06-01"
                        .parse()
                        .expect("static anthropic-version header is valid"),
                );
                headers.insert(
                    reqwest::header::CONTENT_TYPE,
                    "application/json"
                        .parse()
                        .expect("static content-type header is valid"),
                );
                headers
            })
            .build()
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create HTTP client: {}", e))
            })?;

        // Create rate limiter based on config
        let rpm = config.rate_limit_rpm as u32;
        let rpm_nonzero = NonZeroU32::new(rpm)
            .or_else(|| NonZeroU32::new(60))
            .expect("fallback 60 is non-zero");
        let quota = Quota::per_minute(rpm_nonzero);
        let rate_limiter = Arc::new(RateLimiter::direct(quota));

        Ok(Self {
            client,
            config,
            rate_limiter,
        })
    }

    /// Get the API endpoint
    fn endpoint(&self) -> &str {
        self.config
            .endpoint
            .as_deref()
            .unwrap_or("https://api.anthropic.com/v1/messages")
    }

    /// Get the model name
    fn model(&self) -> &str {
        &self.config.model
    }

    /// Make an API request with rate limiting and retry
    async fn request(&self, prompt: &str) -> Result<String> {
        // Wait for rate limiter
        self.rate_limiter.until_ready().await;

        let request = AnthropicRequest {
            model: self.model().to_string(),
            max_tokens: self.config.max_tokens as u32,
            system: SYSTEM_PROMPT.to_string(),
            messages: vec![Message {
                role: "user".to_string(),
                content: prompt.to_string(),
            }],
            temperature: Some(self.config.temperature),
        };

        let backoff = ExponentialBuilder::default()
            .with_max_delay(Duration::from_secs(30))
            .with_max_times(10);

        let response = (|| async {
            let resp = self
                .client
                .post(self.endpoint())
                .json(&request)
                .send()
                .await
                .map_err(|e| {
                    warn!("HTTP request failed: {}", e);
                    CodeGrapherError::EmbeddingError(format!("HTTP request failed: {}", e))
                })?;

            let status = resp.status();

            if status.is_success() {
                let api_response: AnthropicResponse = resp.json().await.map_err(|e| {
                    CodeGrapherError::EmbeddingError(format!("Failed to parse response: {}", e))
                })?;

                Ok(api_response)
            } else if status.as_u16() == 429 || status.as_u16() >= 500 {
                // Rate limit or server error - retry
                let body = resp
                    .text()
                    .await
                    .unwrap_or_else(|_| "<unable to read response body>".to_string());
                warn!("Retryable error {}: {}", status, body);
                Err(CodeGrapherError::EmbeddingError(format!(
                    "API error {}: {}",
                    status, body
                )))
            } else {
                // Client error - don't retry
                let body = resp
                    .text()
                    .await
                    .unwrap_or_else(|_| "<unable to read response body>".to_string());
                Err(CodeGrapherError::EmbeddingError(format!(
                    "API error {}: {}",
                    status, body
                )))
            }
        })
        .retry(backoff)
        .when(|e| {
            // Only retry on transient errors (rate limit or server errors)
            if let CodeGrapherError::EmbeddingError(msg) = e {
                msg.contains("429") || msg.contains("50")
            } else {
                false
            }
        })
        .await?;

        // Extract text from response
        response
            .content
            .first()
            .map(|block| block.text.clone())
            .ok_or_else(|| CodeGrapherError::EmbeddingError("Empty response from API".to_string()))
    }
}

#[async_trait]
impl DescriptionGenerator for AnthropicGenerator {
    async fn generate(&self, chunk: &CodeChunk, context: Option<&str>) -> Result<String> {
        // Skip small chunks
        let min_size = self.config.min_chunk_size;
        if chunk.content.len() < min_size {
            debug!("Skipping small chunk ({} bytes)", chunk.content.len());
            return Ok(String::new());
        }

        let prompt = DescriptionPrompt::single(chunk, context);
        let description = self.request(&prompt).await?;

        Ok(description.trim().to_string())
    }

    async fn generate_batch(
        &self,
        chunks: &[&CodeChunk],
        contexts: &[Option<&str>],
    ) -> Result<Vec<String>> {
        let batch_size = self.config.batch_size;
        let min_size = self.config.min_chunk_size;

        let mut all_descriptions = Vec::with_capacity(chunks.len());

        // Filter out small chunks but track their indices
        let mut valid_chunks: Vec<(usize, &CodeChunk, Option<&str>)> = Vec::new();
        for (i, (chunk, ctx)) in chunks.iter().zip(contexts.iter()).enumerate() {
            if chunk.content.len() >= min_size {
                valid_chunks.push((i, *chunk, *ctx));
            }
        }

        // Process in batches
        for batch in valid_chunks.chunks(batch_size) {
            let batch_chunks: Vec<&CodeChunk> = batch.iter().map(|(_, c, _)| *c).collect();
            let batch_contexts: Vec<Option<&str>> = batch.iter().map(|(_, _, ctx)| *ctx).collect();

            let prompt = DescriptionPrompt::batch(&batch_chunks, &batch_contexts);
            let response = self.request(&prompt).await?;
            let descriptions = DescriptionPrompt::parse_batch_response(&response, batch.len());

            // Map descriptions back to original indices
            for ((idx, _, _), desc) in batch.iter().zip(descriptions.into_iter()) {
                while all_descriptions.len() < *idx {
                    all_descriptions.push(String::new());
                }
                all_descriptions.push(desc);
            }
        }

        // Fill remaining with empty strings
        while all_descriptions.len() < chunks.len() {
            all_descriptions.push(String::new());
        }

        Ok(all_descriptions)
    }

    async fn health_check(&self) -> bool {
        // Simple health check - try to make a minimal request
        let test_chunk = CodeChunk {
            content: "def test(): pass".to_string(),
            span: code_grapher_core::Span {
                start_byte: 0,
                end_byte: 16,
                start_line: 1,
                end_line: 1,
            },
            kind: code_grapher_core::ChunkType::Definition,
            parent_id: uuid::Uuid::nil(),
            llm_description: None,
            context: None,
        };

        match self.generate(&test_chunk, None).await {
            Ok(_) => true,
            Err(e) => {
                warn!("Health check failed: {}", e);
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::LLMProvider;

    fn test_config() -> LLMConfig {
        let mut config = LLMConfig {
            enabled: true,
            provider: LLMProvider::Anthropic,
            model: "claude-3-haiku-20240307".to_string(),
            endpoint: None,
            api_key: Some("test-key".to_string()),
            max_tokens: 256,
            temperature: 0.0,
            batch_size: 5,
            rate_limit_rpm: 60,
            min_chunk_size: 50,
        };
        config.api_key = Some("test-key".to_string());
        config
    }

    #[test]
    fn test_generator_creation() {
        let config = test_config();
        let generator = AnthropicGenerator::new(config);
        assert!(generator.is_ok());
    }

    #[test]
    fn test_generator_without_api_key() {
        let mut config = test_config();
        config.api_key = None;
        // Also need to clear env var for this test
        std::env::remove_var("ANTHROPIC_API_KEY");
        let generator = AnthropicGenerator::new(config);
        assert!(generator.is_err());
    }
}
