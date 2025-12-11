//! Ollama API client for code description generation.

use crate::prompt::{DescriptionPrompt, SYSTEM_PROMPT};
use async_trait::async_trait;
use backon::{ExponentialBuilder, Retryable};
use code_grapher_core::{CodeChunk, CodeGrapherError, DescriptionGenerator, LLMConfig, Result};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tracing::{debug, info, warn};

/// Default Ollama endpoint
const DEFAULT_OLLAMA_ENDPOINT: &str = "http://localhost:11434";

/// Ollama API client for generating code descriptions
pub struct OllamaGenerator {
    client: Client,
    config: LLMConfig,
    endpoint: String,
}

#[derive(Debug, Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    system: String,
    stream: bool,
    options: OllamaOptions,
}

#[derive(Debug, Serialize)]
struct OllamaOptions {
    temperature: f32,
    num_predict: i32,
}

#[derive(Debug, Deserialize)]
struct OllamaResponse {
    response: String,
    #[allow(dead_code)]
    done: bool,
}

impl OllamaGenerator {
    /// Create a new Ollama generator with the given configuration
    pub fn new(config: LLMConfig) -> Result<Self> {
        let endpoint = config
            .effective_endpoint()
            .unwrap_or_else(|| DEFAULT_OLLAMA_ENDPOINT.to_string());

        let client = Client::builder()
            .timeout(Duration::from_secs(120)) // Longer timeout for local inference
            .build()
            .map_err(|e| {
                CodeGrapherError::EmbeddingError(format!("Failed to create HTTP client: {}", e))
            })?;

        info!(
            "Created Ollama generator with model '{}' at '{}'",
            config.model, endpoint
        );

        Ok(Self {
            client,
            config,
            endpoint,
        })
    }

    /// Get the API endpoint for generate
    fn generate_endpoint(&self) -> String {
        format!("{}/api/generate", self.endpoint.trim_end_matches('/'))
    }

    /// Get the model name
    fn model(&self) -> &str {
        &self.config.model
    }

    /// Make an API request with retry
    async fn request(&self, prompt: &str) -> Result<String> {
        let request = OllamaRequest {
            model: self.model().to_string(),
            prompt: prompt.to_string(),
            system: SYSTEM_PROMPT.to_string(),
            stream: false,
            options: OllamaOptions {
                temperature: self.config.temperature,
                num_predict: self.config.max_tokens as i32,
            },
        };

        let backoff = ExponentialBuilder::default()
            .with_max_delay(Duration::from_secs(30))
            .with_max_times(15); // More retries for local inference

        let response = (|| async {
            let resp = self
                .client
                .post(self.generate_endpoint())
                .json(&request)
                .send()
                .await
                .map_err(|e| {
                    warn!("HTTP request to Ollama failed: {}", e);
                    CodeGrapherError::EmbeddingError(format!("HTTP request failed: {}", e))
                })?;

            let status = resp.status();

            if status.is_success() {
                let api_response: OllamaResponse = resp.json().await.map_err(|e| {
                    CodeGrapherError::EmbeddingError(format!(
                        "Failed to parse Ollama response: {}",
                        e
                    ))
                })?;

                Ok(api_response)
            } else if status.as_u16() >= 500 {
                // Server error - retry
                let body = resp
                    .text()
                    .await
                    .unwrap_or_else(|_| "<unable to read response body>".to_string());
                warn!("Ollama server error {}: {}", status, body);
                Err(CodeGrapherError::EmbeddingError(format!(
                    "Ollama error {}: {}",
                    status, body
                )))
            } else {
                // Client error - don't retry
                let body = resp
                    .text()
                    .await
                    .unwrap_or_else(|_| "<unable to read response body>".to_string());
                Err(CodeGrapherError::EmbeddingError(format!(
                    "Ollama error {}: {}",
                    status, body
                )))
            }
        })
        .retry(backoff)
        .when(|e| {
            // Only retry on server errors (5xx)
            if let CodeGrapherError::EmbeddingError(msg) = e {
                msg.contains("50") || msg.contains("HTTP request failed")
            } else {
                false
            }
        })
        .await?;

        Ok(response.response)
    }

    /// Check if Ollama server is available and model is loaded
    async fn check_model(&self) -> Result<bool> {
        let url = format!("{}/api/tags", self.endpoint.trim_end_matches('/'));

        let resp = self.client.get(&url).send().await.map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to connect to Ollama: {}", e))
        })?;

        if !resp.status().is_success() {
            return Ok(false);
        }

        #[derive(Deserialize)]
        struct TagsResponse {
            models: Vec<ModelInfo>,
        }

        #[derive(Deserialize)]
        struct ModelInfo {
            name: String,
        }

        let tags: TagsResponse = resp.json().await.map_err(|e| {
            CodeGrapherError::EmbeddingError(format!("Failed to parse Ollama tags: {}", e))
        })?;

        let model_name = self.model();
        let found = tags
            .models
            .iter()
            .any(|m| m.name == model_name || m.name.starts_with(&format!("{}:", model_name)));

        if !found {
            warn!(
                "Model '{}' not found in Ollama. Available models: {:?}",
                model_name,
                tags.models.iter().map(|m| &m.name).collect::<Vec<_>>()
            );
        }

        Ok(found)
    }
}

#[async_trait]
impl DescriptionGenerator for OllamaGenerator {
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
        let min_size = self.config.min_chunk_size;

        // For Ollama, process sequentially (local inference is usually single-threaded)
        let mut descriptions = Vec::with_capacity(chunks.len());

        for (chunk, ctx) in chunks.iter().zip(contexts.iter()) {
            if chunk.content.len() < min_size {
                descriptions.push(String::new());
                continue;
            }

            let desc = self.generate(chunk, *ctx).await?;
            descriptions.push(desc);
        }

        Ok(descriptions)
    }

    async fn health_check(&self) -> bool {
        match self.check_model().await {
            Ok(found) => {
                if !found {
                    warn!("Ollama health check: model not found");
                }
                found
            }
            Err(e) => {
                warn!("Ollama health check failed: {}", e);
                false
            }
        }
    }
}

/// Ollama model presets for different hardware profiles
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OllamaProfile {
    /// Air profile - lightweight, for MacBook Air / 8GB RAM
    /// Uses qwen2.5-coder:3b
    Air,
    /// Pro profile - high quality, for MacBook Pro / 16GB+ RAM
    /// Uses qwen2.5-coder:14b
    Pro,
}

impl OllamaProfile {
    /// Get the model name for this profile
    pub fn model(&self) -> &'static str {
        match self {
            OllamaProfile::Air => "qwen2.5-coder:3b",
            OllamaProfile::Pro => "qwen2.5-coder:14b",
        }
    }

    /// Get recommended max_tokens for this profile
    pub fn max_tokens(&self) -> usize {
        match self {
            OllamaProfile::Air => 100,
            OllamaProfile::Pro => 150,
        }
    }

    /// Get recommended temperature for this profile
    pub fn temperature(&self) -> f32 {
        0.3
    }

    /// Create LLMConfig for this profile
    pub fn to_config(&self) -> LLMConfig {
        use code_grapher_core::LLMProvider;

        LLMConfig {
            enabled: true,
            provider: LLMProvider::Ollama,
            model: self.model().to_string(),
            endpoint: Some(DEFAULT_OLLAMA_ENDPOINT.to_string()),
            api_key: None,
            max_tokens: self.max_tokens(),
            temperature: self.temperature(),
            batch_size: 1,        // Sequential for local inference
            rate_limit_rpm: 1000, // No rate limit for local
            min_chunk_size: 50,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::LLMProvider;

    fn test_config() -> LLMConfig {
        LLMConfig {
            enabled: true,
            provider: LLMProvider::Ollama,
            model: "qwen2.5-coder:3b".to_string(),
            endpoint: Some("http://localhost:11434".to_string()),
            api_key: None,
            max_tokens: 100,
            temperature: 0.3,
            batch_size: 1,
            rate_limit_rpm: 1000,
            min_chunk_size: 50,
        }
    }

    #[test]
    fn test_generator_creation() {
        let config = test_config();
        let generator = OllamaGenerator::new(config);
        assert!(generator.is_ok());
    }

    #[test]
    fn test_endpoint_construction() {
        let config = test_config();
        let generator = OllamaGenerator::new(config).unwrap();
        assert_eq!(
            generator.generate_endpoint(),
            "http://localhost:11434/api/generate"
        );
    }

    #[test]
    fn test_profiles() {
        assert_eq!(OllamaProfile::Air.model(), "qwen2.5-coder:3b");
        assert_eq!(OllamaProfile::Pro.model(), "qwen2.5-coder:14b");

        let air_config = OllamaProfile::Air.to_config();
        assert_eq!(air_config.model, "qwen2.5-coder:3b");
        assert_eq!(air_config.max_tokens, 100);

        let pro_config = OllamaProfile::Pro.to_config();
        assert_eq!(pro_config.model, "qwen2.5-coder:14b");
        assert_eq!(pro_config.max_tokens, 150);
    }
}
