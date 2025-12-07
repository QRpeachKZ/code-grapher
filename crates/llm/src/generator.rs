//! Factory and utility implementations for description generators.

use crate::ollama::OllamaGenerator;
use crate::AnthropicGenerator;
use async_trait::async_trait;
use code_grapher_core::{
    CodeChunk, CodeGrapherError, DescriptionGenerator, LLMConfig, LLMProvider, Result,
};
use std::sync::Arc;
use tracing::info;

/// Create a description generator based on configuration
pub async fn create_generator(config: &LLMConfig) -> Result<Arc<dyn DescriptionGenerator>> {
    if !config.enabled {
        info!("LLM description generation disabled, using mock generator");
        return Ok(Arc::new(MockGenerator));
    }

    match config.provider {
        LLMProvider::Anthropic => {
            info!("Creating Anthropic description generator");
            let generator = AnthropicGenerator::new(config.clone())?;
            Ok(Arc::new(generator))
        }
        LLMProvider::Ollama => {
            info!(
                "Creating Ollama description generator with model '{}'",
                config.model
            );
            let generator = OllamaGenerator::new(config.clone())?;
            Ok(Arc::new(generator))
        }
        LLMProvider::OpenAI => {
            // OpenAI support can be added later
            Err(CodeGrapherError::ConfigError(
                "OpenAI provider not yet implemented".to_string(),
            ))
        }
        LLMProvider::Local => {
            // Local model support can be added later (e.g., llama.cpp)
            Err(CodeGrapherError::ConfigError(
                "Local provider not yet implemented".to_string(),
            ))
        }
    }
}

/// Mock generator that returns empty descriptions (for testing or when disabled)
#[derive(Debug, Clone, Default)]
pub struct MockGenerator;

#[async_trait]
impl DescriptionGenerator for MockGenerator {
    async fn generate(&self, _chunk: &CodeChunk, _context: Option<&str>) -> Result<String> {
        Ok(String::new())
    }

    async fn generate_batch(
        &self,
        chunks: &[&CodeChunk],
        _contexts: &[Option<&str>],
    ) -> Result<Vec<String>> {
        Ok(vec![String::new(); chunks.len()])
    }

    async fn health_check(&self) -> bool {
        true
    }
}

/// Caching wrapper for description generators
pub struct CachingGenerator<G: DescriptionGenerator> {
    inner: G,
    // Simple in-memory cache keyed by content hash
    cache: std::sync::RwLock<std::collections::HashMap<String, String>>,
}

impl<G: DescriptionGenerator> CachingGenerator<G> {
    pub fn new(inner: G) -> Self {
        Self {
            inner,
            cache: std::sync::RwLock::new(std::collections::HashMap::new()),
        }
    }

    fn cache_key(content: &str) -> String {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        content.hash(&mut hasher);
        format!("{:x}", hasher.finish())
    }
}

#[async_trait]
impl<G: DescriptionGenerator + Send + Sync> DescriptionGenerator for CachingGenerator<G> {
    async fn generate(&self, chunk: &CodeChunk, context: Option<&str>) -> Result<String> {
        let key = Self::cache_key(&chunk.content);

        // Check cache first
        if let Some(cached) = self
            .cache
            .read()
            .expect("cache lock not poisoned")
            .get(&key)
        {
            return Ok(cached.clone());
        }

        // Generate and cache
        let description = self.inner.generate(chunk, context).await?;
        self.cache
            .write()
            .expect("cache lock not poisoned")
            .insert(key, description.clone());

        Ok(description)
    }

    async fn generate_batch(
        &self,
        chunks: &[&CodeChunk],
        contexts: &[Option<&str>],
    ) -> Result<Vec<String>> {
        let mut results = Vec::with_capacity(chunks.len());
        let mut uncached_indices = Vec::new();
        let mut uncached_chunks = Vec::new();
        let mut uncached_contexts = Vec::new();

        // Check cache for each chunk
        {
            let cache = self.cache.read().expect("cache lock not poisoned");
            for (i, (chunk, ctx)) in chunks.iter().zip(contexts.iter()).enumerate() {
                let key = Self::cache_key(&chunk.content);
                if let Some(cached) = cache.get(&key) {
                    results.push(cached.clone());
                } else {
                    results.push(String::new()); // Placeholder
                    uncached_indices.push(i);
                    uncached_chunks.push(*chunk);
                    uncached_contexts.push(*ctx);
                }
            }
        }

        // Generate uncached descriptions
        if !uncached_chunks.is_empty() {
            let new_descriptions = self
                .inner
                .generate_batch(&uncached_chunks, &uncached_contexts)
                .await?;

            // Update cache and results
            let mut cache = self.cache.write().expect("cache lock not poisoned");
            for ((i, chunk), desc) in uncached_indices
                .into_iter()
                .zip(uncached_chunks.iter())
                .zip(new_descriptions.into_iter())
            {
                let key = Self::cache_key(&chunk.content);
                cache.insert(key, desc.clone());
                results[i] = desc;
            }
        }

        Ok(results)
    }

    async fn health_check(&self) -> bool {
        self.inner.health_check().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{ChunkType, Span};

    fn make_chunk(content: &str) -> CodeChunk {
        CodeChunk {
            content: content.to_string(),
            span: Span {
                start_byte: 0,
                end_byte: content.len(),
                start_line: 1,
                end_line: 1,
            },
            kind: ChunkType::Definition,
            parent_id: uuid::Uuid::new_v4(),
            llm_description: None,
            context: None,
        }
    }

    #[tokio::test]
    async fn test_mock_generator() {
        let generator = MockGenerator;
        let chunk = make_chunk("def foo(): pass");

        let desc = generator.generate(&chunk, None).await.unwrap();
        assert!(desc.is_empty());

        let descs = generator.generate_batch(&[&chunk], &[None]).await.unwrap();
        assert_eq!(descs.len(), 1);
        assert!(descs[0].is_empty());

        assert!(generator.health_check().await);
    }

    #[tokio::test]
    async fn test_caching_generator() {
        let mock = MockGenerator;
        let caching = CachingGenerator::new(mock);

        let chunk = make_chunk("def foo(): pass");

        // First call - should call inner
        let desc1 = caching.generate(&chunk, None).await.unwrap();

        // Second call - should use cache
        let desc2 = caching.generate(&chunk, None).await.unwrap();

        assert_eq!(desc1, desc2);
    }

    #[tokio::test]
    async fn test_create_generator_disabled() {
        let config = LLMConfig {
            enabled: false,
            ..Default::default()
        };

        let generator = create_generator(&config).await;
        assert!(generator.is_ok());
    }
}
