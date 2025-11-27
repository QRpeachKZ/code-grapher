/// Hardware profile-based model selection and configuration
///
/// Provides optimal model settings for different hardware tiers.

use code_grapher_core::HardwareProfile;
use serde::{Deserialize, Serialize};

/// Extension trait to add model configuration methods to HardwareProfile
pub trait HardwareProfileExt {
    fn embedder_config(&self) -> EmbedderConfig;
    fn reranker_config(&self) -> RerankerConfig;
    fn embedding_batch_size(&self) -> usize;
    fn retrieval_top_k(&self) -> usize;
    fn reranking_batch_size(&self) -> usize;
}

/// Embedding model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedderConfig {
    /// HuggingFace model ID (e.g., "jinaai/jina-embeddings-v3")
    pub model_id: String,

    /// Embedding vector dimension
    pub dimensions: usize,

    /// Maximum sequence length (tokens)
    pub max_length: usize,

    /// Whether to normalize embeddings to unit length
    pub normalize: bool,

    /// Task type hint for multi-task models (e.g., "retrieval.query", "retrieval.passage")
    pub task_type: Option<String>,
}

/// Reranker model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerConfig {
    /// HuggingFace model ID
    pub model_id: String,

    /// Maximum sequence length for query+document pairs
    pub max_length: usize,

    /// Enable if available
    pub enabled: bool,
}

impl HardwareProfileExt for HardwareProfile {
    /// Get optimal embedder configuration for this profile
    fn embedder_config(&self) -> EmbedderConfig {
        match self {
            HardwareProfile::Pro => EmbedderConfig {
                model_id: "jinaai/jina-embeddings-v3".to_string(),
                dimensions: 1024,
                max_length: 8192,
                normalize: true,
                task_type: Some("retrieval.passage".to_string()),
            },
            HardwareProfile::Air => EmbedderConfig {
                model_id: "BAAI/bge-small-en-v1.5".to_string(),
                dimensions: 384,
                max_length: 512,
                normalize: true,
                task_type: None,
            },
        }
    }

    /// Get optimal reranker configuration for this profile
    fn reranker_config(&self) -> RerankerConfig {
        match self {
            HardwareProfile::Pro => RerankerConfig {
                model_id: "BAAI/bge-reranker-v2-m3".to_string(),
                max_length: 1024,
                enabled: true,
            },
            HardwareProfile::Air => RerankerConfig {
                model_id: "cross-encoder/ms-marco-MiniLM-L-6-v2".to_string(),
                max_length: 512,
                enabled: true,
            },
        }
    }

    /// Get recommended batch size for embeddings
    fn embedding_batch_size(&self) -> usize {
        match self {
            HardwareProfile::Pro => 64,
            HardwareProfile::Air => 32,
        }
    }

    /// Get recommended top-k for initial retrieval
    fn retrieval_top_k(&self) -> usize {
        match self {
            HardwareProfile::Pro => 50,
            HardwareProfile::Air => 20,
        }
    }

    /// Get recommended reranking batch size
    fn reranking_batch_size(&self) -> usize {
        match self {
            HardwareProfile::Pro => 32,
            HardwareProfile::Air => 16,
        }
    }
}

/// Model information for display and validation
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub name: String,
    pub dimensions: usize,
    pub max_context: usize,
    pub memory_footprint_mb: usize,
}

impl EmbedderConfig {
    /// Get human-readable model information
    pub fn model_info(&self) -> ModelInfo {
        ModelInfo {
            name: self.model_id.clone(),
            dimensions: self.dimensions,
            max_context: self.max_length,
            memory_footprint_mb: self.estimate_memory_mb(),
        }
    }

    /// Estimate memory footprint in MB
    fn estimate_memory_mb(&self) -> usize {
        // Rough estimate based on model size
        // Jina v3 (110M params) ≈ 440MB in FP32, ~220MB in FP16
        // BGE-small (33M params) ≈ 132MB in FP32, ~66MB in FP16
        match self.model_id.as_str() {
            "jinaai/jina-embeddings-v3" => 220,
            "BAAI/bge-small-en-v1.5" => 66,
            _ => 100, // Default estimate
        }
    }
}

impl RerankerConfig {
    /// Get human-readable model information
    pub fn model_info(&self) -> ModelInfo {
        ModelInfo {
            name: self.model_id.clone(),
            dimensions: 1, // Rerankers output a single relevance score
            max_context: self.max_length,
            memory_footprint_mb: self.estimate_memory_mb(),
        }
    }

    /// Estimate memory footprint in MB
    fn estimate_memory_mb(&self) -> usize {
        match self.model_id.as_str() {
            "BAAI/bge-reranker-v2-m3" => 560,
            "cross-encoder/ms-marco-MiniLM-L-6-v2" => 90,
            _ => 150,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pro_profile_config() {
        use super::HardwareProfileExt;

        let profile = HardwareProfile::Pro;
        let embedder = profile.embedder_config();
        let reranker = profile.reranker_config();

        assert_eq!(embedder.model_id, "jinaai/jina-embeddings-v3");
        assert_eq!(embedder.dimensions, 1024);
        assert_eq!(embedder.max_length, 8192);
        assert!(embedder.normalize);

        assert_eq!(reranker.model_id, "BAAI/bge-reranker-v2-m3");
        assert!(reranker.enabled);
    }

    #[test]
    fn test_air_profile_config() {
        use super::HardwareProfileExt;

        let profile = HardwareProfile::Air;
        let embedder = profile.embedder_config();
        let reranker = profile.reranker_config();

        assert_eq!(embedder.model_id, "BAAI/bge-small-en-v1.5");
        assert_eq!(embedder.dimensions, 384);
        assert_eq!(embedder.max_length, 512);
        assert!(embedder.normalize);

        assert_eq!(reranker.model_id, "cross-encoder/ms-marco-MiniLM-L-6-v2");
        assert!(reranker.enabled);
    }

    #[test]
    fn test_batch_sizes() {
        use super::HardwareProfileExt;

        assert_eq!(HardwareProfile::Pro.embedding_batch_size(), 64);
        assert_eq!(HardwareProfile::Air.embedding_batch_size(), 32);

        assert_eq!(HardwareProfile::Pro.reranking_batch_size(), 32);
        assert_eq!(HardwareProfile::Air.reranking_batch_size(), 16);
    }

    #[test]
    fn test_model_info() {
        use super::HardwareProfileExt;

        let config = HardwareProfile::Pro.embedder_config();
        let info = config.model_info();

        assert_eq!(info.name, "jinaai/jina-embeddings-v3");
        assert_eq!(info.dimensions, 1024);
        assert_eq!(info.max_context, 8192);
        assert!(info.memory_footprint_mb > 0);
    }
}
