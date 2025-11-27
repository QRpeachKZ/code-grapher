use serde::{Deserialize, Serialize};

/// Embedding configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// Embedding model to use (e.g., "nomic-coderank", "bge-small")
    #[serde(default = "default_model")]
    pub model: String,

    /// Device to use for inference ("metal", "cpu", "auto")
    #[serde(default = "default_device")]
    pub device: String,

    /// Batch size for embedding generation
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    /// Expected embedding dimension (for validation)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimension: Option<usize>,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            device: default_device(),
            batch_size: default_batch_size(),
            dimension: None,
        }
    }
}

impl EmbeddingConfig {
    /// Get the expected dimension for the configured model
    pub fn expected_dimension(&self) -> usize {
        if let Some(dim) = self.dimension {
            return dim;
        }

        // Infer from model name
        match self.model.to_lowercase().as_str() {
            "nomic-coderank" | "nomic" | "coderank" => 768,
            "bge-small" | "bge" => 384,
            _ => 768, // Default to Nomic
        }
    }
}

fn default_model() -> String {
    "nomic-coderank".to_string()
}

fn default_device() -> String {
    "metal".to_string()
}

fn default_batch_size() -> usize {
    32
}

/// Code-grapher configuration
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CodeGrapherConfig {
    /// Embedding configuration
    #[serde(default)]
    pub embedding: EmbeddingConfig,

    /// Indexing configuration
    #[serde(default)]
    pub indexing: IndexingConfig,
}

/// Indexing configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexingConfig {
    /// Include dependencies in indexing
    #[serde(default)]
    pub include_dependencies: bool,

    /// File patterns to exclude
    #[serde(default = "default_exclude_patterns")]
    pub exclude_patterns: Vec<String>,

    /// Show progress during indexing
    #[serde(default = "default_true")]
    pub show_progress: bool,
}

impl Default for IndexingConfig {
    fn default() -> Self {
        Self {
            include_dependencies: false,
            exclude_patterns: default_exclude_patterns(),
            show_progress: true,
        }
    }
}

fn default_exclude_patterns() -> Vec<String> {
    vec![
        "node_modules/**".to_string(),
        "target/**".to_string(),
        "dist/**".to_string(),
        "build/**".to_string(),
        ".git/**".to_string(),
        "__pycache__/**".to_string(),
        "*.min.js".to_string(),
    ]
}

fn default_true() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_embedding_config() {
        let config = EmbeddingConfig::default();
        assert_eq!(config.model, "nomic-coderank");
        assert_eq!(config.device, "metal");
        assert_eq!(config.batch_size, 32);
        assert_eq!(config.expected_dimension(), 768);
    }

    #[test]
    fn test_embedding_dimension_inference() {
        let mut config = EmbeddingConfig::default();

        config.model = "nomic-coderank".to_string();
        assert_eq!(config.expected_dimension(), 768);

        config.model = "bge-small".to_string();
        assert_eq!(config.expected_dimension(), 384);

        config.dimension = Some(1024);
        assert_eq!(config.expected_dimension(), 1024);
    }

    #[test]
    fn test_default_indexing_config() {
        let config = IndexingConfig::default();
        assert!(!config.include_dependencies);
        assert!(config.show_progress);
        assert!(!config.exclude_patterns.is_empty());
    }

    #[test]
    fn test_default_code_grapher_config() {
        let config = CodeGrapherConfig::default();
        assert_eq!(config.embedding.model, "nomic-coderank");
        assert_eq!(config.indexing.show_progress, true);
    }
}
