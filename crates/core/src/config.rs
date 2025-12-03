use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Embedding configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// Model identifier (e.g., "Xenova/bge-m3", "bge-small")
    #[serde(default = "default_model")]
    pub model: String,

    /// Model profile preset (e.g., "bge-m3-full", "bge-small-fast")
    #[serde(default)]
    pub profile: Option<String>,

    /// Embedding dimensions (1024 for bge-m3, 384 for bge-small)
    #[serde(default)]
    pub dimensions: Option<usize>,

    /// Batch size for embedding generation
    #[serde(default = "default_batch_size")]
    pub batch_size: usize,

    /// Maximum sequence length in tokens (8192 for bge-m3)
    #[serde(default = "default_max_sequence_length")]
    pub max_sequence_length: usize,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            model: default_model(),
            profile: None,
            dimensions: None,
            batch_size: default_batch_size(),
            max_sequence_length: default_max_sequence_length(),
        }
    }
}

impl EmbeddingConfig {
    /// Get the expected dimension for the configured model
    pub fn expected_dimension(&self) -> usize {
        if let Some(dim) = self.dimensions {
            return dim;
        }

        // Infer from model name
        match self.model.to_lowercase().as_str() {
            s if s.contains("bge-m3") => 1024,
            s if s.contains("bge-base") => 768,
            s if s.contains("bge-small") => 384,
            "nomic-coderank" | "nomic" | "coderank" => 768,
            _ => 1024, // Default to bge-m3
        }
    }
}

/// Runtime configuration for inference
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    /// Device to use ("coreml", "cpu", "auto")
    #[serde(default = "default_device")]
    pub device: String,

    /// Execution providers in order of preference
    #[serde(default = "default_execution_providers")]
    pub execution_providers: Vec<String>,

    /// Quantization format ("fp32", "fp16", "int8")
    #[serde(default = "default_quantization")]
    pub quantization: String,

    /// Enable Neural Engine on Apple Silicon
    #[serde(default = "default_true")]
    pub enable_neural_engine: bool,

    /// CoreML compiler flags
    #[serde(default)]
    pub coreml_flags: Option<String>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            device: default_device(),
            execution_providers: default_execution_providers(),
            quantization: default_quantization(),
            enable_neural_engine: true,
            coreml_flags: None,
        }
    }
}

/// Memory configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConfig {
    /// Maximum model size in GB
    #[serde(default = "default_max_model_size")]
    pub max_model_size_gb: f64,

    /// Maximum embeddings per batch operation
    #[serde(default = "default_max_batch_embeddings")]
    pub max_batch_embeddings: usize,

    /// Cache size in MB for KV-cache
    #[serde(default = "default_cache_size")]
    pub cache_size_mb: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            max_model_size_gb: default_max_model_size(),
            max_batch_embeddings: default_max_batch_embeddings(),
            cache_size_mb: default_cache_size(),
        }
    }
}

/// Feature flags for embedding models
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeatureConfig {
    /// Enable dense embeddings (main vectors)
    #[serde(default = "default_true")]
    pub dense_embeddings: bool,

    /// Enable sparse embeddings (keyword fallback for BGE-M3)
    #[serde(default = "default_false")]
    pub sparse_embeddings: bool,

    /// Enable ColBERT embeddings (heavy, disabled by default)
    #[serde(default = "default_false")]
    pub colbert_embeddings: bool,

    /// Normalize embeddings to unit length for cosine similarity
    #[serde(default = "default_true")]
    pub normalize_embeddings: bool,
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            dense_embeddings: true,
            sparse_embeddings: false,
            colbert_embeddings: false,
            normalize_embeddings: true,
        }
    }
}

fn default_model() -> String {
    #[cfg(target_os = "macos")]
    return "bge-m3".to_string();
    #[cfg(not(target_os = "macos"))]
    return "bge-small".to_string();
}

fn default_device() -> String {
    #[cfg(target_os = "macos")]
    return "coreml".to_string();
    #[cfg(not(target_os = "macos"))]
    return "cpu".to_string();
}

fn default_batch_size() -> usize {
    8
}

fn default_max_sequence_length() -> usize {
    8192
}

fn default_execution_providers() -> Vec<String> {
    vec!["CoreML".to_string(), "CPU".to_string()]
}

fn default_quantization() -> String {
    "fp16".to_string()
}

fn default_max_model_size() -> f64 {
    2.0
}

fn default_max_batch_embeddings() -> usize {
    1000
}

fn default_cache_size() -> usize {
    4096
}

fn default_true() -> bool {
    true
}

fn default_false() -> bool {
    false
}

/// Vector database backend
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum VectorBackend {
    /// LanceDB - local embedded vector database
    Lance,
    /// Qdrant - high-performance vector search engine (default)
    #[default]
    Qdrant,
}

impl fmt::Display for VectorBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VectorBackend::Lance => write!(f, "lance"),
            VectorBackend::Qdrant => write!(f, "qdrant"),
        }
    }
}

impl FromStr for VectorBackend {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "lance" | "lancedb" => Ok(VectorBackend::Lance),
            "qdrant" => Ok(VectorBackend::Qdrant),
            _ => Err(format!(
                "Unknown vector backend '{}'. Valid options: lance, qdrant",
                s
            )),
        }
    }
}

/// Storage configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageConfig {
    /// Vector database backend (lance or qdrant)
    #[serde(default)]
    pub backend: VectorBackend,

    /// Qdrant server URL (only used when backend = qdrant)
    #[serde(default = "default_qdrant_url")]
    pub qdrant_url: String,

    /// Qdrant collection name
    #[serde(default = "default_qdrant_collection")]
    pub qdrant_collection: String,

    /// Qdrant API key (optional, for cloud deployments)
    #[serde(default)]
    pub qdrant_api_key: Option<String>,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self {
            backend: VectorBackend::default(),
            qdrant_url: default_qdrant_url(),
            qdrant_collection: default_qdrant_collection(),
            qdrant_api_key: None,
        }
    }
}

fn default_qdrant_url() -> String {
    "http://localhost:6334".to_string()
}

fn default_qdrant_collection() -> String {
    "code_nodes".to_string()
}

/// Code-grapher configuration
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CodeGrapherConfig {
    /// Embedding configuration
    #[serde(default)]
    pub embedding: EmbeddingConfig,

    /// Runtime configuration
    #[serde(default)]
    pub runtime: RuntimeConfig,

    /// Memory configuration
    #[serde(default)]
    pub memory: MemoryConfig,

    /// Feature flags
    #[serde(default)]
    pub features: FeatureConfig,

    /// Indexing configuration
    #[serde(default)]
    pub indexing: IndexingConfig,

    /// Storage configuration
    #[serde(default)]
    pub storage: StorageConfig,
}

impl CodeGrapherConfig {
    /// Load configuration from standard locations.
    ///
    /// Priority (highest to lowest):
    /// 1. `.code-grapher.toml` in project directory
    /// 2. `~/.local/share/code-grapher/config.toml` (global)
    /// 3. Default configuration
    pub fn load(project_path: Option<&std::path::Path>) -> Self {
        // Try project-level config first
        if let Some(project) = project_path {
            let project_config = project.join(".code-grapher.toml");
            if project_config.exists() {
                if let Ok(config) = Self::load_from_file(&project_config) {
                    return config;
                }
            }
        }

        // Try global config
        if let Some(dirs) = directories::ProjectDirs::from("", "", "code-grapher") {
            let global_config = dirs.data_dir().join("config.toml");
            if global_config.exists() {
                if let Ok(config) = Self::load_from_file(&global_config) {
                    return config;
                }
            }
        }

        // Return default
        Self::default()
    }

    /// Load configuration from a specific file
    pub fn load_from_file(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        let content = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&content)?;
        Ok(config)
    }

    /// Save configuration to a file
    pub fn save_to_file(&self, path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }

    /// Generate example configuration as TOML string
    pub fn example_toml() -> String {
        let config = Self::default();
        toml::to_string_pretty(&config).unwrap_or_default()
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_embedding_config() {
        let config = EmbeddingConfig::default();
        // Default model depends on platform
        #[cfg(target_os = "macos")]
        assert_eq!(config.model, "bge-m3");
        #[cfg(not(target_os = "macos"))]
        assert_eq!(config.model, "bge-small");

        assert_eq!(config.batch_size, 8);
        assert_eq!(config.max_sequence_length, 8192);
    }

    #[test]
    fn test_embedding_dimension_inference() {
        let mut config = EmbeddingConfig::default();

        config.model = "bge-m3".to_string();
        assert_eq!(config.expected_dimension(), 1024);

        config.model = "Xenova/bge-m3".to_string();
        assert_eq!(config.expected_dimension(), 1024);

        config.model = "bge-base".to_string();
        assert_eq!(config.expected_dimension(), 768);

        config.model = "bge-small".to_string();
        assert_eq!(config.expected_dimension(), 384);

        config.dimensions = Some(512);
        assert_eq!(config.expected_dimension(), 512);
    }

    #[test]
    fn test_runtime_config() {
        let config = RuntimeConfig::default();
        #[cfg(target_os = "macos")]
        assert_eq!(config.device, "coreml");
        assert!(config.enable_neural_engine);
        assert_eq!(config.quantization, "fp16");
        assert_eq!(config.execution_providers, vec!["CoreML", "CPU"]);
    }

    #[test]
    fn test_memory_config() {
        let config = MemoryConfig::default();
        assert_eq!(config.max_model_size_gb, 2.0);
        assert_eq!(config.max_batch_embeddings, 1000);
        assert_eq!(config.cache_size_mb, 4096);
    }

    #[test]
    fn test_feature_config() {
        let config = FeatureConfig::default();
        assert!(config.dense_embeddings);
        assert!(!config.sparse_embeddings);
        assert!(!config.colbert_embeddings);
        assert!(config.normalize_embeddings);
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
        #[cfg(target_os = "macos")]
        assert_eq!(config.embedding.model, "bge-m3");
        assert!(config.indexing.show_progress);
    }
}
