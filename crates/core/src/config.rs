use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Backend mode for embedding and reranking models
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ModelBackend {
    /// Local model (ONNX Runtime / Candle)
    Local {
        /// Model name or path (e.g., "bge-m3", "bge-small")
        model: String,
        /// Device: "metal", "cuda", "cpu", "auto"
        #[serde(default = "default_local_device")]
        device: String,
    },
    /// HTTP API (OpenAI-compatible or TEI)
    Http {
        /// Endpoint URL (e.g., "http://localhost:8080/embed")
        url: String,
        /// Model name for API (optional, some APIs require it)
        #[serde(default)]
        model: Option<String>,
        /// Bearer token for authorization
        /// Supports ${ENV_VAR} syntax for environment variable substitution
        #[serde(default)]
        api_key: Option<String>,
        /// Request timeout in seconds
        #[serde(default = "default_http_timeout")]
        timeout_secs: u64,
    },
}

impl Default for ModelBackend {
    fn default() -> Self {
        ModelBackend::Local {
            model: default_model(),
            device: default_local_device(),
        }
    }
}

impl ModelBackend {
    /// Resolve ${ENV_VAR} in api_key to actual value
    pub fn resolve_api_key(&self) -> Option<String> {
        match self {
            ModelBackend::Http {
                api_key: Some(key), ..
            } => Some(resolve_env_var(key)),
            _ => None,
        }
    }

    /// Check if this is HTTP backend
    pub fn is_http(&self) -> bool {
        matches!(self, ModelBackend::Http { .. })
    }

    /// Check if this is local backend
    pub fn is_local(&self) -> bool {
        matches!(self, ModelBackend::Local { .. })
    }

    /// Get model name regardless of backend type
    pub fn model_name(&self) -> Option<&str> {
        match self {
            ModelBackend::Local { model, .. } => Some(model),
            ModelBackend::Http { model, .. } => model.as_deref(),
        }
    }

    /// Create HTTP backend with minimal config
    pub fn http(url: impl Into<String>) -> Self {
        ModelBackend::Http {
            url: url.into(),
            model: None,
            api_key: None,
            timeout_secs: default_http_timeout(),
        }
    }

    /// Create HTTP backend with full config
    pub fn http_with_auth(
        url: impl Into<String>,
        model: Option<String>,
        api_key: Option<String>,
    ) -> Self {
        ModelBackend::Http {
            url: url.into(),
            model,
            api_key,
            timeout_secs: default_http_timeout(),
        }
    }

    /// Create local backend
    pub fn local(model: impl Into<String>) -> Self {
        ModelBackend::Local {
            model: model.into(),
            device: default_local_device(),
        }
    }
}

/// Resolve ${ENV_VAR} syntax to environment variable value
pub fn resolve_env_var(value: &str) -> String {
    if value.starts_with("${") && value.ends_with('}') {
        let var_name = &value[2..value.len() - 1];
        std::env::var(var_name).unwrap_or_else(|_| value.to_string())
    } else {
        value.to_string()
    }
}

fn default_local_device() -> String {
    #[cfg(target_os = "macos")]
    return "metal".to_string();
    #[cfg(not(target_os = "macos"))]
    return "auto".to_string();
}

fn default_http_timeout() -> u64 {
    30
}

/// Reranker configuration for result reranking
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankerConfig {
    /// Backend for reranker (local Candle or HTTP)
    #[serde(default)]
    pub backend: ModelBackend,
    /// Enable reranking
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Number of results to return after reranking
    #[serde(default = "default_rerank_top_k")]
    pub top_k: usize,
    /// Minimum relevance score threshold (0.0 - 1.0)
    #[serde(default)]
    pub min_score: Option<f32>,
}

impl Default for RerankerConfig {
    fn default() -> Self {
        Self {
            backend: ModelBackend::Local {
                model: "bge-reranker-m3".to_string(),
                device: default_local_device(),
            },
            enabled: true,
            top_k: default_rerank_top_k(),
            min_score: None,
        }
    }
}

impl RerankerConfig {
    /// Create config with HTTP backend
    pub fn with_http(url: impl Into<String>) -> Self {
        Self {
            backend: ModelBackend::http(url),
            ..Default::default()
        }
    }

    /// Create config with local backend
    pub fn with_local(model: impl Into<String>) -> Self {
        Self {
            backend: ModelBackend::local(model),
            ..Default::default()
        }
    }

    /// Disable reranking
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Default::default()
        }
    }
}

fn default_rerank_top_k() -> usize {
    10
}

/// Embedding configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// Backend for embeddings (local or HTTP)
    #[serde(default)]
    pub backend: Option<ModelBackend>,

    /// Model identifier (e.g., "Xenova/bge-m3", "bge-small")
    /// Used when backend is None (legacy config) or Local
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
            backend: None,
            model: default_model(),
            profile: None,
            dimensions: None,
            batch_size: default_batch_size(),
            max_sequence_length: default_max_sequence_length(),
        }
    }
}

impl EmbeddingConfig {
    /// Get effective backend (resolves legacy model field)
    pub fn effective_backend(&self) -> ModelBackend {
        self.backend.clone().unwrap_or_else(|| ModelBackend::Local {
            model: self.model.clone(),
            device: default_local_device(),
        })
    }

    /// Check if using HTTP backend
    pub fn is_http(&self) -> bool {
        self.backend.as_ref().map_or(false, |b| b.is_http())
    }

    /// Create config with HTTP backend
    pub fn with_http(url: impl Into<String>) -> Self {
        Self {
            backend: Some(ModelBackend::http(url)),
            ..Default::default()
        }
    }

    /// Create config with HTTP backend and auth
    pub fn with_http_auth(
        url: impl Into<String>,
        model: Option<String>,
        api_key: Option<String>,
    ) -> Self {
        Self {
            backend: Some(ModelBackend::http_with_auth(url, model, api_key)),
            ..Default::default()
        }
    }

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

    /// Reranker configuration
    #[serde(default)]
    pub reranker: RerankerConfig,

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

    /// LLM configuration for description generation
    #[serde(default)]
    pub llm: LLMConfig,
}

impl CodeGrapherConfig {
    /// Load configuration from standard locations.
    ///
    /// Priority (highest to lowest):
    /// 1. `.code-grapher.toml` in project directory
    /// 2. `~/.local/share/code-grapher/config.toml` (XDG/Linux style)
    /// 3. `~/Library/Application Support/code-grapher/config.toml` (macOS style)
    /// 4. Default configuration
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

        // Try XDG-style config (~/.local/share/code-grapher/config.toml)
        // This takes priority on all platforms for cross-platform consistency
        if let Some(home) = dirs::home_dir() {
            let xdg_config = home
                .join(".local")
                .join("share")
                .join("code-grapher")
                .join("config.toml");
            if xdg_config.exists() {
                if let Ok(config) = Self::load_from_file(&xdg_config) {
                    return config;
                }
            }
        }

        // Try platform-specific global config (~/Library/Application Support on macOS)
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

/// LLM provider for description generation
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LLMProvider {
    /// Anthropic Claude API
    #[default]
    Anthropic,
    /// OpenAI API
    OpenAI,
    /// Ollama local LLM server
    Ollama,
    /// Local LLM (llama.cpp server)
    Local,
}

impl fmt::Display for LLMProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LLMProvider::Anthropic => write!(f, "anthropic"),
            LLMProvider::OpenAI => write!(f, "openai"),
            LLMProvider::Ollama => write!(f, "ollama"),
            LLMProvider::Local => write!(f, "local"),
        }
    }
}

impl FromStr for LLMProvider {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "anthropic" | "claude" => Ok(LLMProvider::Anthropic),
            "openai" | "gpt" => Ok(LLMProvider::OpenAI),
            "ollama" | "qwen" => Ok(LLMProvider::Ollama),
            "local" | "llama" => Ok(LLMProvider::Local),
            _ => Err(format!(
                "Unknown LLM provider '{}'. Valid options: anthropic, openai, ollama, local",
                s
            )),
        }
    }
}

/// LLM configuration for description generation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LLMConfig {
    /// Enable LLM description generation during indexing
    #[serde(default)]
    pub enabled: bool,

    /// LLM provider to use
    #[serde(default)]
    pub provider: LLMProvider,

    /// Model name (e.g., "claude-3-haiku-20240307", "gpt-4o-mini")
    #[serde(default = "default_llm_model")]
    pub model: String,

    /// API endpoint URL (for local LLMs)
    #[serde(default)]
    pub endpoint: Option<String>,

    /// API key (read from environment variable if not set)
    /// For Anthropic: ANTHROPIC_API_KEY
    /// For OpenAI: OPENAI_API_KEY
    #[serde(skip)]
    pub api_key: Option<String>,

    /// Maximum tokens for generated description
    #[serde(default = "default_llm_max_tokens")]
    pub max_tokens: usize,

    /// Temperature for generation (0.0-1.0)
    #[serde(default = "default_llm_temperature")]
    pub temperature: f32,

    /// Batch size for API calls
    #[serde(default = "default_llm_batch_size")]
    pub batch_size: usize,

    /// Rate limit (requests per minute)
    #[serde(default = "default_llm_rate_limit")]
    pub rate_limit_rpm: usize,

    /// Skip generation for chunks smaller than this (characters)
    #[serde(default = "default_min_chunk_size")]
    pub min_chunk_size: usize,
}

impl Default for LLMConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: LLMProvider::default(),
            model: default_llm_model(),
            endpoint: None,
            api_key: None,
            max_tokens: default_llm_max_tokens(),
            temperature: default_llm_temperature(),
            batch_size: default_llm_batch_size(),
            rate_limit_rpm: default_llm_rate_limit(),
            min_chunk_size: default_min_chunk_size(),
        }
    }
}

impl LLMConfig {
    /// Get API key from config or environment
    pub fn get_api_key(&self) -> Option<String> {
        // First check if set directly in config
        if let Some(ref key) = self.api_key {
            return Some(key.clone());
        }

        // Then check environment variable based on provider
        let env_var = match self.provider {
            LLMProvider::Anthropic => "ANTHROPIC_API_KEY",
            LLMProvider::OpenAI => "OPENAI_API_KEY",
            LLMProvider::Ollama => return None, // Ollama doesn't need API key
            LLMProvider::Local => return None,  // Local doesn't need API key
        };

        std::env::var(env_var).ok()
    }

    /// Check if the configuration is valid for use
    pub fn is_valid(&self) -> bool {
        if !self.enabled {
            return false;
        }

        match self.provider {
            LLMProvider::Ollama | LLMProvider::Local => {
                // Local providers need endpoint
                self.endpoint.is_some()
            }
            _ => {
                // Remote providers need API key
                self.get_api_key().is_some()
            }
        }
    }

    /// Get default endpoint for provider
    pub fn default_endpoint(&self) -> Option<String> {
        match self.provider {
            LLMProvider::Ollama => Some("http://localhost:11434".to_string()),
            _ => None,
        }
    }

    /// Get effective endpoint (configured or default)
    pub fn effective_endpoint(&self) -> Option<String> {
        self.endpoint.clone().or_else(|| self.default_endpoint())
    }
}

fn default_llm_model() -> String {
    "claude-3-haiku-20240307".to_string()
}

fn default_llm_max_tokens() -> usize {
    150
}

fn default_llm_temperature() -> f32 {
    0.3
}

fn default_llm_batch_size() -> usize {
    10
}

fn default_llm_rate_limit() -> usize {
    60 // 60 requests per minute (conservative)
}

fn default_min_chunk_size() -> usize {
    50 // Skip very small chunks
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

    #[test]
    fn test_model_backend_default() {
        let backend = ModelBackend::default();
        assert!(backend.is_local());
        assert!(!backend.is_http());
    }

    #[test]
    fn test_model_backend_local() {
        let backend = ModelBackend::local("bge-m3");
        assert!(backend.is_local());
        assert_eq!(backend.model_name(), Some("bge-m3"));
    }

    #[test]
    fn test_model_backend_http() {
        let backend = ModelBackend::http("http://localhost:8080/embed");
        assert!(backend.is_http());
        assert!(!backend.is_local());
        assert_eq!(backend.model_name(), None);
    }

    #[test]
    fn test_model_backend_http_with_auth() {
        let backend = ModelBackend::http_with_auth(
            "http://localhost:8080/embed",
            Some("text-embedding-ada-002".to_string()),
            Some("sk-test123".to_string()),
        );
        assert!(backend.is_http());
        assert_eq!(backend.model_name(), Some("text-embedding-ada-002"));
        assert_eq!(backend.resolve_api_key(), Some("sk-test123".to_string()));
    }

    #[test]
    fn test_resolve_env_var() {
        std::env::set_var("TEST_API_KEY_12345", "secret-value");
        assert_eq!(resolve_env_var("${TEST_API_KEY_12345}"), "secret-value");
        assert_eq!(resolve_env_var("plain-value"), "plain-value");
        assert_eq!(
            resolve_env_var("${NONEXISTENT_VAR_XYZ}"),
            "${NONEXISTENT_VAR_XYZ}"
        );
        std::env::remove_var("TEST_API_KEY_12345");
    }

    #[test]
    fn test_reranker_config_default() {
        let config = RerankerConfig::default();
        assert!(config.enabled);
        assert_eq!(config.top_k, 10);
        assert!(config.backend.is_local());
    }

    #[test]
    fn test_reranker_config_with_http() {
        let config = RerankerConfig::with_http("http://localhost:8080/rerank");
        assert!(config.enabled);
        assert!(config.backend.is_http());
    }

    #[test]
    fn test_reranker_config_disabled() {
        let config = RerankerConfig::disabled();
        assert!(!config.enabled);
    }

    #[test]
    fn test_embedding_config_effective_backend() {
        let config = EmbeddingConfig::default();
        let backend = config.effective_backend();
        assert!(backend.is_local());
    }

    #[test]
    fn test_embedding_config_with_http() {
        let config = EmbeddingConfig::with_http("http://localhost:8080/embed");
        assert!(config.is_http());
        let backend = config.effective_backend();
        assert!(backend.is_http());
    }

    #[test]
    fn test_model_backend_serde_local() {
        let backend = ModelBackend::local("bge-m3");
        let json = serde_json::to_string(&backend).unwrap();
        assert!(json.contains("\"type\":\"local\""));
        assert!(json.contains("\"model\":\"bge-m3\""));

        let parsed: ModelBackend = serde_json::from_str(&json).unwrap();
        assert!(parsed.is_local());
        assert_eq!(parsed.model_name(), Some("bge-m3"));
    }

    #[test]
    fn test_model_backend_serde_http() {
        let backend = ModelBackend::http_with_auth(
            "http://localhost:8080/embed",
            Some("model-name".to_string()),
            Some("api-key".to_string()),
        );
        let json = serde_json::to_string(&backend).unwrap();
        assert!(json.contains("\"type\":\"http\""));
        assert!(json.contains("\"url\":\"http://localhost:8080/embed\""));

        let parsed: ModelBackend = serde_json::from_str(&json).unwrap();
        assert!(parsed.is_http());
    }

    #[test]
    fn test_code_grapher_config_has_reranker() {
        let config = CodeGrapherConfig::default();
        assert!(config.reranker.enabled);
        assert_eq!(config.reranker.top_k, 10);
    }
}
