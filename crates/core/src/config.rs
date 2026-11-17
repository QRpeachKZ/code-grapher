use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::str::FromStr;

use crate::error::{CodeGrapherError, Result};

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

/// Resolve ${ENV_VAR} or ${ENV_VAR:-default} syntax to environment variable value.
///
/// Supports two syntaxes:
/// - `${VAR}` - returns env var value, or literal `${VAR}` if not set (with warning)
/// - `${VAR:-default}` - returns env var value, or `default` if not set
///
/// # Examples
/// ```
/// use code_grapher_core::config::resolve_env_var;
///
/// std::env::set_var("MY_VAR", "hello");
/// assert_eq!(resolve_env_var("${MY_VAR}"), "hello");
/// assert_eq!(resolve_env_var("${MY_VAR:-fallback}"), "hello");
///
/// std::env::remove_var("MY_VAR");
/// assert_eq!(resolve_env_var("${MY_VAR:-fallback}"), "fallback");
/// assert_eq!(resolve_env_var("plain-value"), "plain-value");
/// ```
pub fn resolve_env_var(value: &str) -> String {
    if value.starts_with("${") && value.ends_with('}') {
        let inner = &value[2..value.len() - 1];

        // Check for ${VAR:-default} syntax
        if let Some(sep_pos) = inner.find(":-") {
            let var_name = &inner[..sep_pos];
            let default_value = &inner[sep_pos + 2..];
            std::env::var(var_name).unwrap_or_else(|_| default_value.to_string())
        } else {
            // Simple ${VAR} syntax
            std::env::var(inner).unwrap_or_else(|_| {
                tracing::warn!(
                    "Environment variable '{}' not found, using literal value",
                    inner
                );
                value.to_string()
            })
        }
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
        self.backend.as_ref().is_some_and(|b| b.is_http())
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
    pub fn load_from_file(
        path: &std::path::Path,
    ) -> std::result::Result<Self, Box<dyn std::error::Error>> {
        let content = std::fs::read_to_string(path)?;
        let config: Self = toml::from_str(&content)?;
        Ok(config)
    }

    /// Save configuration to a file
    pub fn save_to_file(
        &self,
        path: &std::path::Path,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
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

// =============================================================================
// AppConfig - New YAML-based configuration system (PHASE-1)
// =============================================================================

/// Server configuration for HTTP transport
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    /// Host address to bind to
    #[serde(default = "default_server_host")]
    pub host: String,
    /// Port to listen on
    #[serde(default = "default_server_port")]
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: default_server_host(),
            port: default_server_port(),
        }
    }
}

fn default_server_host() -> String {
    "127.0.0.1".to_string()
}

fn default_server_port() -> u16 {
    3000
}

/// Logging configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoggingConfig {
    /// Log level: trace, debug, info, warn, error
    #[serde(default = "default_log_level")]
    pub level: String,
    /// Log format: json, pretty
    #[serde(default = "default_log_format")]
    pub format: String,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: default_log_level(),
            format: default_log_format(),
        }
    }
}

fn default_log_level() -> String {
    "info".to_string()
}

fn default_log_format() -> String {
    "pretty".to_string()
}

/// Qdrant-specific storage configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QdrantConfig {
    /// Qdrant server URL
    #[serde(default = "default_qdrant_url")]
    pub url: String,
    /// Qdrant API key (optional, for cloud deployments)
    #[serde(default)]
    pub api_key: Option<String>,
    /// Collection name prefix
    #[serde(default = "default_qdrant_collection_prefix")]
    pub collection_prefix: String,
}

impl Default for QdrantConfig {
    fn default() -> Self {
        Self {
            url: default_qdrant_url(),
            api_key: None,
            collection_prefix: default_qdrant_collection_prefix(),
        }
    }
}

fn default_qdrant_collection_prefix() -> String {
    "code_grapher".to_string()
}

/// Git provider configuration for remote repository access
///
/// Supports GitHub, GitLab, and Bitbucket with token-based authentication.
/// Tokens can be specified directly or via `${ENV_VAR}` syntax.
///
/// # Security
/// Tokens are redacted in Debug output to prevent accidental exposure in logs.
#[derive(Clone, Serialize, Deserialize, Default)]
pub struct GitConfig {
    /// GitHub Personal Access Token
    /// Supports `${ENV_VAR}` syntax: `${GITHUB_TOKEN}`
    #[serde(default)]
    pub github_token: Option<String>,
    /// GitHub API URL (for GitHub Enterprise)
    /// Default: https://api.github.com
    #[serde(default)]
    pub github_url: Option<String>,
    /// GitLab Personal Access Token
    /// Supports `${ENV_VAR}` syntax: `${GITLAB_TOKEN}`
    #[serde(default)]
    pub gitlab_token: Option<String>,
    /// GitLab API URL (for self-hosted GitLab)
    /// Default: https://gitlab.com
    #[serde(default)]
    pub gitlab_url: Option<String>,
    /// Bitbucket username
    #[serde(default)]
    pub bitbucket_username: Option<String>,
    /// Bitbucket App Password
    /// Supports `${ENV_VAR}` syntax: `${BITBUCKET_APP_PASSWORD}`
    #[serde(default)]
    pub bitbucket_app_password: Option<String>,
    /// Bitbucket API URL (for Bitbucket Server)
    /// Default: https://api.bitbucket.org/2.0
    #[serde(default)]
    pub bitbucket_url: Option<String>,
}

impl GitConfig {
    /// Resolve all tokens by expanding `${ENV_VAR}` syntax
    pub fn resolve_tokens(&self) -> Self {
        Self {
            github_token: self.github_token.as_ref().map(|t| resolve_env_var(t)),
            github_url: self.github_url.clone(),
            gitlab_token: self.gitlab_token.as_ref().map(|t| resolve_env_var(t)),
            gitlab_url: self.gitlab_url.clone(),
            bitbucket_username: self.bitbucket_username.clone(),
            bitbucket_app_password: self
                .bitbucket_app_password
                .as_ref()
                .map(|t| resolve_env_var(t)),
            bitbucket_url: self.bitbucket_url.clone(),
        }
    }

    /// Check if GitHub is configured
    pub fn has_github(&self) -> bool {
        self.github_token.is_some()
            || std::env::var("GITHUB_TOKEN").is_ok()
            || std::env::var("GH_TOKEN").is_ok()
    }

    /// Check if GitLab is configured
    pub fn has_gitlab(&self) -> bool {
        self.gitlab_token.is_some() || std::env::var("GITLAB_TOKEN").is_ok()
    }

    /// Check if Bitbucket is configured
    pub fn has_bitbucket(&self) -> bool {
        (self.bitbucket_username.is_some() || std::env::var("BITBUCKET_USERNAME").is_ok())
            && (self.bitbucket_app_password.is_some()
                || std::env::var("BITBUCKET_APP_PASSWORD").is_ok())
    }

    /// Get resolved GitHub token (from config or env)
    pub fn get_github_token(&self) -> Option<String> {
        self.github_token
            .as_ref()
            .map(|t| resolve_env_var(t))
            .or_else(|| std::env::var("GITHUB_TOKEN").ok())
            .or_else(|| std::env::var("GH_TOKEN").ok())
    }

    /// Get resolved GitLab token (from config or env)
    pub fn get_gitlab_token(&self) -> Option<String> {
        self.gitlab_token
            .as_ref()
            .map(|t| resolve_env_var(t))
            .or_else(|| std::env::var("GITLAB_TOKEN").ok())
    }

    /// Get resolved Bitbucket credentials (from config or env)
    pub fn get_bitbucket_credentials(&self) -> Option<(String, String)> {
        let username = self
            .bitbucket_username
            .clone()
            .or_else(|| std::env::var("BITBUCKET_USERNAME").ok())?;

        let password = self
            .bitbucket_app_password
            .as_ref()
            .map(|t| resolve_env_var(t))
            .or_else(|| std::env::var("BITBUCKET_APP_PASSWORD").ok())?;

        Some((username, password))
    }

    /// Get GitHub API URL (defaults to api.github.com)
    pub fn get_github_url(&self) -> Option<String> {
        self.github_url
            .clone()
            .or_else(|| std::env::var("GITHUB_API_URL").ok())
    }

    /// Get GitLab API URL (defaults to gitlab.com)
    pub fn get_gitlab_url(&self) -> Option<String> {
        self.gitlab_url
            .clone()
            .or_else(|| std::env::var("GITLAB_URL").ok())
    }

    /// Get Bitbucket API URL (defaults to api.bitbucket.org/2.0)
    pub fn get_bitbucket_url(&self) -> Option<String> {
        self.bitbucket_url
            .clone()
            .or_else(|| std::env::var("BITBUCKET_URL").ok())
    }
}

// Custom Debug implementation to redact sensitive tokens in log output
impl fmt::Debug for GitConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GitConfig")
            .field(
                "github_token",
                &self.github_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("github_url", &self.github_url)
            .field(
                "gitlab_token",
                &self.gitlab_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("gitlab_url", &self.gitlab_url)
            .field("bitbucket_username", &self.bitbucket_username)
            .field(
                "bitbucket_app_password",
                &self.bitbucket_app_password.as_ref().map(|_| "[REDACTED]"),
            )
            .field("bitbucket_url", &self.bitbucket_url)
            .finish()
    }
}

/// Application configuration loaded from YAML + .env
///
/// Configuration priority (highest to lowest):
/// 1. Environment variables (CODE_GRAPHER_ prefix or direct)
/// 2. `.env` file (loaded into environment)
/// 3. `./application.yml` (project directory)
/// 4. `~/.config/code-grapher/application.yml` (user)
/// 5. `/etc/code-grapher/application.yml` (system-wide)
/// 6. Default values
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AppConfig {
    /// Server configuration for HTTP transport
    #[serde(default)]
    pub server: ServerConfig,
    /// Storage configuration
    #[serde(default)]
    pub storage: AppStorageConfig,
    /// Embedding configuration
    #[serde(default)]
    pub embedding: EmbeddingConfig,
    /// Reranker configuration
    #[serde(default)]
    pub reranker: RerankerConfig,
    /// LLM configuration
    #[serde(default)]
    pub llm: Option<LLMConfig>,
    /// Indexing configuration
    #[serde(default)]
    pub indexing: IndexingConfig,
    /// Logging configuration
    #[serde(default)]
    pub logging: LoggingConfig,
    /// Git provider configuration for remote repository access
    #[serde(default)]
    pub git: GitConfig,
}

/// Storage configuration for AppConfig (includes nested qdrant config)
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AppStorageConfig {
    /// Vector database backend (qdrant or lance)
    #[serde(default)]
    pub backend: VectorBackend,
    /// Qdrant-specific configuration
    #[serde(default)]
    pub qdrant: QdrantConfig,
}

impl AppConfig {
    /// Load configuration with full priority chain
    ///
    /// Priority (highest to lowest):
    /// 1. Environment variables
    /// 2. .env file
    /// 3. ./application.yml (project)
    /// 4. ~/.config/code-grapher/application.yml (user)
    /// 5. /etc/code-grapher/application.yml (system)
    /// 6. Defaults
    pub fn load() -> Result<Self> {
        // Load .env file if present
        if let Ok(env_path) = dotenvy::dotenv() {
            tracing::debug!("Loaded .env from {:?}", env_path);
        }

        // Build config from multiple sources
        let builder = config::Config::builder()
            // System-wide config
            .add_source(config::File::with_name("/etc/code-grapher/application").required(false))
            // User config
            .add_source(
                config::File::with_name(&Self::user_config_path().to_string_lossy())
                    .required(false),
            )
            // Project config
            .add_source(config::File::with_name("application").required(false))
            // Environment variables with CODE_GRAPHER_ prefix
            .add_source(
                config::Environment::with_prefix("CODE_GRAPHER")
                    .separator("__")
                    .try_parsing(true),
            )
            // Direct env vars for secrets (mapped to config paths)
            .add_source(config::Environment::default().source(Some(Self::env_var_mappings())));

        let config = builder
            .build()
            .map_err(|e| CodeGrapherError::ConfigError(format!("Failed to build config: {}", e)))?;

        let app_config: AppConfig = config.try_deserialize().map_err(|e| {
            CodeGrapherError::ConfigError(format!("Failed to deserialize config: {}", e))
        })?;

        Ok(app_config)
    }

    /// Load configuration from a specific YAML file
    pub fn load_from_file(path: &Path) -> Result<Self> {
        // Load .env next to config file
        if let Some(parent) = path.parent() {
            let env_path = parent.join(".env");
            if env_path.exists() {
                dotenvy::from_path(&env_path).ok();
            }
        }

        let content = std::fs::read_to_string(path).map_err(|e| {
            CodeGrapherError::ConfigError(format!("Failed to read config file: {}", e))
        })?;

        let mut config: AppConfig = serde_yaml::from_str(&content).map_err(|e| {
            CodeGrapherError::ConfigError(format!("Failed to parse YAML config: {}", e))
        })?;

        // Apply environment variable overrides
        config.apply_env_overrides();

        Ok(config)
    }

    /// Get path to user config directory
    fn user_config_path() -> std::path::PathBuf {
        dirs::config_dir()
            .unwrap_or_else(|| std::path::PathBuf::from("."))
            .join("code-grapher")
            .join("application.yml")
    }

    /// Environment variable to config path mappings
    const ENV_VAR_MAPPINGS: &'static [(&'static str, &'static str)] = &[
        ("QDRANT_URL", "storage.qdrant.url"),
        ("QDRANT_API_KEY", "storage.qdrant.api_key"),
        ("EMBEDDING_URL", "embedding.backend.url"),
        ("EMBEDDING_API_KEY", "embedding.backend.api_key"),
        ("RERANKER_URL", "reranker.backend.url"),
        ("RERANKER_API_KEY", "reranker.backend.api_key"),
        ("LLM_URL", "llm.endpoint"),
        ("LLM_API_KEY", "llm.api_key"),
        // Git provider credentials
        ("GITHUB_TOKEN", "git.github_token"),
        ("GH_TOKEN", "git.github_token"),
        ("GITHUB_API_URL", "git.github_url"),
        ("GITLAB_TOKEN", "git.gitlab_token"),
        ("GITLAB_URL", "git.gitlab_url"),
        ("BITBUCKET_USERNAME", "git.bitbucket_username"),
        ("BITBUCKET_APP_PASSWORD", "git.bitbucket_app_password"),
        ("BITBUCKET_URL", "git.bitbucket_url"),
    ];

    /// Build environment variable mappings by checking only known variables
    fn env_var_mappings() -> HashMap<String, String> {
        let mut map = HashMap::new();

        for (env_key, config_path) in Self::ENV_VAR_MAPPINGS {
            if let Ok(value) = std::env::var(env_key) {
                map.insert((*config_path).to_string(), value);
            }
        }

        map
    }

    /// Apply environment variable overrides to config
    fn apply_env_overrides(&mut self) {
        // Storage overrides
        if let Ok(url) = std::env::var("QDRANT_URL") {
            self.storage.qdrant.url = url;
        }
        if let Ok(key) = std::env::var("QDRANT_API_KEY") {
            self.storage.qdrant.api_key = Some(key);
        }

        // Embedding overrides
        if let Ok(url) = std::env::var("EMBEDDING_URL") {
            if let Some(ModelBackend::Http { url: ref mut u, .. }) = self.embedding.backend {
                *u = url;
            }
        }

        // Reranker overrides
        if let Ok(url) = std::env::var("RERANKER_URL") {
            if let ModelBackend::Http { url: ref mut u, .. } = self.reranker.backend {
                *u = url;
            }
        }

        // LLM overrides
        if let Ok(url) = std::env::var("LLM_URL") {
            if let Some(ref mut llm) = self.llm {
                llm.endpoint = Some(url);
            }
        }

        // Git provider overrides
        if let Ok(token) = std::env::var("GITHUB_TOKEN") {
            self.git.github_token = Some(token);
        } else if let Ok(token) = std::env::var("GH_TOKEN") {
            self.git.github_token = Some(token);
        }
        if let Ok(url) = std::env::var("GITHUB_API_URL") {
            self.git.github_url = Some(url);
        }
        if let Ok(token) = std::env::var("GITLAB_TOKEN") {
            self.git.gitlab_token = Some(token);
        }
        if let Ok(url) = std::env::var("GITLAB_URL") {
            self.git.gitlab_url = Some(url);
        }
        if let Ok(username) = std::env::var("BITBUCKET_USERNAME") {
            self.git.bitbucket_username = Some(username);
        }
        if let Ok(password) = std::env::var("BITBUCKET_APP_PASSWORD") {
            self.git.bitbucket_app_password = Some(password);
        }
        if let Ok(url) = std::env::var("BITBUCKET_URL") {
            self.git.bitbucket_url = Some(url);
        }
    }

    /// Validate configuration
    pub fn validate(&self) -> Result<()> {
        // Validate storage configuration
        if self.storage.backend == VectorBackend::Qdrant && self.storage.qdrant.url.is_empty() {
            return Err(CodeGrapherError::ConfigError(
                "storage.qdrant.url is required when backend is qdrant".into(),
            ));
        }

        // Validate embedding configuration for HTTP mode
        if let Some(ModelBackend::Http { ref url, .. }) = self.embedding.backend {
            if url.is_empty() {
                return Err(CodeGrapherError::ConfigError(
                    "embedding.backend.url is required for HTTP mode".into(),
                ));
            }
        }

        Ok(())
    }

    /// Convert to legacy CodeGrapherConfig for backward compatibility
    pub fn to_legacy_config(&self) -> CodeGrapherConfig {
        CodeGrapherConfig {
            embedding: self.embedding.clone(),
            reranker: self.reranker.clone(),
            runtime: RuntimeConfig::default(),
            memory: MemoryConfig::default(),
            features: FeatureConfig::default(),
            indexing: self.indexing.clone(),
            storage: StorageConfig {
                backend: self.storage.backend,
                qdrant_url: self.storage.qdrant.url.clone(),
                qdrant_collection: self.storage.qdrant.collection_prefix.clone(),
                qdrant_api_key: self.storage.qdrant.api_key.clone(),
            },
            llm: self.llm.clone().unwrap_or_default(),
        }
    }

    /// Create example YAML configuration string
    pub fn example_yaml() -> String {
        let example = AppConfig::default();
        serde_yaml::to_string(&example).unwrap_or_default()
    }
}

/// Convert from legacy CodeGrapherConfig to AppConfig
impl From<CodeGrapherConfig> for AppConfig {
    fn from(old: CodeGrapherConfig) -> Self {
        AppConfig {
            server: ServerConfig::default(),
            storage: AppStorageConfig {
                backend: old.storage.backend,
                qdrant: QdrantConfig {
                    url: old.storage.qdrant_url,
                    api_key: old.storage.qdrant_api_key,
                    collection_prefix: old.storage.qdrant_collection,
                },
            },
            embedding: old.embedding,
            reranker: old.reranker,
            llm: if old.llm.enabled { Some(old.llm) } else { None },
            indexing: old.indexing,
            logging: LoggingConfig::default(),
            git: GitConfig::default(),
        }
    }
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
    #[allow(clippy::field_reassign_with_default)]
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
    fn test_resolve_env_var_with_default() {
        // Test ${VAR:-default} syntax with existing variable
        std::env::set_var("TEST_VAR_WITH_DEFAULT", "actual-value");
        assert_eq!(
            resolve_env_var("${TEST_VAR_WITH_DEFAULT:-fallback}"),
            "actual-value"
        );
        std::env::remove_var("TEST_VAR_WITH_DEFAULT");

        // Test ${VAR:-default} syntax with missing variable
        assert_eq!(
            resolve_env_var("${MISSING_VAR_12345:-default-value}"),
            "default-value"
        );

        // Test empty default value
        assert_eq!(resolve_env_var("${MISSING_VAR_12345:-}"), "");

        // Test default with special characters
        assert_eq!(
            resolve_env_var("${MISSING_VAR_12345:-http://localhost:6334}"),
            "http://localhost:6334"
        );

        // Test default with multiple colons (URL-like)
        assert_eq!(
            resolve_env_var("${MISSING_VAR_12345:-http://user:pass@host:8080}"),
            "http://user:pass@host:8080"
        );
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

    // =========================================================================
    // AppConfig tests (PHASE-1)
    // =========================================================================

    #[test]
    fn test_server_config_default() {
        let config = ServerConfig::default();
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 3000);
    }

    #[test]
    fn test_logging_config_default() {
        let config = LoggingConfig::default();
        assert_eq!(config.level, "info");
        assert_eq!(config.format, "pretty");
    }

    #[test]
    fn test_qdrant_config_default() {
        let config = QdrantConfig::default();
        assert_eq!(config.url, "http://localhost:6334");
        assert!(config.api_key.is_none());
        assert_eq!(config.collection_prefix, "code_grapher");
    }

    #[test]
    fn test_app_config_default() {
        let config = AppConfig::default();
        assert_eq!(config.server.host, "127.0.0.1");
        assert_eq!(config.server.port, 3000);
        assert_eq!(config.storage.backend, VectorBackend::Qdrant);
        assert!(config.llm.is_none());
        assert_eq!(config.logging.level, "info");
    }

    #[test]
    fn test_app_storage_config_default() {
        let config = AppStorageConfig::default();
        assert_eq!(config.backend, VectorBackend::Qdrant);
        assert_eq!(config.qdrant.url, "http://localhost:6334");
    }

    #[test]
    fn test_app_config_validate_qdrant_url() {
        let mut config = AppConfig::default();
        config.storage.backend = VectorBackend::Qdrant;
        config.storage.qdrant.url = String::new();
        assert!(config.validate().is_err());

        config.storage.qdrant.url = "http://localhost:6334".to_string();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_app_config_validate_embedding_http() {
        let mut config = AppConfig::default();
        config.embedding.backend = Some(ModelBackend::Http {
            url: String::new(),
            model: None,
            api_key: None,
            timeout_secs: 30,
        });
        assert!(config.validate().is_err());

        config.embedding.backend = Some(ModelBackend::Http {
            url: "http://localhost:8080/embed".to_string(),
            model: None,
            api_key: None,
            timeout_secs: 30,
        });
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_app_config_to_legacy() {
        let mut app_config = AppConfig::default();
        app_config.storage.qdrant.url = "http://qdrant:6334".to_string();
        app_config.storage.qdrant.collection_prefix = "test_collection".to_string();

        let legacy = app_config.to_legacy_config();
        assert_eq!(legacy.storage.qdrant_url, "http://qdrant:6334");
        assert_eq!(legacy.storage.qdrant_collection, "test_collection");
        assert_eq!(legacy.storage.backend, VectorBackend::Qdrant);
    }

    #[test]
    fn test_app_config_from_legacy() {
        let mut legacy = CodeGrapherConfig::default();
        legacy.storage.qdrant_url = "http://qdrant:6334".to_string();
        legacy.storage.qdrant_collection = "my_collection".to_string();
        legacy.llm.enabled = true;

        let app_config: AppConfig = legacy.into();
        assert_eq!(app_config.storage.qdrant.url, "http://qdrant:6334");
        assert_eq!(app_config.storage.qdrant.collection_prefix, "my_collection");
        assert!(app_config.llm.is_some());
    }

    #[test]
    fn test_app_config_yaml_serialization() {
        let config = AppConfig::default();
        let yaml = serde_yaml::to_string(&config).unwrap();

        assert!(yaml.contains("server:"));
        assert!(yaml.contains("storage:"));
        assert!(yaml.contains("logging:"));

        // Deserialize back
        let parsed: AppConfig = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(parsed.server.port, config.server.port);
    }

    #[test]
    fn test_app_config_yaml_parse_partial() {
        let yaml = r#"
server:
  port: 8080
storage:
  backend: qdrant
"#;
        let config: AppConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.server.port, 8080);
        assert_eq!(config.server.host, "127.0.0.1"); // default
        assert_eq!(config.storage.backend, VectorBackend::Qdrant);
    }

    #[test]
    fn test_app_config_yaml_with_env_placeholder() {
        let yaml = r#"
storage:
  backend: qdrant
  qdrant:
    url: "${QDRANT_URL:-http://localhost:6334}"
    api_key: "${QDRANT_API_KEY}"
"#;
        // YAML parses these as literal strings
        let config: AppConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(config.storage.qdrant.url.contains("QDRANT_URL"));
    }

    #[test]
    fn test_app_config_example_yaml() {
        let yaml = AppConfig::example_yaml();
        assert!(!yaml.is_empty());
        // Should be valid YAML
        let _: AppConfig = serde_yaml::from_str(&yaml).unwrap();
    }

    #[test]
    fn test_app_config_env_override() {
        // Set env vars
        std::env::set_var("QDRANT_URL", "http://test-qdrant:6334");
        std::env::set_var("QDRANT_API_KEY", "test-key-123");

        let mut config = AppConfig::default();
        config.apply_env_overrides();

        assert_eq!(config.storage.qdrant.url, "http://test-qdrant:6334");
        assert_eq!(
            config.storage.qdrant.api_key,
            Some("test-key-123".to_string())
        );

        // Clean up
        std::env::remove_var("QDRANT_URL");
        std::env::remove_var("QDRANT_API_KEY");
    }

    #[test]
    fn test_app_config_load_from_file() {
        use std::io::Write;

        let temp_dir = tempfile::tempdir().unwrap();
        let config_path = temp_dir.path().join("application.yml");

        let yaml_content = r#"
server:
  host: "0.0.0.0"
  port: 8080
storage:
  backend: qdrant
  qdrant:
    url: "http://qdrant:6334"
logging:
  level: debug
  format: json
"#;
        let mut file = std::fs::File::create(&config_path).unwrap();
        file.write_all(yaml_content.as_bytes()).unwrap();

        let config = AppConfig::load_from_file(&config_path).unwrap();
        assert_eq!(config.server.host, "0.0.0.0");
        assert_eq!(config.server.port, 8080);
        assert_eq!(config.storage.backend, VectorBackend::Qdrant);
        assert_eq!(config.storage.qdrant.url, "http://qdrant:6334");
        assert_eq!(config.logging.level, "debug");
        assert_eq!(config.logging.format, "json");
    }

    // =========================================================================
    // Negative tests (error paths)
    // =========================================================================

    #[test]
    fn test_app_config_load_from_nonexistent_file() {
        let result = AppConfig::load_from_file(std::path::Path::new("/nonexistent/path.yml"));
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(format!("{}", err).contains("Failed to read config file"));
    }

    #[test]
    fn test_app_config_load_from_invalid_yaml() {
        use std::io::Write;

        let temp_dir = tempfile::tempdir().unwrap();
        let config_path = temp_dir.path().join("invalid.yml");

        let invalid_yaml = "invalid: yaml: content: [";
        let mut file = std::fs::File::create(&config_path).unwrap();
        file.write_all(invalid_yaml.as_bytes()).unwrap();

        let result = AppConfig::load_from_file(&config_path);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(format!("{}", err).contains("Failed to parse YAML config"));
    }

    #[test]
    fn test_app_config_yaml_unknown_field() {
        // Unknown fields should be ignored (flexible parsing)
        let yaml = r#"
server:
  port: 3000
unknown_field: "should be ignored"
"#;
        let result: std::result::Result<AppConfig, _> = serde_yaml::from_str(yaml);
        assert!(result.is_ok());
    }

    #[test]
    fn test_app_config_yaml_wrong_type() {
        // Wrong type for port
        let yaml = r#"
server:
  port: "not a number"
"#;
        let result: std::result::Result<AppConfig, _> = serde_yaml::from_str(yaml);
        assert!(result.is_err());
    }

    #[test]
    fn test_app_config_validate_empty_embedding_http_url() {
        let mut config = AppConfig::default();
        config.embedding.backend = Some(ModelBackend::Http {
            url: "".to_string(),
            model: None,
            api_key: None,
            timeout_secs: 30,
        });

        let result = config.validate();
        assert!(result.is_err());
    }

    #[test]
    fn test_app_config_validate_empty_qdrant_url() {
        let mut config = AppConfig::default();
        config.storage.backend = VectorBackend::Qdrant;
        config.storage.qdrant.url = "".to_string();

        let result = config.validate();
        assert!(result.is_err());
    }

    #[test]
    fn test_app_config_validate_lance_without_qdrant_url() {
        // Lance backend doesn't require qdrant URL
        let mut config = AppConfig::default();
        config.storage.backend = VectorBackend::Lance;
        config.storage.qdrant.url = "".to_string();

        let result = config.validate();
        assert!(result.is_ok());
    }

    // =========================================================================
    // GitConfig tests (PHASE-2 Step 9)
    // =========================================================================

    #[test]
    fn test_git_config_default() {
        let config = GitConfig::default();
        assert!(config.github_token.is_none());
        assert!(config.github_url.is_none());
        assert!(config.gitlab_token.is_none());
        assert!(config.gitlab_url.is_none());
        assert!(config.bitbucket_username.is_none());
        assert!(config.bitbucket_app_password.is_none());
        assert!(config.bitbucket_url.is_none());
    }

    #[test]
    fn test_git_config_has_github() {
        let mut config = GitConfig::default();
        assert!(!config.has_github());

        config.github_token = Some("ghp_test".to_string());
        assert!(config.has_github());
    }

    #[test]
    fn test_git_config_has_github_from_env() {
        // Clean up any existing env vars
        std::env::remove_var("GITHUB_TOKEN");
        std::env::remove_var("GH_TOKEN");

        let config = GitConfig::default();
        assert!(!config.has_github());

        std::env::set_var("GITHUB_TOKEN", "ghp_test");
        assert!(config.has_github());

        std::env::remove_var("GITHUB_TOKEN");
        std::env::set_var("GH_TOKEN", "ghp_test");
        assert!(config.has_github());

        // Cleanup
        std::env::remove_var("GH_TOKEN");
    }

    #[test]
    fn test_git_config_has_gitlab() {
        let mut config = GitConfig::default();
        assert!(!config.has_gitlab());

        config.gitlab_token = Some("glpat-test".to_string());
        assert!(config.has_gitlab());
    }

    #[test]
    fn test_git_config_has_bitbucket() {
        let mut config = GitConfig::default();
        assert!(!config.has_bitbucket());

        // Only username is not enough
        config.bitbucket_username = Some("user".to_string());
        assert!(!config.has_bitbucket());

        // Need both username and password
        config.bitbucket_app_password = Some("app_pass".to_string());
        assert!(config.has_bitbucket());
    }

    #[test]
    fn test_git_config_get_github_token() {
        // Clean env
        std::env::remove_var("GITHUB_TOKEN");
        std::env::remove_var("GH_TOKEN");

        let mut config = GitConfig::default();
        assert!(config.get_github_token().is_none());

        // Config takes priority
        config.github_token = Some("config_token".to_string());
        assert_eq!(config.get_github_token(), Some("config_token".to_string()));

        // Env var fallback
        config.github_token = None;
        std::env::set_var("GITHUB_TOKEN", "env_token");
        assert_eq!(config.get_github_token(), Some("env_token".to_string()));

        std::env::remove_var("GITHUB_TOKEN");
    }

    #[test]
    fn test_git_config_resolve_tokens() {
        std::env::set_var("TEST_GH_TOKEN_12345", "resolved_token");

        let config = GitConfig {
            github_token: Some("${TEST_GH_TOKEN_12345}".to_string()),
            github_url: Some("https://github.mycompany.com".to_string()),
            gitlab_token: Some("plain_token".to_string()),
            gitlab_url: None,
            bitbucket_username: Some("user".to_string()),
            bitbucket_app_password: Some("${TEST_GH_TOKEN_12345}".to_string()),
            bitbucket_url: None,
        };

        let resolved = config.resolve_tokens();
        assert_eq!(resolved.github_token, Some("resolved_token".to_string()));
        assert_eq!(
            resolved.github_url,
            Some("https://github.mycompany.com".to_string())
        );
        assert_eq!(resolved.gitlab_token, Some("plain_token".to_string()));
        assert_eq!(
            resolved.bitbucket_app_password,
            Some("resolved_token".to_string())
        );

        std::env::remove_var("TEST_GH_TOKEN_12345");
    }

    #[test]
    fn test_git_config_get_bitbucket_credentials() {
        let mut config = GitConfig::default();
        assert!(config.get_bitbucket_credentials().is_none());

        config.bitbucket_username = Some("user".to_string());
        assert!(config.get_bitbucket_credentials().is_none());

        config.bitbucket_app_password = Some("pass".to_string());
        let creds = config.get_bitbucket_credentials();
        assert!(creds.is_some());
        let (user, pass) = creds.unwrap();
        assert_eq!(user, "user");
        assert_eq!(pass, "pass");
    }

    #[test]
    fn test_git_config_yaml_serialization() {
        let config = GitConfig {
            github_token: Some("ghp_xxx".to_string()),
            github_url: Some("https://api.github.com".to_string()),
            gitlab_token: None,
            gitlab_url: None,
            bitbucket_username: Some("user".to_string()),
            bitbucket_app_password: Some("pass".to_string()),
            bitbucket_url: None,
        };

        let yaml = serde_yaml::to_string(&config).unwrap();
        assert!(yaml.contains("github_token"));
        assert!(yaml.contains("ghp_xxx"));
        assert!(yaml.contains("bitbucket_username"));

        let parsed: GitConfig = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(parsed.github_token, Some("ghp_xxx".to_string()));
        assert_eq!(parsed.bitbucket_username, Some("user".to_string()));
    }

    #[test]
    fn test_git_config_debug_redacts_tokens() {
        let config = GitConfig {
            github_token: Some("ghp_secret_token".to_string()),
            github_url: Some("https://api.github.com".to_string()),
            gitlab_token: Some("glpat_secret_token".to_string()),
            gitlab_url: None,
            bitbucket_username: Some("user".to_string()),
            bitbucket_app_password: Some("secret_password".to_string()),
            bitbucket_url: None,
        };

        let debug_output = format!("{:?}", config);

        // Tokens should be redacted
        assert!(
            !debug_output.contains("ghp_secret_token"),
            "GitHub token should be redacted"
        );
        assert!(
            !debug_output.contains("glpat_secret_token"),
            "GitLab token should be redacted"
        );
        assert!(
            !debug_output.contains("secret_password"),
            "Bitbucket password should be redacted"
        );

        // REDACTED placeholder should be present
        assert!(
            debug_output.contains("[REDACTED]"),
            "Debug output should contain [REDACTED] placeholder"
        );

        // Non-sensitive fields should be visible
        assert!(
            debug_output.contains("https://api.github.com"),
            "GitHub URL should be visible"
        );
        assert!(
            debug_output.contains("user"),
            "Bitbucket username should be visible"
        );
    }

    #[test]
    fn test_app_config_with_git() {
        let yaml = r#"
server:
  port: 3000
git:
  github_token: ghp_test
  gitlab_token: glpat_test
"#;
        let config: AppConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.git.github_token, Some("ghp_test".to_string()));
        assert_eq!(config.git.gitlab_token, Some("glpat_test".to_string()));
        assert!(config.git.has_github());
        assert!(config.git.has_gitlab());
    }

    #[test]
    fn test_app_config_git_env_override() {
        // These tests modify shared env vars, so we use unique test values
        // Clean up to avoid interference from other tests
        std::env::remove_var("GITHUB_TOKEN");
        std::env::remove_var("GH_TOKEN");
        std::env::remove_var("GITLAB_TOKEN");

        std::env::set_var("GITHUB_TOKEN", "env_gh_token_unique_123");
        std::env::set_var("GITLAB_TOKEN", "env_gl_token_unique_123");

        let mut config = AppConfig::default();
        config.apply_env_overrides();

        assert_eq!(
            config.git.github_token,
            Some("env_gh_token_unique_123".to_string())
        );
        assert_eq!(
            config.git.gitlab_token,
            Some("env_gl_token_unique_123".to_string())
        );

        // Cleanup
        std::env::remove_var("GITHUB_TOKEN");
        std::env::remove_var("GITLAB_TOKEN");
    }

    #[test]
    fn test_app_config_git_gh_token_fallback() {
        // Test GH_TOKEN as fallback for GITHUB_TOKEN
        // Clean up BOTH vars to ensure proper fallback test
        std::env::remove_var("GITHUB_TOKEN");
        std::env::remove_var("GH_TOKEN");

        std::env::set_var("GH_TOKEN", "gh_cli_token_unique_456");

        let mut config = AppConfig::default();
        config.apply_env_overrides();

        // Since GITHUB_TOKEN is not set, should fallback to GH_TOKEN
        assert_eq!(
            config.git.github_token,
            Some("gh_cli_token_unique_456".to_string())
        );

        std::env::remove_var("GH_TOKEN");
    }
}
