use thiserror::Error;

#[derive(Error, Debug)]
pub enum CodeGrapherError {
    #[error("Project not found at {path}")]
    ProjectNotFound { path: String },

    #[error("No Python files found in project")]
    EmptyProject,

    #[error("Failed to parse file {path}: {reason}")]
    ParseError { path: String, reason: String },

    #[error("Embedding model error: {0}")]
    EmbeddingError(String),

    #[error("Reranking error: {0}")]
    RerankingError(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    #[error("Symbol not found: {symbol}")]
    SymbolNotFound { symbol: String },

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("MCP protocol error: {0}")]
    McpError(String),

    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Graph error: {0}")]
    GraphError(String),

    #[error("Node not found: {id}")]
    NodeNotFound { id: String },

    #[error("No project selected. Use select_project() to choose a project first")]
    NoProjectSelected,
}

pub type Result<T> = std::result::Result<T, CodeGrapherError>;
