pub mod chunking;
pub mod comments;
pub mod config;
pub mod dependencies;
pub mod docstring;
pub mod entities;
pub mod error;
pub mod hardware;
pub mod impact_analysis;
pub mod project_detector;
pub mod project_refs;
pub mod project_registry;
pub mod traits;
pub mod type_flow;

// Re-export commonly used types
pub use chunking::*;
pub use comments::*;
pub use config::{
    resolve_env_var, CodeGrapherConfig, EmbeddingConfig, FeatureConfig, IndexingConfig, LLMConfig,
    LLMProvider, MemoryConfig, ModelBackend, RerankerConfig, RuntimeConfig, StorageConfig,
    VectorBackend,
};
pub use dependencies::*;
pub use docstring::*;
pub use entities::*;
pub use error::{CodeGrapherError, Result};
pub use hardware::HardwareProfile;
pub use impact_analysis::*;
pub use project_detector::{create_project_node_info, detect_project, DetectionResult};
pub use project_refs::{extract_project_names, has_project_references, parse_project_references};
pub use project_registry::{ProjectInfo, ProjectRegistry};
pub use traits::*;
pub use type_flow::*;
