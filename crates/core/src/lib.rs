pub mod entities;
pub mod error;
pub mod traits;
pub mod project_registry;
pub mod project_detector;
pub mod project_refs;
pub mod config;
pub mod hardware;
pub mod docstring;
pub mod comments;
pub mod dependencies;
pub mod chunking;
pub mod type_flow;
pub mod impact_analysis;

// Re-export commonly used types
pub use entities::*;
pub use error::{CodeGrapherError, Result};
pub use traits::*;
pub use project_registry::{ProjectInfo, ProjectRegistry};
pub use project_detector::{detect_project, create_project_node_info, DetectionResult};
pub use project_refs::{parse_project_references, extract_project_names, has_project_references};
pub use config::{
    CodeGrapherConfig, EmbeddingConfig, RuntimeConfig, MemoryConfig, FeatureConfig, IndexingConfig
};
pub use hardware::HardwareProfile;
pub use docstring::*;
pub use comments::*;
pub use dependencies::*;
pub use chunking::*;
pub use type_flow::*;
pub use impact_analysis::*;
