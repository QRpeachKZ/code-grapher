pub mod entities;
pub mod error;
pub mod traits;
pub mod project_registry;
pub mod config;
pub mod hardware;
pub mod docstring;
pub mod comments;
pub mod dependencies;
pub mod chunking;

// Re-export commonly used types
pub use entities::*;
pub use error::{CodeGrapherError, Result};
pub use traits::*;
pub use project_registry::{ProjectInfo, ProjectRegistry};
pub use config::{CodeGrapherConfig, EmbeddingConfig, IndexingConfig};
pub use hardware::HardwareProfile;
pub use docstring::*;
pub use comments::*;
pub use dependencies::*;
pub use chunking::*;
