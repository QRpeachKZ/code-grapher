pub mod entities;
pub mod error;
pub mod traits;
pub mod project_registry;

// Re-export commonly used types
pub use entities::*;
pub use error::{CodeGrapherError, Result};
pub use traits::*;
pub use project_registry::{ProjectInfo, ProjectRegistry};
