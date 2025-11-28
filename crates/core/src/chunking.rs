use serde::{Deserialize, Serialize};
use crate::entities::Span;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ChunkType {
    /// The signature/definition header (e.g., "def foo(x):")
    Definition,
    /// A logical block of code (e.g., an if-statement, loop, or group of statements)
    Block,
    /// A mix of multiple small blocks
    Mixed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeChunk {
    /// The actual code text of this chunk
    pub content: String,
    
    /// The span in the original file
    pub span: Span,
    
    /// The type of code this chunk represents
    pub kind: ChunkType,
    
    /// The UUID of the parent CodeNode this chunk belongs to
    pub parent_id: uuid::Uuid,
}
