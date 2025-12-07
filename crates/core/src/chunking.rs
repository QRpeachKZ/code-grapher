use crate::entities::Span;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ChunkType {
    /// The signature/definition header (e.g., "def foo(x):")
    Definition,
    /// A logical block of code (e.g., an if-statement, loop, or group of statements)
    Block,
    /// A mix of multiple small blocks
    Mixed,
}

/// A chunk of code extracted from a CodeNode.
///
/// Chunks are used to handle large functions/methods by splitting them
/// into smaller, manageable pieces for embedding.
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

    /// LLM-generated semantic description of this code chunk.
    ///
    /// This field bridges the semantic gap between code syntax and natural language
    /// queries, improving vector search quality for NL queries.
    ///
    /// Example:
    /// - Code: `def validate_email_format(s: str) -> bool: ...`
    /// - Description: "Validates email string format using regex, returns True if valid"
    #[serde(default)]
    pub llm_description: Option<String>,
}
