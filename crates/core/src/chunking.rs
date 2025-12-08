use crate::entities::{ChunkContext, Span};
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

    /// Contextual information for this chunk (imports, parent class/module, type refs).
    ///
    /// Used to inject relevant context into embedding text, improving
    /// search quality by providing semantic context about the chunk's environment.
    #[serde(default)]
    pub context: Option<ChunkContext>,
}

// Note: Context injection into chunk.content is done at parse time in
// crates/parser/src/chunker.rs via chunk_node_with_context().
// The context field stores structured data for potential later use (e.g., MCP tools).
