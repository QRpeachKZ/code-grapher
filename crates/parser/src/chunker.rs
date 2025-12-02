use code_grapher_core::{CodeChunk, Result};
use tree_sitter::Node;
use uuid::Uuid;

pub trait Chunker {
    /// Split a tree-sitter node (representing a function/class) into chunks
    /// `max_tokens` is a soft limit for chunk size.
    fn chunk_node(
        &self,
        node: Node,
        source: &str,
        parent_id: Uuid,
        max_tokens: usize,
    ) -> Result<Vec<CodeChunk>>;
}
