use code_grapher_core::{CodeChunk, Result};
use tree_sitter::Node;
use uuid::Uuid;

/// Context required for chunk extraction with context injection.
pub struct ChunkingContext<'a> {
    /// Source code of the file
    pub source: &'a str,
    /// File path for context header
    pub file_path: &'a str,
    /// Root node of the AST (for finding imports)
    pub root: Option<Node<'a>>,
}

impl<'a> ChunkingContext<'a> {
    /// Create a new chunking context.
    pub fn new(source: &'a str, file_path: &'a str) -> Self {
        Self {
            source,
            file_path,
            root: None,
        }
    }

    /// Set the root node for import extraction.
    pub fn with_root(mut self, root: Node<'a>) -> Self {
        self.root = Some(root);
        self
    }
}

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

    /// Split a tree-sitter node into chunks with context injection.
    ///
    /// This method extracts context (imports, parent class/impl, type refs)
    /// and injects it as a header into each chunk's content.
    fn chunk_node_with_context(
        &self,
        node: Node,
        context: &ChunkingContext,
        parent_id: Uuid,
        max_tokens: usize,
        is_rust: bool,
    ) -> Result<Vec<CodeChunk>> {
        use crate::context_extractor::ContextExtractor;

        let mut chunks = self.chunk_node(node, context.source, parent_id, max_tokens)?;

        // Extract context if root is available
        if let Some(root) = context.root {
            let extractor = ContextExtractor::new(context.source, context.file_path.to_string());
            let chunk_context = extractor.extract_context(node, root);

            // Inject context header into each chunk
            let header = chunk_context.format_header(is_rust);
            if !header.is_empty() {
                for chunk in &mut chunks {
                    chunk.context = Some(chunk_context.clone());
                    chunk.content = format!("{}{}", header, chunk.content);
                }
            }
        }

        Ok(chunks)
    }
}
