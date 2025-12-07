//! cAST (Chunking via Abstract Syntax Trees) module
//!
//! This module provides AST-aware code chunking that respects semantic boundaries.
//! Unlike naive text-based chunking, cAST ensures that chunks correspond to meaningful
//! code units (functions, classes, methods) while respecting token limits.
//!
//! ## Algorithm Overview
//!
//! 1. **Semantic Children**: Extract top-level semantic units (functions, classes, etc.)
//! 2. **Recursive Chunking**: For each node:
//!    - If tokens <= max_chunk_tokens: emit as SingleNode chunk
//!    - If tokens > max_chunk_tokens:
//!      - If has semantic children: recurse into children with merge logic
//!      - Else: forced split for large leaf nodes
//! 3. **Sibling Merging**: Merge adjacent small siblings into MergedSiblings chunks
//!
//! ## Example
//!
//! ```text
//! # Input: 800 token function
//! def large_function():
//!     # 200 tokens of code
//!     if condition:
//!         # 400 tokens of nested code
//!     # 200 more tokens
//!
//! # Output with max_chunk_tokens=512:
//! [MergedSiblings: first 200 tokens + if header]
//! [ForcedSplit: first 256 tokens of if body]
//! [ForcedSplit: remaining 144 tokens of if body]
//! [SingleNode: last 200 tokens]
//! ```

mod chunker;
mod semantic_children;

pub use chunker::CAstChunker;
pub use semantic_children::{get_semantic_children, Language};

use code_grapher_core::{ChunkType, CodeChunk, Span};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Configuration for cAST chunking.
#[derive(Debug, Clone)]
pub struct CAstConfig {
    /// Maximum tokens per chunk (soft limit, may be exceeded for indivisible nodes).
    /// Default: 512
    pub max_chunk_tokens: usize,

    /// Minimum tokens for a chunk (smaller nodes will be merged with siblings).
    /// Default: 64
    pub min_chunk_tokens: usize,

    /// Number of overlap tokens between consecutive chunks.
    /// Default: 0 (no overlap)
    pub overlap_tokens: usize,

    /// Whether to include parent context (class/impl signature) in chunks.
    /// Default: true
    pub include_parent_context: bool,
}

impl Default for CAstConfig {
    fn default() -> Self {
        Self {
            max_chunk_tokens: 512,
            min_chunk_tokens: 64,
            overlap_tokens: 0,
            include_parent_context: true,
        }
    }
}

impl CAstConfig {
    /// Create a new config with default values.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set maximum chunk tokens.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_chunk_tokens = max;
        self
    }

    /// Set minimum chunk tokens.
    pub fn with_min_tokens(mut self, min: usize) -> Self {
        self.min_chunk_tokens = min;
        self
    }

    /// Set overlap tokens.
    pub fn with_overlap(mut self, overlap: usize) -> Self {
        self.overlap_tokens = overlap;
        self
    }

    /// Set whether to include parent context.
    pub fn with_parent_context(mut self, include: bool) -> Self {
        self.include_parent_context = include;
        self
    }
}

/// Kind of AST chunk, indicating how the chunk was created.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AstChunkKind {
    /// A single semantic unit that fits within token limits.
    /// Examples: a small function, a method, a constant definition.
    SingleNode,

    /// Multiple adjacent siblings merged into one chunk.
    /// Used when individual siblings are too small to stand alone.
    MergedSiblings,

    /// A forced split of a large leaf node that cannot be further decomposed.
    /// Examples: a very long string literal, a large data structure literal.
    ForcedSplit,
}

impl AstChunkKind {
    /// Get kind as string for display.
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SingleNode => "single_node",
            Self::MergedSiblings => "merged_siblings",
            Self::ForcedSplit => "forced_split",
        }
    }
}

/// A chunk of code extracted via AST-aware chunking.
#[derive(Debug, Clone)]
pub struct AstChunk {
    /// The source code content of this chunk.
    pub content: String,

    /// Location in the original source file.
    pub span: Span,

    /// How this chunk was created.
    pub kind: AstChunkKind,

    /// Estimated token count (~4 chars per token).
    pub tokens: usize,

    /// AST node kinds that comprise this chunk.
    /// E.g., ["function_definition"], ["expression_statement", "assignment"]
    pub node_kinds: Vec<String>,

    /// Parent context (e.g., class/impl signature) if available.
    /// Only present if `include_parent_context` is true in config.
    pub parent_context: Option<String>,
}

impl AstChunk {
    /// Create a new AST chunk.
    pub fn new(content: String, span: Span, kind: AstChunkKind, node_kinds: Vec<String>) -> Self {
        let tokens = estimate_tokens(&content);
        Self {
            content,
            span,
            kind,
            tokens,
            node_kinds,
            parent_context: None,
        }
    }

    /// Set parent context.
    pub fn with_parent_context(mut self, context: Option<String>) -> Self {
        self.parent_context = context;
        self
    }
}

/// Convert AstChunk to CodeChunk for integration with existing codebase.
impl AstChunk {
    /// Convert to CodeChunk with the given parent_id.
    pub fn to_code_chunk(&self, parent_id: Uuid) -> CodeChunk {
        // Map AstChunkKind to ChunkType
        let chunk_type = match self.kind {
            AstChunkKind::SingleNode => {
                // Check if it looks like a definition (has signature-like content)
                if self.node_kinds.iter().any(|k| {
                    k.contains("definition") || k.contains("function") || k.contains("class")
                }) {
                    ChunkType::Definition
                } else {
                    ChunkType::Block
                }
            }
            AstChunkKind::MergedSiblings => ChunkType::Mixed,
            AstChunkKind::ForcedSplit => ChunkType::Block,
        };

        // Prepend parent context if available
        let content = match &self.parent_context {
            Some(ctx) if !ctx.is_empty() => format!("{}\n\n{}", ctx, self.content),
            _ => self.content.clone(),
        };

        CodeChunk {
            content,
            span: self.span.clone(),
            kind: chunk_type,
            parent_id,
            llm_description: None,
            context: None,
        }
    }
}

/// Estimate token count for a string.
///
/// Uses the approximation of ~4 characters per token, which is
/// reasonable for code (typically has shorter "words" than natural language).
pub fn estimate_tokens(text: &str) -> usize {
    // ~4 chars per token is a common heuristic
    // For code, we use a slightly lower ratio due to operators/punctuation
    text.len().div_ceil(4)
}

/// A pending node waiting for potential merge with siblings.
#[derive(Debug)]
pub(crate) struct PendingNode {
    /// Source content.
    pub content: String,
    /// Span in source.
    pub span: Span,
    /// Estimated tokens.
    pub tokens: usize,
    /// Node kind.
    pub node_kind: String,
}

impl PendingNode {
    /// Create a new pending node.
    pub fn new(content: String, span: Span, node_kind: String) -> Self {
        let tokens = estimate_tokens(&content);
        Self {
            content,
            span,
            tokens,
            node_kind,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = CAstConfig::default();
        assert_eq!(config.max_chunk_tokens, 512);
        assert_eq!(config.min_chunk_tokens, 64);
        assert_eq!(config.overlap_tokens, 0);
        assert!(config.include_parent_context);
    }

    #[test]
    fn test_config_builder() {
        let config = CAstConfig::new()
            .with_max_tokens(1024)
            .with_min_tokens(128)
            .with_overlap(32)
            .with_parent_context(false);

        assert_eq!(config.max_chunk_tokens, 1024);
        assert_eq!(config.min_chunk_tokens, 128);
        assert_eq!(config.overlap_tokens, 32);
        assert!(!config.include_parent_context);
    }

    #[test]
    fn test_estimate_tokens() {
        // Empty string
        assert_eq!(estimate_tokens(""), 0);

        // Short string (4 chars = 1 token)
        assert_eq!(estimate_tokens("abcd"), 1);

        // 8 chars = 2 tokens
        assert_eq!(estimate_tokens("abcdefgh"), 2);

        // Typical function signature
        let sig = "def process_data(input: List[str]) -> Dict[str, Any]:";
        let tokens = estimate_tokens(sig);
        assert!(tokens > 10); // Should be roughly 13-14 tokens
    }

    #[test]
    fn test_ast_chunk_kind_as_str() {
        assert_eq!(AstChunkKind::SingleNode.as_str(), "single_node");
        assert_eq!(AstChunkKind::MergedSiblings.as_str(), "merged_siblings");
        assert_eq!(AstChunkKind::ForcedSplit.as_str(), "forced_split");
    }

    #[test]
    fn test_ast_chunk_creation() {
        let span = Span {
            start_byte: 0,
            end_byte: 100,
            start_line: 1,
            end_line: 5,
        };

        let chunk = AstChunk::new(
            "def foo(): pass".to_string(),
            span.clone(),
            AstChunkKind::SingleNode,
            vec!["function_definition".to_string()],
        );

        assert_eq!(chunk.content, "def foo(): pass");
        assert_eq!(chunk.kind, AstChunkKind::SingleNode);
        assert_eq!(chunk.node_kinds, vec!["function_definition"]);
        assert!(chunk.tokens > 0);
        assert!(chunk.parent_context.is_none());
    }

    #[test]
    fn test_ast_chunk_with_parent_context() {
        let span = Span {
            start_byte: 0,
            end_byte: 100,
            start_line: 1,
            end_line: 5,
        };

        let chunk = AstChunk::new(
            "def method(self): pass".to_string(),
            span,
            AstChunkKind::SingleNode,
            vec!["function_definition".to_string()],
        )
        .with_parent_context(Some("class MyClass:".to_string()));

        assert_eq!(chunk.parent_context, Some("class MyClass:".to_string()));
    }

    #[test]
    fn test_to_code_chunk() {
        let span = Span {
            start_byte: 0,
            end_byte: 50,
            start_line: 1,
            end_line: 3,
        };

        let ast_chunk = AstChunk::new(
            "def foo(): pass".to_string(),
            span.clone(),
            AstChunkKind::SingleNode,
            vec!["function_definition".to_string()],
        );

        let parent_id = Uuid::new_v4();
        let code_chunk = ast_chunk.to_code_chunk(parent_id);

        assert_eq!(code_chunk.content, "def foo(): pass");
        assert_eq!(code_chunk.parent_id, parent_id);
        assert_eq!(code_chunk.kind, ChunkType::Definition);
    }

    #[test]
    fn test_to_code_chunk_with_context() {
        let span = Span {
            start_byte: 0,
            end_byte: 50,
            start_line: 1,
            end_line: 3,
        };

        let ast_chunk = AstChunk::new(
            "def method(self): pass".to_string(),
            span,
            AstChunkKind::SingleNode,
            vec!["function_definition".to_string()],
        )
        .with_parent_context(Some("class MyClass:".to_string()));

        let parent_id = Uuid::new_v4();
        let code_chunk = ast_chunk.to_code_chunk(parent_id);

        assert!(code_chunk.content.starts_with("class MyClass:"));
        assert!(code_chunk.content.contains("def method(self): pass"));
    }

    #[test]
    fn test_merged_siblings_chunk_type() {
        let span = Span {
            start_byte: 0,
            end_byte: 100,
            start_line: 1,
            end_line: 5,
        };

        let ast_chunk = AstChunk::new(
            "x = 1\ny = 2".to_string(),
            span,
            AstChunkKind::MergedSiblings,
            vec!["assignment".to_string(), "assignment".to_string()],
        );

        let code_chunk = ast_chunk.to_code_chunk(Uuid::new_v4());
        assert_eq!(code_chunk.kind, ChunkType::Mixed);
    }

    #[test]
    fn test_forced_split_chunk_type() {
        let span = Span {
            start_byte: 0,
            end_byte: 2000,
            start_line: 1,
            end_line: 50,
        };

        let ast_chunk = AstChunk::new(
            "large content...".to_string(),
            span,
            AstChunkKind::ForcedSplit,
            vec!["string".to_string()],
        );

        let code_chunk = ast_chunk.to_code_chunk(Uuid::new_v4());
        assert_eq!(code_chunk.kind, ChunkType::Block);
    }

    #[test]
    fn test_pending_node() {
        let span = Span {
            start_byte: 10,
            end_byte: 50,
            start_line: 2,
            end_line: 4,
        };

        let pending =
            PendingNode::new("x = 42".to_string(), span.clone(), "assignment".to_string());

        assert_eq!(pending.content, "x = 42");
        assert_eq!(pending.node_kind, "assignment");
        assert!(pending.tokens > 0);
    }
}
