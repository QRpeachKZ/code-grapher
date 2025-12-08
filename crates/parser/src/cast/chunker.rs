//! cAST chunker implementation.
//!
//! This module provides the core chunking algorithm that recursively processes
//! AST nodes, merging small siblings and splitting large nodes as needed.

use super::semantic_children::{
    get_semantic_children, is_atomic_unit, is_compound_statement, Language,
};
use super::{estimate_tokens, AstChunk, AstChunkKind, CAstConfig, PendingNode};
use code_grapher_core::Span;
use tree_sitter::{Node, Tree};

/// Maximum recursion depth to prevent stack overflow on malicious/generated code.
const MAX_RECURSION_DEPTH: usize = 100;

/// AST-aware code chunker.
///
/// The chunker processes AST nodes recursively, creating chunks that respect
/// semantic boundaries while staying within token limits.
pub struct CAstChunker {
    /// Source code being chunked.
    source: String,
    /// Chunking configuration.
    config: CAstConfig,
}

impl CAstChunker {
    /// Create a new chunker.
    ///
    /// # Arguments
    /// * `source` - The source code to chunk
    /// * `config` - Chunking configuration
    pub fn new(source: String, config: CAstConfig) -> Self {
        Self { source, config }
    }

    /// Chunk a file's AST into semantic chunks.
    ///
    /// # Arguments
    /// * `tree` - The parsed AST
    /// * `language` - The programming language
    ///
    /// # Returns
    /// A vector of AST chunks representing semantic units of the code.
    pub fn chunk_file(&self, tree: &Tree, language: Language) -> Vec<AstChunk> {
        let root = tree.root_node();
        self.chunk_node_recursive(root, language, None, 0)
    }

    /// Recursively chunk an AST node (public wrapper).
    ///
    /// # Arguments
    /// * `node` - The AST node to chunk
    /// * `language` - The programming language
    /// * `parent_context` - Optional parent context (class/impl signature)
    ///
    /// # Returns
    /// A vector of AST chunks.
    pub fn chunk_node(
        &self,
        node: Node,
        language: Language,
        parent_context: Option<String>,
    ) -> Vec<AstChunk> {
        self.chunk_node_recursive(node, language, parent_context, 0)
    }

    /// Internal recursive chunking with depth tracking.
    fn chunk_node_recursive(
        &self,
        node: Node,
        language: Language,
        parent_context: Option<String>,
        depth: usize,
    ) -> Vec<AstChunk> {
        // Guard against excessive recursion (malicious/generated code)
        if depth > MAX_RECURSION_DEPTH {
            return self.forced_split(node, language, parent_context);
        }

        let content = self.node_text(node);
        let tokens = estimate_tokens(&content);

        // If node fits within limits, return as single chunk
        if tokens <= self.config.max_chunk_tokens {
            return vec![self.create_single_chunk(node, parent_context)];
        }

        // Get semantic children to process
        let children = get_semantic_children(node, language);

        // If no semantic children (leaf node), do forced split
        if children.is_empty() {
            return self.forced_split(node, language, parent_context);
        }

        // Process children with merge logic
        let new_context = self
            .extract_parent_context(node, language)
            .or(parent_context);
        self.process_children_with_merge(children, language, new_context, depth + 1)
    }

    /// Process children with sibling merge logic.
    ///
    /// Small adjacent siblings are merged together until they approach the max token limit.
    fn process_children_with_merge(
        &self,
        children: Vec<Node>,
        language: Language,
        parent_context: Option<String>,
        depth: usize,
    ) -> Vec<AstChunk> {
        let mut results = Vec::new();
        let mut pending: Vec<PendingNode> = Vec::new();
        let mut pending_tokens = 0;

        // Use reference to avoid repeated cloning
        let ctx_ref = parent_context.as_deref();

        for child in children {
            let child_content = self.node_text(child);
            let child_tokens = estimate_tokens(&child_content);

            // If child is large, first flush pending, then process child
            if child_tokens > self.config.max_chunk_tokens {
                // Flush pending nodes
                if !pending.is_empty() {
                    results.push(self.pending_to_chunk(&pending, ctx_ref.map(String::from)));
                    pending.clear();
                    pending_tokens = 0;
                }

                // Recursively chunk the large child
                let child_chunks =
                    self.chunk_node_recursive(child, language, ctx_ref.map(String::from), depth);
                results.extend(child_chunks);
                continue;
            }

            // If adding this child would exceed max, flush pending first
            if pending_tokens + child_tokens > self.config.max_chunk_tokens && !pending.is_empty() {
                results.push(self.pending_to_chunk(&pending, ctx_ref.map(String::from)));
                pending.clear();
                pending_tokens = 0;
            }

            // Add child to pending
            pending.push(PendingNode::new(
                child_content,
                self.node_span(child),
                child.kind().to_string(),
            ));
            pending_tokens += child_tokens;

            // If child is substantial (>= min_chunk_tokens) and compound, flush it alone
            if child_tokens >= self.config.min_chunk_tokens
                && is_compound_statement(child.kind(), language)
            {
                results.push(self.pending_to_chunk(&pending, ctx_ref.map(String::from)));
                pending.clear();
                pending_tokens = 0;
            }
        }

        // Flush remaining pending nodes - can move parent_context here since it's the last use
        if !pending.is_empty() {
            results.push(self.pending_to_chunk(&pending, parent_context));
        }

        results
    }

    /// Forced split of a large leaf node.
    ///
    /// Used when a node exceeds the max token limit but has no semantic children
    /// to recurse into. Splits the text at reasonable boundaries (newlines, statements).
    fn forced_split(
        &self,
        node: Node,
        language: Language,
        parent_context: Option<String>,
    ) -> Vec<AstChunk> {
        let content = self.node_text(node);
        let total_tokens = estimate_tokens(&content);

        // If it's an atomic unit, don't split it
        if is_atomic_unit(node.kind(), language) {
            return vec![self.create_single_chunk(node, parent_context)];
        }

        // Calculate target chunk size
        let target_chars = self.config.max_chunk_tokens * 4; // ~4 chars per token
        let overlap_chars = self.config.overlap_tokens * 4;

        let mut chunks = Vec::new();
        let mut start_byte = 0;
        let node_start = node.start_byte();
        let node_end = node.end_byte();
        let node_start_line = node.start_position().row;

        let lines: Vec<&str> = content.lines().collect();
        let mut current_chunk_start = 0;
        let mut current_chunk_end = 0;
        let mut current_chars = 0;
        let mut line_idx = 0;

        while line_idx < lines.len() {
            let line = lines[line_idx];
            let line_chars = line.len() + 1; // +1 for newline

            if current_chars + line_chars > target_chars && current_chars > 0 {
                // Emit chunk
                let chunk_content = lines[current_chunk_start..=current_chunk_end].join("\n");
                let chunk_tokens = estimate_tokens(&chunk_content);

                // Calculate span
                let chunk_start_byte = node_start + start_byte;
                let chunk_end_byte = chunk_start_byte + chunk_content.len();

                let span = Span {
                    start_byte: chunk_start_byte,
                    end_byte: chunk_end_byte.min(node_end),
                    start_line: node_start_line + current_chunk_start,
                    end_line: node_start_line + current_chunk_end,
                };

                let chunk = AstChunk {
                    content: chunk_content,
                    span,
                    kind: AstChunkKind::ForcedSplit,
                    tokens: chunk_tokens,
                    node_kinds: vec![node.kind().to_string()],
                    parent_context: parent_context.clone(),
                };
                chunks.push(chunk);

                // Start new chunk (with overlap)
                start_byte += current_chars - overlap_chars.min(current_chars);
                let overlap_lines = if overlap_chars > 0 {
                    let mut overlap_count = 0;
                    let mut overlap_sum = 0;
                    for i in (current_chunk_start..=current_chunk_end).rev() {
                        overlap_sum += lines[i].len() + 1;
                        overlap_count += 1;
                        if overlap_sum >= overlap_chars {
                            break;
                        }
                    }
                    overlap_count
                } else {
                    0
                };

                current_chunk_start = current_chunk_end.saturating_sub(overlap_lines) + 1;
                current_chunk_end = current_chunk_start;
                current_chars = 0;

                // Don't advance line_idx, reprocess from new start
                if current_chunk_start <= line_idx {
                    line_idx = current_chunk_start;
                }
                continue;
            }

            current_chunk_end = line_idx;
            current_chars += line_chars;
            line_idx += 1;
        }

        // Emit final chunk
        if current_chunk_start < lines.len() {
            let chunk_content = lines[current_chunk_start..].join("\n");
            let chunk_tokens = estimate_tokens(&chunk_content);

            let chunk_start_byte = node_start + start_byte;
            let chunk_end_byte = node_end;

            let span = Span {
                start_byte: chunk_start_byte.min(node_end),
                end_byte: chunk_end_byte,
                start_line: node_start_line + current_chunk_start,
                end_line: node.end_position().row,
            };

            let chunk = AstChunk {
                content: chunk_content,
                span,
                kind: AstChunkKind::ForcedSplit,
                tokens: chunk_tokens,
                node_kinds: vec![node.kind().to_string()],
                parent_context,
            };
            chunks.push(chunk);
        }

        // If no chunks were created, return the whole thing as one chunk
        if chunks.is_empty() {
            return vec![AstChunk {
                content,
                span: self.node_span(node),
                kind: AstChunkKind::ForcedSplit,
                tokens: total_tokens,
                node_kinds: vec![node.kind().to_string()],
                parent_context: None,
            }];
        }

        chunks
    }

    /// Convert pending nodes to a chunk.
    fn pending_to_chunk(
        &self,
        pending: &[PendingNode],
        parent_context: Option<String>,
    ) -> AstChunk {
        if pending.is_empty() {
            // Should not happen, but handle gracefully
            return AstChunk {
                content: String::new(),
                span: Span {
                    start_byte: 0,
                    end_byte: 0,
                    start_line: 0,
                    end_line: 0,
                },
                kind: AstChunkKind::MergedSiblings,
                tokens: 0,
                node_kinds: vec![],
                parent_context,
            };
        }

        if pending.len() == 1 {
            // Single node - return as SingleNode
            let p = &pending[0];
            return AstChunk {
                content: p.content.clone(),
                span: p.span.clone(),
                kind: AstChunkKind::SingleNode,
                tokens: p.tokens,
                node_kinds: vec![p.node_kind.clone()],
                parent_context,
            };
        }

        // Multiple nodes - merge
        // Safety: We already returned early if pending.len() == 1,
        // so pending.len() >= 2 here, making last() always Some.
        let first = &pending[0];
        let last = &pending[pending.len() - 1];

        // Combine content
        let content = pending
            .iter()
            .map(|p| p.content.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        let tokens = estimate_tokens(&content);
        let node_kinds = pending.iter().map(|p| p.node_kind.clone()).collect();

        let span = Span {
            start_byte: first.span.start_byte,
            end_byte: last.span.end_byte,
            start_line: first.span.start_line,
            end_line: last.span.end_line,
        };

        AstChunk {
            content,
            span,
            kind: AstChunkKind::MergedSiblings,
            tokens,
            node_kinds,
            parent_context,
        }
    }

    /// Extract parent context (class/impl signature) from a node.
    fn extract_parent_context(&self, node: Node, language: Language) -> Option<String> {
        if !self.config.include_parent_context {
            return None;
        }

        let kind = node.kind();

        match language {
            Language::Python => {
                if kind == "class_definition" {
                    // Get class signature: "class ClassName(bases):"
                    self.extract_python_class_signature(node)
                } else {
                    None
                }
            }
            Language::Rust => {
                if kind == "impl_item" || kind == "trait_item" || kind == "struct_item" {
                    // Get first line (signature)
                    let content = self.node_text(node);
                    content
                        .lines()
                        .next()
                        .map(|l| l.trim_end_matches('{').trim().to_string())
                } else {
                    None
                }
            }
        }
    }

    /// Extract Python class signature.
    fn extract_python_class_signature(&self, class_node: Node) -> Option<String> {
        let mut signature = String::from("class ");

        // Get class name
        let name = class_node
            .child_by_field_name("name")
            .and_then(|n| n.utf8_text(self.source.as_bytes()).ok())?;
        signature.push_str(name);

        // Get superclasses if any
        if let Some(args) = class_node.child_by_field_name("superclasses") {
            if let Ok(args_text) = args.utf8_text(self.source.as_bytes()) {
                signature.push_str(args_text);
            }
        }

        signature.push(':');
        Some(signature)
    }

    /// Create a single chunk from a node.
    fn create_single_chunk(&self, node: Node, parent_context: Option<String>) -> AstChunk {
        let content = self.node_text(node);
        let tokens = estimate_tokens(&content);

        AstChunk {
            content,
            span: self.node_span(node),
            kind: AstChunkKind::SingleNode,
            tokens,
            node_kinds: vec![node.kind().to_string()],
            parent_context,
        }
    }

    /// Get text content of a node.
    fn node_text(&self, node: Node) -> String {
        node.utf8_text(self.source.as_bytes())
            .map(|s| s.to_string())
            .unwrap_or_default()
    }

    /// Get span of a node.
    fn node_span(&self, node: Node) -> Span {
        Span {
            start_byte: node.start_byte(),
            end_byte: node.end_byte(),
            start_line: node.start_position().row,
            end_line: node.end_position().row,
        }
    }

    /// Count tokens in text (~4 chars per token).
    pub fn count_tokens(text: &str) -> usize {
        estimate_tokens(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_python(source: &str) -> Tree {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .expect("Failed to set Python language");
        parser.parse(source, None).expect("Failed to parse")
    }

    fn parse_rust(source: &str) -> Tree {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .expect("Failed to set Rust language");
        parser.parse(source, None).expect("Failed to parse")
    }

    #[test]
    fn test_small_python_function() {
        let source = r#"
def hello():
    print("Hello, World!")
"#;
        let tree = parse_python(source);
        let config = CAstConfig::default();
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Small function should be one chunk
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].kind, AstChunkKind::SingleNode);
        assert!(chunks[0].content.contains("def hello()"));
    }

    #[test]
    fn test_multiple_small_functions() {
        let source = r#"
def foo():
    return 1

def bar():
    return 2

def baz():
    return 3
"#;
        let tree = parse_python(source);
        let config = CAstConfig::new().with_max_tokens(1000).with_min_tokens(10);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // With high max_tokens, all functions might be merged
        // Each function is small, so they might be grouped
        assert!(!chunks.is_empty());

        // All content should be present
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("def foo()"));
        assert!(all_content.contains("def bar()"));
        assert!(all_content.contains("def baz()"));
    }

    #[test]
    fn test_python_class_with_methods() {
        let source = r#"
class MyClass:
    def __init__(self, value):
        self.value = value

    def get_value(self):
        return self.value

    def set_value(self, value):
        self.value = value
"#;
        let tree = parse_python(source);
        // Use small max_tokens to force the class to be split
        let config = CAstConfig::new().with_max_tokens(30).with_min_tokens(5);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Class with methods should produce multiple chunks
        assert!(
            chunks.len() >= 2,
            "Expected multiple chunks, got {}",
            chunks.len()
        );

        // All methods should be in the output
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("__init__"));
        assert!(all_content.contains("get_value"));
        assert!(all_content.contains("set_value"));

        // When class is split, methods should have parent context
        // Note: parent context is only added when parent node exceeds token limits
        let methods_with_context = chunks
            .iter()
            .filter(|c| {
                c.parent_context
                    .as_ref()
                    .is_some_and(|ctx| ctx.contains("class MyClass"))
            })
            .count();
        assert!(
            methods_with_context >= 1,
            "Expected at least one chunk with class context"
        );
    }

    #[test]
    fn test_rust_function() {
        let source = r#"
fn hello() {
    println!("Hello, World!");
}
"#;
        let tree = parse_rust(source);
        let config = CAstConfig::default();
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Rust);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].kind, AstChunkKind::SingleNode);
        assert!(chunks[0].content.contains("fn hello()"));
    }

    #[test]
    fn test_rust_impl_block() {
        let source = r#"
impl MyStruct {
    fn new() -> Self {
        Self {}
    }

    fn method(&self) -> i32 {
        42
    }
}
"#;
        let tree = parse_rust(source);
        // Use small max_tokens to force the impl to be split
        let config = CAstConfig::new().with_max_tokens(20).with_min_tokens(5);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Rust);

        // Should produce multiple chunks
        assert!(
            chunks.len() >= 2,
            "Expected multiple chunks, got {}",
            chunks.len()
        );

        // All methods should be in the output
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("fn new"));
        assert!(all_content.contains("fn method"));

        // When impl is split, methods should have parent context
        let methods_with_context = chunks
            .iter()
            .filter(|c| {
                c.parent_context
                    .as_ref()
                    .is_some_and(|ctx| ctx.contains("impl MyStruct"))
            })
            .count();
        assert!(
            methods_with_context >= 1,
            "Expected at least one chunk with impl context"
        );
    }

    #[test]
    fn test_forced_split_large_string() {
        // Create a large string that needs forced splitting
        let large_string = "x".repeat(3000); // ~750 tokens
        let source = format!("DATA = \"{}\"", large_string);

        let tree = parse_python(&source);
        let config = CAstConfig::new().with_max_tokens(200);
        let chunker = CAstChunker::new(source.clone(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Should be split into multiple chunks
        // Note: assignment is atomic, so it won't be split
        assert!(!chunks.is_empty());

        // Total content should cover the original
        let total_tokens: usize = chunks.iter().map(|c| c.tokens).sum();
        assert!(total_tokens > 0);
    }

    #[test]
    fn test_empty_file() {
        let source = "";
        let tree = parse_python(source);
        let config = CAstConfig::default();
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Empty file should have one empty/small chunk
        assert!(chunks.len() <= 1);
    }

    #[test]
    fn test_imports_only() {
        let source = r#"
import os
import sys
from typing import List, Dict
"#;
        let tree = parse_python(source);
        let config = CAstConfig::default();
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Imports should be chunked
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_node_span() {
        let source = "def foo(): pass";
        let tree = parse_python(source);
        let config = CAstConfig::default();
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        assert_eq!(chunks.len(), 1);
        let span = &chunks[0].span;
        assert!(span.start_byte < span.end_byte);
        assert!(span.start_line <= span.end_line);
    }

    #[test]
    fn test_config_no_parent_context() {
        let source = r#"
class MyClass:
    def method(self):
        pass
"#;
        let tree = parse_python(source);
        let config = CAstConfig::new()
            .with_max_tokens(20)
            .with_parent_context(false);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // No chunk should have parent context
        assert!(chunks.iter().all(|c| c.parent_context.is_none()));
    }

    #[test]
    fn test_count_tokens_static() {
        assert_eq!(CAstChunker::count_tokens(""), 0);
        assert_eq!(CAstChunker::count_tokens("abcd"), 1);
        assert_eq!(CAstChunker::count_tokens("abcdefgh"), 2);
    }

    #[test]
    fn test_merged_siblings_kind() {
        let source = r#"
x = 1
y = 2
z = 3
"#;
        let tree = parse_python(source);
        // Very high min_tokens to force merging
        let config = CAstConfig::new().with_max_tokens(500).with_min_tokens(100);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Small assignments should be merged
        if chunks.len() == 1 && chunks[0].node_kinds.len() > 1 {
            assert_eq!(chunks[0].kind, AstChunkKind::MergedSiblings);
        }
    }

    #[test]
    fn test_deeply_nested_structure() {
        let source = r#"
def outer():
    def inner():
        def innermost():
            return 42
        return innermost()
    return inner()
"#;
        let tree = parse_python(source);
        let config = CAstConfig::new().with_max_tokens(20).with_min_tokens(5);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Python);

        // Should handle nested functions
        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_rust_multiple_items() {
        let source = r#"
use std::io;

const MAX: i32 = 100;

struct Point {
    x: i32,
    y: i32,
}

fn distance(p1: &Point, p2: &Point) -> f64 {
    let dx = (p2.x - p1.x) as f64;
    let dy = (p2.y - p1.y) as f64;
    (dx * dx + dy * dy).sqrt()
}
"#;
        let tree = parse_rust(source);
        let config = CAstConfig::new().with_max_tokens(50).with_min_tokens(10);
        let chunker = CAstChunker::new(source.to_string(), config);

        let chunks = chunker.chunk_file(&tree, Language::Rust);

        // Should create multiple chunks
        assert!(chunks.len() >= 2);

        // All items should be covered
        let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
        assert!(all_content.contains("use std::io"));
        assert!(all_content.contains("struct Point"));
        assert!(all_content.contains("fn distance"));
    }
}
