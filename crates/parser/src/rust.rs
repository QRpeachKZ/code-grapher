use code_grapher_core::{
    CodeNode, NodeKind, Parser, Result, Span,
};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser};
use uuid::Uuid;

mod chunking;
use chunking::RustChunker;
use crate::chunker::Chunker;

pub struct RustParser {
    parser: Mutex<TSParser>,
}

impl RustParser {
    pub fn new() -> Result<Self> {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::ParseError {
                    path: "".to_string(),
                    reason: format!("Failed to set language: {}", e),
                }
            })?;

        Ok(Self {
            parser: Mutex::new(parser),
        })
    }

    fn extract_docstring(&self, node: Node, source: &str) -> Option<String> {
        // Look for doc comments (/// or ///)
        let mut sibling = node.prev_sibling();

        while let Some(s) = sibling {
            if s.kind() == "line_comment" {
                if let Ok(text) = s.utf8_text(source.as_bytes()) {
                    if text.starts_with("///") || text.starts_with("//!") {
                        let doc = text
                            .trim_start_matches(|c| c == '/' || c == '!')
                            .trim()
                            .to_string();
                        return Some(doc);
                    }
                }
                sibling = s.prev_sibling();
            } else if s.kind() == "block_comment" {
                if let Ok(text) = s.utf8_text(source.as_bytes()) {
                    if text.starts_with("/**") || text.starts_with("/*!") {
                        let doc = text
                            .trim_start_matches(|c| c == '/' || c == '*' || c == '!')
                            .trim_end_matches(|c| c == '*' || c == '/')
                            .trim()
                            .to_string();
                        return Some(doc);
                    }
                }
                break;
            } else {
                break;
            }
        }

        None
    }

    fn extract_function_signature(&self, node: Node, source: &str) -> String {
        // Extract function name and parameters
        let mut signature = String::new();

        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                match child.kind() {
                    "identifier" => {
                        if signature.is_empty() {
                            if let Ok(text) = child.utf8_text(source.as_bytes()) {
                                signature.push_str("fn ");
                                signature.push_str(text);
                            }
                        }
                    }
                    "parameters" => {
                        if let Ok(text) = child.utf8_text(source.as_bytes()) {
                            signature.push_str(text);
                        }
                    }
                    "return_type" => {
                        if let Ok(text) = child.utf8_text(source.as_bytes()) {
                            signature.push_str(" ");
                            signature.push_str(text);
                        }
                    }
                    _ => {}
                }

                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        if signature.is_empty() {
            signature = format!("fn {}", node.utf8_text(source.as_bytes()).unwrap_or("unknown"));
        }

        signature
    }


    fn create_code_node(
        &self,
        node: Node,
        source: &str,
        file_path: &Path,
        file_hash: &str,
    ) -> Result<CodeNode> {
        let id = Uuid::new_v4();
        let start_byte = node.start_byte();
        let end_byte = node.end_byte();
        let start_line = node.start_position().row + 1;
        let end_line = node.end_position().row + 1;

        let source_code = node
            .utf8_text(source.as_bytes())
            .unwrap_or("".into())
            .to_string();

        let docstring = self.extract_docstring(node, source);

        let (kind, name, qualified_name) = match node.kind() {
            "function_item" => {
                let sig = self.extract_function_signature(node, source);
                let fn_name = self.extract_function_name(node, source);
                (
                    NodeKind::Function {
                        signature: sig,
                        is_async: self.is_async_function(node, source),
                        decorators: vec![],
                    },
                    fn_name.clone(),
                    fn_name,
                )
            }
            "struct_item" => {
                let struct_name = self.extract_struct_name(node, source);
                (NodeKind::Class {
                    bases: vec![],
                    decorators: vec![],
                }, struct_name.clone(), struct_name)
            }
            "trait_item" => {
                let trait_name = self.extract_trait_name(node, source);
                (NodeKind::Class {
                    bases: vec![],
                    decorators: vec![],
                }, trait_name.clone(), trait_name)
            }
            "impl_item" => {
                let impl_name = self.extract_impl_name(node, source);
                (NodeKind::Class {
                    bases: vec![],
                    decorators: vec![],
                }, impl_name.clone(), impl_name)
            }
            "mod_item" => {
                let mod_name = self.extract_mod_name(node, source);
                (NodeKind::Module, mod_name.clone(), mod_name)
            }
            "enum_item" => {
                let enum_name = self.extract_enum_name(node, source);
                (NodeKind::Class {
                    bases: vec![],
                    decorators: vec![],
                }, enum_name.clone(), enum_name)
            }
            _ => return Err(code_grapher_core::CodeGrapherError::ParseError {
                path: file_path.to_string_lossy().to_string(),
                reason: format!("Unsupported node kind: {}", node.kind()),
            }),
        };

        let chunker = RustChunker::new(2000);
        let chunks = chunker.chunk_node(node, source, id, 2000)?;

        Ok(CodeNode {
            id,
            kind,
            name,
            qualified_name,
            file_path: file_path.to_path_buf(),
            span: Span {
                start_byte,
                end_byte,
                start_line,
                end_line,
            },
            source_code,
            docstring,
            parsed_docstring: None,  // Rust doc comments parsing not implemented yet
            file_hash: file_hash.to_string(),
            comments: None,
            chunks,
        })
    }

    fn extract_function_name(&self, node: Node, source: &str) -> String {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "identifier" {
                    return child
                        .utf8_text(source.as_bytes())
                        .unwrap_or("unknown")
                        .to_string();
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        "unknown".to_string()
    }

    fn extract_struct_name(&self, node: Node, source: &str) -> String {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "type_identifier" {
                    return child
                        .utf8_text(source.as_bytes())
                        .unwrap_or("unknown")
                        .to_string();
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        "unknown".to_string()
    }

    fn extract_trait_name(&self, node: Node, source: &str) -> String {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "type_identifier" {
                    return child
                        .utf8_text(source.as_bytes())
                        .unwrap_or("unknown")
                        .to_string();
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        "unknown".to_string()
    }

    fn extract_impl_name(&self, node: Node, source: &str) -> String {
        // Try to extract the type being implemented for
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "type_identifier" || child.kind() == "generic_type" {
                    return child
                        .utf8_text(source.as_bytes())
                        .unwrap_or("impl")
                        .to_string();
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        "impl".to_string()
    }

    fn extract_mod_name(&self, node: Node, source: &str) -> String {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "identifier" {
                    return child
                        .utf8_text(source.as_bytes())
                        .unwrap_or("mod")
                        .to_string();
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        "mod".to_string()
    }

    fn extract_enum_name(&self, node: Node, source: &str) -> String {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "type_identifier" {
                    return child
                        .utf8_text(source.as_bytes())
                        .unwrap_or("unknown")
                        .to_string();
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        "unknown".to_string()
    }

    fn is_async_function(&self, node: Node, source: &str) -> bool {
        let text = node.utf8_text(source.as_bytes()).unwrap_or("");
        text.contains("async")
    }
}

impl Parser for RustParser {
    fn parse_file(&self, file_path: &Path, source: &str) -> Result<Vec<CodeNode>> {
        let mut parser = self.parser.lock().unwrap();
        let tree = parser
            .parse(source, None)
            .ok_or(code_grapher_core::CodeGrapherError::ParseError {
                path: file_path.to_string_lossy().to_string(),
                reason: "Failed to parse Rust source".to_string(),
            })?;

        // Compute file hash
        let mut hasher = Sha256::new();
        hasher.update(source.as_bytes());
        let file_hash = format!("{:x}", hasher.finalize());

        let mut nodes = Vec::new();
        let cursor = tree.walk();
        let mut stack = vec![cursor.node()];

        while !stack.is_empty() {
            let node = stack.pop().unwrap();

            // Process top-level definitions
            match node.kind() {
                "function_item" | "struct_item" | "trait_item" | "impl_item" | "mod_item"
                | "enum_item" => {
                    if let Ok(code_node) = self.create_code_node(node, source, file_path, &file_hash)
                    {
                        nodes.push(code_node);
                    }
                }
                _ => {}
            }

            // Add children to stack
            let mut child_cursor = node.walk();
            if child_cursor.goto_first_child() {
                loop {
                    let child = child_cursor.node();
                    stack.push(child);
                    if !child_cursor.goto_next_sibling() {
                        break;
                    }
                }
            }
        }

        Ok(nodes)
    }

    fn extract_edges(
        &self,
        _nodes: &[CodeNode],
        _file_contents: &[(PathBuf, String)],
    ) -> Result<Vec<code_grapher_core::CodeEdge>> {
        // For now, we don't extract call/import edges in Rust
        // This would require more sophisticated analysis
        // The basic containment edges are built during parsing
        Ok(Vec::new())
    }

    fn supports(&self, extension: &str) -> bool {
        extension == "rs"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_parse_simple_function() {
        let parser = RustParser::new().unwrap();
        let source = r#"
fn hello() {
    println!("Hello, world!");
}
"#;

        let nodes = parser.parse_file(&PathBuf::from("test.rs"), source).unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].name, "hello");
        assert!(matches!(nodes[0].kind, NodeKind::Function { .. }));
    }

    #[test]
    fn test_parse_struct() {
        let parser = RustParser::new().unwrap();
        let source = r#"
struct Point {
    x: i32,
    y: i32,
}
"#;

        let nodes = parser.parse_file(&PathBuf::from("test.rs"), source).unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].name, "Point");
        assert!(matches!(nodes[0].kind, NodeKind::Class { .. }));
    }

    #[test]
    fn test_parse_trait() {
        let parser = RustParser::new().unwrap();
        let source = r#"
trait Animal {
    fn speak(&self);
}
"#;

        let nodes = parser.parse_file(&PathBuf::from("test.rs"), source).unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].name, "Animal");
    }
}

#[cfg(test)]
mod chunking_tests;
