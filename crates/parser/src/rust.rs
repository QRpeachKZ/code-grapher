use code_grapher_core::{
    CodeEdge, CodeNode, EdgeKind, NodeId, NodeKind, Parser, Result, Span,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser, Query, QueryCursor, StreamingIterator};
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

    /// Extract call edges from function bodies.
    ///
    /// Analyzes the source code of each function node to find
    /// function calls and creates `EdgeKind::Calls` edges.
    fn extract_call_edges<'a>(
        &self,
        nodes: &[CodeNode],
        _file_contents: &[(PathBuf, String)],
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&'a CodeNode>>,
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

        // Tree-sitter query for function calls
        // Matches: identifier() and path::to::function()
        let call_query = match Query::new(
            &tree_sitter_rust::LANGUAGE.into(),
            r#"
            (call_expression
              function: (identifier) @func_name)
            (call_expression
              function: (scoped_identifier
                name: (identifier) @scoped_func_name))
            (call_expression
              function: (field_expression
                field: (field_identifier) @method_name))
            "#,
        ) {
            Ok(q) => q,
            Err(e) => {
                return Err(code_grapher_core::CodeGrapherError::ParseError {
                    path: "query".to_string(),
                    reason: format!("Failed to create call query: {}", e),
                });
            }
        };

        // Process each function node
        for node in nodes {
            // Only process functions
            if !matches!(node.kind, NodeKind::Function { .. }) {
                continue;
            }

            // Parse the node's source code
            let tree = {
                let mut parser = self.parser.lock().map_err(|e| {
                    code_grapher_core::CodeGrapherError::ParseError {
                        path: node.file_path.to_string_lossy().into(),
                        reason: format!("Lock error: {}", e),
                    }
                })?;
                parser.parse(&node.source_code, None)
            };

            let Some(tree) = tree else {
                continue;
            };

            let mut cursor = QueryCursor::new();
            let source_bytes = node.source_code.as_bytes();

            let mut matches = cursor.matches(&call_query, tree.root_node(), source_bytes);
            while let Some(match_) = matches.next() {
                for capture in match_.captures.iter() {
                    let called_name = match capture.node.utf8_text(source_bytes) {
                        Ok(name) => name,
                        Err(_) => continue,
                    };

                    // Skip common macros and std functions
                    if is_rust_builtin(called_name) {
                        continue;
                    }

                    // Try to resolve the called function
                    if let Some(target_id) = self.resolve_call_target(
                        called_name,
                        node,
                        name_to_id,
                        simple_name_to_nodes,
                    ) {
                        // Don't create self-referential edges
                        if target_id != node.id {
                            edges.push(CodeEdge {
                                from_id: node.id,
                                to_id: target_id,
                                kind: EdgeKind::Calls,
                            });
                        }
                    }
                }
            }
        }

        Ok(edges)
    }

    /// Resolve a function call to its target node ID.
    fn resolve_call_target<'a>(
        &self,
        called_name: &str,
        caller: &CodeNode,
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&'a CodeNode>>,
    ) -> Option<NodeId> {
        // Try qualified name (same module path)
        let module_prefix = caller.qualified_name.rsplit_once("::").map(|(m, _)| m).unwrap_or("");
        let qualified = format!("{}::{}", module_prefix, called_name);

        if let Some(&target_id) = name_to_id.get(&qualified) {
            return Some(target_id);
        }

        // Try simple name lookup
        if let Some(candidates) = simple_name_to_nodes.get(called_name) {
            // Prefer same file
            if let Some(same_file) = candidates.iter().find(|n| n.file_path == caller.file_path) {
                return Some(same_file.id);
            }
            // Otherwise first match
            if let Some(first) = candidates.first() {
                return Some(first.id);
            }
        }

        None
    }

    /// Extract use/import edges from file contents.
    fn extract_use_edges<'a>(
        &self,
        nodes: &[CodeNode],
        file_contents: &[(PathBuf, String)],
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&'a CodeNode>>,
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

        // Tree-sitter query for use statements
        let use_query = match Query::new(
            &tree_sitter_rust::LANGUAGE.into(),
            r#"
            (use_declaration
              argument: (scoped_identifier) @use_path)
            (use_declaration
              argument: (identifier) @use_simple)
            (use_declaration
              argument: (use_as_clause
                path: (scoped_identifier) @use_as_path))
            "#,
        ) {
            Ok(q) => q,
            Err(e) => {
                return Err(code_grapher_core::CodeGrapherError::ParseError {
                    path: "query".to_string(),
                    reason: format!("Failed to create use query: {}", e),
                });
            }
        };

        for (file_path, content) in file_contents {
            // Parse the file
            let tree = {
                let mut parser = self.parser.lock().map_err(|e| {
                    code_grapher_core::CodeGrapherError::ParseError {
                        path: file_path.to_string_lossy().into(),
                        reason: format!("Lock error: {}", e),
                    }
                })?;
                parser.parse(content, None)
            };

            let Some(tree) = tree else {
                continue;
            };

            // Find functions in this file
            let file_functions: Vec<&CodeNode> = nodes
                .iter()
                .filter(|n| {
                    n.file_path == *file_path && matches!(n.kind, NodeKind::Function { .. })
                })
                .collect();

            let mut cursor = QueryCursor::new();
            let source_bytes = content.as_bytes();

            let mut matches = cursor.matches(&use_query, tree.root_node(), source_bytes);
            while let Some(match_) = matches.next() {
                for capture in match_.captures.iter() {
                    let use_path: &str = match capture.node.utf8_text(source_bytes) {
                        Ok(path) => path,
                        Err(_) => continue,
                    };

                    // Skip std, crate, super, self
                    if use_path.starts_with("std::")
                        || use_path.starts_with("crate::")
                        || use_path.starts_with("super::")
                        || use_path.starts_with("self::")
                    {
                        continue;
                    }

                    // Extract the final identifier
                    let final_name = use_path.rsplit("::").next().unwrap_or(use_path);

                    // Try to find the imported symbol
                    let use_path_string = use_path.to_string();
                    let final_name_string = final_name.to_string();
                    let target_id = if let Some(&id) = name_to_id.get(use_path) {
                        Some(id)
                    } else if let Some(candidates) = simple_name_to_nodes.get(final_name) {
                        candidates.first().map(|n| n.id)
                    } else {
                        // Try matching with the use path as suffix
                        name_to_id
                            .iter()
                            .find(|(qn, _)| qn.ends_with(&use_path_string) || qn.ends_with(&final_name_string))
                            .map(|(_, id)| *id)
                    };

                    if let Some(target_id) = target_id {
                        // Link from each function in this file to the imported symbol
                        for func in &file_functions {
                            // Only create edge if function actually uses the import
                            if func.source_code.contains(final_name) {
                                edges.push(CodeEdge {
                                    from_id: func.id,
                                    to_id: target_id,
                                    kind: EdgeKind::Imports,
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(edges)
    }
}

/// Check if a function name is a Rust builtin or common macro.
fn is_rust_builtin(name: &str) -> bool {
    matches!(
        name,
        "println"
            | "print"
            | "eprintln"
            | "eprint"
            | "format"
            | "write"
            | "writeln"
            | "panic"
            | "assert"
            | "assert_eq"
            | "assert_ne"
            | "debug_assert"
            | "debug_assert_eq"
            | "debug_assert_ne"
            | "todo"
            | "unimplemented"
            | "unreachable"
            | "vec"
            | "format_args"
            | "env"
            | "option_env"
            | "concat"
            | "stringify"
            | "include"
            | "include_str"
            | "include_bytes"
            | "cfg"
            | "line"
            | "column"
            | "file"
            | "module_path"
            | "Ok"
            | "Err"
            | "Some"
            | "None"
            | "Box"
            | "Rc"
            | "Arc"
            | "Cell"
            | "RefCell"
            | "Mutex"
            | "RwLock"
            | "clone"
            | "default"
            | "new"
            | "unwrap"
            | "unwrap_or"
            | "unwrap_or_else"
            | "expect"
            | "map"
            | "map_err"
            | "and_then"
            | "or_else"
            | "ok"
            | "err"
            | "is_some"
            | "is_none"
            | "is_ok"
            | "is_err"
            | "as_ref"
            | "as_mut"
            | "into"
            | "from"
            | "try_from"
            | "try_into"
            | "to_string"
            | "to_owned"
            | "collect"
            | "iter"
            | "into_iter"
            | "push"
            | "pop"
            | "insert"
            | "remove"
            | "get"
            | "get_mut"
            | "contains"
            | "len"
            | "is_empty"
            | "lock"
            | "spawn"
            | "join"
            | "await"
    )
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
        nodes: &[CodeNode],
        file_contents: &[(PathBuf, String)],
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

        // Build lookup maps for symbol resolution
        let name_to_id: HashMap<String, NodeId> = nodes
            .iter()
            .map(|n| (n.qualified_name.clone(), n.id))
            .collect();

        // Build map by simple name for fallback resolution
        let simple_name_to_nodes: HashMap<&str, Vec<&CodeNode>> = {
            let mut map: HashMap<&str, Vec<&CodeNode>> = HashMap::new();
            for node in nodes {
                map.entry(node.name.as_str()).or_default().push(node);
            }
            map
        };

        // Extract call edges from function bodies
        let call_edges = self.extract_call_edges(nodes, file_contents, &name_to_id, &simple_name_to_nodes)?;
        edges.extend(call_edges);

        // Extract use/import edges
        let use_edges = self.extract_use_edges(nodes, file_contents, &name_to_id, &simple_name_to_nodes)?;
        edges.extend(use_edges);

        // Deduplicate edges
        edges.sort_by(|a, b| {
            (&a.from_id, &a.to_id, format!("{:?}", a.kind))
                .cmp(&(&b.from_id, &b.to_id, format!("{:?}", b.kind)))
        });
        edges.dedup_by(|a, b| a.from_id == b.from_id && a.to_id == b.to_id && a.kind == b.kind);

        Ok(edges)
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

    #[test]
    fn test_extract_call_edges() {
        let parser = RustParser::new().unwrap();
        let source = r#"
fn helper() {
    // helper function
}

fn main() {
    helper();
    helper();
}
"#;

        let path = PathBuf::from("test.rs");
        let nodes = parser.parse_file(&path, source).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, source.to_string())])
            .unwrap();

        // Should find main -> helper call edge
        let call_edges: Vec<_> = edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Calls)
            .collect();

        assert!(
            !call_edges.is_empty(),
            "Should find at least one call edge"
        );

        // Find the main and helper nodes
        let main_node = nodes.iter().find(|n| n.name == "main").unwrap();
        let helper_node = nodes.iter().find(|n| n.name == "helper").unwrap();

        // Verify there's a call edge from main to helper
        let has_main_to_helper = call_edges
            .iter()
            .any(|e| e.from_id == main_node.id && e.to_id == helper_node.id);

        assert!(has_main_to_helper, "Should find main -> helper call edge");
    }

    #[test]
    fn test_no_self_referential_edges() {
        let parser = RustParser::new().unwrap();
        let source = r#"
fn recursive() {
    recursive();
}
"#;

        let path = PathBuf::from("test.rs");
        let nodes = parser.parse_file(&path, source).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, source.to_string())])
            .unwrap();

        // Should NOT find self-referential call edge
        let recursive_node = nodes.iter().find(|n| n.name == "recursive").unwrap();
        let self_call_edges: Vec<_> = edges
            .iter()
            .filter(|e| e.from_id == recursive_node.id && e.to_id == recursive_node.id)
            .collect();

        assert!(
            self_call_edges.is_empty(),
            "Should not create self-referential edges"
        );
    }

    #[test]
    fn test_multiple_function_calls() {
        let parser = RustParser::new().unwrap();
        let source = r#"
fn foo() {}

fn bar() {}

fn caller() {
    foo();
    bar();
}
"#;

        let path = PathBuf::from("test.rs");
        let nodes = parser.parse_file(&path, source).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, source.to_string())])
            .unwrap();

        let call_edges: Vec<_> = edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Calls)
            .collect();

        // Should find 2 call edges: caller -> foo and caller -> bar
        assert!(
            call_edges.len() >= 2,
            "Should find at least 2 call edges, found {}",
            call_edges.len()
        );
    }
}

#[cfg(test)]
mod chunking_tests;
