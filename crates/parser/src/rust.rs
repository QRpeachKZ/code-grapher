use code_grapher_core::{
    CodeEdge, CodeNode, EdgeKind, MethodKind, NodeId, NodeKind, Parser, Result, Span,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser, Query, QueryCursor, StreamingIterator};
use uuid::Uuid;

mod chunking;
use crate::chunker::{Chunker, ChunkingContext};
use chunking::RustChunker;

pub struct RustParser {
    parser: Mutex<TSParser>,
}

impl RustParser {
    pub fn new() -> Result<Self> {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .map_err(|e| code_grapher_core::CodeGrapherError::ParseError {
                path: "".to_string(),
                reason: format!("Failed to set language: {}", e),
            })?;

        Ok(Self {
            parser: Mutex::new(parser),
        })
    }

    /// Build qualified name from file path and context stack.
    /// Example: "crates/parser/src/rust.rs" + ["RustParser", "new"] -> "rust::RustParser::new"
    fn build_qualified_name(&self, file_path: &Path, context: &[String]) -> String {
        let mut parts: Vec<String> = Vec::new();

        // Extract module name from file path
        if let Some(file_stem) = file_path.file_stem() {
            if let Some(stem) = file_stem.to_str() {
                // Skip lib.rs and mod.rs - use parent directory name instead
                if stem == "lib" || stem == "mod" {
                    if let Some(parent) = file_path.parent() {
                        if let Some(parent_name) = parent.file_name() {
                            if let Some(name) = parent_name.to_str() {
                                parts.push(name.to_string());
                            }
                        }
                    }
                } else {
                    parts.push(stem.to_string());
                }
            }
        }

        // Add context (struct/impl/trait names)
        parts.extend(context.iter().cloned());

        parts.join("::")
    }

    fn extract_docstring(&self, node: Node, source: &str) -> Option<String> {
        // Collect all consecutive doc comments before the node
        let mut doc_lines = Vec::new();
        let mut sibling = node.prev_sibling();

        while let Some(s) = sibling {
            if s.kind() == "line_comment" {
                if let Ok(text) = s.utf8_text(source.as_bytes()) {
                    if text.starts_with("///") {
                        let doc = text.trim_start_matches('/').trim().to_string();
                        doc_lines.push(doc);
                        sibling = s.prev_sibling();
                        continue;
                    } else if text.starts_with("//!") {
                        let doc = text
                            .trim_start_matches('/')
                            .trim_start_matches('!')
                            .trim()
                            .to_string();
                        doc_lines.push(doc);
                        sibling = s.prev_sibling();
                        continue;
                    }
                }
            } else if s.kind() == "block_comment" {
                if let Ok(text) = s.utf8_text(source.as_bytes()) {
                    if text.starts_with("/**") || text.starts_with("/*!") {
                        let doc = text
                            .trim_start_matches(['/', '*', '!'])
                            .trim_end_matches(['*', '/'])
                            .trim()
                            .to_string();
                        doc_lines.push(doc);
                    }
                }
            }
            break;
        }

        if doc_lines.is_empty() {
            None
        } else {
            doc_lines.reverse();
            Some(doc_lines.join("\n"))
        }
    }

    fn extract_function_signature(&self, node: Node, source: &str) -> String {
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
                            signature.push(' ');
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
            signature = format!(
                "fn {}",
                node.utf8_text(source.as_bytes()).unwrap_or("unknown")
            );
        }

        signature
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

    /// Extract impl block info: type name and optional trait.
    /// Returns (type_name, Option<trait_name>)
    fn extract_impl_info(&self, node: Node, source: &str) -> (String, Option<String>) {
        let mut type_name = String::new();
        let mut trait_name: Option<String> = None;
        let mut found_for = false;

        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                match child.kind() {
                    "type_identifier" | "generic_type" => {
                        let name = child
                            .utf8_text(source.as_bytes())
                            .unwrap_or("impl")
                            .to_string();

                        if found_for {
                            // After "for" keyword - this is the type being impl'd
                            type_name = name;
                        } else if trait_name.is_none() {
                            // First type identifier could be trait or type
                            trait_name = Some(name);
                        }
                    }
                    "for" => {
                        found_for = true;
                    }
                    _ => {}
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        // If no "for" keyword, the first identifier was the type, not a trait
        if !found_for {
            type_name = trait_name.take().unwrap_or_else(|| "impl".to_string());
        }

        (type_name, trait_name)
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
        // Check for async keyword at the start
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            let first = cursor.node();
            if first.kind() == "async" {
                return true;
            }
        }
        // Fallback: check text
        let text = node.utf8_text(source.as_bytes()).unwrap_or("");
        text.trim_start().starts_with("async")
    }

    /// Determine method kind based on signature.
    fn determine_method_kind(&self, node: Node, source: &str) -> MethodKind {
        // Check for &self, &mut self, self parameters
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "parameters" {
                    if let Ok(params) = child.utf8_text(source.as_bytes()) {
                        if params.contains("&self")
                            || params.contains("&mut self")
                            || params.contains("self")
                        {
                            return MethodKind::Instance;
                        }
                    }
                    // No self parameter - static method
                    return MethodKind::Static;
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        MethodKind::Static
    }

    /// Extract methods from an impl block.
    #[allow(clippy::too_many_arguments)]
    fn extract_impl_methods<'a>(
        &self,
        impl_node: Node<'a>,
        source: &'a str,
        file_path: &Path,
        file_hash: &str,
        impl_type_name: &str,
        context: &[String],
        root_node: Node<'a>,
    ) -> Result<Vec<CodeNode>> {
        let mut methods = Vec::new();
        let chunker = RustChunker::new(2000);
        let file_path_str = file_path.display().to_string();

        // Find the declaration_list (impl body)
        let mut cursor = impl_node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "declaration_list" {
                    // Iterate over items in the impl body
                    let mut body_cursor = child.walk();
                    if body_cursor.goto_first_child() {
                        loop {
                            let item = body_cursor.node();
                            if item.kind() == "function_item" {
                                let fn_name = self.extract_function_name(item, source);
                                let signature = self.extract_function_signature(item, source);
                                let docstring = self.extract_docstring(item, source);
                                let method_kind = self.determine_method_kind(item, source);

                                // Build context with impl type
                                let mut method_context = context.to_vec();
                                method_context.push(impl_type_name.to_string());
                                method_context.push(fn_name.clone());

                                let qualified_name =
                                    self.build_qualified_name(file_path, &method_context);
                                let id = Uuid::new_v4();

                                let source_code =
                                    item.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                                let chunk_ctx = ChunkingContext::new(source, &file_path_str)
                                    .with_root(root_node);
                                let chunks = chunker
                                    .chunk_node_with_context(item, &chunk_ctx, id, 2000, true)?;

                                methods.push(CodeNode {
                                    id,
                                    kind: NodeKind::Method {
                                        signature,
                                        kind: method_kind,
                                        decorators: vec![],
                                    },
                                    name: fn_name,
                                    qualified_name,
                                    file_path: file_path.to_path_buf(),
                                    span: Span {
                                        start_byte: item.start_byte(),
                                        end_byte: item.end_byte(),
                                        start_line: item.start_position().row + 1,
                                        end_line: item.end_position().row + 1,
                                    },
                                    source_code,
                                    docstring,
                                    parsed_docstring: None,
                                    file_hash: file_hash.to_string(),
                                    comments: None,
                                    chunks,
                                    branch_tag: code_grapher_core::BranchTag::default(),
                                    commit_sha: None,
                                    remote_url: None,
                                    contract: None,
                                });
                            }
                            if !body_cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        Ok(methods)
    }

    /// Extract trait methods (signatures without bodies).
    #[allow(clippy::too_many_arguments)]
    fn extract_trait_methods<'a>(
        &self,
        trait_node: Node<'a>,
        source: &'a str,
        file_path: &Path,
        file_hash: &str,
        trait_name: &str,
        context: &[String],
        root_node: Node<'a>,
    ) -> Result<Vec<CodeNode>> {
        let mut methods = Vec::new();
        let chunker = RustChunker::new(2000);
        let file_path_str = file_path.display().to_string();

        // Find the declaration_list (trait body)
        let mut cursor = trait_node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "declaration_list" {
                    let mut body_cursor = child.walk();
                    if body_cursor.goto_first_child() {
                        loop {
                            let item = body_cursor.node();
                            // Match both function_item and function_signature_item
                            if item.kind() == "function_item"
                                || item.kind() == "function_signature_item"
                            {
                                let fn_name = self.extract_function_name(item, source);
                                let signature = self.extract_function_signature(item, source);
                                let docstring = self.extract_docstring(item, source);
                                let method_kind = self.determine_method_kind(item, source);

                                let mut method_context = context.to_vec();
                                method_context.push(trait_name.to_string());
                                method_context.push(fn_name.clone());

                                let qualified_name =
                                    self.build_qualified_name(file_path, &method_context);
                                let id = Uuid::new_v4();

                                let source_code =
                                    item.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                                let chunk_ctx = ChunkingContext::new(source, &file_path_str)
                                    .with_root(root_node);
                                let chunks = chunker
                                    .chunk_node_with_context(item, &chunk_ctx, id, 2000, true)?;

                                methods.push(CodeNode {
                                    id,
                                    kind: NodeKind::Method {
                                        signature,
                                        kind: method_kind,
                                        decorators: vec![],
                                    },
                                    name: fn_name,
                                    qualified_name,
                                    file_path: file_path.to_path_buf(),
                                    span: Span {
                                        start_byte: item.start_byte(),
                                        end_byte: item.end_byte(),
                                        start_line: item.start_position().row + 1,
                                        end_line: item.end_position().row + 1,
                                    },
                                    source_code,
                                    docstring,
                                    parsed_docstring: None,
                                    file_hash: file_hash.to_string(),
                                    comments: None,
                                    chunks,
                                    branch_tag: code_grapher_core::BranchTag::default(),
                                    commit_sha: None,
                                    remote_url: None,
                                    contract: None,
                                });
                            }
                            if !body_cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        Ok(methods)
    }

    /// Extract call edges from function/method bodies.
    fn extract_call_edges(
        &self,
        nodes: &[CodeNode],
        _file_contents: &[(PathBuf, String)],
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&CodeNode>>,
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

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

        // Process each function and method node
        for node in nodes {
            if !matches!(
                node.kind,
                NodeKind::Function { .. } | NodeKind::Method { .. }
            ) {
                continue;
            }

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

                    if is_rust_builtin(called_name) {
                        continue;
                    }

                    if let Some(target_id) = self.resolve_call_target(
                        called_name,
                        node,
                        name_to_id,
                        simple_name_to_nodes,
                    ) {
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
    fn resolve_call_target(
        &self,
        called_name: &str,
        caller: &CodeNode,
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&CodeNode>>,
    ) -> Option<NodeId> {
        // Try qualified name (same module path)
        let module_prefix = caller
            .qualified_name
            .rsplit_once("::")
            .map(|(m, _)| m)
            .unwrap_or("");

        if !module_prefix.is_empty() {
            let qualified = format!("{}::{}", module_prefix, called_name);
            if let Some(&target_id) = name_to_id.get(&qualified) {
                return Some(target_id);
            }
        }

        // Try with parent's parent (for methods in same impl block)
        if let Some((grandparent, _)) = module_prefix.rsplit_once("::") {
            let qualified = format!("{}::{}", grandparent, called_name);
            if let Some(&target_id) = name_to_id.get(&qualified) {
                return Some(target_id);
            }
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
    fn extract_use_edges(
        &self,
        nodes: &[CodeNode],
        file_contents: &[(PathBuf, String)],
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&CodeNode>>,
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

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

            // Find functions and methods in this file
            let file_callables: Vec<&CodeNode> = nodes
                .iter()
                .filter(|n| {
                    n.file_path == *file_path
                        && matches!(n.kind, NodeKind::Function { .. } | NodeKind::Method { .. })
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
                        || use_path.starts_with("core::")
                        || use_path.starts_with("alloc::")
                        || use_path.starts_with("crate::")
                        || use_path.starts_with("super::")
                        || use_path.starts_with("self::")
                    {
                        continue;
                    }

                    let final_name = use_path.rsplit("::").next().unwrap_or(use_path);
                    let use_path_string = use_path.to_string();
                    let final_name_string = final_name.to_string();

                    let target_id = if let Some(&id) = name_to_id.get(use_path) {
                        Some(id)
                    } else if let Some(candidates) = simple_name_to_nodes.get(final_name) {
                        candidates.first().map(|n| n.id)
                    } else {
                        name_to_id
                            .iter()
                            .find(|(qn, _)| {
                                qn.ends_with(&use_path_string) || qn.ends_with(&final_name_string)
                            })
                            .map(|(_, id)| *id)
                    };

                    if let Some(target_id) = target_id {
                        for func in &file_callables {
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

    /// Extract Contains edges (struct -> impl, impl -> method, trait -> method).
    fn extract_contains_edges(
        &self,
        nodes: &[CodeNode],
        name_to_id: &HashMap<String, NodeId>,
    ) -> Vec<CodeEdge> {
        let mut edges = Vec::new();

        for node in nodes {
            // Extract parent from qualified name
            if let Some((parent_qn, _)) = node.qualified_name.rsplit_once("::") {
                if let Some(&parent_id) = name_to_id.get(parent_qn) {
                    if parent_id != node.id {
                        edges.push(CodeEdge {
                            from_id: parent_id,
                            to_id: node.id,
                            kind: EdgeKind::Contains,
                        });
                    }
                }
            }
        }

        edges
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
        let mut parser_guard =
            self.parser
                .lock()
                .map_err(|e| code_grapher_core::CodeGrapherError::ParseError {
                    path: file_path.to_string_lossy().to_string(),
                    reason: format!("Lock error: {}", e),
                })?;

        let tree = parser_guard.parse(source, None).ok_or(
            code_grapher_core::CodeGrapherError::ParseError {
                path: file_path.to_string_lossy().to_string(),
                reason: "Failed to parse Rust source".to_string(),
            },
        )?;

        drop(parser_guard); // Release lock early

        let mut hasher = Sha256::new();
        hasher.update(source.as_bytes());
        let file_hash = format!("{:x}", hasher.finalize());

        let mut nodes = Vec::new();
        let chunker = RustChunker::new(2000);
        let root_node = tree.root_node();
        let file_path_str = file_path.display().to_string();

        // Use a worklist with context for tracking parent structs/traits
        let mut stack: Vec<(Node, Vec<String>)> = vec![(root_node, vec![])];

        while let Some((node, context)) = stack.pop() {
            match node.kind() {
                "function_item" => {
                    // Top-level function (not in impl)
                    if context.is_empty() {
                        let fn_name = self.extract_function_name(node, source);
                        let signature = self.extract_function_signature(node, source);
                        let docstring = self.extract_docstring(node, source);
                        let is_async = self.is_async_function(node, source);

                        let mut fn_context = context.clone();
                        fn_context.push(fn_name.clone());
                        let qualified_name = self.build_qualified_name(file_path, &fn_context);

                        let id = Uuid::new_v4();
                        let source_code =
                            node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                        let chunk_ctx =
                            ChunkingContext::new(source, &file_path_str).with_root(root_node);
                        let chunks =
                            chunker.chunk_node_with_context(node, &chunk_ctx, id, 2000, true)?;

                        nodes.push(CodeNode {
                            id,
                            kind: NodeKind::Function {
                                signature,
                                is_async,
                                decorators: vec![],
                            },
                            name: fn_name,
                            qualified_name,
                            file_path: file_path.to_path_buf(),
                            span: Span {
                                start_byte: node.start_byte(),
                                end_byte: node.end_byte(),
                                start_line: node.start_position().row + 1,
                                end_line: node.end_position().row + 1,
                            },
                            source_code,
                            docstring,
                            parsed_docstring: None,
                            file_hash: file_hash.clone(),
                            comments: None,
                            chunks,
                            branch_tag: code_grapher_core::BranchTag::default(),
                            commit_sha: None,
                            remote_url: None,
                            contract: None,
                        });
                    }
                    // Functions inside impl are handled in impl_item
                }
                "struct_item" => {
                    let struct_name = self.extract_struct_name(node, source);
                    let docstring = self.extract_docstring(node, source);

                    let mut struct_context = context.clone();
                    struct_context.push(struct_name.clone());
                    let qualified_name = self.build_qualified_name(file_path, &struct_context);

                    let id = Uuid::new_v4();
                    let source_code = node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                    let chunk_ctx =
                        ChunkingContext::new(source, &file_path_str).with_root(root_node);
                    let chunks =
                        chunker.chunk_node_with_context(node, &chunk_ctx, id, 2000, true)?;

                    nodes.push(CodeNode {
                        id,
                        kind: NodeKind::Class {
                            bases: vec![],
                            decorators: vec![],
                        },
                        name: struct_name,
                        qualified_name,
                        file_path: file_path.to_path_buf(),
                        span: Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        },
                        source_code,
                        docstring,
                        parsed_docstring: None,
                        file_hash: file_hash.clone(),
                        comments: None,
                        chunks,
                        branch_tag: code_grapher_core::BranchTag::default(),
                        commit_sha: None,
                        remote_url: None,
                        contract: None,
                    });
                }
                "enum_item" => {
                    let enum_name = self.extract_enum_name(node, source);
                    let docstring = self.extract_docstring(node, source);

                    let mut enum_context = context.clone();
                    enum_context.push(enum_name.clone());
                    let qualified_name = self.build_qualified_name(file_path, &enum_context);

                    let id = Uuid::new_v4();
                    let source_code = node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                    let chunk_ctx =
                        ChunkingContext::new(source, &file_path_str).with_root(root_node);
                    let chunks =
                        chunker.chunk_node_with_context(node, &chunk_ctx, id, 2000, true)?;

                    nodes.push(CodeNode {
                        id,
                        kind: NodeKind::Class {
                            bases: vec![],
                            decorators: vec![],
                        },
                        name: enum_name,
                        qualified_name,
                        file_path: file_path.to_path_buf(),
                        span: Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        },
                        source_code,
                        docstring,
                        parsed_docstring: None,
                        file_hash: file_hash.clone(),
                        comments: None,
                        chunks,
                        branch_tag: code_grapher_core::BranchTag::default(),
                        commit_sha: None,
                        remote_url: None,
                        contract: None,
                    });
                }
                "trait_item" => {
                    let trait_name = self.extract_trait_name(node, source);
                    let docstring = self.extract_docstring(node, source);

                    let mut trait_context = context.clone();
                    trait_context.push(trait_name.clone());
                    let qualified_name = self.build_qualified_name(file_path, &trait_context);

                    let id = Uuid::new_v4();
                    let source_code = node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                    let chunk_ctx =
                        ChunkingContext::new(source, &file_path_str).with_root(root_node);
                    let chunks =
                        chunker.chunk_node_with_context(node, &chunk_ctx, id, 2000, true)?;

                    nodes.push(CodeNode {
                        id,
                        kind: NodeKind::Class {
                            bases: vec![],
                            decorators: vec!["trait".to_string()],
                        },
                        name: trait_name.clone(),
                        qualified_name,
                        file_path: file_path.to_path_buf(),
                        span: Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        },
                        source_code,
                        docstring,
                        parsed_docstring: None,
                        file_hash: file_hash.clone(),
                        comments: None,
                        chunks,
                        branch_tag: code_grapher_core::BranchTag::default(),
                        commit_sha: None,
                        remote_url: None,
                        contract: None,
                    });

                    // Extract trait methods
                    let trait_methods = self.extract_trait_methods(
                        node,
                        source,
                        file_path,
                        &file_hash,
                        &trait_name,
                        &context,
                        root_node,
                    )?;
                    nodes.extend(trait_methods);

                    // Skip adding children - methods are already extracted
                    continue;
                }
                "impl_item" => {
                    let (impl_type, _trait_impl) = self.extract_impl_info(node, source);

                    // Don't create a separate node for impl blocks -
                    // just extract methods and link them to the struct/type
                    let impl_methods = self.extract_impl_methods(
                        node, source, file_path, &file_hash, &impl_type, &context, root_node,
                    )?;
                    nodes.extend(impl_methods);

                    // Skip adding children - methods are already extracted
                    continue;
                }
                "mod_item" => {
                    let mod_name = self.extract_mod_name(node, source);
                    let docstring = self.extract_docstring(node, source);

                    let mut mod_context = context.clone();
                    mod_context.push(mod_name.clone());
                    let qualified_name = self.build_qualified_name(file_path, &mod_context);

                    let id = Uuid::new_v4();
                    let source_code = node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                    let chunk_ctx =
                        ChunkingContext::new(source, &file_path_str).with_root(root_node);
                    let chunks =
                        chunker.chunk_node_with_context(node, &chunk_ctx, id, 2000, true)?;

                    nodes.push(CodeNode {
                        id,
                        kind: NodeKind::Module,
                        name: mod_name.clone(),
                        qualified_name,
                        file_path: file_path.to_path_buf(),
                        span: Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        },
                        source_code,
                        docstring,
                        parsed_docstring: None,
                        file_hash: file_hash.clone(),
                        comments: None,
                        chunks,
                        branch_tag: code_grapher_core::BranchTag::default(),
                        commit_sha: None,
                        remote_url: None,
                        contract: None,
                    });

                    // For inline modules, add children with updated context
                    let mut new_context = context.clone();
                    new_context.push(mod_name);

                    let mut child_cursor = node.walk();
                    if child_cursor.goto_first_child() {
                        loop {
                            stack.push((child_cursor.node(), new_context.clone()));
                            if !child_cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }
                    continue; // Skip default child processing
                }
                _ => {}
            }

            // Add children to stack with same context
            let mut child_cursor = node.walk();
            if child_cursor.goto_first_child() {
                loop {
                    stack.push((child_cursor.node(), context.clone()));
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

        let simple_name_to_nodes: HashMap<&str, Vec<&CodeNode>> = {
            let mut map: HashMap<&str, Vec<&CodeNode>> = HashMap::new();
            for node in nodes {
                map.entry(node.name.as_str()).or_default().push(node);
            }
            map
        };

        // Extract Contains edges (impl -> method, trait -> method)
        let contains_edges = self.extract_contains_edges(nodes, &name_to_id);
        edges.extend(contains_edges);

        // Extract call edges from function bodies
        let call_edges =
            self.extract_call_edges(nodes, file_contents, &name_to_id, &simple_name_to_nodes)?;
        edges.extend(call_edges);

        // Extract use/import edges
        let use_edges =
            self.extract_use_edges(nodes, file_contents, &name_to_id, &simple_name_to_nodes)?;
        edges.extend(use_edges);

        // Deduplicate edges
        edges.sort_by(|a, b| {
            (&a.from_id, &a.to_id, format!("{:?}", a.kind)).cmp(&(
                &b.from_id,
                &b.to_id,
                format!("{:?}", b.kind),
            ))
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

        let nodes = parser
            .parse_file(&PathBuf::from("test.rs"), source)
            .unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].name, "hello");
        assert!(matches!(nodes[0].kind, NodeKind::Function { .. }));
        assert_eq!(nodes[0].qualified_name, "test::hello");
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

        let nodes = parser
            .parse_file(&PathBuf::from("test.rs"), source)
            .unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].name, "Point");
        assert!(matches!(nodes[0].kind, NodeKind::Class { .. }));
        assert_eq!(nodes[0].qualified_name, "test::Point");
    }

    #[test]
    fn test_parse_impl_with_methods() {
        let parser = RustParser::new().unwrap();
        let source = r#"
struct Calculator;

impl Calculator {
    fn new() -> Self {
        Calculator
    }

    fn add(&self, a: i32, b: i32) -> i32 {
        a + b
    }
}
"#;

        let nodes = parser
            .parse_file(&PathBuf::from("test.rs"), source)
            .unwrap();

        // struct + 2 methods = 3 (impl block doesn't create separate node)
        assert_eq!(nodes.len(), 3, "Expected struct + 2 methods");

        let struct_node = nodes.iter().find(|n| n.name == "Calculator").unwrap();
        assert_eq!(struct_node.qualified_name, "test::Calculator");

        let new_node = nodes.iter().find(|n| n.name == "new").unwrap();
        assert_eq!(new_node.qualified_name, "test::Calculator::new");
        assert!(matches!(
            new_node.kind,
            NodeKind::Method {
                kind: MethodKind::Static,
                ..
            }
        ));

        let add_node = nodes.iter().find(|n| n.name == "add").unwrap();
        assert_eq!(add_node.qualified_name, "test::Calculator::add");
        assert!(matches!(
            add_node.kind,
            NodeKind::Method {
                kind: MethodKind::Instance,
                ..
            }
        ));
    }

    #[test]
    fn test_parse_trait_with_methods() {
        let parser = RustParser::new().unwrap();
        let source = r#"
trait Animal {
    fn speak(&self);
    fn name(&self) -> String;
}
"#;

        let nodes = parser
            .parse_file(&PathBuf::from("test.rs"), source)
            .unwrap();

        // trait + 2 methods = 3
        assert_eq!(nodes.len(), 3);

        let trait_node = nodes.iter().find(|n| n.name == "Animal").unwrap();
        assert_eq!(trait_node.qualified_name, "test::Animal");

        let speak_node = nodes.iter().find(|n| n.name == "speak").unwrap();
        assert_eq!(speak_node.qualified_name, "test::Animal::speak");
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

        let call_edges: Vec<_> = edges.iter().filter(|e| e.kind == EdgeKind::Calls).collect();

        assert!(!call_edges.is_empty(), "Should find at least one call edge");

        let main_node = nodes.iter().find(|n| n.name == "main").unwrap();
        let helper_node = nodes.iter().find(|n| n.name == "helper").unwrap();

        let has_main_to_helper = call_edges
            .iter()
            .any(|e| e.from_id == main_node.id && e.to_id == helper_node.id);

        assert!(has_main_to_helper, "Should find main -> helper call edge");
    }

    #[test]
    fn test_extract_contains_edges() {
        let parser = RustParser::new().unwrap();
        let source = r#"
struct Foo;

impl Foo {
    fn bar(&self) {}
}
"#;

        let path = PathBuf::from("test.rs");
        let nodes = parser.parse_file(&path, source).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, source.to_string())])
            .unwrap();

        let contains_edges: Vec<_> = edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Contains)
            .collect();

        assert!(!contains_edges.is_empty(), "Should find contains edges");

        // Methods are contained by the struct (via qualified name hierarchy)
        let foo_node = nodes.iter().find(|n| n.name == "Foo").unwrap();
        let bar_node = nodes.iter().find(|n| n.name == "bar").unwrap();

        let has_foo_to_bar = contains_edges
            .iter()
            .any(|e| e.from_id == foo_node.id && e.to_id == bar_node.id);

        assert!(has_foo_to_bar, "Should find Foo -> bar contains edge");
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
    fn test_method_calls_within_impl() {
        let parser = RustParser::new().unwrap();
        let source = r#"
struct Service;

impl Service {
    fn helper(&self) -> i32 {
        42
    }

    fn caller(&self) -> i32 {
        self.helper()
    }
}
"#;

        let path = PathBuf::from("test.rs");
        let nodes = parser.parse_file(&path, source).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, source.to_string())])
            .unwrap();

        let call_edges: Vec<_> = edges.iter().filter(|e| e.kind == EdgeKind::Calls).collect();

        let caller_node = nodes.iter().find(|n| n.name == "caller").unwrap();
        let helper_node = nodes.iter().find(|n| n.name == "helper").unwrap();

        let has_caller_to_helper = call_edges
            .iter()
            .any(|e| e.from_id == caller_node.id && e.to_id == helper_node.id);

        assert!(
            has_caller_to_helper,
            "Should find caller -> helper call edge within same impl"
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

        let call_edges: Vec<_> = edges.iter().filter(|e| e.kind == EdgeKind::Calls).collect();

        assert!(
            call_edges.len() >= 2,
            "Should find at least 2 call edges, found {}",
            call_edges.len()
        );
    }
}

#[cfg(test)]
mod chunking_tests;
