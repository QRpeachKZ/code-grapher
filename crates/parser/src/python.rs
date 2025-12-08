use crate::chunker::{Chunker, ChunkingContext};
use crate::docstring::DocstringParser;
use code_grapher_core::{
    CodeEdge, CodeNode, EdgeKind, MethodKind, NodeId, NodeKind, ParsedDocstring, Parser, Result,
    Span,
};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser, Query, QueryCursor, StreamingIterator};
use uuid::Uuid;

pub mod chunking;
use chunking::PythonChunker;

pub struct PythonParser {
    parser: Mutex<TSParser>,
}

impl PythonParser {
    pub fn new() -> Result<Self> {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .map_err(|e| code_grapher_core::CodeGrapherError::ParseError {
                path: "".to_string(),
                reason: format!("Failed to set language: {}", e),
            })?;

        Ok(Self {
            parser: Mutex::new(parser),
        })
    }

    fn extract_docstring(
        &self,
        node: Node,
        source: &str,
    ) -> (Option<String>, Option<ParsedDocstring>) {
        // Look for expression_statement with string as first child
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "expression_statement" {
                    let mut expr_cursor = child.walk();
                    if expr_cursor.goto_first_child() {
                        let first_child = expr_cursor.node();
                        if first_child.kind() == "string" {
                            if let Ok(raw_text) = first_child.utf8_text(source.as_bytes()) {
                                let text = raw_text
                                    .trim_matches(|c| c == '"' || c == '\'' || c == '\n')
                                    .trim()
                                    .to_string();

                                // Parse the docstring into structured format
                                let parsed = DocstringParser::parse(&text);
                                return (Some(text), Some(parsed));
                            }
                        }
                    }
                }

                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        (None, None)
    }

    fn extract_decorators(&self, node: Node, source: &str) -> Vec<String> {
        let mut decorators = Vec::new();
        let mut sibling = node.prev_sibling();

        while let Some(s) = sibling {
            if s.kind() == "decorator" {
                if let Ok(text) = s.utf8_text(source.as_bytes()) {
                    decorators.push(text.trim().to_string());
                }
                sibling = s.prev_sibling();
            } else {
                break;
            }
        }

        decorators.reverse();
        decorators
    }

    fn extract_function_signature(&self, node: Node, source: &str) -> String {
        // Extract function name and parameters
        let mut name = String::new();
        let mut params = String::new();
        let mut return_type = String::new();

        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                match child.kind() {
                    "identifier" => {
                        if name.is_empty() {
                            if let Ok(text) = child.utf8_text(source.as_bytes()) {
                                name = text.to_string();
                            }
                        }
                    }
                    "parameters" => {
                        if let Ok(text) = child.utf8_text(source.as_bytes()) {
                            params = text.to_string();
                        }
                    }
                    "type" => {
                        if let Ok(text) = child.utf8_text(source.as_bytes()) {
                            return_type = format!(" -> {}", text);
                        }
                    }
                    _ => {}
                }

                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        format!("def {}{}{}", name, params, return_type)
    }

    fn extract_class_bases(&self, node: Node, source: &str) -> Vec<String> {
        let mut bases = Vec::new();
        let mut cursor = node.walk();

        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "argument_list" {
                    let mut arg_cursor = child.walk();
                    if arg_cursor.goto_first_child() {
                        loop {
                            let arg = arg_cursor.node();
                            if arg.kind() == "identifier" || arg.kind() == "attribute" {
                                if let Ok(text) = arg.utf8_text(source.as_bytes()) {
                                    bases.push(text.to_string());
                                }
                            }

                            if !arg_cursor.goto_next_sibling() {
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

        bases
    }

    fn determine_method_kind(&self, node: Node, source: &str, decorators: &[String]) -> MethodKind {
        // Check decorators
        for decorator in decorators {
            if decorator.contains("@classmethod") {
                return MethodKind::Class;
            }
            if decorator.contains("@staticmethod") {
                return MethodKind::Static;
            }
            if decorator.contains("@property") {
                return MethodKind::Property;
            }
        }

        // Check if it's a dunder method
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "identifier" {
                    if let Ok(name) = child.utf8_text(source.as_bytes()) {
                        if name.starts_with("__") && name.ends_with("__") {
                            return MethodKind::Dunder;
                        }
                    }
                    break;
                }

                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        MethodKind::Instance
    }

    fn build_qualified_name(&self, module_path: &Path, names: &[String]) -> String {
        // Convert file path to module path
        let mut module_parts: Vec<String> = Vec::new();

        if let Some(file_stem) = module_path.file_stem() {
            if let Some(stem) = file_stem.to_str() {
                if stem != "__init__" {
                    module_parts.push(stem.to_string());
                }
            }
        }

        module_parts.extend_from_slice(names);
        module_parts.join(".")
    }

    /// Extract call edges from function/method bodies.
    ///
    /// Analyzes the source code of each function/method node to find
    /// function calls and creates `EdgeKind::Calls` edges.
    fn extract_call_edges(
        &self,
        nodes: &[CodeNode],
        _file_contents: &[(PathBuf, String)],
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&CodeNode>>,
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

        // Tree-sitter query for function calls
        // Matches: function_call(identifier) and method_call.method_name()
        let call_query = match Query::new(
            &tree_sitter_python::LANGUAGE.into(),
            r#"
            (call
              function: (identifier) @func_name)
            (call
              function: (attribute
                attribute: (identifier) @method_name))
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

        // Process each function/method node
        for node in nodes {
            // Only process functions and methods
            if !matches!(
                node.kind,
                NodeKind::Function { .. } | NodeKind::Method { .. }
            ) {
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

                    // Skip built-in functions and common patterns
                    if is_builtin_function(called_name) {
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
    ///
    /// Attempts to find the target function by:
    /// 1. Qualified name in the same module
    /// 2. Simple name lookup with same-file preference
    fn resolve_call_target(
        &self,
        called_name: &str,
        caller: &CodeNode,
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&CodeNode>>,
    ) -> Option<NodeId> {
        // Try qualified name in same module
        let module_prefix = caller
            .qualified_name
            .rsplit_once('.')
            .map(|(m, _)| m)
            .unwrap_or("");
        let qualified = format!("{}.{}", module_prefix, called_name);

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

    /// Extract import edges from file contents.
    ///
    /// Creates `EdgeKind::Imports` edges for import statements.
    fn extract_import_edges(
        &self,
        nodes: &[CodeNode],
        file_contents: &[(PathBuf, String)],
        name_to_id: &HashMap<String, NodeId>,
        simple_name_to_nodes: &HashMap<&str, Vec<&CodeNode>>,
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

        // Tree-sitter query for import statements
        let import_query = match Query::new(
            &tree_sitter_python::LANGUAGE.into(),
            r#"
            (import_statement
              name: (dotted_name) @import_module)
            (import_from_statement
              module_name: (dotted_name) @from_module
              name: (dotted_name) @imported_name)
            (import_from_statement
              module_name: (relative_import
                (dotted_name) @relative_module))
            "#,
        ) {
            Ok(q) => q,
            Err(e) => {
                return Err(code_grapher_core::CodeGrapherError::ParseError {
                    path: "query".to_string(),
                    reason: format!("Failed to create import query: {}", e),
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

            // Find functions/methods in this file to link imports from
            let file_functions: Vec<&CodeNode> = nodes
                .iter()
                .filter(|n| {
                    n.file_path == *file_path
                        && matches!(n.kind, NodeKind::Function { .. } | NodeKind::Method { .. })
                })
                .collect();

            let mut cursor = QueryCursor::new();
            let source_bytes = content.as_bytes();

            let mut matches = cursor.matches(&import_query, tree.root_node(), source_bytes);
            while let Some(match_) = matches.next() {
                for capture in match_.captures.iter() {
                    let import_name: &str = match capture.node.utf8_text(source_bytes) {
                        Ok(name) => name,
                        Err(_) => continue,
                    };

                    // Try to find the imported symbol
                    let target_id = if let Some(&id) = name_to_id.get(import_name) {
                        Some(id)
                    } else if let Some(candidates) = simple_name_to_nodes.get(import_name) {
                        candidates.first().map(|n| n.id)
                    } else {
                        // Try matching module prefix
                        let import_string = import_name.to_string();
                        name_to_id
                            .iter()
                            .find(|(qn, _)| {
                                qn.starts_with(import_name) || qn.ends_with(&import_string)
                            })
                            .map(|(_, id)| *id)
                    };

                    if let Some(target_id) = target_id {
                        // Link from each function in this file to the imported symbol
                        for func in &file_functions {
                            // Only create edge if function actually uses the import
                            if func.source_code.contains(import_name) {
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

/// Check if a function name is a Python builtin.
fn is_builtin_function(name: &str) -> bool {
    matches!(
        name,
        "print"
            | "len"
            | "range"
            | "str"
            | "int"
            | "float"
            | "bool"
            | "list"
            | "dict"
            | "set"
            | "tuple"
            | "type"
            | "isinstance"
            | "issubclass"
            | "hasattr"
            | "getattr"
            | "setattr"
            | "delattr"
            | "callable"
            | "iter"
            | "next"
            | "enumerate"
            | "zip"
            | "map"
            | "filter"
            | "sorted"
            | "reversed"
            | "sum"
            | "min"
            | "max"
            | "abs"
            | "all"
            | "any"
            | "open"
            | "input"
            | "super"
            | "repr"
            | "format"
            | "id"
            | "hash"
            | "ord"
            | "chr"
            | "hex"
            | "oct"
            | "bin"
            | "round"
            | "pow"
            | "divmod"
            | "slice"
            | "object"
            | "property"
            | "staticmethod"
            | "classmethod"
            | "vars"
            | "dir"
            | "globals"
            | "locals"
            | "compile"
            | "exec"
            | "eval"
            | "Exception"
            | "ValueError"
            | "TypeError"
            | "KeyError"
            | "IndexError"
            | "AttributeError"
            | "RuntimeError"
            | "StopIteration"
            | "NotImplementedError"
    )
}

impl Default for PythonParser {
    fn default() -> Self {
        Self::new().expect("Failed to create Python parser")
    }
}

impl Parser for PythonParser {
    fn parse_file(&self, path: &Path, content: &str) -> Result<Vec<CodeNode>> {
        let mut nodes = Vec::new();

        // Calculate file hash
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        let file_hash = format!("{:x}", hasher.finalize());

        // Parse the file
        let tree = self
            .parser
            .lock()
            .unwrap()
            .parse(content, None)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::ParseError {
                path: path.display().to_string(),
                reason: "Failed to parse file".to_string(),
            })?;

        let root = tree.root_node();

        // Track context (current class, etc.)
        let mut context_stack: Vec<String> = Vec::new();

        let chunker = PythonChunker::new(2000); // ~500 tokens
        let file_path_str = path.display().to_string();

        // Recursive function to traverse the tree
        #[allow(clippy::too_many_arguments)]
        fn traverse<'a>(
            parser: &PythonParser,
            chunker: &PythonChunker,
            node: Node<'a>,
            source: &'a str,
            path: &Path,
            file_path_str: &'a str,
            file_hash: &str,
            context_stack: &mut Vec<String>,
            nodes: &mut Vec<CodeNode>,
            root_node: Node<'a>,
        ) {
            match node.kind() {
                "module" => {
                    // Process module-level nodes
                    let mut cursor = node.walk();
                    if cursor.goto_first_child() {
                        loop {
                            traverse(
                                parser,
                                chunker,
                                cursor.node(),
                                source,
                                path,
                                file_path_str,
                                file_hash,
                                context_stack,
                                nodes,
                                root_node,
                            );
                            if !cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }
                }
                "class_definition" => {
                    // Extract class information
                    let mut class_name = String::new();
                    let mut cursor = node.walk();

                    if cursor.goto_first_child() {
                        loop {
                            let child = cursor.node();
                            if child.kind() == "identifier" {
                                if let Ok(name) = child.utf8_text(source.as_bytes()) {
                                    class_name = name.to_string();
                                }
                                break;
                            }
                            if !cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }

                    if !class_name.is_empty() {
                        let decorators = parser.extract_decorators(node, source);
                        let bases = parser.extract_class_bases(node, source);
                        let (docstring, parsed_docstring) =
                            if let Some(body) = node.child_by_field_name("body") {
                                parser.extract_docstring(body, source)
                            } else {
                                (None, None)
                            };

                        let qualified_name = parser.build_qualified_name(path, &{
                            let mut names = context_stack.clone();
                            names.push(class_name.clone());
                            names
                        });

                        let source_code =
                            node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                        let span = Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        };

                        let node_id = Uuid::new_v4();
                        let chunk_ctx =
                            ChunkingContext::new(source, file_path_str).with_root(root_node);
                        let chunks = chunker
                            .chunk_node_with_context(node, &chunk_ctx, node_id, 2000, false)
                            .unwrap_or_default();

                        nodes.push(CodeNode {
                            id: node_id,
                            kind: NodeKind::Class { bases, decorators },
                            name: class_name.clone(),
                            qualified_name,
                            file_path: path.to_path_buf(),
                            span,
                            source_code,
                            docstring,
                            parsed_docstring,
                            file_hash: file_hash.to_string(),
                            comments: None,
                            chunks,
                        });

                        // Enter class context
                        context_stack.push(class_name);

                        // Process class body
                        if let Some(body) = node.child_by_field_name("body") {
                            let mut body_cursor = body.walk();
                            if body_cursor.goto_first_child() {
                                loop {
                                    traverse(
                                        parser,
                                        chunker,
                                        body_cursor.node(),
                                        source,
                                        path,
                                        file_path_str,
                                        file_hash,
                                        context_stack,
                                        nodes,
                                        root_node,
                                    );
                                    if !body_cursor.goto_next_sibling() {
                                        break;
                                    }
                                }
                            }
                        }

                        // Exit class context
                        context_stack.pop();
                    }
                }
                "function_definition" => {
                    let mut func_name = String::new();
                    let mut cursor = node.walk();

                    if cursor.goto_first_child() {
                        loop {
                            let child = cursor.node();
                            if child.kind() == "identifier" {
                                if let Ok(name) = child.utf8_text(source.as_bytes()) {
                                    func_name = name.to_string();
                                }
                                break;
                            }
                            if !cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }

                    if !func_name.is_empty() {
                        let decorators = parser.extract_decorators(node, source);
                        let signature = parser.extract_function_signature(node, source);
                        let (docstring, parsed_docstring) =
                            if let Some(body) = node.child_by_field_name("body") {
                                parser.extract_docstring(body, source)
                            } else {
                                (None, None)
                            };

                        let qualified_name = parser.build_qualified_name(path, &{
                            let mut names = context_stack.clone();
                            names.push(func_name.clone());
                            names
                        });

                        let source_code =
                            node.utf8_text(source.as_bytes()).unwrap_or("").to_string();

                        let span = Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        };

                        // Check if async
                        let is_async = node
                            .prev_sibling()
                            .map(|s| s.kind() == "async")
                            .unwrap_or(false);

                        // Determine if it's a method or function
                        let kind = if !context_stack.is_empty() {
                            let method_kind =
                                parser.determine_method_kind(node, source, &decorators);
                            NodeKind::Method {
                                signature,
                                kind: method_kind,
                                decorators,
                            }
                        } else {
                            NodeKind::Function {
                                signature,
                                is_async,
                                decorators,
                            }
                        };

                        let node_id = Uuid::new_v4();
                        let chunk_ctx =
                            ChunkingContext::new(source, file_path_str).with_root(root_node);
                        let chunks = chunker
                            .chunk_node_with_context(node, &chunk_ctx, node_id, 2000, false)
                            .unwrap_or_default();

                        nodes.push(CodeNode {
                            id: node_id,
                            kind,
                            name: func_name,
                            qualified_name,
                            file_path: path.to_path_buf(),
                            span,
                            source_code,
                            docstring,
                            parsed_docstring,
                            file_hash: file_hash.to_string(),
                            comments: None,
                            chunks,
                        });
                    }
                }
                _ => {
                    // Traverse children
                    let mut cursor = node.walk();
                    if cursor.goto_first_child() {
                        loop {
                            traverse(
                                parser,
                                chunker,
                                cursor.node(),
                                source,
                                path,
                                file_path_str,
                                file_hash,
                                context_stack,
                                nodes,
                                root_node,
                            );
                            if !cursor.goto_next_sibling() {
                                break;
                            }
                        }
                    }
                }
            }
        }

        traverse(
            self,
            &chunker,
            root,
            content,
            path,
            &file_path_str,
            &file_hash,
            &mut context_stack,
            &mut nodes,
            root,
        );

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

        // Build parent-child relationships (Contains edges)
        for node in nodes {
            match &node.kind {
                NodeKind::Class { .. } | NodeKind::Function { .. } | NodeKind::Method { .. } => {
                    // Find parent by qualified name
                    let parts: Vec<&str> = node.qualified_name.rsplitn(2, '.').collect();
                    if parts.len() == 2 {
                        let parent_name = parts[1];
                        if let Some(&parent_id) = name_to_id.get(parent_name) {
                            edges.push(CodeEdge {
                                from_id: parent_id,
                                to_id: node.id,
                                kind: EdgeKind::Contains,
                            });
                        }
                    }
                }
                _ => {}
            }
        }

        // Extract Inherits edges from class bases
        for node in nodes {
            if let NodeKind::Class { bases, .. } = &node.kind {
                for base in bases {
                    // Try to find the base class by qualified name first
                    if let Some(&base_id) = name_to_id.get(base) {
                        edges.push(CodeEdge {
                            from_id: node.id,
                            to_id: base_id,
                            kind: EdgeKind::Inherits,
                        });
                    } else if let Some(candidates) = simple_name_to_nodes.get(base.as_str()) {
                        // Fallback to simple name lookup
                        if let Some(base_node) = candidates.first() {
                            edges.push(CodeEdge {
                                from_id: node.id,
                                to_id: base_node.id,
                                kind: EdgeKind::Inherits,
                            });
                        }
                    }
                }
            }
        }

        // Extract Calls edges by analyzing function/method bodies
        // We need to find function calls within each function/method
        let call_edges =
            self.extract_call_edges(nodes, file_contents, &name_to_id, &simple_name_to_nodes)?;
        edges.extend(call_edges);

        // Extract Imports edges from file-level imports
        let import_edges =
            self.extract_import_edges(nodes, file_contents, &name_to_id, &simple_name_to_nodes)?;
        edges.extend(import_edges);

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
        extension == "py"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_function() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
def hello_world():
    """Say hello."""
    print("Hello, world!")
"#;

        let nodes = parser.parse_file(Path::new("test.py"), code).unwrap();

        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].name, "hello_world");
        assert!(matches!(nodes[0].kind, NodeKind::Function { .. }));
        assert_eq!(nodes[0].docstring.as_deref(), Some("Say hello."));
    }

    #[test]
    fn test_parse_class_with_methods() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
class Calculator:
    """A simple calculator."""

    def add(self, a, b):
        """Add two numbers."""
        return a + b

    @staticmethod
    def multiply(a, b):
        return a * b
"#;

        let nodes = parser.parse_file(Path::new("test.py"), code).unwrap();

        assert_eq!(nodes.len(), 3); // 1 class + 2 methods
        assert_eq!(nodes[0].name, "Calculator");
        assert!(matches!(nodes[0].kind, NodeKind::Class { .. }));
    }

    #[test]
    fn test_extract_call_edges() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
def helper():
    pass

def main():
    helper()
    helper()
"#;

        let path = PathBuf::from("test.py");
        let nodes = parser.parse_file(&path, code).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, code.to_string())])
            .unwrap();

        // Should find main -> helper call edge
        let call_edges: Vec<_> = edges.iter().filter(|e| e.kind == EdgeKind::Calls).collect();

        assert!(!call_edges.is_empty(), "Should find at least one call edge");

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
    fn test_extract_inheritance_edges() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
class Base:
    pass

class Child(Base):
    pass
"#;

        let path = PathBuf::from("test.py");
        let nodes = parser.parse_file(&path, code).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, code.to_string())])
            .unwrap();

        // Should find Child -> Base inheritance edge
        let inherit_edges: Vec<_> = edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Inherits)
            .collect();

        assert_eq!(
            inherit_edges.len(),
            1,
            "Should find exactly one inheritance edge"
        );

        let child_node = nodes.iter().find(|n| n.name == "Child").unwrap();
        let base_node = nodes.iter().find(|n| n.name == "Base").unwrap();

        assert_eq!(inherit_edges[0].from_id, child_node.id);
        assert_eq!(inherit_edges[0].to_id, base_node.id);
    }

    #[test]
    fn test_extract_method_call_edges() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
class MyClass:
    def helper(self):
        pass

    def caller(self):
        self.helper()
"#;

        let path = PathBuf::from("test.py");
        let nodes = parser.parse_file(&path, code).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, code.to_string())])
            .unwrap();

        // Should find caller -> helper call edge
        let call_edges: Vec<_> = edges.iter().filter(|e| e.kind == EdgeKind::Calls).collect();

        assert!(
            !call_edges.is_empty(),
            "Should find at least one call edge for method calls"
        );
    }

    #[test]
    fn test_no_self_referential_edges() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
def recursive():
    recursive()
"#;

        let path = PathBuf::from("test.py");
        let nodes = parser.parse_file(&path, code).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, code.to_string())])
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
    fn test_contains_edges() {
        let parser = PythonParser::new().unwrap();
        let code = r#"
class Container:
    def method(self):
        pass
"#;

        let path = PathBuf::from("test.py");
        let nodes = parser.parse_file(&path, code).unwrap();
        let edges = parser
            .extract_edges(&nodes, &[(path, code.to_string())])
            .unwrap();

        // Should find Container -> method contains edge
        let contains_edges: Vec<_> = edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Contains)
            .collect();

        assert!(
            !contains_edges.is_empty(),
            "Should find contains edge for class -> method"
        );

        let container_node = nodes.iter().find(|n| n.name == "Container").unwrap();
        let method_node = nodes.iter().find(|n| n.name == "method").unwrap();

        let has_contains_edge = contains_edges
            .iter()
            .any(|e| e.from_id == container_node.id && e.to_id == method_node.id);

        assert!(
            has_contains_edge,
            "Should find Container -> method contains edge"
        );
    }
}

#[cfg(test)]
mod chunking_tests;
