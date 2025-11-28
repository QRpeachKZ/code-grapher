use code_grapher_core::{
    CodeEdge, CodeNode, EdgeKind, MethodKind, NodeId, NodeKind, Parser, ParsedDocstring, Result, Span,
};
use crate::docstring::DocstringParser;
use crate::chunker::Chunker;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser};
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
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::ParseError {
                    path: "".to_string(),
                    reason: format!("Failed to set language: {}", e),
                }
            })?;

        Ok(Self { parser: Mutex::new(parser) })
    }

    fn extract_docstring(&self, node: Node, source: &str) -> (Option<String>, Option<ParsedDocstring>) {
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
        let tree = self.parser.lock().unwrap().parse(content, None).ok_or_else(|| {
            code_grapher_core::CodeGrapherError::ParseError {
                path: path.display().to_string(),
                reason: "Failed to parse file".to_string(),
            }
        })?;

        let root = tree.root_node();

        // Track context (current class, etc.)
        let mut context_stack: Vec<String> = Vec::new();

        let chunker = PythonChunker::new(2000); // ~500 tokens

        // Recursive function to traverse the tree
        fn traverse(
            parser: &PythonParser,
            chunker: &PythonChunker,
            node: Node,
            source: &str,
            path: &Path,
            file_hash: &str,
            context_stack: &mut Vec<String>,
            nodes: &mut Vec<CodeNode>,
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
                                file_hash,
                                context_stack,
                                nodes,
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
                        let (docstring, parsed_docstring) = if let Some(body) = node.child_by_field_name("body") {
                            parser.extract_docstring(body, source)
                        } else {
                            (None, None)
                        };

                        let qualified_name = parser.build_qualified_name(path, &{
                            let mut names = context_stack.clone();
                            names.push(class_name.clone());
                            names
                        });

                        let source_code = node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string();

                        let span = Span {
                            start_byte: node.start_byte(),
                            end_byte: node.end_byte(),
                            start_line: node.start_position().row + 1,
                            end_line: node.end_position().row + 1,
                        };

                        let node_id = Uuid::new_v4();
                        let chunks = chunker.chunk_node(node, source, node_id, 2000).unwrap_or_default();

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
                                        file_hash,
                                        context_stack,
                                        nodes,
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
                        let (docstring, parsed_docstring) = if let Some(body) = node.child_by_field_name("body") {
                            parser.extract_docstring(body, source)
                        } else {
                            (None, None)
                        };

                        let qualified_name = parser.build_qualified_name(path, &{
                            let mut names = context_stack.clone();
                            names.push(func_name.clone());
                            names
                        });

                        let source_code = node
                            .utf8_text(source.as_bytes())
                            .unwrap_or("")
                            .to_string();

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
                        let chunks = chunker.chunk_node(node, source, node_id, 2000).unwrap_or_default();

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
                                file_hash,
                                context_stack,
                                nodes,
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
            &file_hash,
            &mut context_stack,
            &mut nodes,
        );

        Ok(nodes)
    }

    fn extract_edges(
        &self,
        nodes: &[CodeNode],
        _file_contents: &[(PathBuf, String)],
    ) -> Result<Vec<CodeEdge>> {
        let mut edges = Vec::new();

        // Build lookup map: qualified_name -> NodeId
        let name_to_id: HashMap<String, NodeId> = nodes
            .iter()
            .map(|n| (n.qualified_name.clone(), n.id))
            .collect();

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
                    // Try to find the base class in our nodes
                    if let Some(&base_id) = name_to_id.get(base) {
                        edges.push(CodeEdge {
                            from_id: node.id,
                            to_id: base_id,
                            kind: EdgeKind::Inherits,
                        });
                    }
                }
            }
        }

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

        let nodes = parser
            .parse_file(Path::new("test.py"), code)
            .unwrap();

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

        let nodes = parser
            .parse_file(Path::new("test.py"), code)
            .unwrap();

        assert_eq!(nodes.len(), 3); // 1 class + 2 methods
        assert_eq!(nodes[0].name, "Calculator");
        assert!(matches!(nodes[0].kind, NodeKind::Class { .. }));
    }
}

#[cfg(test)]
mod chunking_tests;

