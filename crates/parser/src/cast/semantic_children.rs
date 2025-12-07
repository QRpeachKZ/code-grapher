//! Semantic children extraction for AST nodes.
//!
//! This module provides language-aware extraction of semantic children from AST nodes.
//! Semantic children are the meaningful units that should be considered for chunking,
//! such as function definitions, class definitions, and import statements.

use tree_sitter::Node;

/// Supported programming languages for semantic children extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Language {
    /// Python programming language.
    Python,
    /// Rust programming language.
    Rust,
}

impl Language {
    /// Determine language from file extension.
    pub fn from_extension(ext: &str) -> Option<Self> {
        match ext.to_lowercase().as_str() {
            "py" | "pyi" | "pyw" => Some(Self::Python),
            "rs" => Some(Self::Rust),
            _ => None,
        }
    }

    /// Get comment prefix for this language.
    pub const fn comment_prefix(&self) -> &'static str {
        match self {
            Self::Python => "#",
            Self::Rust => "//",
        }
    }

    /// Check if this is a Rust language.
    pub const fn is_rust(&self) -> bool {
        matches!(self, Self::Rust)
    }
}

/// Get semantic children of an AST node based on language.
///
/// Semantic children are the meaningful code units that should be considered
/// for chunking. This function filters out syntactic noise (parentheses, commas, etc.)
/// and returns only the nodes that represent actual code constructs.
///
/// # Arguments
/// * `node` - The AST node to extract children from
/// * `language` - The programming language
///
/// # Returns
/// A vector of child nodes that are semantically meaningful.
///
/// # Python Semantic Children
///
/// For `module`:
/// - `function_definition`
/// - `class_definition`
/// - `import_statement`
/// - `import_from_statement`
/// - `decorated_definition`
/// - `expression_statement` (top-level assignments/constants)
///
/// For `class_definition` body:
/// - `function_definition` (methods)
/// - `decorated_definition`
/// - `expression_statement` (class attributes)
///
/// # Rust Semantic Children
///
/// For `source_file`:
/// - `function_item`
/// - `impl_item`
/// - `struct_item`
/// - `enum_item`
/// - `trait_item`
/// - `mod_item`
/// - `use_declaration`
/// - `const_item`
/// - `static_item`
/// - `type_item`
///
/// For `impl_item` body (`declaration_list`):
/// - `function_item` (methods)
/// - `const_item`
/// - `type_item`
pub fn get_semantic_children<'tree>(node: Node<'tree>, language: Language) -> Vec<Node<'tree>> {
    match language {
        Language::Python => get_python_semantic_children(node),
        Language::Rust => get_rust_semantic_children(node),
    }
}

/// Get semantic children for Python AST nodes.
fn get_python_semantic_children<'tree>(node: Node<'tree>) -> Vec<Node<'tree>> {
    let kind = node.kind();

    // For module-level, get top-level definitions
    if kind == "module" {
        return collect_children_by_kinds(
            node,
            &[
                "function_definition",
                "class_definition",
                "import_statement",
                "import_from_statement",
                "decorated_definition",
                "expression_statement", // Top-level constants/assignments
            ],
        );
    }

    // For class body, get methods and class attributes
    if kind == "class_definition" {
        if let Some(body) = node.child_by_field_name("body") {
            return collect_children_by_kinds(
                body,
                &[
                    "function_definition",
                    "decorated_definition",
                    "expression_statement", // Class attributes
                ],
            );
        }
        return Vec::new();
    }

    // For decorated_definition, extract the actual definition
    if kind == "decorated_definition" {
        let mut children = Vec::new();
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            let child_kind = child.kind();
            if child_kind == "function_definition" || child_kind == "class_definition" {
                children.push(child);
            }
        }
        return children;
    }

    // For function/method body, get block statements
    if kind == "function_definition" {
        if let Some(body) = node.child_by_field_name("body") {
            return get_block_children(body);
        }
        return Vec::new();
    }

    // For blocks (if, for, while, etc.), get statements
    if kind == "block" {
        return get_block_children(node);
    }

    // Default: return all named children
    collect_named_children(node)
}

/// Get semantic children for Rust AST nodes.
fn get_rust_semantic_children<'tree>(node: Node<'tree>) -> Vec<Node<'tree>> {
    let kind = node.kind();

    // For source file, get top-level items
    if kind == "source_file" {
        return collect_children_by_kinds(
            node,
            &[
                "function_item",
                "impl_item",
                "struct_item",
                "enum_item",
                "trait_item",
                "mod_item",
                "use_declaration",
                "const_item",
                "static_item",
                "type_item",
                "macro_definition",
            ],
        );
    }

    // For impl/trait body, get methods and associated items
    if kind == "impl_item" || kind == "trait_item" {
        // Find declaration_list child
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "declaration_list" {
                return collect_children_by_kinds(
                    child,
                    &["function_item", "const_item", "type_item"],
                );
            }
        }
        return Vec::new();
    }

    // For mod_item body, get items
    if kind == "mod_item" {
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "declaration_list" {
                return get_rust_semantic_children(child);
            }
        }
        return Vec::new();
    }

    // For declaration_list, get all items
    if kind == "declaration_list" {
        return collect_children_by_kinds(
            node,
            &[
                "function_item",
                "impl_item",
                "struct_item",
                "enum_item",
                "trait_item",
                "mod_item",
                "use_declaration",
                "const_item",
                "static_item",
                "type_item",
            ],
        );
    }

    // For function body, get block statements
    if kind == "function_item" {
        if let Some(body) = node.child_by_field_name("body") {
            return get_block_children(body);
        }
        return Vec::new();
    }

    // For blocks, get statements
    if kind == "block" {
        return get_block_children(node);
    }

    // Default: return all named children
    collect_named_children(node)
}

/// Get children from a block node (statements).
fn get_block_children<'tree>(block: Node<'tree>) -> Vec<Node<'tree>> {
    let mut children = Vec::new();
    let mut cursor = block.walk();

    for child in block.children(&mut cursor) {
        let kind = child.kind();
        // Skip structural tokens
        if kind == "{" || kind == "}" || kind == ":" || kind == "INDENT" || kind == "DEDENT" {
            continue;
        }
        // Include all statement-like nodes
        children.push(child);
    }

    children
}

/// Collect children matching specific kinds.
fn collect_children_by_kinds<'tree>(node: Node<'tree>, kinds: &[&str]) -> Vec<Node<'tree>> {
    let mut children = Vec::new();
    let mut cursor = node.walk();

    for child in node.children(&mut cursor) {
        if kinds.contains(&child.kind()) {
            children.push(child);
        }
    }

    children
}

/// Collect all named children (non-anonymous nodes).
fn collect_named_children<'tree>(node: Node<'tree>) -> Vec<Node<'tree>> {
    let mut children = Vec::new();
    let mut cursor = node.walk();

    for child in node.children(&mut cursor) {
        if child.is_named() {
            children.push(child);
        }
    }

    children
}

/// Check if a node kind represents a semantic unit that should not be split.
///
/// These are "atomic" units that represent a single concept and should be
/// kept together even if they exceed token limits.
pub fn is_atomic_unit(kind: &str, language: Language) -> bool {
    match language {
        Language::Python => matches!(
            kind,
            "import_statement"
                | "import_from_statement"
                | "decorator"
                | "string"
                | "concatenated_string"
                | "assignment"
                | "augmented_assignment"
                | "assert_statement"
                | "return_statement"
                | "yield"
                | "raise_statement"
                | "pass_statement"
                | "break_statement"
                | "continue_statement"
        ),
        Language::Rust => matches!(
            kind,
            "use_declaration"
                | "attribute_item"
                | "string_literal"
                | "raw_string_literal"
                | "assignment_expression"
                | "return_expression"
                | "break_expression"
                | "continue_expression"
                | "let_declaration"
                | "const_item"
                | "static_item"
                | "type_item"
        ),
    }
}

/// Check if a node kind represents a compound statement that can be recursed into.
pub fn is_compound_statement(kind: &str, language: Language) -> bool {
    match language {
        Language::Python => matches!(
            kind,
            "if_statement"
                | "for_statement"
                | "while_statement"
                | "try_statement"
                | "with_statement"
                | "match_statement"
                | "function_definition"
                | "class_definition"
                | "decorated_definition"
        ),
        Language::Rust => matches!(
            kind,
            "if_expression"
                | "match_expression"
                | "loop_expression"
                | "while_expression"
                | "for_expression"
                | "function_item"
                | "impl_item"
                | "trait_item"
                | "mod_item"
                | "struct_item"
                | "enum_item"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_python(source: &str) -> tree_sitter::Tree {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .expect("Failed to set Python language");
        parser.parse(source, None).expect("Failed to parse")
    }

    fn parse_rust(source: &str) -> tree_sitter::Tree {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .expect("Failed to set Rust language");
        parser.parse(source, None).expect("Failed to parse")
    }

    #[test]
    fn test_language_from_extension() {
        assert_eq!(Language::from_extension("py"), Some(Language::Python));
        assert_eq!(Language::from_extension("pyi"), Some(Language::Python));
        assert_eq!(Language::from_extension("rs"), Some(Language::Rust));
        assert_eq!(Language::from_extension("js"), None);
        assert_eq!(Language::from_extension("PY"), Some(Language::Python));
    }

    #[test]
    fn test_language_comment_prefix() {
        assert_eq!(Language::Python.comment_prefix(), "#");
        assert_eq!(Language::Rust.comment_prefix(), "//");
    }

    #[test]
    fn test_python_module_semantic_children() {
        let source = r#"
import os
from typing import List

def foo():
    pass

class Bar:
    def method(self):
        pass

@decorator
def decorated():
    pass

CONSTANT = 42
"#;
        let tree = parse_python(source);
        let root = tree.root_node();

        let children = get_semantic_children(root, Language::Python);

        // Should find: import, import_from, function_definition (foo),
        // class_definition, decorated_definition, expression_statement
        assert!(children.len() >= 5);

        let kinds: Vec<&str> = children.iter().map(|n| n.kind()).collect();
        assert!(kinds.contains(&"import_statement"));
        assert!(kinds.contains(&"import_from_statement"));
        assert!(kinds.contains(&"function_definition"));
        assert!(kinds.contains(&"class_definition"));
        assert!(kinds.contains(&"decorated_definition"));
    }

    #[test]
    fn test_python_class_semantic_children() {
        let source = r#"
class MyClass:
    class_attr = "value"

    def __init__(self):
        pass

    @property
    def name(self):
        return self._name

    def method(self):
        pass
"#;
        let tree = parse_python(source);
        let root = tree.root_node();

        // Find the class node
        let mut cursor = root.walk();
        let mut class_node = None;
        for child in root.children(&mut cursor) {
            if child.kind() == "class_definition" {
                class_node = Some(child);
                break;
            }
        }
        let class_node = class_node.expect("Class not found");

        let children = get_semantic_children(class_node, Language::Python);

        // Should find: class_attr (expression_statement), __init__, name (decorated), method
        assert!(children.len() >= 3);

        let kinds: Vec<&str> = children.iter().map(|n| n.kind()).collect();
        assert!(kinds
            .iter()
            .any(|k| *k == "function_definition" || *k == "decorated_definition"));
    }

    #[test]
    fn test_rust_source_file_semantic_children() {
        let source = r#"
use std::collections::HashMap;

const MAX_SIZE: usize = 100;

fn foo() {}

struct Bar {
    field: i32,
}

impl Bar {
    fn new() -> Self {
        Self { field: 0 }
    }
}

trait MyTrait {
    fn method(&self);
}

enum Status {
    Active,
    Inactive,
}
"#;
        let tree = parse_rust(source);
        let root = tree.root_node();

        let children = get_semantic_children(root, Language::Rust);

        // Should find: use_declaration, const_item, function_item, struct_item,
        // impl_item, trait_item, enum_item
        assert!(children.len() >= 6);

        let kinds: Vec<&str> = children.iter().map(|n| n.kind()).collect();
        assert!(kinds.contains(&"use_declaration"));
        assert!(kinds.contains(&"function_item"));
        assert!(kinds.contains(&"struct_item"));
        assert!(kinds.contains(&"impl_item"));
        assert!(kinds.contains(&"enum_item"));
    }

    #[test]
    fn test_rust_impl_semantic_children() {
        let source = r#"
impl MyStruct {
    const CONSTANT: i32 = 42;

    fn new() -> Self {
        Self {}
    }

    fn method(&self) {
        // ...
    }
}
"#;
        let tree = parse_rust(source);
        let root = tree.root_node();

        // Find the impl node
        let mut cursor = root.walk();
        let mut impl_node = None;
        for child in root.children(&mut cursor) {
            if child.kind() == "impl_item" {
                impl_node = Some(child);
                break;
            }
        }
        let impl_node = impl_node.expect("Impl not found");

        let children = get_semantic_children(impl_node, Language::Rust);

        // Should find: const_item, new(), method()
        assert!(children.len() >= 2);

        let kinds: Vec<&str> = children.iter().map(|n| n.kind()).collect();
        assert!(kinds.iter().filter(|k| **k == "function_item").count() >= 2);
    }

    #[test]
    fn test_is_atomic_unit_python() {
        assert!(is_atomic_unit("import_statement", Language::Python));
        assert!(is_atomic_unit("import_from_statement", Language::Python));
        assert!(is_atomic_unit("return_statement", Language::Python));
        assert!(is_atomic_unit("pass_statement", Language::Python));
        assert!(!is_atomic_unit("function_definition", Language::Python));
        assert!(!is_atomic_unit("class_definition", Language::Python));
    }

    #[test]
    fn test_is_atomic_unit_rust() {
        assert!(is_atomic_unit("use_declaration", Language::Rust));
        assert!(is_atomic_unit("let_declaration", Language::Rust));
        assert!(is_atomic_unit("return_expression", Language::Rust));
        assert!(!is_atomic_unit("function_item", Language::Rust));
        assert!(!is_atomic_unit("impl_item", Language::Rust));
    }

    #[test]
    fn test_is_compound_statement_python() {
        assert!(is_compound_statement("if_statement", Language::Python));
        assert!(is_compound_statement("for_statement", Language::Python));
        assert!(is_compound_statement(
            "function_definition",
            Language::Python
        ));
        assert!(is_compound_statement("class_definition", Language::Python));
        assert!(!is_compound_statement("assignment", Language::Python));
        assert!(!is_compound_statement(
            "expression_statement",
            Language::Python
        ));
    }

    #[test]
    fn test_is_compound_statement_rust() {
        assert!(is_compound_statement("if_expression", Language::Rust));
        assert!(is_compound_statement("match_expression", Language::Rust));
        assert!(is_compound_statement("function_item", Language::Rust));
        assert!(is_compound_statement("impl_item", Language::Rust));
        assert!(!is_compound_statement("let_declaration", Language::Rust));
        assert!(!is_compound_statement(
            "expression_statement",
            Language::Rust
        ));
    }

    #[test]
    fn test_empty_module() {
        let source = "";
        let tree = parse_python(source);
        let root = tree.root_node();

        let children = get_semantic_children(root, Language::Python);
        assert!(children.is_empty());
    }

    #[test]
    fn test_empty_class() {
        // A class with only pass has no semantic children (pass is not a definition)
        let source = "class Empty: pass";
        let tree = parse_python(source);
        let root = tree.root_node();

        let mut cursor = root.walk();
        let mut class_node = None;
        for child in root.children(&mut cursor) {
            if child.kind() == "class_definition" {
                class_node = Some(child);
                break;
            }
        }
        let class_node = class_node.expect("Class not found");

        let children = get_semantic_children(class_node, Language::Python);
        // "pass" is a pass_statement, not a function_definition or expression_statement
        // So it's expected to be empty for semantic children
        assert!(children.is_empty());
    }

    #[test]
    fn test_decorated_definition_extraction() {
        let source = r#"
@decorator
@another_decorator
def decorated_function():
    pass
"#;
        let tree = parse_python(source);
        let root = tree.root_node();

        let children = get_semantic_children(root, Language::Python);

        // Should find the decorated_definition
        assert!(!children.is_empty());
        assert!(children.iter().any(|n| n.kind() == "decorated_definition"));
    }
}
