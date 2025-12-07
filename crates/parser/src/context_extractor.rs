//! Context extraction from AST for chunk enrichment
//!
//! This module provides functionality to extract contextual information from AST nodes,
//! including imports, parent class/impl context, and type references. This context
//! is used to enrich code chunks before embedding, improving search quality.

use code_grapher_core::{ChunkContext, FieldInfo, ImportInfo, ParentContext, ParentKind, TypeRef};
use std::collections::HashSet;
use tree_sitter::Node;

/// Extracts context information from AST for chunk enrichment.
///
/// The extractor analyzes AST nodes to gather:
/// - Relevant imports (only those actually used in the chunk)
/// - Parent class/impl context with signature and fields
/// - Type references from function signatures
pub struct ContextExtractor<'a> {
    source: &'a str,
    file_path: String,
}

impl<'a> ContextExtractor<'a> {
    /// Create a new context extractor.
    ///
    /// # Arguments
    /// * `source` - The source code being analyzed
    /// * `file_path` - Path to the source file
    pub fn new(source: &'a str, file_path: String) -> Self {
        Self { source, file_path }
    }

    /// Extract context for a function/method node.
    ///
    /// # Arguments
    /// * `node` - The AST node to extract context for (typically a function/method)
    /// * `root` - The root AST node (for finding imports)
    ///
    /// # Returns
    /// A `ChunkContext` containing imports, parent context, and type references
    pub fn extract_context(&self, node: Node, root: Node) -> ChunkContext {
        let used_names = self.collect_identifiers(node);

        ChunkContext {
            file_path: self.file_path.clone(),
            imports: self.extract_relevant_imports(root, &used_names),
            parent: self.extract_parent_context(node),
            type_refs: self.extract_type_refs(node),
        }
    }

    /// Collect all identifiers used in a node.
    fn collect_identifiers(&self, node: Node) -> HashSet<String> {
        let mut identifiers = HashSet::new();
        self.collect_identifiers_recursive(node, &mut identifiers);
        identifiers
    }

    fn collect_identifiers_recursive(&self, node: Node, identifiers: &mut HashSet<String>) {
        if node.kind() == "identifier" || node.kind() == "type_identifier" {
            if let Ok(name) = node.utf8_text(self.source.as_bytes()) {
                identifiers.insert(name.to_string());
            }
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.collect_identifiers_recursive(child, identifiers);
        }
    }

    /// Extract imports that are relevant to the used names.
    fn extract_relevant_imports(
        &self,
        root: Node,
        used_names: &HashSet<String>,
    ) -> Vec<ImportInfo> {
        let mut imports = Vec::new();
        self.find_imports_recursive(root, used_names, &mut imports);
        imports
    }

    fn find_imports_recursive(
        &self,
        node: Node,
        used_names: &HashSet<String>,
        imports: &mut Vec<ImportInfo>,
    ) {
        let kind = node.kind();

        // Python imports
        if kind == "import_statement" || kind == "import_from_statement" {
            if let Some(import_info) = self.parse_python_import(node, used_names) {
                if !import_info.used_names.is_empty() {
                    imports.push(import_info);
                }
            }
        }
        // Rust use statements
        else if kind == "use_declaration" {
            if let Some(import_info) = self.parse_rust_use(node, used_names) {
                if !import_info.used_names.is_empty() {
                    imports.push(import_info);
                }
            }
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.find_imports_recursive(child, used_names, imports);
        }
    }

    fn parse_python_import(&self, node: Node, used_names: &HashSet<String>) -> Option<ImportInfo> {
        let statement = node.utf8_text(self.source.as_bytes()).ok()?.to_string();
        let mut matched_names = Vec::new();

        // Find imported names that are used
        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            if child.kind() == "dotted_name" || child.kind() == "aliased_import" {
                let name = self.get_imported_name(child);
                if let Some(n) = name {
                    if used_names.contains(&n) {
                        matched_names.push(n);
                    }
                }
            }
        }

        Some(ImportInfo {
            statement,
            used_names: matched_names,
        })
    }

    fn parse_rust_use(&self, node: Node, used_names: &HashSet<String>) -> Option<ImportInfo> {
        let statement = node.utf8_text(self.source.as_bytes()).ok()?.to_string();
        let mut matched_names = Vec::new();

        // Find used identifiers in use statement
        self.find_used_names_in_use(node, used_names, &mut matched_names);

        Some(ImportInfo {
            statement,
            used_names: matched_names,
        })
    }

    fn find_used_names_in_use(
        &self,
        node: Node,
        used_names: &HashSet<String>,
        matched: &mut Vec<String>,
    ) {
        if node.kind() == "identifier" {
            if let Ok(name) = node.utf8_text(self.source.as_bytes()) {
                if used_names.contains(name) && !matched.contains(&name.to_string()) {
                    matched.push(name.to_string());
                }
            }
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.find_used_names_in_use(child, used_names, matched);
        }
    }

    fn get_imported_name(&self, node: Node) -> Option<String> {
        // For aliased import, get the alias
        if node.kind() == "aliased_import" {
            if let Some(alias) = node.child_by_field_name("alias") {
                return alias
                    .utf8_text(self.source.as_bytes())
                    .ok()
                    .map(|s| s.to_string());
            }
        }

        // Get the last part of dotted name
        if let Ok(text) = node.utf8_text(self.source.as_bytes()) {
            let parts: Vec<&str> = text.split('.').collect();
            return parts.last().map(|s| s.to_string());
        }

        None
    }

    /// Extract parent class/impl context.
    fn extract_parent_context(&self, node: Node) -> Option<ParentContext> {
        let mut current = node.parent();

        while let Some(parent) = current {
            let kind = parent.kind();

            // Python class
            if kind == "class_definition" {
                return self.extract_python_class_context(parent, node);
            }
            // Rust impl block
            else if kind == "impl_item" {
                return self.extract_rust_impl_context(parent);
            }

            current = parent.parent();
        }

        None
    }

    fn extract_python_class_context(
        &self,
        class_node: Node,
        method_node: Node,
    ) -> Option<ParentContext> {
        let name = class_node
            .child_by_field_name("name")?
            .utf8_text(self.source.as_bytes())
            .ok()?
            .to_string();

        // Get signature (class Name(bases):)
        let signature = self.get_python_class_signature(class_node);

        // Find relevant fields (self.xxx used in method)
        let relevant_fields = self.extract_python_relevant_fields(class_node, method_node);

        Some(ParentContext {
            kind: ParentKind::Class,
            name,
            signature,
            relevant_fields,
        })
    }

    fn get_python_class_signature(&self, class_node: Node) -> Option<String> {
        let name = class_node
            .child_by_field_name("name")?
            .utf8_text(self.source.as_bytes())
            .ok()?;

        // Try to get superclasses
        let mut sig = format!("class {}", name);
        if let Some(args) = class_node.child_by_field_name("superclasses") {
            if let Ok(args_text) = args.utf8_text(self.source.as_bytes()) {
                sig.push_str(args_text);
            }
        }

        Some(sig)
    }

    fn extract_python_relevant_fields(
        &self,
        class_node: Node,
        method_node: Node,
    ) -> Vec<FieldInfo> {
        let mut fields = Vec::new();
        let mut used_fields = HashSet::new();

        // Find self.xxx patterns in method
        self.find_self_accesses(method_node, &mut used_fields);

        // Find field definitions in class body (__init__ or class-level annotations)
        self.find_class_fields(class_node, &used_fields, &mut fields);

        fields
    }

    fn find_self_accesses(&self, node: Node, fields: &mut HashSet<String>) {
        if node.kind() == "attribute" {
            if let Some(obj) = node.child_by_field_name("object") {
                if let Ok("self") = obj.utf8_text(self.source.as_bytes()) {
                    if let Some(attr) = node.child_by_field_name("attribute") {
                        if let Ok(name) = attr.utf8_text(self.source.as_bytes()) {
                            fields.insert(name.to_string());
                        }
                    }
                }
            }
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.find_self_accesses(child, fields);
        }
    }

    fn find_class_fields(
        &self,
        class_node: Node,
        used_fields: &HashSet<String>,
        fields: &mut Vec<FieldInfo>,
    ) {
        let mut cursor = class_node.walk();
        for child in class_node.children(&mut cursor) {
            // Look for type-annotated assignments in class body
            if child.kind() == "expression_statement" {
                if let Some(assign) = child.child(0) {
                    if assign.kind() == "assignment" {
                        if let Some(target) = assign.child_by_field_name("left") {
                            if let Ok(name) = target.utf8_text(self.source.as_bytes()) {
                                if used_fields.contains(name) {
                                    let type_annotation = assign
                                        .child_by_field_name("type")
                                        .and_then(|t| t.utf8_text(self.source.as_bytes()).ok())
                                        .map(|s| s.to_string());
                                    fields.push(FieldInfo {
                                        name: name.to_string(),
                                        type_annotation,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn extract_rust_impl_context(&self, impl_node: Node) -> Option<ParentContext> {
        // Get impl signature
        let signature = impl_node
            .utf8_text(self.source.as_bytes())
            .ok()
            .and_then(|s| {
                s.lines()
                    .next()
                    .map(|l| l.trim_end_matches('{').trim().to_string())
            });

        // Get type name
        let name = impl_node
            .child_by_field_name("type")
            .and_then(|t| t.utf8_text(self.source.as_bytes()).ok())
            .map(|s| s.to_string())
            .unwrap_or_default();

        Some(ParentContext {
            kind: ParentKind::Impl,
            name,
            signature,
            relevant_fields: Vec::new(), // TODO: extract struct fields
        })
    }

    /// Extract type references from function signature.
    fn extract_type_refs(&self, node: Node) -> Vec<TypeRef> {
        let mut type_refs = Vec::new();
        self.find_type_annotations(node, &mut type_refs);
        type_refs
    }

    fn find_type_annotations(&self, node: Node, type_refs: &mut Vec<TypeRef>) {
        let kind = node.kind();

        // Python type annotations
        if kind == "type" {
            if let Ok(type_text) = node.utf8_text(self.source.as_bytes()) {
                // Skip primitives and common stdlib types
                if !self.is_primitive_type(type_text) {
                    type_refs.push(TypeRef {
                        name: type_text.to_string(),
                        qualified_name: None,
                        defined_in: None,
                        is_generic: type_text.contains('['),
                        parameters: Vec::new(),
                    });
                }
            }
        }
        // Rust type annotations
        else if kind == "type_identifier" || kind == "generic_type" {
            if let Ok(type_text) = node.utf8_text(self.source.as_bytes()) {
                if !self.is_primitive_type(type_text) {
                    type_refs.push(TypeRef {
                        name: type_text.to_string(),
                        qualified_name: None,
                        defined_in: None,
                        is_generic: kind == "generic_type",
                        parameters: Vec::new(),
                    });
                }
            }
        }

        let mut cursor = node.walk();
        for child in node.children(&mut cursor) {
            self.find_type_annotations(child, type_refs);
        }
    }

    fn is_primitive_type(&self, type_name: &str) -> bool {
        // Skip common primitives and stdlib types
        matches!(
            type_name,
            "str"
                | "int"
                | "float"
                | "bool"
                | "None"
                | "bytes"
                | "String"
                | "i8"
                | "i16"
                | "i32"
                | "i64"
                | "i128"
                | "u8"
                | "u16"
                | "u32"
                | "u64"
                | "u128"
                | "f32"
                | "f64"
                | "usize"
                | "isize"
                | "List"
                | "Dict"
                | "Set"
                | "Tuple"
                | "Optional"
                | "Any"
                | "Vec"
                | "HashMap"
                | "HashSet"
                | "Option"
                | "Result"
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_extractor() {
        let source = "def foo(x: int) -> str: return str(x)";
        let extractor = ContextExtractor::new(source, "test.py".to_string());
        assert_eq!(extractor.file_path, "test.py");
    }

    #[test]
    fn test_is_primitive_type() {
        let extractor = ContextExtractor::new("", "test.py".to_string());

        // Python primitives
        assert!(extractor.is_primitive_type("str"));
        assert!(extractor.is_primitive_type("int"));
        assert!(extractor.is_primitive_type("float"));
        assert!(extractor.is_primitive_type("bool"));
        assert!(extractor.is_primitive_type("None"));

        // Rust primitives
        assert!(extractor.is_primitive_type("String"));
        assert!(extractor.is_primitive_type("i32"));
        assert!(extractor.is_primitive_type("u64"));
        assert!(extractor.is_primitive_type("f32"));
        assert!(extractor.is_primitive_type("usize"));

        // Generic containers (stdlib)
        assert!(extractor.is_primitive_type("List"));
        assert!(extractor.is_primitive_type("Dict"));
        assert!(extractor.is_primitive_type("Vec"));
        assert!(extractor.is_primitive_type("Option"));
        assert!(extractor.is_primitive_type("Result"));

        // User-defined types should not be primitives
        assert!(!extractor.is_primitive_type("User"));
        assert!(!extractor.is_primitive_type("MyClass"));
        assert!(!extractor.is_primitive_type("CustomType"));
    }

    #[test]
    fn test_collect_identifiers_python() {
        let source = r#"
def process(user: User, data: dict) -> Response:
    result = user.validate(data)
    return Response(result)
"#;
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .expect("Failed to set Python language");
        let tree = parser.parse(source, None).expect("Failed to parse");

        let extractor = ContextExtractor::new(source, "test.py".to_string());
        let identifiers = extractor.collect_identifiers(tree.root_node());

        assert!(identifiers.contains("user"));
        assert!(identifiers.contains("User"));
        assert!(identifiers.contains("data"));
        assert!(identifiers.contains("Response"));
        assert!(identifiers.contains("result"));
        assert!(identifiers.contains("validate"));
    }

    #[test]
    fn test_collect_identifiers_rust() {
        let source = r#"
fn process(user: &User, data: Data) -> Response {
    let result = user.validate(&data);
    Response::new(result)
}
"#;
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .expect("Failed to set Rust language");
        let tree = parser.parse(source, None).expect("Failed to parse");

        let extractor = ContextExtractor::new(source, "test.rs".to_string());
        let identifiers = extractor.collect_identifiers(tree.root_node());

        assert!(identifiers.contains("user"));
        assert!(identifiers.contains("User"));
        assert!(identifiers.contains("data"));
        assert!(identifiers.contains("Data"));
        assert!(identifiers.contains("Response"));
        assert!(identifiers.contains("result"));
    }

    #[test]
    fn test_extract_context_with_imports_python() {
        let source = r#"
from app.models import User, Response
from typing import Optional

def process(user: User, data: dict) -> Response:
    result = user.validate(data)
    return Response(result)
"#;
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .expect("Failed to set Python language");
        let tree = parser.parse(source, None).expect("Failed to parse");
        let root = tree.root_node();

        // Find the function node
        let mut cursor = root.walk();
        let mut func_node = None;
        for child in root.children(&mut cursor) {
            if child.kind() == "function_definition" {
                func_node = Some(child);
                break;
            }
        }
        let func_node = func_node.expect("Function not found");

        let extractor = ContextExtractor::new(source, "app/handlers.py".to_string());
        let context = extractor.extract_context(func_node, root);

        // Should have file_path
        assert_eq!(context.file_path, "app/handlers.py");

        // Should extract relevant imports
        assert!(!context.imports.is_empty());

        // Should have type refs for User and Response
        assert!(!context.type_refs.is_empty());
    }

    #[test]
    fn test_extract_context_format_header_python() {
        let source = r#"
from models import User

class MyClass:
    def method(self, user: User):
        self.user = user
"#;
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .expect("Failed to set Python language");
        let tree = parser.parse(source, None).expect("Failed to parse");
        let root = tree.root_node();

        // Find the method node (inside class)
        let mut cursor = root.walk();
        let mut method_node = None;
        for child in root.children(&mut cursor) {
            if child.kind() == "class_definition" {
                if let Some(body) = child.child_by_field_name("body") {
                    let mut body_cursor = body.walk();
                    for body_child in body.children(&mut body_cursor) {
                        if body_child.kind() == "function_definition" {
                            method_node = Some(body_child);
                            break;
                        }
                    }
                }
                break;
            }
        }
        let method_node = method_node.expect("Method not found");

        let extractor = ContextExtractor::new(source, "mymodule.py".to_string());
        let context = extractor.extract_context(method_node, root);

        // Should have parent context
        assert!(context.parent.is_some());
        let parent = context.parent.as_ref().unwrap();
        assert_eq!(parent.kind, ParentKind::Class);
        assert_eq!(parent.name, "MyClass");

        // Format header should produce a comment block
        let header = context.format_header(false); // false = Python style
        assert!(header.contains("# file:"));
        assert!(header.contains("mymodule.py"));
    }

    #[test]
    fn test_extract_context_format_header_rust() {
        let source = r#"
use models::User;

impl MyStruct {
    fn method(&self, user: &User) {
        self.user = user;
    }
}
"#;
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .expect("Failed to set Rust language");
        let tree = parser.parse(source, None).expect("Failed to parse");
        let root = tree.root_node();

        // Find the method node (inside impl)
        let mut cursor = root.walk();
        let mut method_node = None;
        for child in root.children(&mut cursor) {
            if child.kind() == "impl_item" {
                let mut impl_cursor = child.walk();
                for impl_child in child.children(&mut impl_cursor) {
                    if impl_child.kind() == "declaration_list" {
                        let mut list_cursor = impl_child.walk();
                        for list_child in impl_child.children(&mut list_cursor) {
                            if list_child.kind() == "function_item" {
                                method_node = Some(list_child);
                                break;
                            }
                        }
                    }
                }
                break;
            }
        }
        let method_node = method_node.expect("Method not found");

        let extractor = ContextExtractor::new(source, "mymodule.rs".to_string());
        let context = extractor.extract_context(method_node, root);

        // Should have parent context (impl)
        assert!(context.parent.is_some());
        let parent = context.parent.as_ref().unwrap();
        assert_eq!(parent.kind, ParentKind::Impl);

        // Format header should produce Rust-style comments
        let header = context.format_header(true); // true = Rust style
        assert!(header.contains("// file:"));
        assert!(header.contains("mymodule.rs"));
    }
}
