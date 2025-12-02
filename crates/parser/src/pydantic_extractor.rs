//! Pydantic Schema Extractor
//!
//! Extracts Pydantic model schemas from Python source code using tree-sitter.
//! Supports `BaseModel`, `BaseSettings`, and common Pydantic patterns.
//!
//! # Example
//! ```ignore
//! use code_grapher_parser::pydantic_extractor::PydanticExtractor;
//!
//! let extractor = PydanticExtractor::new()?;
//! let schemas = extractor.extract_schemas(source, "models.py");
//! ```

use code_grapher_core::{FieldType, JsonSchema, PydanticModelRef, SourceLocation};
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser};

/// Known Pydantic base classes that indicate a model definition.
const PYDANTIC_BASE_CLASSES: &[&str] = &[
    "BaseModel",
    "BaseSettings",
    "BaseConfig",
    "GenericModel",
    // SQLModel is Pydantic-based
    "SQLModel",
];

/// Error type for Pydantic extraction.
#[derive(Debug, thiserror::Error)]
pub enum PydanticExtractorError {
    /// Failed to initialize tree-sitter parser.
    #[error("failed to initialize parser: {0}")]
    ParserInit(String),

    /// Failed to compile tree-sitter query.
    #[error("failed to compile query: {0}")]
    QueryCompile(String),

    /// Failed to parse source code.
    #[error("failed to parse source: {0}")]
    ParseFailed(String),

    /// Lock error on parser mutex.
    #[error("parser lock error: {0}")]
    LockError(String),
}

/// Result type alias for Pydantic extractor operations.
pub type Result<T> = std::result::Result<T, PydanticExtractorError>;

/// Pydantic Schema Extractor.
///
/// Uses tree-sitter to parse Python source code and extract
/// Pydantic model definitions into `JsonSchema` structures.
///
/// # Thread Safety
/// The extractor uses internal locking and can be safely shared
/// between threads.
pub struct PydanticExtractor {
    /// Tree-sitter parser with Python language.
    parser: Mutex<TSParser>,
}

impl PydanticExtractor {
    /// Create a new Pydantic extractor.
    ///
    /// # Errors
    /// Returns an error if tree-sitter initialization fails.
    ///
    /// # Example
    /// ```ignore
    /// let extractor = PydanticExtractor::new()?;
    /// ```
    pub fn new() -> Result<Self> {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .map_err(|e| PydanticExtractorError::ParserInit(e.to_string()))?;

        Ok(Self {
            parser: Mutex::new(parser),
        })
    }

    /// Extract all Pydantic schemas from source code.
    ///
    /// Parses the source and finds all classes inheriting from Pydantic
    /// base classes (BaseModel, BaseSettings, etc.).
    ///
    /// # Arguments
    /// * `source` - Python source code to parse
    /// * `file_path` - Path to the source file (for location info)
    ///
    /// # Returns
    /// A vector of extracted `JsonSchema` objects.
    ///
    /// # Example
    /// ```ignore
    /// let source = r#"
    /// class User(BaseModel):
    ///     name: str
    ///     email: str
    ///     age: int | None = None
    /// "#;
    /// let schemas = extractor.extract_schemas(source, "models.py");
    /// ```
    pub fn extract_schemas(&self, source: &str, file_path: &str) -> Vec<JsonSchema> {
        let tree = {
            let mut parser = match self.parser.lock() {
                Ok(p) => p,
                Err(_) => return Vec::new(),
            };
            match parser.parse(source, None) {
                Some(t) => t,
                None => return Vec::new(),
            }
        };

        let root = tree.root_node();
        let source_bytes = source.as_bytes();

        // Find all Pydantic classes
        let mut schemas = Vec::new();
        self.find_pydantic_classes(root, source_bytes, file_path, &mut schemas);

        schemas
    }

    /// Extract schemas with detailed error reporting.
    ///
    /// Similar to `extract_schemas` but returns a `Result` with error details.
    ///
    /// # Errors
    /// Returns an error if parsing fails or the parser lock cannot be acquired.
    pub fn extract_schemas_checked(
        &self,
        source: &str,
        file_path: &str,
    ) -> Result<Vec<JsonSchema>> {
        let tree = {
            let mut parser = self
                .parser
                .lock()
                .map_err(|e| PydanticExtractorError::LockError(e.to_string()))?;
            parser.parse(source, None).ok_or_else(|| {
                PydanticExtractorError::ParseFailed(format!("failed to parse: {}", file_path))
            })?
        };

        let root = tree.root_node();
        let source_bytes = source.as_bytes();

        let mut schemas = Vec::new();
        self.find_pydantic_classes(root, source_bytes, file_path, &mut schemas);

        Ok(schemas)
    }

    /// Find a Pydantic model by name in a list of schemas.
    ///
    /// # Arguments
    /// * `schemas` - List of extracted schemas
    /// * `name` - Model class name to find
    ///
    /// # Returns
    /// A `PydanticModelRef` if found, None otherwise.
    pub fn find_model_by_name(
        &self,
        schemas: &[JsonSchema],
        name: &str,
        module_path: &str,
    ) -> Option<PydanticModelRef> {
        schemas.iter().find(|s| s.name == name).map(|schema| {
            PydanticModelRef::new(name.to_string(), module_path.to_string(), schema.clone())
        })
    }

    /// Find all models that match a predicate.
    ///
    /// # Arguments
    /// * `schemas` - List of extracted schemas
    /// * `predicate` - Function to filter models
    ///
    /// # Returns
    /// A vector of matching schemas.
    pub fn find_models_where<'a, F>(
        &self,
        schemas: &'a [JsonSchema],
        predicate: F,
    ) -> Vec<&'a JsonSchema>
    where
        F: Fn(&JsonSchema) -> bool,
    {
        schemas.iter().filter(|s| predicate(s)).collect()
    }

    /// Recursively find Pydantic class definitions.
    fn find_pydantic_classes(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
        schemas: &mut Vec<JsonSchema>,
    ) {
        if node.kind() == "class_definition" {
            if let Some(schema) = self.extract_class_schema(node, source, file_path) {
                schemas.push(schema);
            }
        }

        // Recursively process children
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                self.find_pydantic_classes(cursor.node(), source, file_path, schemas);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
    }

    /// Extract schema from a class definition node.
    fn extract_class_schema(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
    ) -> Option<JsonSchema> {
        // Get class name
        let class_name = self.get_class_name(node, source)?;

        // Check if it inherits from a Pydantic base class
        if !self.is_pydantic_class(node, source) {
            return None;
        }

        // Get class body
        let body = node.child_by_field_name("body")?;

        // Extract fields from class body
        let (fields, required) = self.extract_fields(body, source);

        // Build location
        let location = SourceLocation::new(
            file_path,
            node.start_position().row + 1,
            node.start_position().column + 1,
        );

        Some(
            JsonSchema::new(class_name)
                .with_location(location)
                .apply_fields(fields, required),
        )
    }

    /// Get the class name from a class_definition node.
    fn get_class_name(&self, node: Node, source: &[u8]) -> Option<String> {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "identifier" {
                    return child.utf8_text(source).ok().map(|s| s.to_string());
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
        None
    }

    /// Check if a class inherits from a Pydantic base class.
    fn is_pydantic_class(&self, node: Node, source: &[u8]) -> bool {
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "argument_list" {
                    // Check each argument for Pydantic base classes
                    let mut arg_cursor = child.walk();
                    if arg_cursor.goto_first_child() {
                        loop {
                            let arg = arg_cursor.node();
                            if arg.kind() == "identifier" || arg.kind() == "attribute" {
                                if let Ok(text) = arg.utf8_text(source) {
                                    // Check if it's a known Pydantic base or ends with known bases
                                    if PYDANTIC_BASE_CLASSES.contains(&text) {
                                        return true;
                                    }
                                    // Handle qualified names like pydantic.BaseModel
                                    if PYDANTIC_BASE_CLASSES
                                        .iter()
                                        .any(|base| text.ends_with(base))
                                    {
                                        return true;
                                    }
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
        false
    }

    /// Extract fields from a class body.
    ///
    /// Returns a tuple of (fields_map, required_fields_list).
    fn extract_fields(&self, body: Node, source: &[u8]) -> (Vec<(String, FieldType)>, Vec<String>) {
        let mut fields = Vec::new();
        let mut required = Vec::new();

        // Walk through body statements
        let mut cursor = body.walk();
        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "expression_statement" {
                    if let Some((name, field_type, is_required)) =
                        self.extract_field_from_statement(child, source)
                    {
                        if is_required {
                            required.push(name.clone());
                        }
                        fields.push((name, field_type));
                    }
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        (fields, required)
    }

    /// Extract a field from an expression statement.
    ///
    /// Returns (field_name, FieldType, is_required).
    fn extract_field_from_statement(
        &self,
        node: Node,
        source: &[u8],
    ) -> Option<(String, FieldType, bool)> {
        let mut cursor = node.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        let child = cursor.node();

        match child.kind() {
            // Typed assignment: name: str = "default"
            "assignment" => self.extract_from_assignment(child, source),
            // Type annotation without value: name: str
            "type" => self.extract_from_type_annotation(node, source),
            _ => None,
        }
    }

    /// Extract field from an assignment node.
    fn extract_from_assignment(
        &self,
        node: Node,
        source: &[u8],
    ) -> Option<(String, FieldType, bool)> {
        let left = node.child_by_field_name("left")?;
        let type_annotation = node.child_by_field_name("type");
        let right = node.child_by_field_name("right");

        // Get field name
        let field_name = left.utf8_text(source).ok()?.to_string();

        // Skip private fields and Config class
        if field_name.starts_with('_') || field_name == "Config" {
            return None;
        }

        // Get type annotation if present
        let type_name = if let Some(type_node) = type_annotation {
            type_node.utf8_text(source).ok()?.to_string()
        } else {
            "Any".to_string()
        };

        // Determine if field is optional
        let is_optional = self.is_optional_type(&type_name);
        let has_default = right.is_some();
        let has_field_ellipsis = right
            .map(|r| self.is_field_required(r, source))
            .unwrap_or(false);

        // Field is required if:
        // - No default value, OR
        // - Default is Field(...) (ellipsis)
        let is_required = !has_default || has_field_ellipsis;

        // Field is optional if type is Optional or has a default value
        let is_field_optional = is_optional || !is_required;

        let field_type = if is_field_optional {
            FieldType::optional(&type_name)
        } else {
            FieldType::required(&type_name)
        };

        Some((field_name, field_type, is_required && !is_optional))
    }

    /// Extract field from a standalone type annotation.
    fn extract_from_type_annotation(
        &self,
        statement_node: Node,
        source: &[u8],
    ) -> Option<(String, FieldType, bool)> {
        // Look for pattern: identifier ":" type
        let mut cursor = statement_node.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        let mut field_name: Option<String> = None;
        let mut type_name: Option<String> = None;

        loop {
            let child = cursor.node();
            match child.kind() {
                "identifier" if field_name.is_none() => {
                    field_name = child.utf8_text(source).ok().map(|s| s.to_string());
                }
                "type" => {
                    type_name = child.utf8_text(source).ok().map(|s| s.to_string());
                }
                _ => {}
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        let name = field_name?;
        let type_str = type_name.unwrap_or_else(|| "Any".to_string());

        // Skip private fields and Config
        if name.starts_with('_') || name == "Config" {
            return None;
        }

        let is_optional = self.is_optional_type(&type_str);
        let field_type = if is_optional {
            FieldType::optional(&type_str)
        } else {
            FieldType::required(&type_str)
        };

        // Standalone type annotation without default means required
        Some((name, field_type, !is_optional))
    }

    /// Check if a type string indicates an optional type.
    fn is_optional_type(&self, type_str: &str) -> bool {
        type_str.starts_with("Optional[")
            || type_str.contains(" | None")
            || type_str.contains("None |")
            || type_str == "None"
    }

    /// Check if a Field() call uses ellipsis (required marker).
    fn is_field_required(&self, value_node: Node, source: &[u8]) -> bool {
        if value_node.kind() == "call" {
            // Check if it's a Field() call
            let mut cursor = value_node.walk();
            if cursor.goto_first_child() {
                let func = cursor.node();
                if let Ok(func_name) = func.utf8_text(source) {
                    if func_name == "Field" {
                        // Look for ellipsis in arguments
                        while cursor.goto_next_sibling() {
                            let arg = cursor.node();
                            if arg.kind() == "argument_list" {
                                let arg_text = arg.utf8_text(source).unwrap_or("");
                                // Field(...) indicates required
                                if arg_text.contains("...") && !arg_text.contains("default") {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }
}

/// Extension trait for JsonSchema to support builder pattern with fields.
trait JsonSchemaExt {
    fn apply_fields(self, fields: Vec<(String, FieldType)>, required: Vec<String>) -> Self;
}

impl JsonSchemaExt for JsonSchema {
    fn apply_fields(mut self, fields: Vec<(String, FieldType)>, required: Vec<String>) -> Self {
        for (name, field_type) in fields {
            self.fields.insert(name, field_type);
        }
        self.required = required;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_extractor() -> PydanticExtractor {
        PydanticExtractor::new().unwrap()
    }

    #[test]
    fn test_simple_model() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class User(BaseModel):
    name: str
    email: str
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let user = &schemas[0];
        assert_eq!(user.name, "User");
        assert_eq!(user.fields.len(), 2);
        assert!(user.fields.contains_key("name"));
        assert!(user.fields.contains_key("email"));
        assert_eq!(user.required.len(), 2);
        assert!(user.required.contains(&"name".to_string()));
        assert!(user.required.contains(&"email".to_string()));
    }

    #[test]
    fn test_model_with_optional_fields() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel
from typing import Optional

class UserCreate(BaseModel):
    name: str
    email: str
    age: int | None = None
    bio: Optional[str] = None
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let user = &schemas[0];
        assert_eq!(user.name, "UserCreate");
        assert_eq!(user.fields.len(), 4);

        // Check required fields
        assert!(user.required.contains(&"name".to_string()));
        assert!(user.required.contains(&"email".to_string()));

        // Check optional fields are not in required
        assert!(!user.required.contains(&"age".to_string()));
        assert!(!user.required.contains(&"bio".to_string()));

        // Verify field types
        assert!(user.fields.get("age").unwrap().is_optional);
        assert!(user.fields.get("bio").unwrap().is_optional);
    }

    #[test]
    fn test_model_with_field_function() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel, Field
from decimal import Decimal

class PaymentRequest(BaseModel):
    amount: Decimal = Field(..., gt=0)
    currency: str = Field(default="USD")
    description: str = Field(default=None)
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let payment = &schemas[0];
        assert_eq!(payment.name, "PaymentRequest");
        assert_eq!(payment.fields.len(), 3);

        // Field(...) is required
        assert!(payment.required.contains(&"amount".to_string()));

        // Field(default=...) is optional
        assert!(!payment.required.contains(&"currency".to_string()));
        assert!(!payment.required.contains(&"description".to_string()));
    }

    #[test]
    fn test_model_with_defaults() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class Config(BaseModel):
    debug: bool = False
    port: int = 8080
    host: str
"#;

        let schemas = extractor.extract_schemas(source, "config.py");
        assert_eq!(schemas.len(), 1);

        let config = &schemas[0];
        assert_eq!(config.name, "Config");

        // host is required (no default)
        assert!(config.required.contains(&"host".to_string()));

        // debug and port have defaults, so not required
        assert!(!config.required.contains(&"debug".to_string()));
        assert!(!config.required.contains(&"port".to_string()));
    }

    #[test]
    fn test_base_settings() {
        let extractor = create_extractor();
        let source = r#"
from pydantic_settings import BaseSettings

class AppSettings(BaseSettings):
    database_url: str
    secret_key: str
    debug: bool = False
"#;

        let schemas = extractor.extract_schemas(source, "settings.py");
        assert_eq!(schemas.len(), 1);

        let settings = &schemas[0];
        assert_eq!(settings.name, "AppSettings");
        assert_eq!(settings.fields.len(), 3);
    }

    #[test]
    fn test_multiple_models() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class UserBase(BaseModel):
    name: str
    email: str

class UserCreate(BaseModel):
    name: str
    email: str
    password: str

class UserResponse(BaseModel):
    id: int
    name: str
    email: str
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 3);

        let names: Vec<&str> = schemas.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"UserBase"));
        assert!(names.contains(&"UserCreate"));
        assert!(names.contains(&"UserResponse"));
    }

    #[test]
    fn test_nested_types() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel
from typing import List, Dict

class Order(BaseModel):
    id: int
    items: List[str]
    metadata: Dict[str, Any]
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let order = &schemas[0];
        assert_eq!(order.fields.get("items").unwrap().type_name, "List[str]");
        assert_eq!(
            order.fields.get("metadata").unwrap().type_name,
            "Dict[str, Any]"
        );
    }

    #[test]
    fn test_find_model_by_name() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class User(BaseModel):
    name: str

class Post(BaseModel):
    title: str
"#;

        let schemas = extractor.extract_schemas(source, "models.py");

        let user_ref = extractor.find_model_by_name(&schemas, "User", "app.models");
        assert!(user_ref.is_some());

        let user_ref = user_ref.unwrap();
        assert_eq!(user_ref.name, "User");
        assert_eq!(user_ref.module_path, "app.models");
        assert_eq!(user_ref.schema.name, "User");

        let not_found = extractor.find_model_by_name(&schemas, "NotExists", "app.models");
        assert!(not_found.is_none());
    }

    #[test]
    fn test_non_pydantic_class_ignored() {
        let extractor = create_extractor();
        let source = r#"
class RegularClass:
    def __init__(self):
        pass

class AnotherClass(SomeOtherBase):
    value: int
"#;

        let schemas = extractor.extract_schemas(source, "classes.py");
        assert_eq!(schemas.len(), 0);
    }

    #[test]
    fn test_source_location() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class User(BaseModel):
    name: str
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let location = schemas[0].source_location.as_ref().unwrap();
        assert_eq!(location.file_path, "models.py");
        assert_eq!(location.line, 4); // Line 4 where class definition starts
    }

    #[test]
    fn test_private_fields_ignored() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class User(BaseModel):
    name: str
    _private: str = "internal"
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let user = &schemas[0];
        assert_eq!(user.fields.len(), 1);
        assert!(user.fields.contains_key("name"));
        assert!(!user.fields.contains_key("_private"));
    }

    #[test]
    fn test_config_class_ignored() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class User(BaseModel):
    name: str

    class Config:
        from_attributes = True
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let user = &schemas[0];
        // Config should not be treated as a field
        assert!(!user.fields.contains_key("Config"));
    }

    #[test]
    fn test_sqlmodel() {
        let extractor = create_extractor();
        let source = r#"
from sqlmodel import SQLModel, Field

class Hero(SQLModel, table=True):
    id: int = Field(default=None, primary_key=True)
    name: str
    secret_name: str
    age: int | None = None
"#;

        let schemas = extractor.extract_schemas(source, "models.py");
        assert_eq!(schemas.len(), 1);

        let hero = &schemas[0];
        assert_eq!(hero.name, "Hero");
        assert!(hero.fields.contains_key("name"));
    }

    #[test]
    fn test_find_models_where() {
        let extractor = create_extractor();
        let source = r#"
from pydantic import BaseModel

class UserCreate(BaseModel):
    name: str
    email: str
    password: str

class UserResponse(BaseModel):
    id: int
    name: str

class Post(BaseModel):
    title: str
"#;

        let schemas = extractor.extract_schemas(source, "models.py");

        // Find models with "User" in name
        let user_models = extractor.find_models_where(&schemas, |s| s.name.contains("User"));
        assert_eq!(user_models.len(), 2);

        // Find models with password field
        let with_password =
            extractor.find_models_where(&schemas, |s| s.fields.contains_key("password"));
        assert_eq!(with_password.len(), 1);
        assert_eq!(with_password[0].name, "UserCreate");
    }
}
