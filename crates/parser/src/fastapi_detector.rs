//! FastAPI Endpoint Detector
//!
//! Detects FastAPI/Starlette route handlers from Python source code using tree-sitter.
//! Extracts HTTP method, path, request/response models, and handler metadata.
//!
//! # Supported Patterns
//! - `@app.get("/path")`
//! - `@router.post("/path", response_model=Model)`
//! - `@app.put("/path/{param}")`
//!
//! # Example
//! ```ignore
//! use code_grapher_parser::fastapi_detector::FastApiDetector;
//!
//! let detector = FastApiDetector::new()?;
//! let endpoints = detector.detect_endpoints(source, "routes.py");
//! ```

use code_grapher_core::{DetectedHttpEndpoint, HttpMethod, JsonSchema, PydanticModelRef};
use lazy_static::lazy_static;
use regex::Regex;
use std::collections::HashSet;
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser};

/// Known standard/primitive types to exclude from request model detection.
const PRIMITIVE_TYPES: &[&str] = &[
    "str",
    "int",
    "float",
    "bool",
    "bytes",
    "None",
    "Any",
    "UUID",
    "uuid",
    "Path",
    "Query",
    "Header",
    "Cookie",
    "Body",
    "Form",
    "File",
    "UploadFile",
    "Request",
    "Response",
    "BackgroundTasks",
    "WebSocket",
    "HTTPException",
];

lazy_static! {
    /// Regex for path parameters: `{param_name}` or `{param_name:path}`
    static ref PATH_PARAM_REGEX: Regex = Regex::new(r"\{([a-zA-Z_][a-zA-Z0-9_]*)(?::[^}]*)?\}").expect("valid regex");
}

/// Error type for FastAPI endpoint detection.
#[derive(Debug, thiserror::Error)]
pub enum FastApiDetectorError {
    /// Failed to initialize tree-sitter parser.
    #[error("failed to initialize parser: {0}")]
    ParserInit(String),

    /// Failed to parse source code.
    #[error("failed to parse source: {0}")]
    ParseFailed(String),

    /// Lock error on parser mutex.
    #[error("parser lock error: {0}")]
    LockError(String),
}

/// Result type alias for FastAPI detector operations.
pub type Result<T> = std::result::Result<T, FastApiDetectorError>;

/// FastAPI Endpoint Detector.
///
/// Uses tree-sitter to parse Python source code and detect
/// FastAPI/Starlette route handlers.
///
/// # Thread Safety
/// The detector uses internal locking and can be safely shared between threads.
pub struct FastApiDetector {
    /// Tree-sitter parser with Python language.
    parser: Mutex<TSParser>,
}

impl FastApiDetector {
    /// Create a new FastAPI endpoint detector.
    ///
    /// # Errors
    /// Returns an error if tree-sitter initialization fails.
    ///
    /// # Example
    /// ```ignore
    /// let detector = FastApiDetector::new()?;
    /// ```
    pub fn new() -> Result<Self> {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .map_err(|e| FastApiDetectorError::ParserInit(e.to_string()))?;

        Ok(Self {
            parser: Mutex::new(parser),
        })
    }

    /// Detect all FastAPI endpoints in source code.
    ///
    /// Parses the source and finds all decorated functions that match
    /// FastAPI route patterns (`@app.get`, `@router.post`, etc.).
    ///
    /// # Arguments
    /// * `source` - Python source code to parse
    /// * `file_path` - Path to the source file (for location info)
    ///
    /// # Returns
    /// A vector of detected `DetectedHttpEndpoint` objects.
    ///
    /// # Example
    /// ```ignore
    /// let source = r#"
    /// @app.post("/users")
    /// async def create_user(user: UserCreate) -> UserResponse:
    ///     pass
    /// "#;
    /// let endpoints = detector.detect_endpoints(source, "routes.py");
    /// ```
    pub fn detect_endpoints(&self, source: &str, file_path: &str) -> Vec<DetectedHttpEndpoint> {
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

        let mut endpoints = Vec::new();
        self.find_decorated_functions(root, source_bytes, file_path, &mut endpoints);

        endpoints
    }

    /// Detect endpoints with detailed error reporting.
    ///
    /// Similar to `detect_endpoints` but returns a `Result` with error details.
    ///
    /// # Errors
    /// Returns an error if parsing fails or the parser lock cannot be acquired.
    pub fn detect_endpoints_checked(
        &self,
        source: &str,
        file_path: &str,
    ) -> Result<Vec<DetectedHttpEndpoint>> {
        let tree = {
            let mut parser = self
                .parser
                .lock()
                .map_err(|e| FastApiDetectorError::LockError(e.to_string()))?;
            parser.parse(source, None).ok_or_else(|| {
                FastApiDetectorError::ParseFailed(format!("failed to parse: {}", file_path))
            })?
        };

        let root = tree.root_node();
        let source_bytes = source.as_bytes();

        let mut endpoints = Vec::new();
        self.find_decorated_functions(root, source_bytes, file_path, &mut endpoints);

        Ok(endpoints)
    }

    /// Normalize path parameters to canonical form.
    ///
    /// Replaces specific parameter names with generic `{param}` placeholders
    /// for consistent matching between providers and consumers.
    ///
    /// # Arguments
    /// * `path` - The route path to normalize
    ///
    /// # Returns
    /// Normalized path with `{param}` placeholders.
    ///
    /// # Example
    /// ```ignore
    /// assert_eq!(
    ///     FastApiDetector::normalize_path_pattern("/users/{user_id}"),
    ///     "/users/{param}"
    /// );
    /// assert_eq!(
    ///     FastApiDetector::normalize_path_pattern("/orders/{order_id}/items/{item_id}"),
    ///     "/orders/{param}/items/{param}"
    /// );
    /// ```
    #[must_use]
    pub fn normalize_path_pattern(path: &str) -> String {
        PATH_PARAM_REGEX.replace_all(path, "{param}").to_string()
    }

    /// Extract path parameter names from a path.
    ///
    /// # Arguments
    /// * `path` - The route path to extract parameters from
    ///
    /// # Returns
    /// Set of parameter names found in the path.
    #[must_use]
    pub fn extract_path_params(path: &str) -> HashSet<String> {
        PATH_PARAM_REGEX
            .captures_iter(path)
            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
            .collect()
    }

    /// Recursively find decorated function definitions.
    fn find_decorated_functions(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
        endpoints: &mut Vec<DetectedHttpEndpoint>,
    ) {
        if node.kind() == "decorated_definition" {
            if let Some(endpoint) = self.extract_endpoint(node, source, file_path) {
                endpoints.push(endpoint);
            }
        }

        // Recursively process children
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                self.find_decorated_functions(cursor.node(), source, file_path, endpoints);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
    }

    /// Extract endpoint information from a decorated function definition.
    fn extract_endpoint(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
    ) -> Option<DetectedHttpEndpoint> {
        // Find decorator with HTTP method
        let (method, path, response_model_kwarg) = self.find_http_decorator(node, source)?;

        // Find function definition
        let func_def = self.find_function_definition(node)?;

        // Get function name
        let handler_name = self.get_function_name(func_def, source)?;

        // Get line number
        let line_number = func_def.start_position().row + 1;

        // Extract path parameters for filtering
        let path_params = Self::extract_path_params(&path);

        // Extract request model from function parameters
        let request_model = self.extract_request_model(func_def, source, &path_params);

        // Extract response model from return type or response_model kwarg
        let response_model =
            self.extract_response_model(func_def, source, response_model_kwarg.as_deref());

        // Extract docstring
        let docstring = self.extract_docstring(func_def, source);

        Some(DetectedHttpEndpoint {
            method,
            path,
            handler_node_id: uuid::Uuid::new_v4(),
            handler_name,
            file_path: file_path.to_string(),
            line_number,
            request_model,
            response_model,
            docstring,
        })
    }

    /// Find HTTP method decorator and extract method, path, and response_model.
    fn find_http_decorator(
        &self,
        node: Node,
        source: &[u8],
    ) -> Option<(HttpMethod, String, Option<String>)> {
        let mut cursor = node.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            if child.kind() == "decorator" {
                if let Some(result) = self.parse_decorator(child, source) {
                    return Some(result);
                }
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Parse a decorator node for HTTP method information.
    fn parse_decorator(
        &self,
        decorator: Node,
        source: &[u8],
    ) -> Option<(HttpMethod, String, Option<String>)> {
        // Look for call expression: @router.get("/path")
        let mut cursor = decorator.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            if child.kind() == "call" {
                return self.parse_decorator_call(child, source);
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Parse a decorator call expression.
    fn parse_decorator_call(
        &self,
        call: Node,
        source: &[u8],
    ) -> Option<(HttpMethod, String, Option<String>)> {
        let function = call.child_by_field_name("function")?;

        // Check if it's an attribute access: router.get
        if function.kind() != "attribute" {
            return None;
        }

        // Get the method name (get, post, put, etc.)
        let method_name = self.get_attribute_name(function, source)?;
        let http_method = HttpMethod::parse(&method_name)?;

        // Get arguments
        let arguments = call.child_by_field_name("arguments")?;

        // Extract path (first positional argument)
        let path = self.extract_path_argument(arguments, source)?;

        // Extract response_model kwarg if present
        let response_model_kwarg = self.extract_response_model_kwarg(arguments, source);

        Some((http_method, path, response_model_kwarg))
    }

    /// Get the attribute name from an attribute node (e.g., "get" from "router.get").
    fn get_attribute_name(&self, attribute: Node, source: &[u8]) -> Option<String> {
        let mut cursor = attribute.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        // Find the attribute (method name), which is the last identifier
        let mut attr_name = None;
        loop {
            let child = cursor.node();
            if child.kind() == "identifier" {
                if let Ok(text) = child.utf8_text(source) {
                    attr_name = Some(text.to_string());
                }
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        attr_name
    }

    /// Extract the path argument from decorator arguments.
    fn extract_path_argument(&self, arguments: Node, source: &[u8]) -> Option<String> {
        let mut cursor = arguments.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            // Look for string literal (first positional argument)
            if child.kind() == "string" {
                return self.extract_string_value(child, source);
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Extract response_model kwarg value.
    fn extract_response_model_kwarg(&self, arguments: Node, source: &[u8]) -> Option<String> {
        let mut cursor = arguments.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            if child.kind() == "keyword_argument" {
                if let Some((name, value)) = self.parse_keyword_argument(child, source) {
                    if name == "response_model" {
                        return Some(value);
                    }
                }
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Parse a keyword argument node.
    fn parse_keyword_argument(&self, node: Node, source: &[u8]) -> Option<(String, String)> {
        let name_node = node.child_by_field_name("name")?;
        let value_node = node.child_by_field_name("value")?;

        let name = name_node.utf8_text(source).ok()?.to_string();
        let value = value_node.utf8_text(source).ok()?.to_string();

        Some((name, value))
    }

    /// Extract string value from a string node (removing quotes).
    fn extract_string_value(&self, node: Node, source: &[u8]) -> Option<String> {
        let text = node.utf8_text(source).ok()?;
        // Remove quotes (single, double, or triple)
        let trimmed = text
            .trim_start_matches("\"\"\"")
            .trim_start_matches("'''")
            .trim_start_matches('"')
            .trim_start_matches('\'')
            .trim_start_matches("f\"")
            .trim_start_matches("f'")
            .trim_end_matches("\"\"\"")
            .trim_end_matches("'''")
            .trim_end_matches('"')
            .trim_end_matches('\'');
        Some(trimmed.to_string())
    }

    /// Find the function definition within a decorated definition.
    fn find_function_definition<'a>(&self, node: Node<'a>) -> Option<Node<'a>> {
        let mut cursor = node.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            if child.kind() == "function_definition" {
                return Some(child);
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Get the function name from a function definition.
    fn get_function_name(&self, func_def: Node, source: &[u8]) -> Option<String> {
        let name_node = func_def.child_by_field_name("name")?;
        name_node.utf8_text(source).ok().map(|s| s.to_string())
    }

    /// Extract request model from function parameters.
    ///
    /// Logic:
    /// 1. Find typed parameters in function
    /// 2. Exclude path parameters (those in path: `{user_id}` -> `user_id`)
    /// 3. Exclude `Depends()` parameters
    /// 4. Exclude standard types (str, int, bool, UUID, etc.)
    /// 5. First remaining Pydantic type is request_model
    fn extract_request_model(
        &self,
        func_def: Node,
        source: &[u8],
        path_params: &HashSet<String>,
    ) -> Option<PydanticModelRef> {
        let parameters = func_def.child_by_field_name("parameters")?;

        let mut cursor = parameters.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            if child.kind() == "typed_parameter" || child.kind() == "typed_default_parameter" {
                if let Some(model_ref) =
                    self.check_parameter_for_request_model(child, source, path_params)
                {
                    return Some(model_ref);
                }
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Check a single parameter for being a request model.
    fn check_parameter_for_request_model(
        &self,
        param: Node,
        source: &[u8],
        path_params: &HashSet<String>,
    ) -> Option<PydanticModelRef> {
        // Try to get name and type - tree-sitter-python structure varies
        // For typed_parameter: identifier, ":", type
        // For default_parameter with type: identifier, ":", type, "=", value
        let (param_name, type_name) = self.extract_param_name_and_type(param, source)?;

        // Skip if it's a path parameter
        if path_params.contains(&param_name) {
            return None;
        }

        // Skip 'self' and 'cls'
        if param_name == "self" || param_name == "cls" {
            return None;
        }

        // Skip primitive types
        if self.is_primitive_type(&type_name) {
            return None;
        }

        // Check for Depends() in default value
        if self.has_depends_default(param, source) {
            return None;
        }

        // This looks like a request model
        Some(PydanticModelRef::new(
            type_name.clone(),
            String::new(), // Module path unknown at this stage
            JsonSchema::new(type_name),
        ))
    }

    /// Extract parameter name and type from a typed parameter node.
    ///
    /// tree-sitter-python structures for parameters:
    /// - typed_parameter: (identifier) ":" (type)
    /// - default_parameter: (identifier) "=" (value)
    /// - typed_default_parameter: (identifier) ":" (type) "=" (value)
    fn extract_param_name_and_type(&self, param: Node, source: &[u8]) -> Option<(String, String)> {
        let mut name: Option<String> = None;
        let mut type_str: Option<String> = None;

        let mut cursor = param.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            match child.kind() {
                "identifier" if name.is_none() => {
                    name = child.utf8_text(source).ok().map(|s| s.to_string());
                }
                "type" => {
                    type_str = child.utf8_text(source).ok().map(|s| s.to_string());
                }
                _ => {}
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        match (name, type_str) {
            (Some(n), Some(t)) => Some((n, t)),
            _ => None,
        }
    }

    /// Check if parameter has Depends() as default value.
    fn has_depends_default(&self, param: Node, source: &[u8]) -> bool {
        let mut cursor = param.walk();
        if !cursor.goto_first_child() {
            return false;
        }

        // Look for "=" followed by a call to Depends
        let mut found_equals = false;
        loop {
            let child = cursor.node();
            if child.kind() == "=" {
                found_equals = true;
            } else if found_equals && child.kind() == "call" {
                return self.is_depends_call(child, source);
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        false
    }

    /// Check if a type is a primitive/standard type.
    fn is_primitive_type(&self, type_name: &str) -> bool {
        // Handle Optional[T], List[T], etc.
        let base_type = type_name
            .split('[')
            .next()
            .unwrap_or(type_name)
            .split('|')
            .next()
            .unwrap_or(type_name)
            .trim();

        PRIMITIVE_TYPES.contains(&base_type)
    }

    /// Check if a value node is a Depends() call.
    fn is_depends_call(&self, value: Node, source: &[u8]) -> bool {
        if value.kind() == "call" {
            if let Some(function) = value.child_by_field_name("function") {
                if let Ok(func_name) = function.utf8_text(source) {
                    return func_name == "Depends" || func_name.ends_with(".Depends");
                }
            }
        }
        false
    }

    /// Extract response model from return type annotation or response_model kwarg.
    fn extract_response_model(
        &self,
        func_def: Node,
        source: &[u8],
        response_model_kwarg: Option<&str>,
    ) -> Option<PydanticModelRef> {
        // First check response_model kwarg
        if let Some(model_name) = response_model_kwarg {
            if !self.is_primitive_type(model_name) {
                return Some(PydanticModelRef::new(
                    model_name.to_string(),
                    String::new(),
                    JsonSchema::new(model_name),
                ));
            }
        }

        // Fall back to return type annotation
        let return_type = func_def.child_by_field_name("return_type")?;
        let type_name = return_type.utf8_text(source).ok()?.to_string();

        // Skip primitive types and None
        if self.is_primitive_type(&type_name) || type_name == "None" {
            return None;
        }

        Some(PydanticModelRef::new(
            type_name.clone(),
            String::new(),
            JsonSchema::new(type_name),
        ))
    }

    /// Extract docstring from function body.
    fn extract_docstring(&self, func_def: Node, source: &[u8]) -> Option<String> {
        let body = func_def.child_by_field_name("body")?;

        let mut cursor = body.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        // First statement might be docstring
        let first_stmt = cursor.node();
        if first_stmt.kind() == "expression_statement" {
            let mut stmt_cursor = first_stmt.walk();
            if stmt_cursor.goto_first_child() {
                let expr = stmt_cursor.node();
                if expr.kind() == "string" {
                    return self.extract_string_value(expr, source);
                }
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_detector() -> FastApiDetector {
        FastApiDetector::new().expect("failed to create detector")
    }

    #[test]
    fn test_basic_endpoint() {
        let detector = create_detector();
        let source = r#"
from fastapi import FastAPI

app = FastAPI()

@app.post("/users")
async def create_user(user: UserCreate) -> UserResponse:
    """Creates a new user account"""
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        let endpoint = &endpoints[0];
        assert_eq!(endpoint.method, HttpMethod::Post);
        assert_eq!(endpoint.path, "/users");
        assert_eq!(endpoint.handler_name, "create_user");
        assert_eq!(endpoint.file_path, "routes.py");

        // Check request model
        assert!(endpoint.request_model.is_some());
        let req_model = endpoint.request_model.as_ref().unwrap();
        assert_eq!(req_model.name, "UserCreate");

        // Check response model
        assert!(endpoint.response_model.is_some());
        let resp_model = endpoint.response_model.as_ref().unwrap();
        assert_eq!(resp_model.name, "UserResponse");

        // Check docstring
        assert_eq!(
            endpoint.docstring.as_deref(),
            Some("Creates a new user account")
        );
    }

    #[test]
    fn test_endpoint_with_response_model_kwarg() {
        let detector = create_detector();
        let source = r#"
@app.get("/users/{user_id}", response_model=UserResponse)
async def get_user(user_id: UUID) -> UserResponse:
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        let endpoint = &endpoints[0];
        assert_eq!(endpoint.method, HttpMethod::Get);
        assert_eq!(endpoint.path, "/users/{user_id}");
        assert_eq!(endpoint.handler_name, "get_user");

        // UUID should be excluded from request model (primitive type)
        assert!(endpoint.request_model.is_none());

        // response_model kwarg takes precedence
        assert!(endpoint.response_model.is_some());
        assert_eq!(
            endpoint.response_model.as_ref().unwrap().name,
            "UserResponse"
        );
    }

    #[test]
    fn test_router_endpoint() {
        let detector = create_detector();
        let source = r#"
from fastapi import APIRouter, Depends

router = APIRouter()

@router.post("/orders")
async def create_order(order: OrderCreate, user: User = Depends(get_current_user)):
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "orders.py");
        assert_eq!(endpoints.len(), 1);

        let endpoint = &endpoints[0];
        assert_eq!(endpoint.method, HttpMethod::Post);
        assert_eq!(endpoint.path, "/orders");

        // OrderCreate is request model, User with Depends should be excluded
        assert!(endpoint.request_model.is_some());
        assert_eq!(endpoint.request_model.as_ref().unwrap().name, "OrderCreate");
    }

    #[test]
    fn test_multiple_path_parameters() {
        let detector = create_detector();
        let source = r#"
@app.put("/orders/{order_id}/items/{item_id}")
async def update_item(order_id: UUID, item_id: UUID, item: ItemUpdate):
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        let endpoint = &endpoints[0];
        assert_eq!(endpoint.method, HttpMethod::Put);
        assert_eq!(endpoint.path, "/orders/{order_id}/items/{item_id}");

        // Path params (order_id, item_id) should be excluded
        // Only ItemUpdate should be detected as request model
        assert!(endpoint.request_model.is_some());
        assert_eq!(endpoint.request_model.as_ref().unwrap().name, "ItemUpdate");
    }

    #[test]
    fn test_normalize_path_pattern() {
        assert_eq!(
            FastApiDetector::normalize_path_pattern("/users/{user_id}"),
            "/users/{param}"
        );
        assert_eq!(
            FastApiDetector::normalize_path_pattern("/orders/{order_id}/items/{item_id}"),
            "/orders/{param}/items/{param}"
        );
        assert_eq!(
            FastApiDetector::normalize_path_pattern("/files/{file_path:path}"),
            "/files/{param}"
        );
        assert_eq!(FastApiDetector::normalize_path_pattern("/users"), "/users");
    }

    #[test]
    fn test_extract_path_params() {
        let params = FastApiDetector::extract_path_params("/users/{user_id}/posts/{post_id}");
        assert_eq!(params.len(), 2);
        assert!(params.contains("user_id"));
        assert!(params.contains("post_id"));

        let params = FastApiDetector::extract_path_params("/users");
        assert!(params.is_empty());
    }

    #[test]
    fn test_all_http_methods() {
        let detector = create_detector();
        let source = r#"
@app.get("/resource")
async def get_resource():
    pass

@app.post("/resource")
async def create_resource():
    pass

@app.put("/resource/{id}")
async def update_resource(id: int):
    pass

@app.patch("/resource/{id}")
async def patch_resource(id: int):
    pass

@app.delete("/resource/{id}")
async def delete_resource(id: int):
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 5);

        let methods: Vec<HttpMethod> = endpoints.iter().map(|e| e.method).collect();
        assert!(methods.contains(&HttpMethod::Get));
        assert!(methods.contains(&HttpMethod::Post));
        assert!(methods.contains(&HttpMethod::Put));
        assert!(methods.contains(&HttpMethod::Patch));
        assert!(methods.contains(&HttpMethod::Delete));
    }

    #[test]
    fn test_no_decorators_no_endpoints() {
        let detector = create_detector();
        let source = r#"
async def regular_function(data: SomeModel):
    pass

class RegularClass:
    def method(self):
        pass
"#;

        let endpoints = detector.detect_endpoints(source, "utils.py");
        assert!(endpoints.is_empty());
    }

    #[test]
    fn test_non_http_decorator_ignored() {
        let detector = create_detector();
        let source = r#"
@some_decorator
async def decorated_function():
    pass

@app.on_event("startup")
async def startup():
    pass

@app.middleware("http")
async def middleware(request, call_next):
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "app.py");
        assert!(endpoints.is_empty());
    }

    #[test]
    fn test_primitive_types_excluded() {
        let detector = create_detector();
        let source = r#"
@app.get("/items")
async def get_items(
    skip: int = 0,
    limit: int = 100,
    search: str = None,
    active: bool = True,
    request: Request = None,
):
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        // No request model since all params are primitive types
        assert!(endpoints[0].request_model.is_none());
    }

    #[test]
    fn test_line_number() {
        let detector = create_detector();
        let source = r#"
# Comment line 1
# Comment line 2

@app.get("/test")
async def test_handler():
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        // Function definition is on line 6
        assert_eq!(endpoints[0].line_number, 6);
    }

    #[test]
    fn test_detect_endpoints_checked_error() {
        let detector = create_detector();
        let result = detector.detect_endpoints_checked("valid code", "test.py");
        assert!(result.is_ok());
    }

    #[test]
    fn test_sync_function() {
        let detector = create_detector();
        let source = r#"
@app.get("/sync")
def sync_handler(data: InputModel) -> OutputModel:
    return OutputModel()
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        let endpoint = &endpoints[0];
        assert_eq!(endpoint.handler_name, "sync_handler");
        assert!(endpoint.request_model.is_some());
        assert!(endpoint.response_model.is_some());
    }

    #[test]
    fn test_optional_type_annotation() {
        let detector = create_detector();
        let source = r#"
@app.post("/items")
async def create_item(item: Optional[ItemCreate]) -> ItemResponse:
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        // Optional[ItemCreate] should still be detected
        assert!(endpoints[0].request_model.is_some());
        assert_eq!(
            endpoints[0].request_model.as_ref().unwrap().name,
            "Optional[ItemCreate]"
        );
    }

    #[test]
    fn test_list_response_model() {
        let detector = create_detector();
        let source = r#"
@app.get("/users", response_model=List[UserResponse])
async def list_users():
    pass
"#;

        let endpoints = detector.detect_endpoints(source, "routes.py");
        assert_eq!(endpoints.len(), 1);

        assert!(endpoints[0].response_model.is_some());
        assert_eq!(
            endpoints[0].response_model.as_ref().unwrap().name,
            "List[UserResponse]"
        );
    }
}
