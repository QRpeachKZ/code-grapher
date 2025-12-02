//! HTTP Client Call Detector
//!
//! Detects HTTP client calls (httpx, requests, aiohttp) from Python source code
//! using tree-sitter. Extracts HTTP method, URL pattern, and request metadata.
//!
//! # Supported Libraries
//! - `httpx` (sync and async)
//! - `requests`
//! - `aiohttp` (ClientSession)
//!
//! # Supported Patterns
//! - Direct calls: `httpx.post("/users", json=data)`
//! - Client calls: `client.get(f"/users/{user_id}")`
//! - Async calls: `await client.post("/orders")`
//!
//! # Example
//! ```ignore
//! use code_grapher_parser::httpx_detector::HttpxDetector;
//!
//! let detector = HttpxDetector::new()?;
//! let calls = detector.detect_calls(source, "client.py");
//! ```

use code_grapher_core::{DetectedHttpCall, HttpMethod, JsonSchema, PydanticModelRef};
use lazy_static::lazy_static;
use regex::Regex;
use std::collections::HashSet;
use std::sync::Mutex;
use tree_sitter::{Node, Parser as TSParser};

/// Known HTTP client module names.
const HTTP_CLIENT_MODULES: &[&str] = &["httpx", "requests", "aiohttp"];

/// Known HTTP client variable patterns (common naming conventions).
const HTTP_CLIENT_PATTERNS: &[&str] = &[
    "client",
    "http_client",
    "session",
    "http",
    "api_client",
    "service_client",
];

lazy_static! {
    /// Regex for extracting path from full URLs.
    /// Matches: http(s)://host:port/path or just /path
    static ref URL_PATH_REGEX: Regex = Regex::new(
        r"^(?:https?://[^/]+)?(/[^?#]*)"
    ).expect("valid regex");

    /// Regex for f-string variable interpolation.
    /// Matches: {variable_name} or {expression}
    static ref FSTRING_VAR_REGEX: Regex = Regex::new(
        r"\{([^}:]+)(?::[^}]*)?\}"
    ).expect("valid regex");

    /// Regex for detecting base URL variables in f-strings.
    /// Matches: {BASE_URL} or {self.base_url} at the start
    static ref BASE_URL_VAR_REGEX: Regex = Regex::new(
        r"^\{([A-Z_][A-Z0-9_]*|self\.[a-z_][a-z0-9_]*)\}"
    ).expect("valid regex");
}

/// Error type for HTTP client detection.
#[derive(Debug, thiserror::Error)]
pub enum HttpxDetectorError {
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

/// Result type alias for HTTP client detector operations.
pub type Result<T> = std::result::Result<T, HttpxDetectorError>;

/// HTTP Client Call Detector.
///
/// Uses tree-sitter to parse Python source code and detect
/// HTTP client calls (httpx, requests, aiohttp).
///
/// # Thread Safety
/// The detector uses internal locking and can be safely shared between threads.
pub struct HttpxDetector {
    /// Tree-sitter parser with Python language.
    parser: Mutex<TSParser>,
    /// Known HTTP client variable names in current scope.
    known_clients: Mutex<HashSet<String>>,
}

impl HttpxDetector {
    /// Create a new HTTP client detector.
    ///
    /// # Errors
    /// Returns an error if tree-sitter initialization fails.
    ///
    /// # Example
    /// ```ignore
    /// let detector = HttpxDetector::new()?;
    /// ```
    pub fn new() -> Result<Self> {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .map_err(|e| HttpxDetectorError::ParserInit(e.to_string()))?;

        Ok(Self {
            parser: Mutex::new(parser),
            known_clients: Mutex::new(HashSet::new()),
        })
    }

    /// Detect all HTTP client calls in source code.
    ///
    /// Parses the source and finds all HTTP client method calls
    /// (get, post, put, patch, delete) from httpx, requests, or aiohttp.
    ///
    /// # Arguments
    /// * `source` - Python source code to parse
    /// * `file_path` - Path to the source file (for location info)
    ///
    /// # Returns
    /// A vector of detected `DetectedHttpCall` objects.
    ///
    /// # Example
    /// ```ignore
    /// let source = r#"
    /// async with httpx.AsyncClient() as client:
    ///     resp = await client.get("/users")
    /// "#;
    /// let calls = detector.detect_calls(source, "client.py");
    /// ```
    pub fn detect_calls(&self, source: &str, file_path: &str) -> Vec<DetectedHttpCall> {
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

        // Clear and repopulate known clients
        if let Ok(mut clients) = self.known_clients.lock() {
            clients.clear();
        }

        let root = tree.root_node();
        let source_bytes = source.as_bytes();

        // First pass: find client assignments
        self.find_client_assignments(root, source_bytes);

        // Second pass: find HTTP calls
        let mut calls = Vec::new();
        self.find_http_calls(root, source_bytes, file_path, &mut calls);

        calls
    }

    /// Detect calls with detailed error reporting.
    ///
    /// Similar to `detect_calls` but returns a `Result` with error details.
    ///
    /// # Errors
    /// Returns an error if parsing fails or the parser lock cannot be acquired.
    pub fn detect_calls_checked(
        &self,
        source: &str,
        file_path: &str,
    ) -> Result<Vec<DetectedHttpCall>> {
        let tree = {
            let mut parser = self
                .parser
                .lock()
                .map_err(|e| HttpxDetectorError::LockError(e.to_string()))?;
            parser.parse(source, None).ok_or_else(|| {
                HttpxDetectorError::ParseFailed(format!("failed to parse: {}", file_path))
            })?
        };

        // Clear and repopulate known clients
        if let Ok(mut clients) = self.known_clients.lock() {
            clients.clear();
        }

        let root = tree.root_node();
        let source_bytes = source.as_bytes();

        // First pass: find client assignments
        self.find_client_assignments(root, source_bytes);

        // Second pass: find HTTP calls
        let mut calls = Vec::new();
        self.find_http_calls(root, source_bytes, file_path, &mut calls);

        Ok(calls)
    }

    /// Find HTTP client variable assignments in the code.
    ///
    /// Detects patterns like:
    /// - `client = httpx.AsyncClient()`
    /// - `self.client = httpx.Client(base_url=...)`
    /// - `session = aiohttp.ClientSession()`
    fn find_client_assignments(&self, node: Node, source: &[u8]) {
        // Look for assignments
        if node.kind() == "assignment" {
            if let Some(client_name) = self.extract_client_assignment(node, source) {
                if let Ok(mut clients) = self.known_clients.lock() {
                    clients.insert(client_name);
                }
            }
        }

        // Look for with statements: `async with httpx.AsyncClient() as client:`
        if node.kind() == "with_clause" || node.kind() == "with_item" {
            if let Some(client_name) = self.extract_with_client(node, source) {
                if let Ok(mut clients) = self.known_clients.lock() {
                    clients.insert(client_name);
                }
            }
        }

        // Recursively process children
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                self.find_client_assignments(cursor.node(), source);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
    }

    /// Extract client variable name from an assignment.
    fn extract_client_assignment(&self, node: Node, source: &[u8]) -> Option<String> {
        let left = node.child_by_field_name("left")?;
        let right = node.child_by_field_name("right")?;

        // Check if right side is an HTTP client constructor
        if self.is_http_client_constructor(right, source) {
            // Get the variable name (could be simple identifier or attribute like self.client)
            return left.utf8_text(source).ok().map(|s| s.to_string());
        }

        None
    }

    /// Extract client variable from a with statement.
    fn extract_with_client(&self, node: Node, source: &[u8]) -> Option<String> {
        // Look for pattern: `with_item: (call) as (identifier)`
        let mut cursor = node.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        let mut found_client_constructor = false;
        let mut client_name: Option<String> = None;

        loop {
            let child = cursor.node();

            // Check if this is an HTTP client constructor call
            if child.kind() == "call" && self.is_http_client_constructor(child, source) {
                found_client_constructor = true;
            }

            // Look for the "as" alias
            if (child.kind() == "as_pattern" || child.kind() == "identifier")
                && found_client_constructor
            {
                // Get the alias name
                if child.kind() == "as_pattern" {
                    // as_pattern has alias as second child
                    if let Some(alias) = child.child_by_field_name("alias") {
                        client_name = alias.utf8_text(source).ok().map(|s| s.to_string());
                    }
                } else if child.kind() == "identifier" {
                    client_name = child.utf8_text(source).ok().map(|s| s.to_string());
                }
            }

            if !cursor.goto_next_sibling() {
                break;
            }
        }

        if found_client_constructor {
            client_name
        } else {
            None
        }
    }

    /// Check if a node is an HTTP client constructor call.
    fn is_http_client_constructor(&self, node: Node, source: &[u8]) -> bool {
        if node.kind() != "call" {
            return false;
        }

        let function = match node.child_by_field_name("function") {
            Some(f) => f,
            None => return false,
        };

        let func_text = match function.utf8_text(source) {
            Ok(t) => t,
            Err(_) => return false,
        };

        // Check for known HTTP client constructors
        let constructor_patterns = [
            "httpx.Client",
            "httpx.AsyncClient",
            "requests.Session",
            "aiohttp.ClientSession",
        ];

        constructor_patterns
            .iter()
            .any(|pattern| func_text.contains(pattern))
    }

    /// Recursively find HTTP client calls.
    fn find_http_calls(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
        calls: &mut Vec<DetectedHttpCall>,
    ) {
        // Check for await expressions wrapping calls - process await directly
        // to avoid double-counting when we later visit the child call node
        if node.kind() == "await" {
            let mut cursor = node.walk();
            if cursor.goto_first_child() {
                loop {
                    let child = cursor.node();
                    if child.kind() == "call" {
                        if let Some(call) = self.extract_http_call(child, source, file_path) {
                            calls.push(call);
                        }
                        // Skip recursing into children of await since we handled the call
                        return;
                    }
                    if !cursor.goto_next_sibling() {
                        break;
                    }
                }
            }
        }

        // Check for call expressions (non-await)
        if node.kind() == "call" {
            // Check if parent is await - if so, skip (already handled above)
            let is_awaited = node.parent().map(|p| p.kind() == "await").unwrap_or(false);

            if !is_awaited {
                if let Some(call) = self.extract_http_call(node, source, file_path) {
                    calls.push(call);
                }
            }
        }

        // Recursively process children
        let mut cursor = node.walk();
        if cursor.goto_first_child() {
            loop {
                self.find_http_calls(cursor.node(), source, file_path, calls);
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }
    }

    /// Extract HTTP call information from a call node.
    fn extract_http_call(
        &self,
        node: Node,
        source: &[u8],
        file_path: &str,
    ) -> Option<DetectedHttpCall> {
        let function = node.child_by_field_name("function")?;

        // Must be an attribute access: obj.method
        if function.kind() != "attribute" {
            return None;
        }

        // Get the method name (get, post, put, patch, delete)
        let method_name = self.get_attribute_method(function, source)?;
        let http_method = HttpMethod::parse(&method_name)?;

        // Get the object being called on
        let object = self.get_attribute_object(function, source)?;

        // Check if this is an HTTP client call
        if !self.is_http_client_object(&object, source) {
            return None;
        }

        // Get arguments
        let arguments = node.child_by_field_name("arguments")?;

        // Extract URL from first argument
        let (url_pattern, base_url_var) = self.extract_url_from_arguments(arguments, source)?;

        // Extract request model from json= kwarg
        let request_model = self.extract_request_model(arguments, source);

        // Get line number
        let line_number = node.start_position().row + 1;

        // Find enclosing function name
        let caller_name = self.find_enclosing_function(node, source);

        Some(DetectedHttpCall {
            method: http_method,
            url_pattern,
            caller_node_id: uuid::Uuid::new_v4(),
            caller_name: caller_name.unwrap_or_else(|| "<module>".to_string()),
            file_path: file_path.to_string(),
            line_number,
            request_model,
            base_url_var,
        })
    }

    /// Get the method name from an attribute node.
    fn get_attribute_method(&self, attribute: Node, source: &[u8]) -> Option<String> {
        let attr = attribute.child_by_field_name("attribute")?;
        attr.utf8_text(source).ok().map(|s| s.to_string())
    }

    /// Get the object from an attribute node.
    fn get_attribute_object(&self, attribute: Node, source: &[u8]) -> Option<String> {
        let obj = attribute.child_by_field_name("object")?;
        obj.utf8_text(source).ok().map(|s| s.to_string())
    }

    /// Check if an object is a known HTTP client.
    fn is_http_client_object(&self, object: &str, _source: &[u8]) -> bool {
        // Check if it's a known HTTP client module
        if HTTP_CLIENT_MODULES.contains(&object) {
            return true;
        }

        // Check if it matches common client variable patterns
        let object_lower = object.to_lowercase();
        for pattern in HTTP_CLIENT_PATTERNS {
            if object_lower.contains(pattern) {
                return true;
            }
        }

        // Check if it's a known client variable
        if let Ok(clients) = self.known_clients.lock() {
            if clients.contains(object) {
                return true;
            }
        }

        // Check for self.client patterns
        if let Some(attr) = object.strip_prefix("self.") {
            let attr_lower = attr.to_lowercase();
            for pattern in HTTP_CLIENT_PATTERNS {
                if attr_lower.contains(pattern) {
                    return true;
                }
            }
        }

        false
    }

    /// Extract URL pattern from call arguments.
    ///
    /// Returns (url_pattern, base_url_var).
    fn extract_url_from_arguments(
        &self,
        arguments: Node,
        source: &[u8],
    ) -> Option<(String, Option<String>)> {
        let mut cursor = arguments.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();

            // Look for first positional string argument (URL)
            match child.kind() {
                "string" => {
                    // Get raw text to check for f-string prefix
                    let raw_text = child.utf8_text(source).ok()?;
                    let is_fstring = raw_text.starts_with("f\"") || raw_text.starts_with("f'");

                    let url = self.extract_string_value(child, source)?;
                    if is_fstring {
                        let (pattern, base_var) = Self::extract_fstring_pattern(&url);
                        return Some((pattern, base_var));
                    } else {
                        let pattern = Self::extract_url_pattern(&url);
                        return Some((pattern, None));
                    }
                }
                // f-string: formatted_string or string with f prefix
                "concatenated_string" => {
                    // Try to extract from concatenated string
                    if let Some(url) = self.extract_concatenated_string(child, source) {
                        let (pattern, base_var) = Self::extract_fstring_pattern(&url);
                        return Some((pattern, base_var));
                    }
                }
                // Check for identifier that might be "url" kwarg
                "keyword_argument" => {
                    if let Some((name, value)) = self.parse_keyword_argument(child, source) {
                        if name == "url" {
                            let pattern = Self::extract_url_pattern(&value);
                            return Some((pattern, None));
                        }
                    }
                }
                _ => {
                    // Try to get text of any node as URL
                    if let Ok(text) = child.utf8_text(source) {
                        // Check if it looks like a string (starts with quote or f-string)
                        let trimmed = text.trim();
                        if trimmed.starts_with('"')
                            || trimmed.starts_with('\'')
                            || trimmed.starts_with("f\"")
                            || trimmed.starts_with("f'")
                        {
                            let url = self.clean_string_literal(trimmed);
                            let (pattern, base_var) = if trimmed.starts_with('f') {
                                Self::extract_fstring_pattern(&url)
                            } else {
                                (Self::extract_url_pattern(&url), None)
                            };
                            return Some((pattern, base_var));
                        }
                    }
                }
            }

            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Extract string value from a string node (removing quotes).
    fn extract_string_value(&self, node: Node, source: &[u8]) -> Option<String> {
        let text = node.utf8_text(source).ok()?;
        Some(self.clean_string_literal(text))
    }

    /// Clean a string literal by removing quotes and prefixes.
    fn clean_string_literal(&self, text: &str) -> String {
        text.trim_start_matches("f\"")
            .trim_start_matches("f'")
            .trim_start_matches("r\"")
            .trim_start_matches("r'")
            .trim_start_matches("\"\"\"")
            .trim_start_matches("'''")
            .trim_start_matches('"')
            .trim_start_matches('\'')
            .trim_end_matches("\"\"\"")
            .trim_end_matches("'''")
            .trim_end_matches('"')
            .trim_end_matches('\'')
            .to_string()
    }

    /// Extract content from a concatenated string.
    fn extract_concatenated_string(&self, node: Node, source: &[u8]) -> Option<String> {
        let mut result = String::new();
        let mut cursor = node.walk();

        if cursor.goto_first_child() {
            loop {
                let child = cursor.node();
                if child.kind() == "string" {
                    if let Some(part) = self.extract_string_value(child, source) {
                        result.push_str(&part);
                    }
                }
                if !cursor.goto_next_sibling() {
                    break;
                }
            }
        }

        if result.is_empty() {
            None
        } else {
            Some(result)
        }
    }

    /// Parse a keyword argument node.
    fn parse_keyword_argument(&self, node: Node, source: &[u8]) -> Option<(String, String)> {
        let name_node = node.child_by_field_name("name")?;
        let value_node = node.child_by_field_name("value")?;

        let name = name_node.utf8_text(source).ok()?.to_string();
        let value = value_node.utf8_text(source).ok()?.to_string();

        Some((name, self.clean_string_literal(&value)))
    }

    /// Extract URL pattern from a URL string.
    ///
    /// Logic:
    /// 1. If URL is a simple path "/users" - use as is
    /// 2. If URL is full URL "http://service/users" - extract path "/users"
    /// 3. If URL is entirely dynamic - return "{dynamic}"
    #[must_use]
    pub fn extract_url_pattern(url: &str) -> String {
        let url = url.trim();

        // If empty, return dynamic
        if url.is_empty() {
            return "{dynamic}".to_string();
        }

        // If it starts with a slash, it's already a path
        if url.starts_with('/') {
            return url.to_string();
        }

        // Try to extract path from full URL
        if let Some(caps) = URL_PATH_REGEX.captures(url) {
            if let Some(path) = caps.get(1) {
                return path.as_str().to_string();
            }
        }

        // If URL doesn't start with http and doesn't start with /,
        // it might be a variable - return as dynamic
        if !url.starts_with("http") {
            return "{dynamic}".to_string();
        }

        url.to_string()
    }

    /// Extract pattern from f-string URL.
    ///
    /// Returns (pattern, base_url_var).
    ///
    /// Logic:
    /// 1. Extract base URL variable if present at start
    /// 2. Replace interpolated variables with {param}
    /// 3. Keep static path parts
    #[must_use]
    pub fn extract_fstring_pattern(url: &str) -> (String, Option<String>) {
        let url = url.trim();

        // Check for base URL variable at start
        let base_url_var = BASE_URL_VAR_REGEX
            .captures(url)
            .and_then(|caps| caps.get(1))
            .map(|m| m.as_str().to_string());

        // Remove the base URL variable prefix if present
        let path_part = if base_url_var.is_some() {
            // Find the first / after the base URL variable
            if let Some(slash_pos) = url.find('/') {
                &url[slash_pos..]
            } else {
                // No path after base URL, return dynamic
                return ("{dynamic}".to_string(), base_url_var);
            }
        } else {
            url
        };

        // Replace all {variable} with {param}
        let normalized = FSTRING_VAR_REGEX.replace_all(path_part, "{param}");

        // Extract just the path if it's a full URL
        let pattern = Self::extract_url_pattern(&normalized);

        (pattern, base_url_var)
    }

    /// Normalize a URL path pattern.
    ///
    /// Replaces specific parameter names with generic `{param}` placeholders.
    #[must_use]
    pub fn normalize_path_pattern(path: &str) -> String {
        FSTRING_VAR_REGEX.replace_all(path, "{param}").to_string()
    }

    /// Extract request model from json= keyword argument.
    fn extract_request_model(&self, arguments: Node, source: &[u8]) -> Option<PydanticModelRef> {
        let mut cursor = arguments.walk();
        if !cursor.goto_first_child() {
            return None;
        }

        loop {
            let child = cursor.node();
            if child.kind() == "keyword_argument" {
                if let Some((name, value)) = self.parse_keyword_argument(child, source) {
                    if name == "json" {
                        // Try to extract model name from value
                        // Common patterns:
                        // - json=user_data.model_dump()
                        // - json=data.dict()
                        // - json={"field": value}
                        // - json=UserCreate(...)
                        if let Some(model_name) = self.extract_model_from_json_arg(&value) {
                            return Some(PydanticModelRef::new(
                                model_name.clone(),
                                String::new(),
                                JsonSchema::new(model_name),
                            ));
                        }
                    }
                }
            }
            if !cursor.goto_next_sibling() {
                break;
            }
        }

        None
    }

    /// Extract model name from json= argument value.
    fn extract_model_from_json_arg(&self, value: &str) -> Option<String> {
        let value = value.trim();

        // Pattern: ModelName(...) - constructor call
        if let Some(paren_pos) = value.find('(') {
            let potential_model = &value[..paren_pos];
            // Check if it looks like a class name (starts with uppercase)
            if potential_model
                .chars()
                .next()
                .is_some_and(|c| c.is_uppercase())
            {
                return Some(potential_model.to_string());
            }
        }

        // Pattern: variable.model_dump() or variable.dict()
        // Can't determine model name from this pattern
        if value.contains(".model_dump()") || value.contains(".dict()") {
            return None;
        }

        None
    }

    /// Find the enclosing function name for a node.
    fn find_enclosing_function(&self, node: Node, source: &[u8]) -> Option<String> {
        let mut current = node.parent();

        while let Some(parent) = current {
            if parent.kind() == "function_definition" {
                if let Some(name) = parent.child_by_field_name("name") {
                    return name.utf8_text(source).ok().map(|s| s.to_string());
                }
            }
            current = parent.parent();
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_detector() -> HttpxDetector {
        HttpxDetector::new().expect("failed to create detector")
    }

    #[test]
    fn test_direct_httpx_call() {
        let detector = create_detector();
        let source = r#"
import httpx

response = httpx.post("http://user-service/users", json=user_data)
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert_eq!(call.method, HttpMethod::Post);
        assert_eq!(call.url_pattern, "/users");
        assert_eq!(call.file_path, "client.py");
    }

    #[test]
    fn test_fstring_url() {
        let detector = create_detector();
        let source = r#"
USER_SERVICE = "http://user-service"

async def get_user(user_id: str):
    async with httpx.AsyncClient() as client:
        resp = await client.get(f"{USER_SERVICE}/users/{user_id}")
        return resp.json()
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert_eq!(call.method, HttpMethod::Get);
        assert_eq!(call.url_pattern, "/users/{param}");
        assert_eq!(call.base_url_var, Some("USER_SERVICE".to_string()));
        assert_eq!(call.caller_name, "get_user");
    }

    #[test]
    fn test_client_attribute() {
        let detector = create_detector();
        let source = r#"
class UserClient:
    def __init__(self):
        self.client = httpx.AsyncClient(base_url=USER_SERVICE_URL)

    async def get_user(self, user_id: str):
        resp = await self.client.get(f"/users/{user_id}")
        return resp.json()
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert_eq!(call.method, HttpMethod::Get);
        assert_eq!(call.url_pattern, "/users/{param}");
        assert_eq!(call.caller_name, "get_user");
    }

    #[test]
    fn test_requests_library() {
        let detector = create_detector();
        let source = r#"
import requests

resp = requests.post("https://api.example.com/orders", json=data)
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert_eq!(call.method, HttpMethod::Post);
        assert_eq!(call.url_pattern, "/orders");
    }

    #[test]
    fn test_all_http_methods() {
        let detector = create_detector();
        let source = r#"
import httpx

httpx.get("/resource")
httpx.post("/resource")
httpx.put("/resource/1")
httpx.patch("/resource/1")
httpx.delete("/resource/1")
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 5);

        let methods: Vec<HttpMethod> = calls.iter().map(|c| c.method).collect();
        assert!(methods.contains(&HttpMethod::Get));
        assert!(methods.contains(&HttpMethod::Post));
        assert!(methods.contains(&HttpMethod::Put));
        assert!(methods.contains(&HttpMethod::Patch));
        assert!(methods.contains(&HttpMethod::Delete));
    }

    #[test]
    fn test_extract_url_pattern_simple_path() {
        assert_eq!(HttpxDetector::extract_url_pattern("/users"), "/users");
        assert_eq!(
            HttpxDetector::extract_url_pattern("/users/123"),
            "/users/123"
        );
    }

    #[test]
    fn test_extract_url_pattern_full_url() {
        assert_eq!(
            HttpxDetector::extract_url_pattern("http://service/users"),
            "/users"
        );
        assert_eq!(
            HttpxDetector::extract_url_pattern("https://api.example.com/orders"),
            "/orders"
        );
        assert_eq!(
            HttpxDetector::extract_url_pattern("http://localhost:8080/api/v1/items"),
            "/api/v1/items"
        );
    }

    #[test]
    fn test_extract_fstring_pattern() {
        let (pattern, base_var) = HttpxDetector::extract_fstring_pattern("{BASE_URL}/users/{id}");
        assert_eq!(pattern, "/users/{param}");
        assert_eq!(base_var, Some("BASE_URL".to_string()));

        let (pattern, base_var) = HttpxDetector::extract_fstring_pattern("/users/{user_id}");
        assert_eq!(pattern, "/users/{param}");
        assert!(base_var.is_none());
    }

    #[test]
    fn test_no_http_calls() {
        let detector = create_detector();
        let source = r#"
def regular_function():
    result = some_object.get("key")
    return result
"#;

        let calls = detector.detect_calls(source, "utils.py");
        assert!(calls.is_empty());
    }

    #[test]
    fn test_async_with_client() {
        let detector = create_detector();
        let source = r#"
async def fetch_data():
    async with httpx.AsyncClient() as client:
        resp = await client.get("/data")
        return resp.json()
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert_eq!(call.method, HttpMethod::Get);
        assert_eq!(call.url_pattern, "/data");
        assert_eq!(call.caller_name, "fetch_data");
    }

    #[test]
    fn test_json_with_model_constructor() {
        let detector = create_detector();
        let source = r#"
import httpx

resp = httpx.post("/users", json=UserCreate(name="test"))
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);

        // Note: request_model extraction from constructor depends on parsing
        // This test verifies the call is detected
        let call = &calls[0];
        assert_eq!(call.method, HttpMethod::Post);
        assert_eq!(call.url_pattern, "/users");
    }

    #[test]
    fn test_line_number() {
        let detector = create_detector();
        let source = r#"
# Line 1
# Line 2
import httpx  # Line 3
# Line 4
resp = httpx.get("/test")  # Line 5
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].line_number, 6);
    }

    #[test]
    fn test_multiple_calls_in_function() {
        let detector = create_detector();
        let source = r#"
async def sync_data():
    async with httpx.AsyncClient() as client:
        users = await client.get("/users")
        orders = await client.get("/orders")
        await client.post("/sync", json={"status": "done"})
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 3);

        assert_eq!(calls[0].url_pattern, "/users");
        assert_eq!(calls[1].url_pattern, "/orders");
        assert_eq!(calls[2].url_pattern, "/sync");
    }

    #[test]
    fn test_session_variable() {
        let detector = create_detector();
        let source = r#"
session = requests.Session()
session.get("/data")
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, HttpMethod::Get);
    }

    #[test]
    fn test_normalize_path_pattern() {
        assert_eq!(
            HttpxDetector::normalize_path_pattern("/users/{user_id}"),
            "/users/{param}"
        );
        assert_eq!(
            HttpxDetector::normalize_path_pattern("/orders/{order_id}/items/{item_id}"),
            "/orders/{param}/items/{param}"
        );
        assert_eq!(HttpxDetector::normalize_path_pattern("/users"), "/users");
    }

    #[test]
    fn test_dynamic_url() {
        let detector = create_detector();
        let source = r#"
import httpx

url = get_dynamic_url()
httpx.get(url)
"#;

        // This case won't be detected because url is a variable, not a string
        let calls = detector.detect_calls(source, "client.py");
        assert!(calls.is_empty());
    }

    #[test]
    fn test_api_client_naming() {
        let detector = create_detector();
        let source = r#"
api_client = httpx.Client()
api_client.post("/users")
"#;

        let calls = detector.detect_calls(source, "client.py");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].method, HttpMethod::Post);
    }
}
