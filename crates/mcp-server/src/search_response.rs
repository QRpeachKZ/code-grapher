//! Optimized search response types for MCP tools.
//!
//! These types provide configurable detail levels to reduce token consumption
//! in LLM context windows while maintaining usefulness.

use serde::Serialize;

/// A single search result with configurable detail.
#[derive(Debug, Clone, Serialize)]
pub struct SearchResultItem {
    /// Symbol name (e.g., "IngestionBatchRequest").
    pub name: String,

    /// Fully qualified name (e.g., "api.schemas.IngestionBatchRequest").
    pub qualified_name: String,

    /// Node kind: "function", "class", "method", "module", "documentation".
    pub kind: String,

    /// Function/class signature (e.g., "def process(data: Dict) -> Result").
    pub signature: String,

    /// File path and line number (e.g., "src/api/schemas.py:45").
    pub location: String,

    /// Similarity score (0.0 - 1.0).
    pub score: f32,

    /// Unique node ID for use with get_definition.
    pub node_id: String,

    // --- Fields below are optional based on detail level ---
    /// Docstring/documentation (included in summary and full).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docstring: Option<String>,

    /// Code preview - first N lines (included in summary).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,

    /// Full source code (included in full, truncated to max_source_lines).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_code: Option<String>,

    /// Whether source_code was truncated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,

    /// Total lines in original source (if truncated).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_lines: Option<usize>,
}

/// Search response with metadata.
#[derive(Debug, Clone, Serialize)]
pub struct SearchResponse {
    /// Search results.
    pub results: Vec<SearchResultItem>,

    /// Total results found (before k limit).
    pub total_found: usize,

    /// Number of results returned.
    pub returned: usize,

    /// Whether results were truncated due to token budget.
    pub truncated_by_budget: bool,

    /// Original k requested (may differ from returned if budget-limited).
    pub requested_k: usize,

    /// Approximate tokens in this response.
    pub approx_tokens: usize,

    /// Detail level used.
    pub detail_level: String,

    /// Hint for getting more detail.
    pub hint: String,
}

impl SearchResponse {
    /// Format the response as human-readable text for MCP tool output.
    pub fn to_text(&self, project_name: &str, query: &str) -> String {
        let mut output = format!(
            "🔍 Searching in project: {}\nFound {} results for \"{}\" (showing {}):\n\n",
            project_name, self.total_found, query, self.returned
        );

        for (i, result) in self.results.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} ({}) - {}\n",
                i + 1,
                result.qualified_name,
                result.kind,
                result.location
            ));
            output.push_str(&format!("   ID: {}\n", result.node_id));
            output.push_str(&format!("   Score: {:.3}\n", result.score));
            output.push_str(&format!("   Signature: {}\n", result.signature));

            if let Some(ref doc) = result.docstring {
                output.push_str(&format!("   Docstring: {}\n", doc));
            }

            if let Some(ref preview) = result.preview {
                output.push_str("   Preview:\n");
                for line in preview.lines() {
                    output.push_str(&format!("      {}\n", line));
                }
            }

            if let Some(ref source) = result.source_code {
                // Detect language from location
                let lang = detect_language_from_location(&result.location);
                output.push_str(&format!("   ```{}\n", lang));
                for line in source.lines() {
                    output.push_str(&format!("   {}\n", line));
                }
                output.push_str("   ```\n");
                if result.truncated == Some(true) {
                    if let Some(total) = result.total_lines {
                        output.push_str(&format!(
                            "   (truncated, {} total lines)\n",
                            total
                        ));
                    }
                }
            }

            output.push('\n');
        }

        // Add metadata
        output.push_str(&format!("---\nDetail level: {}\n", self.detail_level));
        output.push_str(&format!("Approx. tokens: {}\n", self.approx_tokens));
        if self.truncated_by_budget {
            output.push_str("⚠️ Results truncated by token budget\n");
        }
        output.push_str(&format!("💡 {}\n", self.hint));

        output
    }
}

/// Helper to detect language from a location string like "src/api/schemas.py:45".
fn detect_language_from_location(location: &str) -> &'static str {
    let path = location.split(':').next().unwrap_or("");
    if let Some(ext_pos) = path.rfind('.') {
        match &path[ext_pos + 1..] {
            "rs" => "rust",
            "py" => "python",
            "js" => "javascript",
            "ts" => "typescript",
            "jsx" => "javascript",
            "tsx" => "typescript",
            "go" => "go",
            "java" => "java",
            "cpp" | "cc" | "cxx" => "cpp",
            "c" => "c",
            "h" | "hpp" => "cpp",
            "md" => "markdown",
            _ => "",
        }
    } else {
        ""
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_result_item_minimal_serialization() {
        let item = SearchResultItem {
            name: "test_func".to_string(),
            qualified_name: "module.test_func".to_string(),
            kind: "function".to_string(),
            signature: "def test_func(a: int) -> bool".to_string(),
            location: "src/test.py:42".to_string(),
            score: 0.95,
            node_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            docstring: None,
            preview: None,
            source_code: None,
            truncated: None,
            total_lines: None,
        };

        let json = serde_json::to_string(&item).unwrap();
        // Should not contain optional fields when None
        assert!(!json.contains("docstring"));
        assert!(!json.contains("preview"));
        assert!(!json.contains("source_code"));
        assert!(!json.contains("truncated"));
        assert!(!json.contains("total_lines"));
    }

    #[test]
    fn test_search_result_item_full_serialization() {
        let item = SearchResultItem {
            name: "test_func".to_string(),
            qualified_name: "module.test_func".to_string(),
            kind: "function".to_string(),
            signature: "def test_func(a: int) -> bool".to_string(),
            location: "src/test.py:42".to_string(),
            score: 0.95,
            node_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            docstring: Some("Test function".to_string()),
            preview: Some("def test_func(a: int) -> bool:\n    ...".to_string()),
            source_code: Some("def test_func(a: int) -> bool:\n    return True".to_string()),
            truncated: Some(false),
            total_lines: Some(2),
        };

        let json = serde_json::to_string(&item).unwrap();
        assert!(json.contains("docstring"));
        assert!(json.contains("preview"));
        assert!(json.contains("source_code"));
        assert!(json.contains("truncated"));
        assert!(json.contains("total_lines"));
    }

    #[test]
    fn test_detect_language_from_location() {
        assert_eq!(detect_language_from_location("src/test.py:42"), "python");
        assert_eq!(detect_language_from_location("src/lib.rs:100"), "rust");
        assert_eq!(detect_language_from_location("src/app.ts:10"), "typescript");
        assert_eq!(detect_language_from_location("src/app.js:10"), "javascript");
        assert_eq!(detect_language_from_location("README.md:1"), "markdown");
        assert_eq!(detect_language_from_location("unknown:1"), "");
    }

    #[test]
    fn test_search_response_to_text() {
        let response = SearchResponse {
            results: vec![SearchResultItem {
                name: "test_func".to_string(),
                qualified_name: "module.test_func".to_string(),
                kind: "function".to_string(),
                signature: "def test_func(a: int) -> bool".to_string(),
                location: "src/test.py:42".to_string(),
                score: 0.95,
                node_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
                docstring: Some("Test function".to_string()),
                preview: None,
                source_code: None,
                truncated: None,
                total_lines: None,
            }],
            total_found: 1,
            returned: 1,
            truncated_by_budget: false,
            requested_k: 10,
            approx_tokens: 100,
            detail_level: "summary".to_string(),
            hint: "Use get_definition(node_id) for full source".to_string(),
        };

        let text = response.to_text("test-project", "test query");
        assert!(text.contains("test-project"));
        assert!(text.contains("test query"));
        assert!(text.contains("module.test_func"));
        assert!(text.contains("Test function"));
        assert!(text.contains("summary"));
    }
}
