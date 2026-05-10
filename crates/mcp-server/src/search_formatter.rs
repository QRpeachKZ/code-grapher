//! Search result formatting with configurable detail levels and token budgeting.
//!
//! This module provides efficient formatting of search results while respecting
//! token budgets to optimize LLM context usage.

use std::str::FromStr;

use code_grapher_core::{CodeNode, MethodKind, NodeKind, RetrievalResult};
use code_grapher_retriever::{RerankStrategy, RetrievalFeedback};
use glob::Pattern;

use crate::detail_level::DetailLevel;
use crate::search_response::{SearchResponse, SearchResultItem};
use crate::toon_format::OutputFormat;

/// Parameters for search code execution.
#[derive(Debug, Clone)]
pub struct SearchParams {
    /// Natural language search query.
    pub query: String,

    /// Number of results to return (default: 10, max: 50).
    pub k: usize,

    /// Response detail level.
    pub detail: DetailLevel,

    /// Output format for the response (text/json/toon).
    pub format: OutputFormat,

    /// Maximum lines of source code per result (only applies to detail="full").
    pub max_source_lines: usize,

    /// Maximum total tokens in response (approximate).
    pub max_tokens: usize,

    /// Filter by node kind.
    pub kind: String,

    /// Filter by file path pattern (glob).
    pub file_pattern: Option<String>,

    /// Reranking strategy.
    pub rerank: RerankStrategy,
}

impl Default for SearchParams {
    fn default() -> Self {
        Self {
            query: String::new(),
            k: 10,
            detail: DetailLevel::default(),
            format: OutputFormat::Text,
            max_source_lines: 30,
            max_tokens: 4000,
            kind: "all".to_string(),
            file_pattern: None,
            rerank: RerankStrategy::default(),
        }
    }
}

impl SearchParams {
    /// Create from JSON parameters.
    pub fn from_json(params: &serde_json::Value) -> Self {
        let mut result = Self::default();

        if let Some(q) = params["query"].as_str() {
            result.query = q.to_string();
        }

        if let Some(k) = params["k"].as_u64() {
            result.k = k as usize;
        }

        if let Some(detail) = params["detail"].as_str() {
            result.detail = DetailLevel::from_str_lossy(detail);
        }

        if let Some(format) = params["format"].as_str() {
            result.format = OutputFormat::from_str(format);
        }

        if let Some(max_lines) = params["max_source_lines"].as_u64() {
            result.max_source_lines = max_lines as usize;
        }

        if let Some(max_tokens) = params["max_tokens"].as_u64() {
            result.max_tokens = max_tokens as usize;
        }

        if let Some(kind) = params["kind"].as_str() {
            result.kind = kind.to_string();
        }

        if let Some(pattern) = params["file_pattern"].as_str() {
            result.file_pattern = Some(pattern.to_string());
        }

        if let Some(rerank) = params["rerank"].as_str() {
            // RerankStrategy::from_str is infallible (returns Infallible error)
            result.rerank = RerankStrategy::from_str(rerank).unwrap_or_default();
        }

        result.sanitize();
        result
    }

    /// Clamp parameters to valid ranges.
    pub fn sanitize(&mut self) {
        self.k = self.k.clamp(1, 50);
        self.max_source_lines = self.max_source_lines.clamp(5, 200);
        self.max_tokens = self.max_tokens.clamp(500, 20000);
    }
}

/// Search result formatter with token budget support.
pub struct SearchFormatter;

impl SearchFormatter {
    /// Format search results with token budget enforcement.
    pub fn format_results(results: &[RetrievalResult], params: &SearchParams) -> SearchResponse {
        Self::format_results_with_feedback(results, params, None)
    }

    /// Format search results with optional retrieval feedback.
    pub fn format_results_with_feedback(
        results: &[RetrievalResult],
        params: &SearchParams,
        feedback: Option<RetrievalFeedback>,
    ) -> SearchResponse {
        // Apply filters
        let filtered: Vec<_> = results
            .iter()
            .filter(|r| Self::matches_kind_filter(&r.node, &params.kind))
            .filter(|r| Self::matches_file_pattern(&r.node, params.file_pattern.as_deref()))
            .take(params.k)
            .collect();

        let total_found = filtered.len();

        // Format results with token budget
        let (items, truncated_by_budget, approx_tokens) =
            Self::format_with_budget(&filtered, params);

        let hint = Self::generate_hint(params, items.len(), truncated_by_budget);

        SearchResponse {
            results: items,
            total_found,
            returned: filtered.len().min(params.k),
            truncated_by_budget,
            requested_k: params.k,
            approx_tokens,
            detail_level: params.detail.as_str().to_string(),
            hint,
            feedback,
        }
    }

    /// Format the response as TOON.
    pub fn format_toon(response: &SearchResponse, query: &str, project_name: &str) -> String {
        crate::toon_format::search_response_to_toon(response, query, project_name)
    }

    /// Format results while respecting token budget.
    fn format_with_budget(
        results: &[&RetrievalResult],
        params: &SearchParams,
    ) -> (Vec<SearchResultItem>, bool, usize) {
        let mut formatted = Vec::with_capacity(results.len());
        let mut total_tokens = 100; // Base overhead for response structure
        let mut truncated = false;

        for result in results {
            let item = Self::format_result(result, params);
            let item_tokens = Self::estimate_tokens(&item);

            if total_tokens + item_tokens > params.max_tokens {
                truncated = true;
                break;
            }

            total_tokens += item_tokens;
            formatted.push(item);
        }

        (formatted, truncated, total_tokens)
    }

    /// Format a single result based on detail level.
    fn format_result(result: &RetrievalResult, params: &SearchParams) -> SearchResultItem {
        let node = &result.node;
        let signature = Self::extract_signature(node);
        let location = format!("{}:{}", node.file_path.display(), node.span.start_line);

        // Base item (always included)
        let mut item = SearchResultItem {
            name: node.name.clone(),
            qualified_name: node.qualified_name.clone(),
            kind: Self::node_kind_string(&node.kind).to_string(),
            signature,
            location,
            score: result.score,
            node_id: node.id.to_string(),
            docstring: None,
            preview: None,
            source_code: None,
            truncated: None,
            total_lines: None,
        };

        // Add fields based on detail level
        match params.detail {
            DetailLevel::Minimal => {
                // Nothing extra
            }
            DetailLevel::Summary => {
                item.docstring = Self::truncate_docstring(&node.docstring, 200);
                item.preview = Some(Self::generate_preview(&node.source_code, 5));
            }
            DetailLevel::Full => {
                item.docstring = node.docstring.clone();
                let (source, was_truncated) =
                    Self::truncate_source(&node.source_code, params.max_source_lines);
                item.source_code = Some(source);
                item.truncated = Some(was_truncated);
                if was_truncated {
                    item.total_lines = Some(node.source_code.lines().count());
                }
            }
        }

        item
    }

    /// Extract signature from node.
    pub fn extract_signature(node: &CodeNode) -> String {
        match &node.kind {
            NodeKind::Function {
                signature,
                is_async,
                ..
            } => {
                if *is_async {
                    format!("async {signature}")
                } else {
                    signature.clone()
                }
            }
            NodeKind::Method {
                signature, kind, ..
            } => {
                let prefix = match kind {
                    MethodKind::Class => "@classmethod ",
                    MethodKind::Static => "@staticmethod ",
                    MethodKind::Property => "@property ",
                    _ => "",
                };
                format!("{prefix}{signature}")
            }
            NodeKind::Class { bases, .. } => {
                if bases.is_empty() {
                    format!("class {}", node.name)
                } else {
                    format!("class {}({})", node.name, bases.join(", "))
                }
            }
            NodeKind::Module => format!("module {}", node.name),
            NodeKind::Documentation { doc_type, .. } => {
                format!("{:?}: {}", doc_type, node.name)
            }
            NodeKind::Project(info) => {
                format!("project {} ({})", info.name, info.language)
            }
        }
    }

    /// Generate code preview (first N lines).
    fn generate_preview(source: &str, max_lines: usize) -> String {
        let lines: Vec<&str> = source.lines().take(max_lines).collect();
        let preview = lines.join("\n");

        if source.lines().count() > max_lines {
            format!("{preview}\n    ...")
        } else {
            preview
        }
    }

    /// Truncate source code to max lines.
    fn truncate_source(source: &str, max_lines: usize) -> (String, bool) {
        let lines: Vec<&str> = source.lines().collect();
        let total = lines.len();

        if total <= max_lines {
            return (source.to_string(), false);
        }

        let truncated: Vec<&str> = lines.into_iter().take(max_lines).collect();
        let mut result = truncated.join("\n");
        result.push_str(&format!("\n    // ... ({} more lines)", total - max_lines));

        (result, true)
    }

    /// Truncate docstring to max characters.
    fn truncate_docstring(docstring: &Option<String>, max_chars: usize) -> Option<String> {
        docstring.as_ref().map(|doc| {
            if doc.len() <= max_chars {
                doc.clone()
            } else {
                let truncated: String = doc.chars().take(max_chars).collect();
                format!("{truncated}...")
            }
        })
    }

    /// Estimate tokens in a result item.
    /// Rough heuristic: 1 token ≈ 4 characters.
    pub fn estimate_tokens(item: &SearchResultItem) -> usize {
        let mut chars = 0;

        chars += item.name.len();
        chars += item.qualified_name.len();
        chars += item.kind.len();
        chars += item.signature.len();
        chars += item.location.len();
        chars += 20; // score, node_id overhead

        if let Some(ref doc) = item.docstring {
            chars += doc.len();
        }
        if let Some(ref preview) = item.preview {
            chars += preview.len();
        }
        if let Some(ref source) = item.source_code {
            chars += source.len();
        }

        // JSON overhead (keys, quotes, etc.)
        chars += 100;

        chars / 4
    }

    /// Generate helpful hint based on results.
    fn generate_hint(params: &SearchParams, returned: usize, truncated: bool) -> String {
        match params.detail {
            DetailLevel::Minimal => {
                "Use get_definition(node_id) to see full source code, or search with detail=\"summary\" for previews".to_string()
            }
            DetailLevel::Summary => {
                if truncated {
                    "Results truncated by token budget. Use get_definition(node_id) for full source of specific symbols".to_string()
                } else if returned > 0 {
                    "Use get_definition(node_id) for full source code".to_string()
                } else {
                    "No results found. Try broader search terms".to_string()
                }
            }
            DetailLevel::Full => {
                if truncated {
                    "Results truncated. Reduce k or max_source_lines, or use detail=\"summary\" for more results".to_string()
                } else {
                    "Full source code included".to_string()
                }
            }
        }
    }

    /// Check if node matches kind filter.
    pub fn matches_kind_filter(node: &CodeNode, filter: &str) -> bool {
        if filter == "all" {
            return true;
        }

        let kind_str = Self::node_kind_string(&node.kind);
        kind_str.eq_ignore_ascii_case(filter)
    }

    /// Check if node matches file pattern.
    pub fn matches_file_pattern(node: &CodeNode, pattern: Option<&str>) -> bool {
        let Some(pattern) = pattern else {
            return true;
        };

        let path_str = node.file_path.to_string_lossy();

        // Simple glob matching
        if let Ok(glob) = Pattern::new(pattern) {
            glob.matches(&path_str)
        } else {
            // Fallback to contains
            path_str.contains(pattern)
        }
    }

    /// Convert NodeKind to string.
    pub fn node_kind_string(kind: &NodeKind) -> &'static str {
        match kind {
            NodeKind::Module => "module",
            NodeKind::Class { .. } => "class",
            NodeKind::Function { .. } => "function",
            NodeKind::Method { .. } => "method",
            NodeKind::Documentation { .. } => "documentation",
            NodeKind::Project(_) => "project",
        }
    }
}

/// Auto-select an output format based on estimated token size.
#[must_use]
pub fn auto_select_format(result_count: usize, detail: DetailLevel) -> OutputFormat {
    let estimated_tokens = match detail {
        DetailLevel::Minimal => result_count * 50,
        DetailLevel::Summary => result_count * 150,
        DetailLevel::Full => result_count * 400,
    };

    if estimated_tokens > 2000 {
        OutputFormat::Toon
    } else {
        OutputFormat::Text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::Span;
    use uuid::Uuid;

    fn create_test_node(name: &str, source_lines: usize) -> CodeNode {
        let source: String = (0..source_lines)
            .map(|i| format!("    line {} of code", i))
            .collect::<Vec<_>>()
            .join("\n");

        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}(arg1, arg2)", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: format!("module.{}", name),
            file_path: "test.py".into(),
            span: Span {
                start_byte: 0,
                end_byte: source.len(),
                start_line: 1,
                end_line: source_lines,
            },
            source_code: source,
            docstring: Some("Test function docstring".to_string()),
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: vec![],
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        }
    }

    fn create_test_result(name: &str, source_lines: usize, score: f32) -> RetrievalResult {
        RetrievalResult {
            node: create_test_node(name, source_lines),
            score,
            is_direct_match: true,
        }
    }

    #[test]
    fn test_detail_level_minimal() {
        let result = create_test_result("test_func", 50, 0.9);
        let params = SearchParams {
            query: "test".to_string(),
            k: 10,
            detail: DetailLevel::Minimal,
            format: OutputFormat::Text,
            max_source_lines: 30,
            max_tokens: 4000,
            kind: "all".to_string(),
            file_pattern: None,
            rerank: RerankStrategy::Auto,
        };

        let formatted = SearchFormatter::format_result(&result, &params);

        assert!(formatted.docstring.is_none());
        assert!(formatted.preview.is_none());
        assert!(formatted.source_code.is_none());
        assert!(!formatted.name.is_empty());
        assert!(!formatted.signature.is_empty());
    }

    #[test]
    fn test_detail_level_summary() {
        let result = create_test_result("test_func", 50, 0.9);
        let params = SearchParams {
            query: "test".to_string(),
            k: 10,
            detail: DetailLevel::Summary,
            format: OutputFormat::Text,
            max_source_lines: 30,
            max_tokens: 4000,
            kind: "all".to_string(),
            file_pattern: None,
            rerank: RerankStrategy::Auto,
        };

        let formatted = SearchFormatter::format_result(&result, &params);

        assert!(formatted.docstring.is_some());
        assert!(formatted.preview.is_some());
        assert!(formatted.source_code.is_none());

        // Preview should be limited
        let preview = formatted.preview.unwrap();
        assert!(preview.lines().count() <= 6); // 5 + "..."
    }

    #[test]
    fn test_detail_level_full_truncation() {
        let result = create_test_result("test_func", 100, 0.9);
        let params = SearchParams {
            query: "test".to_string(),
            k: 10,
            detail: DetailLevel::Full,
            format: OutputFormat::Text,
            max_source_lines: 30,
            max_tokens: 4000,
            kind: "all".to_string(),
            file_pattern: None,
            rerank: RerankStrategy::Auto,
        };

        let formatted = SearchFormatter::format_result(&result, &params);

        assert!(formatted.source_code.is_some());
        assert_eq!(formatted.truncated, Some(true));
        assert_eq!(formatted.total_lines, Some(100));

        let source = formatted.source_code.unwrap();
        assert!(source.contains("... (70 more lines)"));
    }

    #[test]
    fn test_token_budget_enforcement() {
        let results: Vec<RetrievalResult> = (0..20)
            .map(|i| create_test_result(&format!("func_{}", i), 50, 0.9 - (i as f32 * 0.01)))
            .collect();

        let params = SearchParams {
            query: "test".to_string(),
            k: 20,
            detail: DetailLevel::Full,
            format: OutputFormat::Text,
            max_source_lines: 30,
            max_tokens: 2000, // Limited budget
            kind: "all".to_string(),
            file_pattern: None,
            rerank: RerankStrategy::Auto,
        };

        let refs: Vec<&RetrievalResult> = results.iter().collect();
        let (formatted, truncated, tokens) = SearchFormatter::format_with_budget(&refs, &params);

        assert!(truncated);
        assert!(formatted.len() < 20);
        assert!(tokens <= 2000);
    }

    #[test]
    fn test_token_estimation() {
        // Minimal result should be ~50 tokens
        let minimal = SearchResultItem {
            name: "test_function".to_string(),
            qualified_name: "module.submodule.test_function".to_string(),
            kind: "function".to_string(),
            signature: "def test_function(a: int, b: str) -> bool".to_string(),
            location: "src/module/test.py:42".to_string(),
            score: 0.95,
            node_id: "550e8400-e29b-41d4-a716-446655440000".to_string(),
            docstring: None,
            preview: None,
            source_code: None,
            truncated: None,
            total_lines: None,
        };

        let tokens = SearchFormatter::estimate_tokens(&minimal);
        assert!(
            tokens >= 30 && tokens <= 80,
            "Minimal tokens: {}, expected 30-80",
            tokens
        );

        // Summary result should be ~150 tokens
        let summary = SearchResultItem {
            docstring: Some("This function does something useful with the inputs".to_string()),
            preview: Some("def test_function(a: int, b: str) -> bool:\n    \"\"\"Docstring\"\"\"\n    result = process(a, b)\n    return result\n    ...".to_string()),
            ..minimal.clone()
        };

        let tokens = SearchFormatter::estimate_tokens(&summary);
        assert!(
            tokens >= 80 && tokens <= 200,
            "Summary tokens: {}, expected 80-200",
            tokens
        );
    }

    #[test]
    fn test_kind_filter() {
        let func_node = create_test_node("my_func", 10);
        assert!(SearchFormatter::matches_kind_filter(&func_node, "all"));
        assert!(SearchFormatter::matches_kind_filter(&func_node, "function"));
        assert!(!SearchFormatter::matches_kind_filter(&func_node, "class"));
    }

    #[test]
    fn test_file_pattern_filter() {
        let mut node = create_test_node("test", 10);
        node.file_path = "src/api/handlers.py".into();

        assert!(SearchFormatter::matches_file_pattern(&node, None));
        assert!(SearchFormatter::matches_file_pattern(
            &node,
            Some("src/api/*.py")
        ));
        assert!(SearchFormatter::matches_file_pattern(
            &node,
            Some("**/handlers.py")
        ));
        assert!(!SearchFormatter::matches_file_pattern(
            &node,
            Some("tests/*.py")
        ));
    }

    #[test]
    fn test_signature_extraction() {
        // Function
        let func = CodeNode {
            kind: NodeKind::Function {
                signature: "def process(data: Dict) -> Result".to_string(),
                is_async: true,
                decorators: vec![],
            },
            ..create_test_node("process", 10)
        };
        assert_eq!(
            SearchFormatter::extract_signature(&func),
            "async def process(data: Dict) -> Result"
        );

        // Class with bases
        let class = CodeNode {
            kind: NodeKind::Class {
                bases: vec!["BaseModel".to_string(), "Mixin".to_string()],
                decorators: vec![],
            },
            name: "MyClass".to_string(),
            ..create_test_node("MyClass", 10)
        };
        assert_eq!(
            SearchFormatter::extract_signature(&class),
            "class MyClass(BaseModel, Mixin)"
        );
    }

    #[test]
    fn test_search_params_from_json() {
        let json = serde_json::json!({
            "query": "test query",
            "k": 20,
            "detail": "minimal",
            "format": "toon",
            "max_source_lines": 50,
            "max_tokens": 3000,
            "kind": "function",
            "file_pattern": "*.py"
        });

        let params = SearchParams::from_json(&json);
        assert_eq!(params.query, "test query");
        assert_eq!(params.k, 20);
        assert_eq!(params.detail, DetailLevel::Minimal);
        assert_eq!(params.format, OutputFormat::Toon);
        assert_eq!(params.max_source_lines, 50);
        assert_eq!(params.max_tokens, 3000);
        assert_eq!(params.kind, "function");
        assert_eq!(params.file_pattern, Some("*.py".to_string()));
    }

    #[test]
    fn test_search_params_sanitize() {
        let mut params = SearchParams {
            k: 100,                 // Over max
            max_source_lines: 1000, // Over max
            max_tokens: 100,        // Under min
            ..Default::default()
        };

        params.sanitize();

        assert_eq!(params.k, 50); // Clamped to max
        assert_eq!(params.max_source_lines, 200); // Clamped to max
        assert_eq!(params.max_tokens, 500); // Clamped to min
    }
}
