//! CRAG result validation.
//!
//! This module provides validation logic for determining whether search results
//! are relevant to a given query. It supports three validation strategies:
//!
//! - **Rule-based**: Fast heuristic validation using keyword matching
//! - **LLM-based**: Accurate validation using language models
//! - **Hybrid**: Rule-based first, LLM for uncertain cases
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_retriever::crag::{CragConfig, CragValidator};
//!
//! let config = CragConfig::default();
//! let validator = CragValidator::new(config);
//!
//! let results = vec![/* search results */];
//! let validation = validator.validate("error handling", &results).await;
//!
//! if validation.needs_correction {
//!     // Apply corrective actions
//! }
//! ```

use crate::crag::config::{CragConfig, ValidationMethod};
use crate::crag::types::{QueryTerms, ValidationResult};
use code_grapher_core::SearchResult;
use std::sync::Arc;

/// Stop words to filter from queries.
///
/// These common words are removed during query term extraction as they
/// don't contribute to relevance matching.
const STOP_WORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "find", "search", "look", "show",
    "get", "how", "what", "where", "code", "function", "method", "class", "file", "all", "for",
    "in", "of", "to", "and", "or", "that", "this", "it", "with", "from", "by", "at", "on", "as",
    "do", "does", "did", "can", "could", "would", "should", "will", "have", "has", "had", "i",
    "me", "my", "we", "you", "your", "which", "who", "whose", "any", "some", "every", "each",
];

/// Test-related keywords that indicate a test query.
const TEST_KEYWORDS: &[&str] = &[
    "test",
    "tests",
    "testing",
    "spec",
    "specs",
    "unit",
    "integration",
    "e2e",
    "mock",
    "stub",
    "fixture",
    "assert",
    "expect",
    "pytest",
    "unittest",
];

/// Trait for LLM-based validation (optional dependency).
///
/// Implementations of this trait can use language models to assess
/// whether search results are relevant to a query. This enables
/// more accurate validation at the cost of latency and API calls.
///
/// # Example
///
/// ```rust,ignore
/// struct ClaudeLlmValidator {
///     client: AnthropicClient,
/// }
///
/// #[async_trait::async_trait]
/// impl LlmValidator for ClaudeLlmValidator {
///     async fn validate(
///         &self,
///         query: &str,
///         results: &[SearchResult]
///     ) -> Option<ValidationResult> {
///         // Call Claude API to assess relevance
///         Some(ValidationResult::all_relevant(results.len(), 0.9))
///     }
/// }
/// ```
#[async_trait::async_trait]
pub trait LlmValidator: Send + Sync {
    /// Validates search results against a query using an LLM.
    ///
    /// Returns `None` if validation fails (e.g., API error).
    /// Returns `Some(ValidationResult)` with relevance assessment.
    async fn validate(&self, query: &str, results: &[SearchResult]) -> Option<ValidationResult>;
}

/// CRAG validator for assessing search result relevance.
///
/// The validator supports multiple validation strategies:
/// - Rule-based: Fast heuristic validation
/// - LLM-based: Accurate model-based validation
/// - Hybrid: Combines both approaches
///
/// # Example
///
/// ```rust,ignore
/// let validator = CragValidator::new(CragConfig::default());
/// let result = validator.validate("find error handlers", &results).await;
/// ```
pub struct CragValidator {
    config: CragConfig,
    llm_client: Option<Arc<dyn LlmValidator>>,
}

impl CragValidator {
    /// Creates a new validator with the given configuration.
    ///
    /// The validator starts without an LLM client. Use [`with_llm`](Self::with_llm)
    /// to add LLM validation support.
    #[must_use]
    pub fn new(config: CragConfig) -> Self {
        Self {
            config,
            llm_client: None,
        }
    }

    /// Adds an LLM client for LLM-based or hybrid validation.
    ///
    /// Required for [`ValidationMethod::LlmBased`] and recommended
    /// for [`ValidationMethod::Hybrid`].
    #[must_use]
    pub fn with_llm(mut self, client: Arc<dyn LlmValidator>) -> Self {
        self.llm_client = Some(client);
        self
    }

    /// Main validation entry point.
    ///
    /// Dispatches to the appropriate validation method based on configuration.
    ///
    /// # Arguments
    ///
    /// * `query` - The original search query
    /// * `results` - Search results to validate
    ///
    /// # Returns
    ///
    /// A [`ValidationResult`] indicating which results are relevant
    /// and whether corrective action is needed.
    pub async fn validate(&self, query: &str, results: &[SearchResult]) -> ValidationResult {
        if results.is_empty() {
            return ValidationResult::none_relevant();
        }

        match self.config.validation_method {
            ValidationMethod::RuleBased => self.validate_rule_based(query, results),
            ValidationMethod::LlmBased => self.validate_llm_based(query, results).await,
            ValidationMethod::Hybrid => self.validate_hybrid(query, results).await,
        }
    }

    /// Rule-based validation (fast, no LLM).
    ///
    /// Uses heuristics to assess result relevance:
    /// - Keyword overlap between query and result
    /// - Symbol name matching
    /// - Retriever score normalization
    /// - Negative signals (test files, deprecated, mocks)
    fn validate_rule_based(&self, query: &str, results: &[SearchResult]) -> ValidationResult {
        let query_terms = self.extract_query_terms(query);

        let mut relevant_indices = Vec::new();
        let mut total_score = 0.0f32;

        for (idx, result) in results.iter().enumerate() {
            let relevance_score = self.calculate_relevance_score(&query_terms, result);

            if relevance_score >= self.config.relevance_threshold {
                relevant_indices.push(idx);
                total_score += relevance_score;
            }
        }

        let avg_score = if relevant_indices.is_empty() {
            0.0
        } else {
            total_score / relevant_indices.len() as f32
        };

        let needs_correction = relevant_indices.len() < self.config.min_relevant_results;

        if relevant_indices.is_empty() {
            ValidationResult::none_relevant()
        } else {
            let mut result = ValidationResult::partial(relevant_indices, avg_score);
            if needs_correction {
                result.needs_correction = true;
            }
            result
        }
    }

    /// LLM-based validation (accurate).
    ///
    /// Uses a language model to assess query-result relevance.
    /// Falls back to rule-based validation if no LLM client is configured.
    async fn validate_llm_based(&self, query: &str, results: &[SearchResult]) -> ValidationResult {
        // Fall back to rule-based if no LLM client
        let Some(ref llm_client) = self.llm_client else {
            return self.validate_rule_based(query, results);
        };

        // Call LLM for validation
        match llm_client.validate(query, results).await {
            Some(result) => result,
            None => {
                // LLM call failed, fall back to rule-based
                self.validate_rule_based(query, results)
            }
        }
    }

    /// Hybrid validation: rule-based first, LLM for uncertain cases.
    ///
    /// This approach provides a balance between speed and accuracy:
    /// 1. Apply rule-based validation first
    /// 2. If confidence is in the uncertain range, escalate to LLM
    /// 3. Use LLM result if available, otherwise keep rule-based result
    async fn validate_hybrid(&self, query: &str, results: &[SearchResult]) -> ValidationResult {
        let rule_result = self.validate_rule_based(query, results);

        // Check if confidence is in uncertain range
        let is_uncertain = rule_result.confidence >= self.config.uncertain_threshold_low
            && rule_result.confidence <= self.config.uncertain_threshold_high;

        if !is_uncertain {
            return rule_result;
        }

        // Escalate to LLM for uncertain cases
        if let Some(ref llm_client) = self.llm_client {
            if let Some(llm_result) = llm_client.validate(query, results).await {
                return llm_result;
            }
        }

        // Keep rule-based result if LLM unavailable or failed
        rule_result
    }

    /// Calculate relevance score for a single result.
    ///
    /// Combines multiple signals:
    /// 1. Keyword overlap (0.0 - 0.4)
    /// 2. Symbol name match (0.0 - 0.3)
    /// 3. Retriever score normalization (0.0 - 0.2)
    /// 4. Negative signals: test files, deprecated, mock/stub (-0.1 to -0.2)
    fn calculate_relevance_score(&self, query_terms: &QueryTerms, result: &SearchResult) -> f32 {
        let mut score = 0.0f32;

        // 1. Keyword overlap (0.0 - 0.4)
        let keyword_score = self.calculate_keyword_overlap(query_terms, result);
        score += keyword_score * 0.4;

        // 2. Symbol name match (0.0 - 0.3)
        let symbol_score = self.calculate_symbol_match(query_terms, result);
        score += symbol_score * 0.3;

        // 3. Retriever score normalization (0.0 - 0.2)
        // Assume result.score is already normalized [0, 1]
        score += result.score.clamp(0.0, 1.0) * 0.2;

        // 4. Base relevance (0.1) - gives benefit of doubt
        score += 0.1;

        // Apply negative signals
        // Test file penalty (unless query is about tests)
        if !query_terms.is_test_query && self.is_test_file(result) {
            score -= 0.15;
        }

        // Deprecated penalty
        if self.is_deprecated(result) {
            score -= 0.1;
        }

        // Mock/stub penalty (unless query is about mocks)
        if !query_terms.is_test_query && self.is_mock_or_stub(result) {
            score -= 0.1;
        }

        score.clamp(0.0, 1.0)
    }

    /// Calculate keyword overlap between query terms and result content.
    fn calculate_keyword_overlap(&self, query_terms: &QueryTerms, result: &SearchResult) -> f32 {
        if query_terms.keywords.is_empty() {
            return 0.0;
        }

        let source_lower = result.node.source_code.to_lowercase();
        let name_lower = result.node.name.to_lowercase();
        let qualified_lower = result.node.qualified_name.to_lowercase();

        let mut matches = 0;
        for keyword in &query_terms.keywords {
            let keyword_lower = keyword.to_lowercase();
            if source_lower.contains(&keyword_lower)
                || name_lower.contains(&keyword_lower)
                || qualified_lower.contains(&keyword_lower)
            {
                matches += 1;
            }
        }

        matches as f32 / query_terms.keywords.len() as f32
    }

    /// Calculate how well the symbol name matches query terms.
    fn calculate_symbol_match(&self, query_terms: &QueryTerms, result: &SearchResult) -> f32 {
        if query_terms.keywords.is_empty() {
            return 0.0;
        }

        let name_lower = result.node.name.to_lowercase();
        let name_parts = self.split_identifier(&name_lower);

        let mut best_match = 0.0f32;

        for keyword in &query_terms.keywords {
            let keyword_lower = keyword.to_lowercase();

            // Exact match
            if name_lower == keyword_lower {
                best_match = best_match.max(1.0);
                continue;
            }

            // Contains keyword
            if name_lower.contains(&keyword_lower) {
                best_match = best_match.max(0.8);
                continue;
            }

            // Keyword is part of identifier (snake_case, camelCase)
            for part in &name_parts {
                if part == &keyword_lower {
                    best_match = best_match.max(0.9);
                    break;
                } else if part.contains(&keyword_lower) || keyword_lower.contains(part) {
                    best_match = best_match.max(0.6);
                }
            }
        }

        best_match
    }

    /// Split an identifier into parts (handles snake_case and camelCase).
    fn split_identifier(&self, identifier: &str) -> Vec<String> {
        let mut parts = Vec::new();
        let mut current = String::new();

        for ch in identifier.chars() {
            if ch == '_' || ch == '-' {
                if !current.is_empty() {
                    parts.push(current.clone());
                    current.clear();
                }
            } else if ch.is_uppercase() && !current.is_empty() {
                // camelCase boundary
                parts.push(current.clone());
                current.clear();
                current.push(ch.to_ascii_lowercase());
            } else {
                current.push(ch.to_ascii_lowercase());
            }
        }

        if !current.is_empty() {
            parts.push(current);
        }

        parts
    }

    /// Extract query terms from a query string.
    ///
    /// Filters stop words and detects special query characteristics.
    fn extract_query_terms(&self, query: &str) -> QueryTerms {
        let words: Vec<String> = query
            .split_whitespace()
            .map(|s| s.to_lowercase())
            .filter(|word| {
                // Filter out stop words
                !STOP_WORDS.contains(&word.as_str())
            })
            .filter(|word| {
                // Filter out very short words (less than 2 chars)
                word.len() >= 2
            })
            .collect();

        // Detect if this is a test-related query
        let is_test_query = words.iter().any(|w| TEST_KEYWORDS.contains(&w.as_str()));

        // Detect if this looks like an exact symbol query
        // (single word, looks like an identifier)
        let is_exact_symbol_query = words.len() == 1
            && words
                .first()
                .map(|w| w.chars().all(|c| c.is_alphanumeric() || c == '_'))
                .unwrap_or(false);

        QueryTerms::new(words)
            .with_test_flag(is_test_query)
            .with_exact_symbol_flag(is_exact_symbol_query)
    }

    /// Check if result is from a test file.
    fn is_test_file(&self, result: &SearchResult) -> bool {
        let path = result.node.file_path.to_string_lossy().to_lowercase();

        // Common test file patterns
        path.contains("/test/")
            || path.contains("/tests/")
            || path.contains("_test.")
            || path.contains("_spec.")
            || path.contains("test_")
            || path.contains(".test.")
            || path.contains(".spec.")
            || path.contains("/conftest.")
            || path.ends_with("_test.py")
            || path.ends_with("_test.rs")
    }

    /// Check if result contains deprecated markers.
    fn is_deprecated(&self, result: &SearchResult) -> bool {
        let source = &result.node.source_code;

        // Common deprecation markers
        source.contains("@deprecated")
            || source.contains("#[deprecated")
            || source.contains("# DEPRECATED")
            || source.contains("// DEPRECATED")
            || source.contains("DeprecationWarning")
            || source.contains("warnings.warn") && source.to_lowercase().contains("deprecat")
    }

    /// Check if result is a mock/stub.
    fn is_mock_or_stub(&self, result: &SearchResult) -> bool {
        let name_lower = result.node.name.to_lowercase();
        let source_lower = result.node.source_code.to_lowercase();

        // Name-based detection
        name_lower.starts_with("mock")
            || name_lower.starts_with("stub")
            || name_lower.starts_with("fake")
            || name_lower.ends_with("mock")
            || name_lower.ends_with("stub")
            || name_lower.ends_with("fake")
            // Content-based detection
            || source_lower.contains("@mock")
            || source_lower.contains("@patch")
            || source_lower.contains("unittest.mock")
            || source_lower.contains("mockito")
            || source_lower.contains("mocker.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::path::PathBuf;
    use uuid::Uuid;

    /// Create a test SearchResult with the given name and source code.
    fn make_result(name: &str, source: &str, file_path: &str, score: f32) -> SearchResult {
        SearchResult {
            node: CodeNode {
                id: Uuid::new_v4(),
                kind: NodeKind::Function {
                    signature: format!("def {name}()"),
                    is_async: false,
                    decorators: Vec::new(),
                },
                name: name.to_string(),
                qualified_name: format!("module.{name}"),
                file_path: PathBuf::from(file_path),
                span: Span {
                    start_byte: 0,
                    end_byte: source.len(),
                    start_line: 1,
                    end_line: 10,
                },
                source_code: source.to_string(),
                docstring: None,
                parsed_docstring: None,
                file_hash: "abc123".to_string(),
                comments: None,
                chunks: Vec::new(),
                branch_tag: code_grapher_core::BranchTag::default(),
                commit_sha: None,
                remote_url: None,
                contract: None,
            },
            score,
        }
    }

    #[test]
    fn test_extract_query_terms_filters_stop_words() {
        let validator = CragValidator::new(CragConfig::default());
        let terms = validator.extract_query_terms("find the function for error handling");

        // "find", "the", "for" should be filtered
        assert!(!terms.keywords.contains(&"find".to_string()));
        assert!(!terms.keywords.contains(&"the".to_string()));
        assert!(!terms.keywords.contains(&"for".to_string()));
        assert!(!terms.keywords.contains(&"function".to_string()));

        // "error", "handling" should remain
        assert!(terms.keywords.contains(&"error".to_string()));
        assert!(terms.keywords.contains(&"handling".to_string()));
    }

    #[test]
    fn test_extract_query_terms_detects_test_query() {
        let validator = CragValidator::new(CragConfig::default());

        let terms = validator.extract_query_terms("find unit tests for parsing");
        assert!(terms.is_test_query);

        let terms = validator.extract_query_terms("error handling function");
        assert!(!terms.is_test_query);

        let terms = validator.extract_query_terms("mock implementation");
        assert!(terms.is_test_query);
    }

    #[test]
    fn test_extract_query_terms_detects_exact_symbol() {
        let validator = CragValidator::new(CragConfig::default());

        let terms = validator.extract_query_terms("parse_config");
        assert!(terms.is_exact_symbol_query);

        let terms = validator.extract_query_terms("parse config function");
        assert!(!terms.is_exact_symbol_query);
    }

    #[test]
    fn test_is_test_file() {
        let validator = CragValidator::new(CragConfig::default());

        // Test files
        let test_result = make_result(
            "test_parse",
            "def test_parse(): pass",
            "src/tests/test_parser.py",
            0.8,
        );
        assert!(validator.is_test_file(&test_result));

        let spec_result = make_result("parse_spec", "fn parse_spec()", "src/parser.spec.rs", 0.8);
        assert!(validator.is_test_file(&spec_result));

        // Non-test file
        let normal_result = make_result("parse", "def parse(): pass", "src/parser.py", 0.8);
        assert!(!validator.is_test_file(&normal_result));
    }

    #[test]
    fn test_is_deprecated() {
        let validator = CragValidator::new(CragConfig::default());

        // Deprecated function (Python decorator)
        let deprecated_py = make_result(
            "old_func",
            "@deprecated\ndef old_func(): pass",
            "src/utils.py",
            0.8,
        );
        assert!(validator.is_deprecated(&deprecated_py));

        // Deprecated function (Rust attribute)
        let deprecated_rs = make_result(
            "old_func",
            "#[deprecated]\npub fn old_func() {}",
            "src/utils.rs",
            0.8,
        );
        assert!(validator.is_deprecated(&deprecated_rs));

        // Normal function
        let normal = make_result("new_func", "def new_func(): pass", "src/utils.py", 0.8);
        assert!(!validator.is_deprecated(&normal));
    }

    #[test]
    fn test_is_mock_or_stub() {
        let validator = CragValidator::new(CragConfig::default());

        // Mock class
        let mock_class = make_result("MockParser", "class MockParser: pass", "src/mocks.py", 0.8);
        assert!(validator.is_mock_or_stub(&mock_class));

        // Stub function
        let stub_func = make_result(
            "parser_stub",
            "def parser_stub(): pass",
            "src/stubs.py",
            0.8,
        );
        assert!(validator.is_mock_or_stub(&stub_func));

        // Using unittest.mock
        let mock_patch = make_result(
            "test_parse",
            "from unittest.mock import patch\n@patch('parser.parse')",
            "src/test.py",
            0.8,
        );
        assert!(validator.is_mock_or_stub(&mock_patch));

        // Normal function
        let normal = make_result("parse", "def parse(): pass", "src/parser.py", 0.8);
        assert!(!validator.is_mock_or_stub(&normal));
    }

    #[test]
    fn test_keyword_overlap_calculation() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("error handling validation");

        // Result contains all keywords
        let good_result = make_result(
            "handle_error",
            "def handle_error():\n    # validation and error handling",
            "src/errors.py",
            0.8,
        );
        let overlap = validator.calculate_keyword_overlap(&query_terms, &good_result);
        assert!(overlap >= 0.9, "Expected high overlap, got {overlap}");

        // Result contains some keywords
        let partial_result = make_result(
            "process",
            "def process():\n    # error handling",
            "src/utils.py",
            0.8,
        );
        let overlap = validator.calculate_keyword_overlap(&query_terms, &partial_result);
        assert!(overlap > 0.0 && overlap < 1.0);

        // Result contains no keywords
        let no_match = make_result(
            "calculate",
            "def calculate():\n    return 42",
            "src/math.py",
            0.8,
        );
        let overlap = validator.calculate_keyword_overlap(&query_terms, &no_match);
        assert!(overlap < 0.1);
    }

    #[test]
    fn test_symbol_match_exact() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("parse_config");

        let exact_match = make_result(
            "parse_config",
            "def parse_config(): pass",
            "src/config.py",
            0.8,
        );
        let score = validator.calculate_symbol_match(&query_terms, &exact_match);
        assert!(
            (score - 1.0).abs() < f32::EPSILON,
            "Expected exact match score 1.0, got {score}"
        );
    }

    #[test]
    fn test_symbol_match_partial() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("parse");

        // Contains keyword
        let partial_match = make_result(
            "parse_config",
            "def parse_config(): pass",
            "src/config.py",
            0.8,
        );
        let score = validator.calculate_symbol_match(&query_terms, &partial_match);
        assert!(score > 0.5, "Expected partial match, got {score}");
    }

    #[test]
    fn test_split_identifier_snake_case() {
        let validator = CragValidator::new(CragConfig::default());

        let parts = validator.split_identifier("parse_config_file");
        assert_eq!(parts, vec!["parse", "config", "file"]);
    }

    #[test]
    fn test_split_identifier_camel_case() {
        let validator = CragValidator::new(CragConfig::default());

        let parts = validator.split_identifier("parseConfigFile");
        assert_eq!(parts, vec!["parse", "config", "file"]);
    }

    #[test]
    fn test_split_identifier_mixed() {
        let validator = CragValidator::new(CragConfig::default());

        let parts = validator.split_identifier("parse_ConfigFile");
        assert_eq!(parts, vec!["parse", "config", "file"]);
    }

    #[test]
    fn test_relevance_score_with_penalties() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("error handling");

        // Normal result
        let normal = make_result(
            "handle_error",
            "def handle_error(): # error handling",
            "src/errors.py",
            0.8,
        );
        let normal_score = validator.calculate_relevance_score(&query_terms, &normal);

        // Test file (should have penalty)
        let test = make_result(
            "test_handle_error",
            "def test_handle_error(): # error handling",
            "src/tests/test_errors.py",
            0.8,
        );
        let test_score = validator.calculate_relevance_score(&query_terms, &test);

        assert!(
            test_score < normal_score,
            "Test file should have lower score: {test_score} vs {normal_score}"
        );
    }

    #[test]
    fn test_relevance_score_test_query_no_penalty() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("test error handling");

        // Test file with test query (no penalty)
        let test = make_result(
            "test_handle_error",
            "def test_handle_error(): # error handling",
            "src/tests/test_errors.py",
            0.8,
        );
        let score = validator.calculate_relevance_score(&query_terms, &test);

        // Should have reasonable score (no test file penalty)
        assert!(
            score >= 0.4,
            "Test query searching test files should not be penalized: {score}"
        );
    }

    #[tokio::test]
    async fn test_validate_rule_based_all_relevant() {
        let config = CragConfig::default().with_relevance_threshold(0.3);
        let validator = CragValidator::new(config);

        let results = vec![
            make_result(
                "handle_error",
                "def handle_error(): pass",
                "src/errors.py",
                0.9,
            ),
            make_result(
                "process_error",
                "def process_error(): pass",
                "src/errors.py",
                0.85,
            ),
        ];

        let validation = validator.validate("error", &results).await;

        assert!(!validation.relevant_indices.is_empty());
        assert_eq!(validation.relevant_indices.len(), 2);
    }

    #[tokio::test]
    async fn test_validate_rule_based_partial() {
        let config = CragConfig::default()
            .with_relevance_threshold(0.5)
            .with_min_relevant_results(1);
        let validator = CragValidator::new(config);

        let results = vec![
            make_result(
                "handle_error",
                "def handle_error(): # error",
                "src/errors.py",
                0.9,
            ),
            make_result(
                "calculate",
                "def calculate(): return 42",
                "src/math.py",
                0.3,
            ),
        ];

        let validation = validator.validate("error handling", &results).await;

        // First result should be relevant, second should not
        assert!(
            validation.relevant_indices.contains(&0),
            "First result should be relevant"
        );
    }

    #[tokio::test]
    async fn test_validate_empty_results() {
        let validator = CragValidator::new(CragConfig::default());
        let validation = validator.validate("anything", &[]).await;

        assert!(validation.relevant_indices.is_empty());
        assert!(validation.needs_correction);
    }

    #[tokio::test]
    async fn test_validate_hybrid_uncertain_range() {
        let config = CragConfig::default()
            .with_relevance_threshold(0.3)
            .with_validation_method(ValidationMethod::Hybrid);

        // Hybrid without LLM falls back to rule-based
        let validator = CragValidator::new(config);

        let results = vec![make_result(
            "process",
            "def process(): pass",
            "src/utils.py",
            0.5,
        )];

        let validation = validator.validate("processing data", &results).await;

        // Should complete without LLM
        assert!(!validation.relevant_indices.is_empty() || validation.needs_correction);
    }

    #[test]
    fn test_deprecated_penalty_applied() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("parse data");

        // Normal function
        let normal = make_result("parse", "def parse(): pass", "src/parser.py", 0.8);
        let normal_score = validator.calculate_relevance_score(&query_terms, &normal);

        // Deprecated function
        let deprecated = make_result(
            "parse",
            "@deprecated\ndef parse(): pass",
            "src/parser.py",
            0.8,
        );
        let deprecated_score = validator.calculate_relevance_score(&query_terms, &deprecated);

        assert!(
            deprecated_score < normal_score,
            "Deprecated should have lower score: {deprecated_score} vs {normal_score}"
        );
    }

    #[test]
    fn test_mock_penalty_applied() {
        let validator = CragValidator::new(CragConfig::default());
        let query_terms = validator.extract_query_terms("parse data");

        // Normal function
        let normal = make_result("Parser", "class Parser: pass", "src/parser.py", 0.8);
        let normal_score = validator.calculate_relevance_score(&query_terms, &normal);

        // Mock class
        let mock = make_result("MockParser", "class MockParser: pass", "src/mocks.py", 0.8);
        let mock_score = validator.calculate_relevance_score(&query_terms, &mock);

        assert!(
            mock_score < normal_score,
            "Mock should have lower score: {mock_score} vs {normal_score}"
        );
    }

    /// Mock LLM validator for testing
    struct MockLlmValidator {
        always_relevant: bool,
    }

    #[async_trait::async_trait]
    impl LlmValidator for MockLlmValidator {
        async fn validate(
            &self,
            _query: &str,
            results: &[SearchResult],
        ) -> Option<ValidationResult> {
            if self.always_relevant {
                Some(ValidationResult::all_relevant(results.len(), 0.95))
            } else {
                Some(ValidationResult::none_relevant())
            }
        }
    }

    #[tokio::test]
    async fn test_validate_llm_based_with_client() {
        let config = CragConfig::default().with_validation_method(ValidationMethod::LlmBased);
        let validator = CragValidator::new(config).with_llm(Arc::new(MockLlmValidator {
            always_relevant: true,
        }));

        let results = vec![make_result("anything", "code", "src/file.py", 0.5)];

        let validation = validator.validate("query", &results).await;

        // Should use LLM result
        assert_eq!(validation.relevant_indices.len(), 1);
        assert!(validation.confidence > 0.9);
    }

    #[tokio::test]
    async fn test_validate_llm_based_fallback_on_none() {
        let config = CragConfig::default().with_validation_method(ValidationMethod::LlmBased);

        // Create a validator with an LLM that returns None
        struct FailingLlmValidator;

        #[async_trait::async_trait]
        impl LlmValidator for FailingLlmValidator {
            async fn validate(
                &self,
                _query: &str,
                _results: &[SearchResult],
            ) -> Option<ValidationResult> {
                None // Simulate failure
            }
        }

        let validator = CragValidator::new(config).with_llm(Arc::new(FailingLlmValidator));

        let results = vec![make_result(
            "parse",
            "def parse(): pass",
            "src/parser.py",
            0.8,
        )];

        // Should fall back to rule-based
        let validation = validator.validate("parse", &results).await;
        assert!(!validation.relevant_indices.is_empty() || validation.needs_correction);
    }
}
