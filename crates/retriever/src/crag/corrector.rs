//! CRAG corrector for applying corrective actions.
//!
//! This module provides the corrector component that executes corrective actions
//! when search results fail validation. It supports multiple strategies:
//!
//! - **Filtering**: Remove irrelevant results based on validation
//! - **Query refinement**: Use suggested refinements from validation
//! - **Search expansion**: Generate related queries using synonyms
//! - **Retry with increased k**: Broaden search when results are insufficient
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_retriever::crag::{CragConfig, CragCorrector};
//!
//! // Create a corrector with a retriever
//! let corrector = CragCorrector::new(config, retriever);
//!
//! // Apply corrections
//! let result = corrector.correct(query, original_results, validation).await;
//!
//! if result.is_success() {
//!     println!("Found {} results after correction", result.result_count());
//! }
//! ```

use crate::crag::types::ValidationResult;
use crate::crag::{
    CorrectiveAction, CragConfig, CragMetadata, CragResult, QueryRefiner, ValidationStatus,
};
use code_grapher_core::{NodeId, SearchResult};
use std::collections::HashSet;
use std::time::Instant;

/// Trait for retrieval operations (for dependency injection).
///
/// This trait abstracts the search functionality, allowing the corrector
/// to be tested with mock retrievers and used with different retrieval
/// implementations.
///
/// # Example
///
/// ```rust,ignore
/// struct MyRetriever { /* ... */ }
///
/// #[async_trait::async_trait]
/// impl Retriever for MyRetriever {
///     async fn search(&self, query: &str, k: usize) -> anyhow::Result<Vec<SearchResult>> {
///         // Perform search...
///         Ok(vec![])
///     }
/// }
/// ```
#[async_trait::async_trait]
pub trait Retriever: Send + Sync {
    /// Searches for documents matching the query.
    ///
    /// # Arguments
    ///
    /// * `query` - The search query string
    /// * `k` - Maximum number of results to return
    ///
    /// # Returns
    ///
    /// A vector of search results or an error.
    async fn search(&self, query: &str, k: usize) -> anyhow::Result<Vec<SearchResult>>;
}

/// Corrector applies corrective actions to improve search results.
///
/// The corrector executes a pipeline of corrective actions based on
/// validation results. It supports filtering, query refinement, search
/// expansion, and retry strategies.
///
/// # Type Parameters
///
/// * `R` - The retriever implementation for performing searches
///
/// # Example
///
/// ```rust,ignore
/// let corrector = CragCorrector::new(config, retriever);
/// let result = corrector.correct("error handling", results, validation).await;
/// ```
pub struct CragCorrector<R: Retriever> {
    config: CragConfig,
    retriever: R,
    query_refiner: QueryRefiner,
}

impl<R: Retriever> CragCorrector<R> {
    /// Creates a new corrector with the given configuration and retriever.
    ///
    /// # Arguments
    ///
    /// * `config` - CRAG configuration settings
    /// * `retriever` - The retriever to use for searches
    #[must_use]
    pub fn new(config: CragConfig, retriever: R) -> Self {
        Self {
            config,
            retriever,
            query_refiner: QueryRefiner::new(),
        }
    }

    /// Executes the correction pipeline.
    ///
    /// Applies corrective actions based on validation results:
    /// 1. Filter irrelevant results
    /// 2. If insufficient results, try query refinement
    /// 3. If still insufficient, expand search with synonyms
    /// 4. If still insufficient, retry with increased k
    ///
    /// # Arguments
    ///
    /// * `query` - The original search query
    /// * `original_results` - Results from the initial search
    /// * `validation` - Validation result indicating relevance
    ///
    /// # Returns
    ///
    /// A [`CragResult`] containing the corrected results and metadata.
    pub async fn correct(
        &self,
        query: &str,
        original_results: Vec<SearchResult>,
        validation: ValidationResult,
    ) -> CragResult {
        let start_time = Instant::now();
        let mut actions = Vec::new();
        let mut current_results = original_results.clone();
        let mut current_confidence = validation.confidence;
        let mut search_attempts = 1usize;
        let original_count = original_results.len();

        // Action 1: Filter irrelevant results
        if !validation.relevant_indices.is_empty()
            && validation.relevant_indices.len() < original_results.len()
        {
            let filtered = self.filter_results(&original_results, &validation.relevant_indices);
            let removed_count = original_results.len().saturating_sub(filtered.len());

            if removed_count > 0 {
                actions.push(CorrectiveAction::filtered(removed_count));
                current_results = filtered;
            }
        }

        // Check if we have enough results after filtering
        if current_results.len() >= self.config.min_relevant_results {
            return self.build_result(ResultBuildParams {
                results: current_results,
                status: ValidationStatus::PartiallyRelevant,
                confidence: current_confidence,
                actions,
                original_count,
                search_attempts,
                start_time,
            });
        }

        // Action 2: Query refinement (if suggested)
        if self.config.enable_query_refinement {
            if let Some(refined) = &validation.suggested_refinement {
                match self
                    .retriever
                    .search(refined, self.config.min_relevant_results * 2)
                    .await
                {
                    Ok(new_results) => {
                        if !new_results.is_empty() {
                            actions.push(CorrectiveAction::refined(query, refined.clone()));
                            current_results = self.merge_results(current_results, new_results);
                            search_attempts += 1;

                            // Adjust confidence for refined query
                            current_confidence = (current_confidence + 0.1).min(1.0);
                        }
                    }
                    Err(_) => {
                        // Log error but continue with other corrections
                    }
                }
            }
        }

        // Check if we have enough results after refinement
        if current_results.len() >= self.config.min_relevant_results {
            return self.build_result(ResultBuildParams {
                results: current_results,
                status: ValidationStatus::Corrected,
                confidence: current_confidence,
                actions,
                original_count,
                search_attempts,
                start_time,
            });
        }

        // Action 3: Search expansion with synonyms
        if self.config.enable_search_expansion
            && current_results.len() < self.config.min_relevant_results
        {
            let expanded_queries = self.query_refiner.expand_query(query);
            let mut additional_queries = Vec::new();

            // Skip the first one (it's the original query)
            for expanded in expanded_queries.into_iter().skip(1) {
                if current_results.len() >= self.config.min_relevant_results {
                    break;
                }

                match self
                    .retriever
                    .search(&expanded, self.config.min_relevant_results)
                    .await
                {
                    Ok(new_results) => {
                        if !new_results.is_empty() {
                            additional_queries.push(expanded);
                            current_results = self.merge_results(current_results, new_results);
                            search_attempts += 1;
                        }
                    }
                    Err(_) => {
                        // Continue with other queries
                    }
                }
            }

            if !additional_queries.is_empty() {
                actions.push(CorrectiveAction::expanded(additional_queries));
            }
        }

        // Check if we have enough results after expansion
        if current_results.len() >= self.config.min_relevant_results {
            return self.build_result(ResultBuildParams {
                results: current_results,
                status: ValidationStatus::Corrected,
                confidence: current_confidence,
                actions,
                original_count,
                search_attempts,
                start_time,
            });
        }

        // Action 4: Retry with increased k
        if current_results.len() < self.config.min_relevant_results {
            let base_k = self.config.min_relevant_results * 2;

            for attempt in 1..=self.config.max_retries {
                if current_results.len() >= self.config.min_relevant_results {
                    break;
                }

                let expanded_k = base_k * (attempt + 1);
                match self.retriever.search(query, expanded_k).await {
                    Ok(new_results) => {
                        if !new_results.is_empty() {
                            actions.push(CorrectiveAction::retry(attempt));
                            current_results = self.merge_results(current_results, new_results);
                            search_attempts += 1;
                        }
                    }
                    Err(_) => {
                        // Continue with next attempt
                    }
                }
            }
        }

        // Determine final status
        let status = if current_results.is_empty() {
            ValidationStatus::NotFound
        } else if current_results.len() < self.config.min_relevant_results {
            // Lower confidence for insufficient results
            current_confidence = (current_confidence * 0.7).max(0.1);
            actions.push(CorrectiveAction::lowered_confidence(
                "insufficient results after correction attempts".to_string(),
            ));
            ValidationStatus::Corrected
        } else {
            ValidationStatus::Corrected
        };

        self.build_result(ResultBuildParams {
            results: current_results,
            status,
            confidence: current_confidence,
            actions,
            original_count,
            search_attempts,
            start_time,
        })
    }

    /// Filters results to keep only those at the specified indices.
    fn filter_results(
        &self,
        results: &[SearchResult],
        relevant_indices: &[usize],
    ) -> Vec<SearchResult> {
        let index_set: HashSet<usize> = relevant_indices.iter().copied().collect();

        results
            .iter()
            .enumerate()
            .filter(|(idx, _)| index_set.contains(idx))
            .map(|(_, result)| result.clone())
            .collect()
    }

    /// Merges results with deduplication by node_id.
    ///
    /// Results are deduplicated by `node.id` and re-sorted by score (descending).
    fn merge_results(
        &self,
        existing: Vec<SearchResult>,
        new: Vec<SearchResult>,
    ) -> Vec<SearchResult> {
        let mut seen_ids: HashSet<NodeId> = HashSet::new();
        let mut merged = Vec::with_capacity(existing.len() + new.len());

        // Add existing results first
        for result in existing {
            if seen_ids.insert(result.node.id) {
                merged.push(result);
            }
        }

        // Add new results if not duplicates
        for result in new {
            if seen_ids.insert(result.node.id) {
                merged.push(result);
            }
        }

        // Sort by score descending
        merged.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        merged
    }

    /// Builds the final CragResult with metadata.
    fn build_result(&self, params: ResultBuildParams) -> CragResult {
        let filtered_count = params.results.len();
        let duration_ms = params.start_time.elapsed().as_millis() as u64;

        // Calculate average score of final results
        let avg_score = if params.results.is_empty() {
            None
        } else {
            let total: f32 = params.results.iter().map(|r| r.score).sum();
            Some(total / params.results.len() as f32)
        };

        let metadata = CragMetadata {
            original_count: params.original_count,
            filtered_count,
            search_attempts: params.search_attempts,
            duration_ms,
            llm_calls: 0, // Corrector doesn't make LLM calls directly
            avg_relevance_score: avg_score,
        };

        CragResult {
            results: params.results,
            validation: params.status,
            confidence: params.confidence.clamp(0.0, 1.0),
            actions_taken: params.actions,
            metadata,
        }
    }
}

/// Parameters for building a CragResult.
struct ResultBuildParams {
    results: Vec<SearchResult>,
    status: ValidationStatus,
    confidence: f32,
    actions: Vec<CorrectiveAction>,
    original_count: usize,
    search_attempts: usize,
    start_time: Instant,
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use uuid::Uuid;

    /// Mock retriever for testing.
    struct MockRetriever {
        /// Results to return for each search.
        results: Vec<SearchResult>,
        /// Count of search calls.
        call_count: Arc<AtomicUsize>,
        /// Whether to simulate failure.
        should_fail: bool,
    }

    impl MockRetriever {
        fn new(results: Vec<SearchResult>) -> Self {
            Self {
                results,
                call_count: Arc::new(AtomicUsize::new(0)),
                should_fail: false,
            }
        }

        fn with_failure() -> Self {
            Self {
                results: Vec::new(),
                call_count: Arc::new(AtomicUsize::new(0)),
                should_fail: true,
            }
        }

        #[allow(dead_code)]
        fn call_count(&self) -> usize {
            self.call_count.load(Ordering::SeqCst)
        }
    }

    #[async_trait::async_trait]
    impl Retriever for MockRetriever {
        async fn search(&self, _query: &str, k: usize) -> anyhow::Result<Vec<SearchResult>> {
            self.call_count.fetch_add(1, Ordering::SeqCst);

            if self.should_fail {
                return Err(anyhow::anyhow!("mock failure"));
            }

            Ok(self.results.iter().take(k).cloned().collect())
        }
    }

    /// Creates a test SearchResult.
    fn make_result(name: &str, source: &str, score: f32) -> SearchResult {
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
                file_path: PathBuf::from(format!("src/{name}.py")),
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

    /// Creates a test SearchResult with specific UUID.
    fn make_result_with_id(id: Uuid, name: &str, score: f32) -> SearchResult {
        let mut result = make_result(name, &format!("def {name}(): pass"), score);
        result.node.id = id;
        result
    }

    #[tokio::test]
    async fn test_correct_filters_irrelevant_results() {
        let config = CragConfig::default().with_min_relevant_results(1);
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![
            make_result("handle_error", "def handle_error(): pass", 0.9),
            make_result("unrelated", "def unrelated(): pass", 0.3),
            make_result("process_error", "def process_error(): pass", 0.85),
        ];

        // Only indices 0 and 2 are relevant
        let validation = ValidationResult::partial(vec![0, 2], 0.7);

        let result = corrector
            .correct("error handling", original, validation)
            .await;

        assert_eq!(result.results.len(), 2);
        assert!(result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::FilteredResults { removed_count: 1 })));
    }

    #[tokio::test]
    async fn test_correct_uses_query_refinement() {
        let refined_results = vec![
            make_result("better_error", "def better_error(): pass", 0.95),
            make_result("error_handler", "def error_handler(): pass", 0.9),
        ];

        let config = CragConfig::default().with_min_relevant_results(2);
        let retriever = MockRetriever::new(refined_results);
        let corrector = CragCorrector::new(config, retriever);

        // Start with no results
        let original = vec![];
        let validation =
            ValidationResult::none_relevant().with_refinement("error handling function");

        let result = corrector.correct("error", original, validation).await;

        assert!(!result.results.is_empty());
        assert!(result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::RefinedQuery { .. })));
    }

    #[tokio::test]
    async fn test_correct_expands_search_with_synonyms() {
        let expanded_results = vec![make_result(
            "catch_exception",
            "def catch_exception(): pass",
            0.85,
        )];

        let config = CragConfig::default().with_min_relevant_results(2);
        let retriever = MockRetriever::new(expanded_results);
        let corrector = CragCorrector::new(config, retriever);

        // Start with one result
        let original = vec![make_result("handle_error", "def handle_error(): pass", 0.9)];
        let validation = ValidationResult::partial(vec![0], 0.5);

        let result = corrector
            .correct("handle error", original, validation)
            .await;

        // Should have attempted expansion
        let has_expansion = result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::ExpandedSearch { .. }));
        assert!(
            has_expansion || result.results.len() >= 2,
            "Expected expansion or sufficient results"
        );
    }

    #[tokio::test]
    async fn test_correct_retries_with_increased_k() {
        let retry_results = vec![
            make_result("func1", "def func1(): pass", 0.8),
            make_result("func2", "def func2(): pass", 0.75),
            make_result("func3", "def func3(): pass", 0.7),
        ];

        let config = CragConfig {
            min_relevant_results: 3,
            max_retries: 2,
            enable_query_refinement: false,
            enable_search_expansion: false,
            ..CragConfig::default()
        };
        let retriever = MockRetriever::new(retry_results);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![make_result("func0", "def func0(): pass", 0.9)];
        let validation = ValidationResult::partial(vec![0], 0.5);

        let result = corrector.correct("function", original, validation).await;

        // Should have retry actions
        let has_retry = result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::RetrySearch { .. }));
        assert!(has_retry, "Expected retry action");
    }

    #[tokio::test]
    async fn test_correct_handles_no_relevant_results() {
        let config = CragConfig {
            max_retries: 1,
            enable_query_refinement: false,
            enable_search_expansion: false,
            ..CragConfig::default()
        };
        let retriever = MockRetriever::new(vec![]); // Returns empty
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![];
        let validation = ValidationResult::none_relevant();

        let result = corrector.correct("nonexistent", original, validation).await;

        assert_eq!(result.validation, ValidationStatus::NotFound);
        assert!(result.results.is_empty());
    }

    #[tokio::test]
    async fn test_correct_returns_partially_relevant_when_enough_results() {
        let config = CragConfig::default().with_min_relevant_results(2);
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![
            make_result("func1", "def func1(): pass", 0.9),
            make_result("func2", "def func2(): pass", 0.85),
            make_result("irrelevant", "def irrelevant(): pass", 0.3),
        ];

        let validation = ValidationResult::partial(vec![0, 1], 0.8);

        let result = corrector.correct("function", original, validation).await;

        assert_eq!(result.validation, ValidationStatus::PartiallyRelevant);
        assert_eq!(result.results.len(), 2);
    }

    #[tokio::test]
    async fn test_correct_handles_retriever_failures() {
        let config = CragConfig::default();
        let retriever = MockRetriever::with_failure();
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![make_result("func1", "def func1(): pass", 0.5)];
        let validation = ValidationResult::partial(vec![0], 0.5).with_refinement("better query");

        // Should not panic despite failures
        let result = corrector.correct("query", original, validation).await;

        // Should still return something
        assert!(!result.results.is_empty() || result.validation == ValidationStatus::NotFound);
    }

    #[tokio::test]
    async fn test_merge_results_deduplicates() {
        let config = CragConfig::default();
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let id1 = Uuid::new_v4();
        let id2 = Uuid::new_v4();

        let existing = vec![
            make_result_with_id(id1, "func1", 0.9),
            make_result_with_id(id2, "func2", 0.8),
        ];

        let new = vec![
            make_result_with_id(id1, "func1", 0.85), // Duplicate
            make_result_with_id(Uuid::new_v4(), "func3", 0.7),
        ];

        let merged = corrector.merge_results(existing, new);

        assert_eq!(merged.len(), 3, "Should have 3 unique results");

        // Should be sorted by score descending
        for i in 0..merged.len() - 1 {
            assert!(
                merged[i].score >= merged[i + 1].score,
                "Results should be sorted by score descending"
            );
        }
    }

    #[tokio::test]
    async fn test_merge_results_sorts_by_score() {
        let config = CragConfig::default();
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let existing = vec![make_result("low", "def low(): pass", 0.3)];

        let new = vec![
            make_result("high", "def high(): pass", 0.95),
            make_result("mid", "def mid(): pass", 0.6),
        ];

        let merged = corrector.merge_results(existing, new);

        assert_eq!(merged.len(), 3);
        assert!((merged[0].score - 0.95).abs() < f32::EPSILON);
        assert!((merged[1].score - 0.6).abs() < f32::EPSILON);
        assert!((merged[2].score - 0.3).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn test_correct_builds_metadata() {
        let config = CragConfig::default().with_min_relevant_results(1);
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![
            make_result("func1", "def func1(): pass", 0.9),
            make_result("func2", "def func2(): pass", 0.8),
        ];

        let validation = ValidationResult::partial(vec![0], 0.7);

        let result = corrector.correct("function", original, validation).await;

        assert_eq!(result.metadata.original_count, 2);
        assert!(result.metadata.filtered_count >= 1);
        assert!(result.metadata.search_attempts >= 1);
        assert!(result.metadata.avg_relevance_score.is_some());
    }

    #[tokio::test]
    async fn test_correct_records_all_actions() {
        let new_results = vec![make_result("new_func", "def new_func(): pass", 0.7)];

        let config = CragConfig {
            min_relevant_results: 5,
            max_retries: 1,
            enable_query_refinement: true,
            enable_search_expansion: true,
            ..CragConfig::default()
        };
        let retriever = MockRetriever::new(new_results);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![make_result("func1", "def func1(): pass", 0.9)];
        let validation = ValidationResult::partial(vec![0], 0.5).with_refinement("better query");

        let result = corrector
            .correct("handle error", original, validation)
            .await;

        // Should have multiple actions
        assert!(
            !result.actions_taken.is_empty(),
            "Should have recorded actions"
        );
    }

    #[tokio::test]
    async fn test_correct_lowers_confidence_when_insufficient() {
        let config = CragConfig {
            min_relevant_results: 10,
            max_retries: 1,
            enable_query_refinement: false,
            enable_search_expansion: false,
            ..CragConfig::default()
        };
        let retriever = MockRetriever::new(vec![]); // Returns empty
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![make_result("func1", "def func1(): pass", 0.5)];
        let validation = ValidationResult::partial(vec![0], 0.8);

        let result = corrector.correct("query", original, validation).await;

        // Confidence should be lowered
        assert!(
            result.confidence < 0.8,
            "Confidence should be lowered for insufficient results"
        );

        // Should have LoweredConfidence action
        let has_lowered = result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::LoweredConfidence { .. }));
        assert!(has_lowered, "Should have LoweredConfidence action");
    }

    #[test]
    fn test_filter_results() {
        let config = CragConfig::default();
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let results = vec![
            make_result("a", "pass", 0.9),
            make_result("b", "pass", 0.8),
            make_result("c", "pass", 0.7),
            make_result("d", "pass", 0.6),
        ];

        let filtered = corrector.filter_results(&results, &[0, 2]);

        assert_eq!(filtered.len(), 2);
        assert_eq!(filtered[0].node.name, "a");
        assert_eq!(filtered[1].node.name, "c");
    }

    #[test]
    fn test_filter_results_empty_indices() {
        let config = CragConfig::default();
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let results = vec![make_result("a", "pass", 0.9), make_result("b", "pass", 0.8)];

        let filtered = corrector.filter_results(&results, &[]);

        assert!(filtered.is_empty());
    }

    #[test]
    fn test_filter_results_all_indices() {
        let config = CragConfig::default();
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let results = vec![make_result("a", "pass", 0.9), make_result("b", "pass", 0.8)];

        let filtered = corrector.filter_results(&results, &[0, 1]);

        assert_eq!(filtered.len(), 2);
    }

    #[tokio::test]
    async fn test_correct_skips_disabled_refinement() {
        let config = CragConfig {
            enable_query_refinement: false,
            ..CragConfig::default()
        };
        let retriever = MockRetriever::new(vec![]);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![];
        let validation = ValidationResult::none_relevant().with_refinement("should not be used");

        let result = corrector.correct("query", original, validation).await;

        // Should not have RefinedQuery action
        let has_refined = result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::RefinedQuery { .. }));
        assert!(!has_refined, "Should not refine when disabled");
    }

    #[tokio::test]
    async fn test_correct_skips_disabled_expansion() {
        let config = CragConfig {
            enable_search_expansion: false,
            min_relevant_results: 5,
            ..CragConfig::default()
        };
        let retriever = MockRetriever::new(vec![make_result("new", "pass", 0.8)]);
        let corrector = CragCorrector::new(config, retriever);

        let original = vec![make_result("func", "pass", 0.7)];
        let validation = ValidationResult::partial(vec![0], 0.5);

        let result = corrector
            .correct("handle error", original, validation)
            .await;

        // Should not have ExpandedSearch action
        let has_expanded = result
            .actions_taken
            .iter()
            .any(|a| matches!(a, CorrectiveAction::ExpandedSearch { .. }));
        assert!(!has_expanded, "Should not expand when disabled");
    }
}
