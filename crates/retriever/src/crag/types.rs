//! CRAG (Corrective RAG) core types.
//!
//! This module defines the types used for CRAG result validation,
//! corrective actions, and metadata tracking.

use code_grapher_core::SearchResult;
use serde::{Deserialize, Serialize};

/// Status of validation for a search result set.
///
/// Indicates the outcome of CRAG validation and whether
/// corrective actions were applied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationStatus {
    /// All results are deemed relevant to the query.
    ///
    /// No corrective actions were needed.
    #[default]
    Relevant,

    /// Some results are relevant, but others were filtered out.
    ///
    /// Partial match - some useful results found but with mixed quality.
    PartiallyRelevant,

    /// Results were corrected through query refinement or expansion.
    ///
    /// Initial results were insufficient, but corrective actions
    /// succeeded in finding relevant results.
    Corrected,

    /// No relevant results found despite correction attempts.
    ///
    /// CRAG exhausted all retry and expansion options without
    /// finding sufficiently relevant results.
    NotFound,
}

impl ValidationStatus {
    /// Returns true if the status indicates successful retrieval.
    #[must_use]
    pub const fn is_success(&self) -> bool {
        matches!(
            self,
            Self::Relevant | Self::PartiallyRelevant | Self::Corrected
        )
    }

    /// Returns true if corrective actions were applied.
    #[must_use]
    pub const fn was_corrected(&self) -> bool {
        matches!(self, Self::Corrected)
    }

    /// Returns the status name as a string slice.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Relevant => "relevant",
            Self::PartiallyRelevant => "partially_relevant",
            Self::Corrected => "corrected",
            Self::NotFound => "not_found",
        }
    }
}

/// Corrective action taken by CRAG to improve results.
///
/// Tracks what actions were applied during the CRAG process,
/// useful for debugging and understanding retrieval behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum CorrectiveAction {
    /// Low-relevance results were filtered out.
    FilteredResults {
        /// Number of results removed.
        removed_count: usize,
    },

    /// Query was refined to be more specific.
    RefinedQuery {
        /// Original user query.
        original: String,
        /// Refined query used for retry.
        refined: String,
    },

    /// Search was retried with current or refined query.
    RetrySearch {
        /// Retry attempt number (1-indexed).
        attempt: usize,
    },

    /// Search was expanded with additional related queries.
    ExpandedSearch {
        /// Additional queries generated for expansion.
        additional_queries: Vec<String>,
    },

    /// Confidence was lowered due to quality issues.
    LoweredConfidence {
        /// Reason for confidence reduction.
        reason: String,
    },

    /// Results were reranked based on relevance.
    RerankedResults {
        /// Number of results that changed position.
        positions_changed: usize,
    },

    /// Used web search fallback (for external knowledge).
    WebSearchFallback {
        /// Query sent to web search.
        query: String,
    },
}

impl CorrectiveAction {
    /// Returns the action type as a string slice.
    #[must_use]
    pub const fn action_type(&self) -> &'static str {
        match self {
            Self::FilteredResults { .. } => "filtered_results",
            Self::RefinedQuery { .. } => "refined_query",
            Self::RetrySearch { .. } => "retry_search",
            Self::ExpandedSearch { .. } => "expanded_search",
            Self::LoweredConfidence { .. } => "lowered_confidence",
            Self::RerankedResults { .. } => "reranked_results",
            Self::WebSearchFallback { .. } => "web_search_fallback",
        }
    }

    /// Creates a FilteredResults action.
    #[must_use]
    pub const fn filtered(removed_count: usize) -> Self {
        Self::FilteredResults { removed_count }
    }

    /// Creates a RefinedQuery action.
    #[must_use]
    pub fn refined(original: impl Into<String>, refined: impl Into<String>) -> Self {
        Self::RefinedQuery {
            original: original.into(),
            refined: refined.into(),
        }
    }

    /// Creates a RetrySearch action.
    #[must_use]
    pub const fn retry(attempt: usize) -> Self {
        Self::RetrySearch { attempt }
    }

    /// Creates an ExpandedSearch action.
    #[must_use]
    pub fn expanded(additional_queries: Vec<String>) -> Self {
        Self::ExpandedSearch { additional_queries }
    }

    /// Creates a LoweredConfidence action.
    #[must_use]
    pub fn lowered_confidence(reason: impl Into<String>) -> Self {
        Self::LoweredConfidence {
            reason: reason.into(),
        }
    }
}

/// Metadata about CRAG processing for diagnostics.
///
/// Provides statistics and timing information about the CRAG
/// validation and correction process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CragMetadata {
    /// Number of results before CRAG processing.
    pub original_count: usize,

    /// Number of results after CRAG processing.
    pub filtered_count: usize,

    /// Total number of search attempts (including retries).
    pub search_attempts: usize,

    /// Total duration of CRAG processing in milliseconds.
    pub duration_ms: u64,

    /// Number of LLM validation calls made (if using LLM validation).
    pub llm_calls: usize,

    /// Average relevance score of final results.
    pub avg_relevance_score: Option<f32>,
}

impl Default for CragMetadata {
    fn default() -> Self {
        Self {
            original_count: 0,
            filtered_count: 0,
            search_attempts: 1,
            duration_ms: 0,
            llm_calls: 0,
            avg_relevance_score: None,
        }
    }
}

impl CragMetadata {
    /// Creates new metadata with initial result count.
    #[must_use]
    pub fn new(original_count: usize) -> Self {
        Self {
            original_count,
            filtered_count: original_count,
            ..Self::default()
        }
    }

    /// Returns the number of results filtered out.
    #[must_use]
    pub fn removed_count(&self) -> usize {
        self.original_count.saturating_sub(self.filtered_count)
    }

    /// Returns the filter ratio (0.0 = none filtered, 1.0 = all filtered).
    #[must_use]
    pub fn filter_ratio(&self) -> f32 {
        if self.original_count == 0 {
            0.0
        } else {
            self.removed_count() as f32 / self.original_count as f32
        }
    }

    /// Records the final result count after filtering.
    pub fn set_filtered_count(&mut self, count: usize) {
        self.filtered_count = count;
    }

    /// Increments the search attempt counter.
    pub fn increment_attempts(&mut self) {
        self.search_attempts = self.search_attempts.saturating_add(1);
    }

    /// Increments the LLM call counter.
    pub fn increment_llm_calls(&mut self) {
        self.llm_calls = self.llm_calls.saturating_add(1);
    }

    /// Sets the processing duration.
    pub fn set_duration(&mut self, duration_ms: u64) {
        self.duration_ms = duration_ms;
    }

    /// Sets the average relevance score.
    pub fn set_avg_score(&mut self, score: f32) {
        self.avg_relevance_score = Some(score.clamp(0.0, 1.0));
    }
}

/// Result of CRAG-enhanced retrieval.
///
/// Contains the final search results along with validation status,
/// confidence score, and details about any corrective actions taken.
///
/// # Example
///
/// ```rust,ignore
/// use code_grapher_retriever::crag::{CragResult, ValidationStatus};
///
/// let result = crag_retriever.search("error handling").await?;
///
/// if result.validation.is_success() {
///     println!("Found {} results with confidence {:.2}",
///         result.results.len(),
///         result.confidence
///     );
/// }
///
/// for action in &result.actions_taken {
///     println!("Action: {:?}", action);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct CragResult {
    /// Final search results after CRAG processing.
    pub results: Vec<SearchResult>,

    /// Validation status indicating result quality.
    pub validation: ValidationStatus,

    /// Overall confidence score (0.0 - 1.0) in result relevance.
    ///
    /// Higher values indicate greater confidence that results
    /// are relevant to the query.
    pub confidence: f32,

    /// List of corrective actions applied during processing.
    pub actions_taken: Vec<CorrectiveAction>,

    /// Processing metadata for diagnostics.
    pub metadata: CragMetadata,
}

impl CragResult {
    /// Creates a new CRAG result with the given search results.
    #[must_use]
    pub fn new(results: Vec<SearchResult>) -> Self {
        let count = results.len();
        Self {
            results,
            validation: ValidationStatus::Relevant,
            confidence: 1.0,
            actions_taken: Vec::new(),
            metadata: CragMetadata::new(count),
        }
    }

    /// Creates a result indicating no relevant results were found.
    #[must_use]
    pub fn not_found() -> Self {
        Self {
            results: Vec::new(),
            validation: ValidationStatus::NotFound,
            confidence: 0.0,
            actions_taken: Vec::new(),
            metadata: CragMetadata::default(),
        }
    }

    /// Creates a result with passthrough (no CRAG processing).
    ///
    /// Used when CRAG is disabled in configuration.
    #[must_use]
    pub fn passthrough(results: Vec<SearchResult>) -> Self {
        let count = results.len();
        Self {
            results,
            validation: ValidationStatus::Relevant,
            confidence: 1.0,
            actions_taken: Vec::new(),
            metadata: CragMetadata::new(count),
        }
    }

    /// Returns true if results were found.
    #[must_use]
    pub fn has_results(&self) -> bool {
        !self.results.is_empty()
    }

    /// Returns the number of final results.
    #[must_use]
    pub fn result_count(&self) -> usize {
        self.results.len()
    }

    /// Returns true if this result is considered successful.
    #[must_use]
    pub fn is_success(&self) -> bool {
        self.validation.is_success() && self.has_results()
    }

    /// Sets the validation status.
    pub fn set_validation(&mut self, status: ValidationStatus) {
        self.validation = status;
    }

    /// Sets the confidence score, clamping to valid range.
    pub fn set_confidence(&mut self, confidence: f32) {
        self.confidence = confidence.clamp(0.0, 1.0);
    }

    /// Records a corrective action.
    pub fn record_action(&mut self, action: CorrectiveAction) {
        self.actions_taken.push(action);
    }

    /// Updates results and filtered count.
    pub fn set_results(&mut self, results: Vec<SearchResult>) {
        self.metadata.set_filtered_count(results.len());
        self.results = results;
    }
}

// ============================================================================
// Validation types
// ============================================================================

/// Result from validation of a single result or result set.
///
/// Used by validators to communicate validation outcomes back to
/// the CRAG orchestrator.
#[derive(Debug, Clone)]
pub struct ValidationResult {
    /// Indices of results deemed relevant (into original results vec).
    pub relevant_indices: Vec<usize>,

    /// Overall confidence in the validation (0.0 - 1.0).
    pub confidence: f32,

    /// Whether corrective action is recommended.
    pub needs_correction: bool,

    /// Suggested query refinement if applicable.
    pub suggested_refinement: Option<String>,
}

impl ValidationResult {
    /// Creates a validation result where all results are relevant.
    #[must_use]
    pub fn all_relevant(count: usize, confidence: f32) -> Self {
        Self {
            relevant_indices: (0..count).collect(),
            confidence: confidence.clamp(0.0, 1.0),
            needs_correction: false,
            suggested_refinement: None,
        }
    }

    /// Creates a validation result where no results are relevant.
    #[must_use]
    pub fn none_relevant() -> Self {
        Self {
            relevant_indices: Vec::new(),
            confidence: 0.0,
            needs_correction: true,
            suggested_refinement: None,
        }
    }

    /// Creates a validation result with specific relevant indices.
    #[must_use]
    pub fn partial(relevant_indices: Vec<usize>, confidence: f32) -> Self {
        Self {
            relevant_indices,
            confidence: confidence.clamp(0.0, 1.0),
            needs_correction: false,
            suggested_refinement: None,
        }
    }

    /// Adds a suggested query refinement.
    #[must_use]
    pub fn with_refinement(mut self, refinement: impl Into<String>) -> Self {
        self.suggested_refinement = Some(refinement.into());
        self.needs_correction = true;
        self
    }

    /// Returns the count of relevant results.
    #[must_use]
    pub fn relevant_count(&self) -> usize {
        self.relevant_indices.len()
    }
}

/// Parsed query terms for rule-based validation.
///
/// Extracts keywords and query characteristics to support
/// fast heuristic-based relevance assessment.
#[derive(Debug, Clone, Default)]
pub struct QueryTerms {
    /// Extracted keywords from the query.
    pub keywords: Vec<String>,

    /// Whether the query appears to be about tests.
    pub is_test_query: bool,

    /// Whether the query is asking for a specific symbol by name.
    pub is_exact_symbol_query: bool,

    /// File path filter if specified in query.
    /// Reserved for future use (file-scoped queries).
    #[allow(dead_code)]
    pub file_filter: Option<String>,
}

impl QueryTerms {
    /// Creates new query terms from extracted keywords.
    #[must_use]
    pub fn new(keywords: Vec<String>) -> Self {
        Self {
            keywords,
            ..Self::default()
        }
    }

    /// Sets the test query flag.
    #[must_use]
    pub fn with_test_flag(mut self, is_test: bool) -> Self {
        self.is_test_query = is_test;
        self
    }

    /// Sets the exact symbol query flag.
    #[must_use]
    pub fn with_exact_symbol_flag(mut self, is_exact: bool) -> Self {
        self.is_exact_symbol_query = is_exact;
        self
    }

    /// Sets the file filter.
    /// Reserved for future use (file-scoped queries).
    #[must_use]
    #[allow(dead_code)]
    pub fn with_file_filter(mut self, filter: impl Into<String>) -> Self {
        self.file_filter = Some(filter.into());
        self
    }

    /// Returns true if query has meaningful keywords.
    #[must_use]
    #[allow(dead_code)]
    pub fn has_keywords(&self) -> bool {
        !self.keywords.is_empty()
    }

    /// Returns the keyword count.
    #[must_use]
    #[allow(dead_code)]
    pub fn keyword_count(&self) -> usize {
        self.keywords.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validation_status_methods() {
        assert!(ValidationStatus::Relevant.is_success());
        assert!(ValidationStatus::PartiallyRelevant.is_success());
        assert!(ValidationStatus::Corrected.is_success());
        assert!(!ValidationStatus::NotFound.is_success());

        assert!(!ValidationStatus::Relevant.was_corrected());
        assert!(ValidationStatus::Corrected.was_corrected());
    }

    #[test]
    fn test_validation_status_as_str() {
        assert_eq!(ValidationStatus::Relevant.as_str(), "relevant");
        assert_eq!(
            ValidationStatus::PartiallyRelevant.as_str(),
            "partially_relevant"
        );
        assert_eq!(ValidationStatus::Corrected.as_str(), "corrected");
        assert_eq!(ValidationStatus::NotFound.as_str(), "not_found");
    }

    #[test]
    fn test_corrective_action_constructors() {
        let filtered = CorrectiveAction::filtered(5);
        assert_eq!(filtered.action_type(), "filtered_results");

        let refined = CorrectiveAction::refined("original", "refined");
        assert_eq!(refined.action_type(), "refined_query");

        let retry = CorrectiveAction::retry(2);
        assert_eq!(retry.action_type(), "retry_search");

        let expanded = CorrectiveAction::expanded(vec!["q1".to_string()]);
        assert_eq!(expanded.action_type(), "expanded_search");

        let lowered = CorrectiveAction::lowered_confidence("low scores");
        assert_eq!(lowered.action_type(), "lowered_confidence");
    }

    #[test]
    fn test_crag_metadata_default() {
        let meta = CragMetadata::default();
        assert_eq!(meta.original_count, 0);
        assert_eq!(meta.filtered_count, 0);
        assert_eq!(meta.search_attempts, 1);
        assert_eq!(meta.duration_ms, 0);
        assert_eq!(meta.llm_calls, 0);
        assert!(meta.avg_relevance_score.is_none());
    }

    #[test]
    fn test_crag_metadata_calculations() {
        let mut meta = CragMetadata::new(10);
        meta.set_filtered_count(7);

        assert_eq!(meta.removed_count(), 3);
        assert!((meta.filter_ratio() - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn test_crag_metadata_empty() {
        let meta = CragMetadata::new(0);
        assert_eq!(meta.filter_ratio(), 0.0);
    }

    #[test]
    fn test_crag_result_new() {
        let result = CragResult::new(Vec::new());
        assert!(result.results.is_empty());
        assert_eq!(result.validation, ValidationStatus::Relevant);
        assert!((result.confidence - 1.0).abs() < f32::EPSILON);
        assert!(result.actions_taken.is_empty());
    }

    #[test]
    fn test_crag_result_not_found() {
        let result = CragResult::not_found();
        assert!(!result.has_results());
        assert_eq!(result.validation, ValidationStatus::NotFound);
        assert!((result.confidence - 0.0).abs() < f32::EPSILON);
        assert!(!result.is_success());
    }

    #[test]
    fn test_crag_result_confidence_clamping() {
        let mut result = CragResult::new(Vec::new());
        result.set_confidence(1.5);
        assert!((result.confidence - 1.0).abs() < f32::EPSILON);

        result.set_confidence(-0.5);
        assert!((result.confidence - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_validation_result_all_relevant() {
        let result = ValidationResult::all_relevant(5, 0.9);
        assert_eq!(result.relevant_count(), 5);
        assert!((result.confidence - 0.9).abs() < f32::EPSILON);
        assert!(!result.needs_correction);
    }

    #[test]
    fn test_validation_result_none_relevant() {
        let result = ValidationResult::none_relevant();
        assert_eq!(result.relevant_count(), 0);
        assert!(result.needs_correction);
    }

    #[test]
    fn test_validation_result_with_refinement() {
        let result =
            ValidationResult::partial(vec![0, 2], 0.6).with_refinement("more specific query");
        assert!(result.needs_correction);
        assert!(result.suggested_refinement.is_some());
    }

    #[test]
    fn test_query_terms() {
        let terms = QueryTerms::new(vec!["error".to_string(), "handling".to_string()])
            .with_test_flag(true)
            .with_file_filter("src/");

        assert!(terms.has_keywords());
        assert_eq!(terms.keyword_count(), 2);
        assert!(terms.is_test_query);
        assert_eq!(terms.file_filter.as_deref(), Some("src/"));
    }

    #[test]
    fn test_serde_validation_status() {
        let status = ValidationStatus::PartiallyRelevant;
        let json = serde_json::to_string(&status).expect("serialize");
        assert!(json.contains("partially_relevant"));

        let parsed: ValidationStatus = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(parsed, status);
    }

    #[test]
    fn test_serde_corrective_action() {
        let action = CorrectiveAction::RefinedQuery {
            original: "foo".to_string(),
            refined: "foo bar".to_string(),
        };
        let json = serde_json::to_string(&action).expect("serialize");
        assert!(json.contains("refined_query"));
        assert!(json.contains("foo bar"));
    }
}
