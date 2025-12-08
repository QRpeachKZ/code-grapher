//! CRAG (Corrective RAG) configuration types.
//!
//! This module provides configuration for the CRAG retrieval enhancement system,
//! which validates and corrects search results to improve retrieval quality.

use serde::{Deserialize, Serialize};

/// Validation method for determining result relevance.
///
/// Controls how CRAG determines whether retrieved documents are relevant
/// to the query. Different methods offer trade-offs between speed and accuracy.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationMethod {
    /// Fast rule-based validation using heuristics only.
    ///
    /// Uses keyword matching, semantic similarity thresholds, and
    /// structural analysis. No external API calls required.
    /// Best for: High-throughput scenarios, cost-sensitive deployments.
    RuleBased,

    /// Accurate LLM-based validation.
    ///
    /// Uses a language model to assess relevance between query and results.
    /// More accurate but requires LLM API access and incurs latency/cost.
    /// Best for: High-stakes queries, complex semantic matching.
    LlmBased,

    /// Hybrid approach: rule-based first, LLM for uncertain cases.
    ///
    /// Applies fast rule-based validation first. Only invokes LLM for
    /// results that fall in an "uncertain" confidence range.
    /// Best for: Balanced accuracy/cost, production deployments.
    #[default]
    Hybrid,
}

impl ValidationMethod {
    /// Returns true if this method requires LLM access.
    #[must_use]
    pub const fn requires_llm(&self) -> bool {
        matches!(self, Self::LlmBased | Self::Hybrid)
    }

    /// Returns the method name as a string slice.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::RuleBased => "rule_based",
            Self::LlmBased => "llm_based",
            Self::Hybrid => "hybrid",
        }
    }
}

/// Configuration for the CRAG (Corrective RAG) system.
///
/// CRAG enhances standard RAG retrieval by validating results and
/// applying corrective actions when results are deemed irrelevant or
/// partially relevant.
///
/// # Example
///
/// ```rust
/// use code_grapher_retriever::crag::{CragConfig, ValidationMethod};
///
/// let config = CragConfig::default();
/// assert!(config.enabled);
/// assert_eq!(config.relevance_threshold, 0.4);
///
/// let strict_config = CragConfig {
///     relevance_threshold: 0.6,
///     min_relevant_results: 3,
///     validation_method: ValidationMethod::LlmBased,
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CragConfig {
    /// Whether CRAG is enabled.
    ///
    /// When disabled, search results are returned without validation
    /// or correction. Default: `true`.
    pub enabled: bool,

    /// Method used to validate result relevance.
    ///
    /// See [`ValidationMethod`] for available options.
    /// Default: [`ValidationMethod::Hybrid`].
    pub validation_method: ValidationMethod,

    /// Minimum relevance score threshold (0.0 - 1.0).
    ///
    /// Results with scores below this threshold are considered
    /// potentially irrelevant and may trigger corrective actions.
    /// Default: `0.4`.
    pub relevance_threshold: f32,

    /// Minimum number of results that must be relevant.
    ///
    /// If fewer than this many results pass validation, CRAG will
    /// attempt corrective actions (query refinement, search expansion).
    /// Default: `2`.
    pub min_relevant_results: usize,

    /// Maximum retry attempts for search.
    ///
    /// When results are deemed irrelevant, CRAG may retry with refined
    /// queries. This limits the number of retry attempts.
    /// Default: `2`.
    pub max_retries: usize,

    /// Enable query refinement for failed searches.
    ///
    /// When enabled, CRAG will attempt to refine ambiguous or too-broad
    /// queries to improve result relevance. Default: `true`.
    pub enable_query_refinement: bool,

    /// Enable search expansion for low-result queries.
    ///
    /// When enabled, CRAG will generate additional related queries
    /// to expand the search space when initial results are insufficient.
    /// Default: `true`.
    pub enable_search_expansion: bool,

    /// Confidence threshold for hybrid validation.
    ///
    /// In hybrid mode, results with confidence between
    /// `uncertain_threshold_low` and `uncertain_threshold_high`
    /// are escalated to LLM validation. Default: `0.3`.
    pub uncertain_threshold_low: f32,

    /// Upper confidence threshold for hybrid validation.
    ///
    /// Results above this threshold are accepted without LLM check.
    /// Default: `0.7`.
    pub uncertain_threshold_high: f32,
}

impl Default for CragConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            validation_method: ValidationMethod::default(),
            relevance_threshold: 0.4,
            min_relevant_results: 2,
            max_retries: 2,
            enable_query_refinement: true,
            enable_search_expansion: true,
            uncertain_threshold_low: 0.3,
            uncertain_threshold_high: 0.7,
        }
    }
}

impl CragConfig {
    /// Creates a new CRAG configuration with default values.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a disabled CRAG configuration (passthrough mode).
    #[must_use]
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Self::default()
        }
    }

    /// Creates a configuration optimized for fast rule-based validation.
    ///
    /// No LLM calls, lower accuracy but faster and cheaper.
    #[must_use]
    pub fn fast() -> Self {
        Self {
            validation_method: ValidationMethod::RuleBased,
            max_retries: 1,
            enable_search_expansion: false,
            ..Self::default()
        }
    }

    /// Creates a configuration optimized for accuracy using LLM validation.
    ///
    /// Higher accuracy but slower and requires LLM API access.
    #[must_use]
    pub fn accurate() -> Self {
        Self {
            validation_method: ValidationMethod::LlmBased,
            relevance_threshold: 0.5,
            min_relevant_results: 3,
            max_retries: 3,
            ..Self::default()
        }
    }

    /// Sets the relevance threshold, clamping to valid range.
    #[must_use]
    pub fn with_relevance_threshold(mut self, threshold: f32) -> Self {
        self.relevance_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Sets the validation method.
    #[must_use]
    pub fn with_validation_method(mut self, method: ValidationMethod) -> Self {
        self.validation_method = method;
        self
    }

    /// Sets the minimum relevant results count.
    #[must_use]
    pub fn with_min_relevant_results(mut self, count: usize) -> Self {
        self.min_relevant_results = count;
        self
    }

    /// Validates the configuration and returns any issues found.
    ///
    /// Returns `None` if configuration is valid, or `Some(message)`
    /// describing the validation error.
    #[must_use]
    pub fn validate(&self) -> Option<String> {
        if self.relevance_threshold < 0.0 || self.relevance_threshold > 1.0 {
            return Some(format!(
                "relevance_threshold must be between 0.0 and 1.0, got {}",
                self.relevance_threshold
            ));
        }

        if self.uncertain_threshold_low >= self.uncertain_threshold_high {
            return Some(format!(
                "uncertain_threshold_low ({}) must be less than uncertain_threshold_high ({})",
                self.uncertain_threshold_low, self.uncertain_threshold_high
            ));
        }

        if self.max_retries > 10 {
            return Some(format!(
                "max_retries should not exceed 10, got {}",
                self.max_retries
            ));
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = CragConfig::default();
        assert!(config.enabled);
        assert_eq!(config.validation_method, ValidationMethod::Hybrid);
        assert!((config.relevance_threshold - 0.4).abs() < f32::EPSILON);
        assert_eq!(config.min_relevant_results, 2);
        assert_eq!(config.max_retries, 2);
        assert!(config.enable_query_refinement);
        assert!(config.enable_search_expansion);
    }

    #[test]
    fn test_disabled_config() {
        let config = CragConfig::disabled();
        assert!(!config.enabled);
    }

    #[test]
    fn test_fast_config() {
        let config = CragConfig::fast();
        assert_eq!(config.validation_method, ValidationMethod::RuleBased);
        assert_eq!(config.max_retries, 1);
        assert!(!config.enable_search_expansion);
    }

    #[test]
    fn test_accurate_config() {
        let config = CragConfig::accurate();
        assert_eq!(config.validation_method, ValidationMethod::LlmBased);
        assert_eq!(config.min_relevant_results, 3);
        assert_eq!(config.max_retries, 3);
    }

    #[test]
    fn test_with_relevance_threshold_clamping() {
        let config = CragConfig::default().with_relevance_threshold(1.5);
        assert!((config.relevance_threshold - 1.0).abs() < f32::EPSILON);

        let config = CragConfig::default().with_relevance_threshold(-0.5);
        assert!((config.relevance_threshold - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_validation_method_requires_llm() {
        assert!(!ValidationMethod::RuleBased.requires_llm());
        assert!(ValidationMethod::LlmBased.requires_llm());
        assert!(ValidationMethod::Hybrid.requires_llm());
    }

    #[test]
    fn test_validation_method_as_str() {
        assert_eq!(ValidationMethod::RuleBased.as_str(), "rule_based");
        assert_eq!(ValidationMethod::LlmBased.as_str(), "llm_based");
        assert_eq!(ValidationMethod::Hybrid.as_str(), "hybrid");
    }

    #[test]
    fn test_config_validation() {
        let valid = CragConfig::default();
        assert!(valid.validate().is_none());

        let invalid_threshold = CragConfig {
            relevance_threshold: 1.5,
            ..Default::default()
        };
        assert!(invalid_threshold.validate().is_some());

        let invalid_uncertain = CragConfig {
            uncertain_threshold_low: 0.8,
            uncertain_threshold_high: 0.5,
            ..Default::default()
        };
        assert!(invalid_uncertain.validate().is_some());

        let invalid_retries = CragConfig {
            max_retries: 100,
            ..Default::default()
        };
        assert!(invalid_retries.validate().is_some());
    }

    #[test]
    fn test_serde_roundtrip() {
        let config = CragConfig::default();
        let json = serde_json::to_string(&config).expect("serialize");
        let parsed: CragConfig = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(config.enabled, parsed.enabled);
        assert_eq!(config.validation_method, parsed.validation_method);
        assert!((config.relevance_threshold - parsed.relevance_threshold).abs() < f32::EPSILON);
    }
}
