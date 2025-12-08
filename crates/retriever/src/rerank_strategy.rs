//! Rerank strategy and decision making.
//!
//! This module provides the strategy enum and decision logic for
//! determining when to apply reranking based on query analysis.

use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::rerank_signals::RerankSignals;

/// Reranking strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RerankStrategy {
    /// Smart heuristics decide based on query complexity.
    #[default]
    Auto,
    /// Always use reranking for maximum precision.
    Always,
    /// Never use reranking for fastest response.
    Never,
}

impl RerankStrategy {
    /// Get string representation.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Always => "always",
            Self::Never => "never",
        }
    }
}

impl FromStr for RerankStrategy {
    type Err = std::convert::Infallible;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s.to_lowercase().as_str() {
            "always" => Self::Always,
            "never" => Self::Never,
            _ => Self::Auto,
        })
    }
}

/// Result of rerank decision.
#[derive(Debug, Clone)]
pub struct RerankDecision {
    /// Whether to use reranking.
    pub should_rerank: bool,
    /// Strategy that was used.
    pub strategy: RerankStrategy,
    /// Reason for decision (human-readable).
    pub reason: String,
    /// Signals analysis (if auto).
    pub signals: Option<RerankSignals>,
    /// Score from signals (if auto).
    pub signal_score: Option<f32>,
}

/// Threshold for auto reranking decision.
pub const AUTO_RERANK_THRESHOLD: f32 = 0.4;

/// K threshold - small k benefits more from reranking.
const SMALL_K_THRESHOLD: usize = 7;

/// K threshold - large k should skip reranking for speed.
const LARGE_K_THRESHOLD: usize = 15;

impl RerankDecision {
    /// Make rerank decision based on strategy, query, and parameters.
    #[must_use]
    pub fn decide(strategy: RerankStrategy, query: &str, k: usize) -> Self {
        match strategy {
            RerankStrategy::Always => Self {
                should_rerank: true,
                strategy,
                reason: "rerank=always specified".to_string(),
                signals: None,
                signal_score: None,
            },

            RerankStrategy::Never => Self {
                should_rerank: false,
                strategy,
                reason: "rerank=never specified".to_string(),
                signals: None,
                signal_score: None,
            },

            RerankStrategy::Auto => Self::decide_auto(query, k),
        }
    }

    /// Auto decision based on heuristics.
    fn decide_auto(query: &str, k: usize) -> Self {
        let signals = RerankSignals::analyze(query);
        let mut score = signals.score;

        // Adjust score based on k
        if k <= SMALL_K_THRESHOLD {
            // Small k = precision matters, boost rerank score
            score += 0.2;
        } else if k > LARGE_K_THRESHOLD {
            // Large k = speed matters, reduce rerank score
            score -= 0.25;
        }

        let score = score.clamp(0.0, 1.0);
        let should_rerank = score >= AUTO_RERANK_THRESHOLD;

        let reason = format!(
            "auto: {} (score={:.2}, k={})",
            signals.decision_reason(AUTO_RERANK_THRESHOLD),
            score,
            k
        );

        Self {
            should_rerank,
            strategy: RerankStrategy::Auto,
            reason,
            signals: Some(signals),
            signal_score: Some(score),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strategy_from_str() {
        assert_eq!(
            RerankStrategy::from_str("always"),
            Ok(RerankStrategy::Always)
        );
        assert_eq!(
            RerankStrategy::from_str("ALWAYS"),
            Ok(RerankStrategy::Always)
        );
        assert_eq!(RerankStrategy::from_str("never"), Ok(RerankStrategy::Never));
        assert_eq!(RerankStrategy::from_str("NEVER"), Ok(RerankStrategy::Never));
        assert_eq!(RerankStrategy::from_str("auto"), Ok(RerankStrategy::Auto));
        assert_eq!(
            RerankStrategy::from_str("unknown"),
            Ok(RerankStrategy::Auto)
        );
        assert_eq!(RerankStrategy::from_str(""), Ok(RerankStrategy::Auto));
    }

    #[test]
    fn test_strategy_as_str() {
        assert_eq!(RerankStrategy::Auto.as_str(), "auto");
        assert_eq!(RerankStrategy::Always.as_str(), "always");
        assert_eq!(RerankStrategy::Never.as_str(), "never");
    }

    #[test]
    fn test_always_strategy() {
        let decision = RerankDecision::decide(RerankStrategy::Always, "simple query", 10);
        assert!(decision.should_rerank);
        assert!(decision.signals.is_none());
        assert!(decision.reason.contains("always"));
    }

    #[test]
    fn test_never_strategy() {
        let decision = RerankDecision::decide(
            RerankStrategy::Never,
            "how to implement complex authentication flow",
            5,
        );
        assert!(!decision.should_rerank);
        assert!(decision.reason.contains("never"));
    }

    #[test]
    fn test_auto_complex_query_reranks() {
        let decision = RerankDecision::decide(
            RerankStrategy::Auto,
            "how to implement authentication middleware pattern",
            5,
        );
        assert!(
            decision.should_rerank,
            "Complex query should trigger rerank"
        );
        assert!(decision.signals.is_some());
        assert!(decision.reason.contains("auto"));
    }

    #[test]
    fn test_auto_simple_query_no_rerank() {
        let decision = RerankDecision::decide(RerankStrategy::Auto, "calculate_tax", 10);
        assert!(
            !decision.should_rerank,
            "Simple symbol query should not trigger rerank"
        );
    }

    #[test]
    fn test_auto_small_k_boosts_rerank() {
        // Same query, different k
        let decision_small_k = RerankDecision::decide(RerankStrategy::Auto, "user validation", 3);
        let decision_large_k = RerankDecision::decide(RerankStrategy::Auto, "user validation", 20);

        // Small k should be more likely to rerank
        let small_score = decision_small_k.signal_score.unwrap_or(0.0);
        let large_score = decision_large_k.signal_score.unwrap_or(0.0);

        assert!(
            small_score > large_score,
            "Small k score ({}) should be > large k score ({})",
            small_score,
            large_score
        );
    }

    #[test]
    fn test_auto_large_k_reduces_rerank() {
        // A moderately complex query
        let decision_medium_k =
            RerankDecision::decide(RerankStrategy::Auto, "error handling logic", 10);
        let decision_large_k =
            RerankDecision::decide(RerankStrategy::Auto, "error handling logic", 25);

        let medium_score = decision_medium_k.signal_score.unwrap_or(0.0);
        let large_score = decision_large_k.signal_score.unwrap_or(0.0);

        assert!(
            medium_score > large_score,
            "Medium k score ({}) should be > large k score ({})",
            medium_score,
            large_score
        );
    }

    #[test]
    fn test_decision_contains_signals() {
        let decision = RerankDecision::decide(RerankStrategy::Auto, "test query", 10);

        assert!(decision.signals.is_some());
        let signals = decision.signals.unwrap();
        assert_eq!(signals.word_count, 2);
    }

    #[test]
    fn test_decision_reason_format() {
        let decision = RerankDecision::decide(RerankStrategy::Auto, "how to handle errors", 5);

        assert!(decision.reason.contains("auto:"));
        assert!(decision.reason.contains("score="));
        assert!(decision.reason.contains("k=5"));
    }

    #[test]
    fn test_serde_strategy() {
        let strategies = [
            RerankStrategy::Auto,
            RerankStrategy::Always,
            RerankStrategy::Never,
        ];

        for strategy in strategies {
            let json = serde_json::to_string(&strategy).unwrap();
            let parsed: RerankStrategy = serde_json::from_str(&json).unwrap();
            assert_eq!(strategy, parsed);
        }
    }

    #[test]
    fn test_threshold_boundary() {
        // Create a query that should be right at the threshold
        // Score from "user validation" alone is likely ~0.35-0.4
        // With k=7 (small), +0.2 boost should push it over 0.4
        let decision_small = RerankDecision::decide(RerankStrategy::Auto, "user validation", 7);

        // With k=16 (large), -0.25 penalty should keep it under 0.4
        let decision_large = RerankDecision::decide(RerankStrategy::Auto, "user validation", 16);

        // The small k version should be more likely to rerank
        assert!(
            decision_small.signal_score.unwrap_or(0.0) > decision_large.signal_score.unwrap_or(0.0),
            "Small k should have higher score"
        );
    }
}
