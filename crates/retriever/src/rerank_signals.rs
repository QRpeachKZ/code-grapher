//! Rerank signals analysis for query complexity detection.
//!
//! This module analyzes search queries to extract signals that indicate
//! whether reranking would be beneficial. Complex queries with semantic
//! content benefit from reranking, while exact symbol searches do not.

use serde::{Deserialize, Serialize};

/// Signals extracted from query for rerank decision.
///
/// These signals help determine whether a query would benefit from
/// cross-encoder reranking based on its complexity and type.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RerankSignals {
    /// Number of words in query.
    pub word_count: usize,

    /// Query contains conceptual/semantic words.
    pub has_conceptual_words: bool,

    /// Query contains negation ("not", "except", "without").
    pub has_negation: bool,

    /// Query contains comparison ("similar", "like", "vs", "compare").
    pub has_comparison: bool,

    /// Query contains question words ("how", "why", "what").
    pub has_question: bool,

    /// Query looks like exact symbol search (camelCase, snake_case, etc.).
    pub is_exact_symbol: bool,

    /// Query contains file path pattern.
    pub has_file_pattern: bool,

    /// Query contains code-specific syntax.
    pub has_code_syntax: bool,

    /// Computed rerank score (0.0 - 1.0).
    pub score: f32,
}

/// Conceptual/semantic words that indicate complex queries.
const CONCEPTUAL_WORDS: &[&str] = &[
    "how",
    "why",
    "what",
    "implement",
    "implementation",
    "pattern",
    "approach",
    "design",
    "architecture",
    "handle",
    "process",
    "manage",
    "logic",
    "flow",
    "algorithm",
    "strategy",
    "best",
    "proper",
    "correct",
    "example",
    "usage",
    "use case",
    "scenario",
    "where",
    "find",
    "locate",
    "search",
];

/// Negation words that increase query complexity.
const NEGATION_WORDS: &[&str] = &[
    "not",
    "without",
    "except",
    "exclude",
    "excluding",
    "ignore",
    "skip",
    "avoid",
    "other than",
];

/// Comparison words indicating semantic search.
const COMPARISON_WORDS: &[&str] = &[
    "similar",
    "like",
    "same as",
    "related",
    "compare",
    "vs",
    "versus",
    "difference",
    "between",
    "alternative",
];

/// Question words.
const QUESTION_WORDS: &[&str] = &["how", "why", "what", "where", "when", "which", "who"];

impl RerankSignals {
    /// Analyze a query and extract signals.
    #[must_use]
    pub fn analyze(query: &str) -> Self {
        let query_lower = query.to_lowercase();
        let words: Vec<&str> = query.split_whitespace().collect();

        let word_count = words.len();

        let has_conceptual_words = CONCEPTUAL_WORDS.iter().any(|w| query_lower.contains(w));

        let has_negation = NEGATION_WORDS.iter().any(|w| query_lower.contains(w));

        let has_comparison = COMPARISON_WORDS.iter().any(|w| query_lower.contains(w));

        let has_question = QUESTION_WORDS.iter().any(|w| {
            query_lower.starts_with(w)
                || query_lower.contains(&format!(" {} ", w))
                || query_lower.contains(&format!(" {}", w))
        });

        let is_exact_symbol = Self::detect_exact_symbol(query);

        let has_file_pattern = query.contains('/')
            || query.contains('\\')
            || query.contains(".py")
            || query.contains(".rs")
            || query.contains(".ts")
            || query.contains(".js")
            || query.contains('*');

        let has_code_syntax = query.contains("::")
            || query.contains("()")
            || query.contains("->")
            || query.contains("def ")
            || query.contains("fn ")
            || query.contains("class ")
            || query.contains("impl ")
            || query.contains("struct ");

        let mut signals = Self {
            word_count,
            has_conceptual_words,
            has_negation,
            has_comparison,
            has_question,
            is_exact_symbol,
            has_file_pattern,
            has_code_syntax,
            score: 0.0,
        };

        signals.score = signals.compute_score();
        signals
    }

    /// Detect if query looks like exact symbol search.
    fn detect_exact_symbol(query: &str) -> bool {
        let trimmed = query.trim();

        // Single word that looks like identifier
        if !trimmed.contains(' ') {
            // snake_case
            if trimmed.contains('_') && trimmed.chars().all(|c| c.is_alphanumeric() || c == '_') {
                return true;
            }
            // camelCase or PascalCase
            if trimmed.chars().any(|c| c.is_uppercase())
                && trimmed.chars().all(|c| c.is_alphanumeric())
            {
                return true;
            }
            // Looks like function call
            if trimmed.ends_with("()") {
                return true;
            }
        }

        // Qualified name: module.Class.method or module::function
        if (trimmed.contains('.') || trimmed.contains("::"))
            && !trimmed.contains(' ')
            && trimmed
                .chars()
                .all(|c| c.is_alphanumeric() || c == '.' || c == ':' || c == '_')
        {
            return true;
        }

        false
    }

    /// Compute rerank score based on signals.
    fn compute_score(&self) -> f32 {
        let mut score: f32 = 0.0;

        // Word count contribution (longer = more complex)
        score += match self.word_count {
            0..=2 => 0.0,
            3..=4 => 0.2,
            5..=7 => 0.4,
            _ => 0.5,
        };

        // Conceptual words strongly indicate need for reranking
        if self.has_conceptual_words {
            score += 0.35;
        }

        // Negation increases complexity
        if self.has_negation {
            score += 0.25;
        }

        // Comparison queries benefit from reranking
        if self.has_comparison {
            score += 0.3;
        }

        // Question format indicates semantic search
        if self.has_question {
            score += 0.2;
        }

        // Exact symbol search - reranking less useful
        if self.is_exact_symbol {
            score -= 0.4;
        }

        // File patterns - usually exact search
        if self.has_file_pattern {
            score -= 0.2;
        }

        // Code syntax - often exact search
        if self.has_code_syntax {
            score -= 0.15;
        }

        // Clamp to [0, 1]
        score.clamp(0.0, 1.0)
    }

    /// Get human-readable reason for rerank decision.
    #[must_use]
    pub fn decision_reason(&self, threshold: f32) -> String {
        let mut reasons = Vec::new();

        if self.has_conceptual_words {
            reasons.push("conceptual query");
        }
        if self.has_comparison {
            reasons.push("comparison query");
        }
        if self.has_negation {
            reasons.push("contains negation");
        }
        if self.has_question {
            reasons.push("question format");
        }
        if self.word_count >= 5 {
            reasons.push("complex multi-word query");
        }
        if self.is_exact_symbol {
            reasons.push("exact symbol search");
        }

        if self.score >= threshold {
            if reasons.is_empty() {
                "general complexity score".to_string()
            } else {
                reasons.join(", ")
            }
        } else if self.is_exact_symbol {
            "exact symbol search (fast path)".to_string()
        } else if self.has_file_pattern {
            "file pattern search".to_string()
        } else {
            "simple query".to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_symbol_detection_snake_case() {
        assert!(RerankSignals::detect_exact_symbol("calculate_tax"));
        assert!(RerankSignals::detect_exact_symbol("process_user_request"));
        assert!(RerankSignals::detect_exact_symbol("get_item"));
    }

    #[test]
    fn test_exact_symbol_detection_camel_case() {
        assert!(RerankSignals::detect_exact_symbol("UserService"));
        assert!(RerankSignals::detect_exact_symbol("processOrder"));
        assert!(RerankSignals::detect_exact_symbol("HttpClient"));
    }

    #[test]
    fn test_exact_symbol_detection_function_call() {
        assert!(RerankSignals::detect_exact_symbol("process_order()"));
        assert!(RerankSignals::detect_exact_symbol("getData()"));
    }

    #[test]
    fn test_exact_symbol_detection_qualified_names() {
        assert!(RerankSignals::detect_exact_symbol(
            "module.ClassName.method"
        ));
        assert!(RerankSignals::detect_exact_symbol(
            "crate::module::function"
        ));
        assert!(RerankSignals::detect_exact_symbol("api.handlers.process"));
    }

    #[test]
    fn test_not_exact_symbol() {
        assert!(!RerankSignals::detect_exact_symbol("how to calculate tax"));
        assert!(!RerankSignals::detect_exact_symbol("find user service"));
        assert!(!RerankSignals::detect_exact_symbol(
            "error handling pattern"
        ));
    }

    #[test]
    fn test_conceptual_query_high_score() {
        let signals = RerankSignals::analyze("how to implement authentication");
        assert!(signals.has_conceptual_words);
        assert!(signals.has_question);
        assert!(
            signals.score > 0.5,
            "Score {} should be > 0.5",
            signals.score
        );
    }

    #[test]
    fn test_exact_symbol_low_score() {
        let signals = RerankSignals::analyze("calculate_total_price");
        assert!(signals.is_exact_symbol);
        assert!(
            signals.score < 0.3,
            "Score {} should be < 0.3",
            signals.score
        );
    }

    #[test]
    fn test_comparison_query() {
        let signals = RerankSignals::analyze("similar to user authentication");
        assert!(signals.has_comparison);
        assert!(
            signals.score > 0.4,
            "Score {} should be > 0.4",
            signals.score
        );
    }

    #[test]
    fn test_negation_query() {
        let signals = RerankSignals::analyze("validation without database");
        assert!(signals.has_negation);
        assert!(
            signals.score > 0.3,
            "Score {} should be > 0.3",
            signals.score
        );
    }

    #[test]
    fn test_file_pattern_low_score() {
        let signals = RerankSignals::analyze("src/handlers/*.py");
        assert!(signals.has_file_pattern);
        assert!(
            signals.score < 0.3,
            "Score {} should be < 0.3",
            signals.score
        );
    }

    #[test]
    fn test_code_syntax_reduces_score() {
        let signals = RerankSignals::analyze("module::function");
        assert!(signals.has_code_syntax);
        assert!(signals.is_exact_symbol);
    }

    #[test]
    fn test_decision_reason_conceptual() {
        let signals = RerankSignals::analyze("how to implement error handling pattern");
        let reason = signals.decision_reason(0.4);
        assert!(
            reason.contains("conceptual") || reason.contains("question"),
            "Reason: {}",
            reason
        );
    }

    #[test]
    fn test_decision_reason_exact_symbol() {
        let signals = RerankSignals::analyze("UserService");
        let reason = signals.decision_reason(0.4);
        assert!(
            reason.contains("exact symbol"),
            "Reason '{}' should contain 'exact symbol'",
            reason
        );
    }

    #[test]
    fn test_word_count_affects_score() {
        let short = RerankSignals::analyze("test");
        let long =
            RerankSignals::analyze("find the function that handles user authentication flow");

        assert!(
            long.score > short.score,
            "Long query score {} should be > short query score {}",
            long.score,
            short.score
        );
    }

    #[test]
    fn test_score_clamped() {
        // Very complex query
        let signals = RerankSignals::analyze(
            "how to implement similar authentication pattern without database like oauth compare alternatives"
        );
        assert!(signals.score <= 1.0);
        assert!(signals.score >= 0.0);

        // Edge case: empty query
        let empty = RerankSignals::analyze("");
        assert!(empty.score >= 0.0);
        assert!(empty.score <= 1.0);
    }
}
