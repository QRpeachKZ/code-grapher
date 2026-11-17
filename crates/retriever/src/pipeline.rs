//! Retrieval pipeline with optional reranking and feedback metrics.
//!
//! This module provides the main retrieval pipeline that combines hybrid search
//! with optional cross-encoder reranking based on query complexity analysis.

use std::time::Instant;

use code_grapher_core::{Result, SearchResult};
use serde::Serialize;

use crate::hybrid::HybridSearch;
use crate::rerank_strategy::{RerankDecision, RerankStrategy};
use crate::reranker::Reranker;

/// Feedback metrics from retrieval operation.
///
/// Provides detailed metrics about the retrieval process for
/// debugging, monitoring, and LLM feedback.
#[derive(Debug, Clone, Serialize)]
pub struct RetrievalFeedback {
    /// Whether reranking was performed.
    pub reranked: bool,

    /// Strategy used.
    pub strategy: String,

    /// Reason for rerank decision.
    pub rerank_reason: String,

    /// Signal score (if auto).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub signal_score: Option<f32>,

    /// Top result score.
    pub top_score: f32,

    /// Score improvement from reranking (if applicable).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score_improvement: Option<f32>,

    /// Average score of returned results.
    pub avg_score: f32,

    /// Score standard deviation (indicates result quality spread).
    pub score_std_dev: f32,

    /// Total latency in milliseconds.
    pub latency_ms: u64,

    /// Hybrid search latency.
    pub hybrid_latency_ms: u64,

    /// Reranking latency (if applicable).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank_latency_ms: Option<u64>,

    /// Number of candidates considered before reranking.
    pub candidates_count: usize,

    /// Number of results returned.
    pub results_count: usize,
}

impl RetrievalFeedback {
    /// Compute score statistics from results.
    fn compute_stats(results: &[SearchResult]) -> (f32, f32, f32) {
        if results.is_empty() {
            return (0.0, 0.0, 0.0);
        }

        let top_score = results.first().map(|r| r.score).unwrap_or(0.0);

        let sum: f32 = results.iter().map(|r| r.score).sum();
        let avg = sum / results.len() as f32;

        let variance: f32 =
            results.iter().map(|r| (r.score - avg).powi(2)).sum::<f32>() / results.len() as f32;
        let std_dev = variance.sqrt();

        (top_score, avg, std_dev)
    }

    /// Create feedback for results without reranking.
    fn without_rerank(
        results: &[SearchResult],
        decision: &RerankDecision,
        latency_ms: u64,
        candidates_count: usize,
    ) -> Self {
        let (top_score, avg_score, score_std_dev) = Self::compute_stats(results);

        Self {
            reranked: false,
            strategy: decision.strategy.as_str().to_string(),
            rerank_reason: decision.reason.clone(),
            signal_score: decision.signal_score,
            top_score,
            score_improvement: None,
            avg_score,
            score_std_dev,
            latency_ms,
            hybrid_latency_ms: latency_ms,
            rerank_latency_ms: None,
            candidates_count,
            results_count: results.len(),
        }
    }

    /// Create feedback for results with reranking.
    #[allow(clippy::too_many_arguments)]
    fn with_rerank(
        results: &[SearchResult],
        decision: &RerankDecision,
        pre_rerank_top_score: f32,
        total_latency_ms: u64,
        hybrid_latency_ms: u64,
        rerank_latency_ms: u64,
        candidates_count: usize,
    ) -> Self {
        let (top_score, avg_score, score_std_dev) = Self::compute_stats(results);
        let score_improvement = top_score - pre_rerank_top_score;

        Self {
            reranked: true,
            strategy: decision.strategy.as_str().to_string(),
            rerank_reason: decision.reason.clone(),
            signal_score: decision.signal_score,
            top_score,
            score_improvement: Some(score_improvement),
            avg_score,
            score_std_dev,
            latency_ms: total_latency_ms,
            hybrid_latency_ms,
            rerank_latency_ms: Some(rerank_latency_ms),
            candidates_count,
            results_count: results.len(),
        }
    }
}

/// Configuration for retrieval pipeline.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Multiplier for candidate fetching (candidates = k * multiplier).
    pub candidate_multiplier: usize,
    /// Maximum candidates to fetch.
    pub max_candidates: usize,
    /// Minimum candidates to fetch.
    pub min_candidates: usize,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            candidate_multiplier: 3,
            max_candidates: 50,
            min_candidates: 10,
        }
    }
}

/// Full retrieval pipeline with optional reranking.
///
/// Combines hybrid search (vector + BM25) with cross-encoder reranking
/// based on query complexity analysis.
pub struct RetrievalPipeline<'a, R: Reranker> {
    hybrid: &'a HybridSearch<'a>,
    reranker: &'a R,
    config: PipelineConfig,
}

impl<'a, R: Reranker> RetrievalPipeline<'a, R> {
    /// Create new pipeline.
    pub fn new(hybrid: &'a HybridSearch<'a>, reranker: &'a R) -> Self {
        Self {
            hybrid,
            reranker,
            config: PipelineConfig::default(),
        }
    }

    /// Create with custom config.
    pub fn with_config(
        hybrid: &'a HybridSearch<'a>,
        reranker: &'a R,
        config: PipelineConfig,
    ) -> Self {
        Self {
            hybrid,
            reranker,
            config,
        }
    }

    /// Search with automatic rerank decision.
    ///
    /// # Arguments
    /// * `query` - Search query string
    /// * `k` - Number of results to return
    /// * `strategy` - Reranking strategy (auto, always, never)
    ///
    /// # Returns
    /// Tuple of (results, feedback metrics)
    pub async fn search(
        &self,
        query: &str,
        k: usize,
        strategy: RerankStrategy,
    ) -> Result<(Vec<SearchResult>, RetrievalFeedback)> {
        let total_start = Instant::now();

        // Make rerank decision
        let decision = RerankDecision::decide(strategy, query, k);

        // Calculate how many candidates to fetch
        let candidate_k = if decision.should_rerank {
            let computed = k * self.config.candidate_multiplier;
            computed.clamp(self.config.min_candidates, self.config.max_candidates)
        } else {
            k
        };

        // Step 1: Hybrid search
        let hybrid_start = Instant::now();
        let candidates = self.hybrid.search(query, candidate_k).await?;
        let hybrid_latency = hybrid_start.elapsed().as_millis() as u64;

        let candidates_count = candidates.len();

        // Capture pre-rerank top score for comparison
        let pre_rerank_top_score = candidates.first().map(|r| r.score).unwrap_or(0.0);

        // Step 2: Rerank if decided
        if decision.should_rerank && !candidates.is_empty() {
            let rerank_start = Instant::now();
            let reranked = self.reranker.rerank(query, candidates, k).await?;
            let rerank_latency = rerank_start.elapsed().as_millis() as u64;
            let total_latency = total_start.elapsed().as_millis() as u64;

            let feedback = RetrievalFeedback::with_rerank(
                &reranked,
                &decision,
                pre_rerank_top_score,
                total_latency,
                hybrid_latency,
                rerank_latency,
                candidates_count,
            );

            Ok((reranked, feedback))
        } else {
            // Just take top k without reranking
            let results: Vec<_> = candidates.into_iter().take(k).collect();
            let total_latency = total_start.elapsed().as_millis() as u64;

            let feedback = RetrievalFeedback::without_rerank(
                &results,
                &decision,
                total_latency,
                candidates_count,
            );

            Ok((results, feedback))
        }
    }
}

/// Pipeline without reranker (fallback when reranker unavailable).
///
/// Provides the same interface as `RetrievalPipeline` but without reranking.
pub struct SimplePipeline<'a> {
    hybrid: &'a HybridSearch<'a>,
}

impl<'a> SimplePipeline<'a> {
    /// Create a new simple pipeline.
    pub fn new(hybrid: &'a HybridSearch<'a>) -> Self {
        Self { hybrid }
    }

    /// Search without reranking.
    pub async fn search(
        &self,
        query: &str,
        k: usize,
    ) -> Result<(Vec<SearchResult>, RetrievalFeedback)> {
        let start = Instant::now();

        let results = self.hybrid.search(query, k).await?;

        let latency = start.elapsed().as_millis() as u64;
        let (top_score, avg_score, score_std_dev) = RetrievalFeedback::compute_stats(&results);

        let feedback = RetrievalFeedback {
            reranked: false,
            strategy: "none".to_string(),
            rerank_reason: "reranker not available".to_string(),
            signal_score: None,
            top_score,
            score_improvement: None,
            avg_score,
            score_std_dev,
            latency_ms: latency,
            hybrid_latency_ms: latency,
            rerank_latency_ms: None,
            candidates_count: results.len(),
            results_count: results.len(),
        };

        Ok((results, feedback))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::path::PathBuf;
    use uuid::Uuid;

    fn create_mock_result(name: &str, score: f32) -> SearchResult {
        SearchResult {
            node: CodeNode {
                id: Uuid::new_v4(),
                name: name.to_string(),
                qualified_name: format!("module.{}", name),
                kind: NodeKind::Function {
                    signature: format!("def {}()", name),
                    is_async: false,
                    decorators: vec![],
                },
                file_path: PathBuf::from("test.py"),
                span: Span {
                    start_byte: 0,
                    end_byte: 100,
                    start_line: 1,
                    end_line: 10,
                },
                source_code: String::new(),
                docstring: None,
                parsed_docstring: None,
                file_hash: String::new(),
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
    fn test_feedback_stats_computation() {
        let results = vec![
            create_mock_result("func1", 0.9),
            create_mock_result("func2", 0.8),
            create_mock_result("func3", 0.7),
        ];

        let (top, avg, std_dev) = RetrievalFeedback::compute_stats(&results);

        assert!((top - 0.9).abs() < 0.001, "Top score should be 0.9");
        assert!((avg - 0.8).abs() < 0.001, "Average should be 0.8");
        assert!(std_dev > 0.0, "Std dev should be positive");
    }

    #[test]
    fn test_feedback_stats_empty() {
        let results: Vec<SearchResult> = vec![];
        let (top, avg, std_dev) = RetrievalFeedback::compute_stats(&results);

        assert_eq!(top, 0.0);
        assert_eq!(avg, 0.0);
        assert_eq!(std_dev, 0.0);
    }

    #[test]
    fn test_feedback_stats_single() {
        let results = vec![create_mock_result("func1", 0.9)];
        let (top, avg, std_dev) = RetrievalFeedback::compute_stats(&results);

        assert!((top - 0.9).abs() < 0.001);
        assert!((avg - 0.9).abs() < 0.001);
        assert_eq!(std_dev, 0.0); // Single item has no variance
    }

    #[test]
    fn test_pipeline_config_default() {
        let config = PipelineConfig::default();

        assert_eq!(config.candidate_multiplier, 3);
        assert_eq!(config.max_candidates, 50);
        assert_eq!(config.min_candidates, 10);
    }

    #[test]
    fn test_feedback_serialization() {
        let feedback = RetrievalFeedback {
            reranked: true,
            strategy: "auto".to_string(),
            rerank_reason: "conceptual query".to_string(),
            signal_score: Some(0.65),
            top_score: 0.92,
            score_improvement: Some(0.15),
            avg_score: 0.78,
            score_std_dev: 0.08,
            latency_ms: 245,
            hybrid_latency_ms: 85,
            rerank_latency_ms: Some(156),
            candidates_count: 15,
            results_count: 5,
        };

        let json = serde_json::to_string(&feedback).unwrap();
        assert!(json.contains("reranked"));
        assert!(json.contains("signal_score"));
        assert!(json.contains("score_improvement"));
        assert!(json.contains("rerank_latency_ms"));
    }

    #[test]
    fn test_feedback_serialization_skip_none() {
        let feedback = RetrievalFeedback {
            reranked: false,
            strategy: "never".to_string(),
            rerank_reason: "rerank=never specified".to_string(),
            signal_score: None,
            top_score: 0.85,
            score_improvement: None,
            avg_score: 0.72,
            score_std_dev: 0.1,
            latency_ms: 62,
            hybrid_latency_ms: 62,
            rerank_latency_ms: None,
            candidates_count: 10,
            results_count: 10,
        };

        let json = serde_json::to_string(&feedback).unwrap();
        // These should be skipped when None
        assert!(!json.contains("signal_score"));
        assert!(!json.contains("score_improvement"));
        assert!(!json.contains("rerank_latency_ms"));
    }

    #[test]
    fn test_feedback_without_rerank() {
        let results = vec![
            create_mock_result("func1", 0.9),
            create_mock_result("func2", 0.8),
        ];

        let decision = RerankDecision::decide(RerankStrategy::Never, "test", 10);

        let feedback = RetrievalFeedback::without_rerank(&results, &decision, 100, 2);

        assert!(!feedback.reranked);
        assert_eq!(feedback.strategy, "never");
        assert!(feedback.score_improvement.is_none());
        assert!(feedback.rerank_latency_ms.is_none());
        assert_eq!(feedback.results_count, 2);
    }

    #[test]
    fn test_feedback_with_rerank() {
        let results = vec![
            create_mock_result("func1", 0.95),
            create_mock_result("func2", 0.85),
        ];

        let decision = RerankDecision::decide(RerankStrategy::Always, "test", 5);

        let feedback = RetrievalFeedback::with_rerank(
            &results, &decision, 0.80, // pre-rerank top score
            200,  // total latency
            80,   // hybrid latency
            115,  // rerank latency
            10,   // candidates
        );

        assert!(feedback.reranked);
        assert_eq!(feedback.strategy, "always");
        assert!(feedback.score_improvement.is_some());
        assert!((feedback.score_improvement.unwrap() - 0.15).abs() < 0.001);
        assert_eq!(feedback.rerank_latency_ms, Some(115));
        assert_eq!(feedback.hybrid_latency_ms, 80);
    }
}
