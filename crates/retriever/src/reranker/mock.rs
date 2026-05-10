use super::traits::Reranker;
use async_trait::async_trait;
use code_grapher_core::{Result, SearchResult};

/// Mock reranker for testing the pipeline
///
/// This simple reranker scores based on text similarity heuristics:
/// - Exact matches in name get highest score
/// - Partial matches get medium score
/// - Semantic keywords get low score
///
/// This allows testing the reranking pipeline without model download overhead.
pub struct MockReranker {
    name: String,
}

impl MockReranker {
    pub fn new() -> Self {
        Self {
            name: "mock-reranker".to_string(),
        }
    }

    fn compute_score(&self, query: &str, result: &SearchResult) -> f32 {
        let query_lower = query.to_lowercase();
        let name_lower = result.node.name.to_lowercase();
        let qualified_lower = result.node.qualified_name.to_lowercase();

        let mut score = 0.0;

        // Exact name match: +1.0
        if name_lower == query_lower {
            score += 1.0;
        }

        // Qualified name exact match: +0.9
        if qualified_lower == query_lower {
            score += 0.9;
        }

        // Name contains query: +0.5
        if name_lower.contains(&query_lower) {
            score += 0.5;
        }

        // Qualified name contains query: +0.3
        if qualified_lower.contains(&query_lower) {
            score += 0.3;
        }

        // Check each query word
        for word in query_lower.split_whitespace() {
            if word.len() < 3 {
                continue; // Skip short words
            }

            if name_lower.contains(word) {
                score += 0.2;
            }

            if let Some(ref docstring) = result.node.docstring {
                if docstring.to_lowercase().contains(word) {
                    score += 0.1;
                }
            }
        }

        // Bonus for function/method kind matching query intent
        match &result.node.kind {
            code_grapher_core::NodeKind::Function { .. } => {
                if query_lower.contains("function") || query_lower.contains("def") {
                    score += 0.1;
                }
            }
            code_grapher_core::NodeKind::Class { .. } => {
                if query_lower.contains("class") {
                    score += 0.1;
                }
            }
            _ => {}
        }

        score
    }
}

impl Default for MockReranker {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Reranker for MockReranker {
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<SearchResult>,
        top_k: usize,
    ) -> Result<Vec<SearchResult>> {
        if candidates.is_empty() {
            return Ok(vec![]);
        }

        // Score all candidates
        let mut scored: Vec<(SearchResult, f32)> = candidates
            .into_iter()
            .map(|result| {
                let score = self.compute_score(query, &result);
                (result, score)
            })
            .collect();

        // Sort by score descending
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Take top k and update scores
        let reranked: Vec<SearchResult> = scored
            .into_iter()
            .take(top_k)
            .map(|(mut result, score)| {
                result.score = score;
                result
            })
            .collect();

        Ok(reranked)
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn is_loaded(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::path::PathBuf;
    use uuid::Uuid;

    fn create_test_result(name: &str, qualified_name: &str, score: f32) -> SearchResult {
        SearchResult {
            node: CodeNode {
                id: Uuid::new_v4(),
                kind: NodeKind::Function {
                    signature: format!("def {}()", name),
                    is_async: false,
                    decorators: vec![],
                },
                name: name.to_string(),
                qualified_name: qualified_name.to_string(),
                file_path: PathBuf::from("test.py"),
                span: Span {
                    start_byte: 0,
                    end_byte: 0,
                    start_line: 1,
                    end_line: 1,
                },
                source_code: String::new(),
                docstring: Some("Test function".to_string()),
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

    #[tokio::test]
    async fn test_mock_reranker_exact_match() {
        let reranker = MockReranker::new();

        let candidates = vec![
            create_test_result("calculate_tax", "myapp.calculate_tax", 0.5),
            create_test_result("process_payment", "myapp.process_payment", 0.6),
            create_test_result("calculate_total", "myapp.calculate_total", 0.7),
        ];

        let reranked = reranker
            .rerank("calculate_tax", candidates, 3)
            .await
            .unwrap();

        // Exact match should be first
        assert_eq!(reranked[0].node.name, "calculate_tax");
        assert!(reranked[0].score > 1.0); // Exact match gets high score
    }

    #[tokio::test]
    async fn test_mock_reranker_partial_match() {
        let reranker = MockReranker::new();

        let candidates = vec![
            create_test_result("calculate_tax", "myapp.calculate_tax", 0.5),
            create_test_result("calculate_total", "myapp.calculate_total", 0.6),
            create_test_result("unrelated", "myapp.unrelated", 0.7),
        ];

        let reranked = reranker.rerank("calculate", candidates, 3).await.unwrap();

        // Both calculate functions should rank higher than unrelated
        assert!(reranked[0].node.name.contains("calculate"));
        assert!(reranked[1].node.name.contains("calculate"));
    }
}
