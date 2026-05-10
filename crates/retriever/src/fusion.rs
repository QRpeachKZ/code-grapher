use code_grapher_core::{NodeId, SearchResult};
use std::collections::HashMap;

/// Reciprocal Rank Fusion (RRF) for combining ranked lists
///
/// RRF formula: score(d) = Σ 1/(k + rank_r(d))
/// where k is a constant (typically 60) and rank_r(d) is the rank of document d in result list r
///
/// See: https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
pub struct ReciprocalRankFusion {
    k: f32,
}

impl ReciprocalRankFusion {
    /// Create a new RRF instance with default k=60
    pub fn new() -> Self {
        Self { k: 60.0 }
    }

    /// Create a new RRF instance with custom k value
    pub fn with_k(k: f32) -> Self {
        Self { k }
    }

    /// Fuse multiple ranked lists using RRF
    ///
    /// # Arguments
    /// * `result_lists` - Vector of search result lists, each with their own ranking
    ///
    /// # Returns
    /// Merged and re-ranked list of search results
    pub fn fuse(&self, result_lists: Vec<Vec<SearchResult>>) -> Vec<SearchResult> {
        let mut rrf_scores: HashMap<NodeId, f32> = HashMap::new();
        let mut node_map: HashMap<NodeId, SearchResult> = HashMap::new();

        // Calculate RRF scores from each result list
        for results in result_lists {
            for (rank, result) in results.into_iter().enumerate() {
                let node_id = result.node.id;

                // RRF score: 1 / (k + rank)
                // rank starts at 0, so rank 0 gets score 1/(k+0), rank 1 gets 1/(k+1), etc.
                let rrf_score = 1.0 / (self.k + (rank as f32));

                // Accumulate scores from different ranking methods
                *rrf_scores.entry(node_id).or_insert(0.0) += rrf_score;

                // Store the result (use the one with highest original score if duplicate)
                node_map
                    .entry(node_id)
                    .and_modify(|existing| {
                        if result.score > existing.score {
                            *existing = result.clone();
                        }
                    })
                    .or_insert(result);
            }
        }

        // Convert to vector and sort by RRF score
        let mut merged: Vec<(NodeId, f32)> = rrf_scores.into_iter().collect();
        merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Build final results with RRF scores
        merged
            .into_iter()
            .filter_map(|(node_id, rrf_score)| {
                node_map.get(&node_id).map(|result| SearchResult {
                    node: result.node.clone(),
                    score: rrf_score,
                })
            })
            .collect()
    }

    /// Fuse two result lists (convenience method for hybrid search)
    pub fn fuse_two(
        &self,
        vector_results: Vec<SearchResult>,
        bm25_results: Vec<SearchResult>,
    ) -> Vec<SearchResult> {
        self.fuse(vec![vector_results, bm25_results])
    }

    /// Fuse with custom weights for different retrieval methods
    ///
    /// # Arguments
    /// * `weighted_lists` - Vector of (weight, results) tuples
    ///
    /// # Returns
    /// Weighted RRF fusion
    pub fn fuse_weighted(
        &self,
        weighted_lists: Vec<(f32, Vec<SearchResult>)>,
    ) -> Vec<SearchResult> {
        let mut rrf_scores: HashMap<NodeId, f32> = HashMap::new();
        let mut node_map: HashMap<NodeId, SearchResult> = HashMap::new();

        for (weight, results) in weighted_lists {
            for (rank, result) in results.into_iter().enumerate() {
                let node_id = result.node.id;

                // Weighted RRF: weight * (1 / (k + rank))
                let rrf_score = weight * (1.0 / (self.k + (rank as f32)));

                *rrf_scores.entry(node_id).or_insert(0.0) += rrf_score;

                node_map
                    .entry(node_id)
                    .and_modify(|existing| {
                        if result.score > existing.score {
                            *existing = result.clone();
                        }
                    })
                    .or_insert(result);
            }
        }

        let mut merged: Vec<(NodeId, f32)> = rrf_scores.into_iter().collect();
        merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        merged
            .into_iter()
            .filter_map(|(node_id, rrf_score)| {
                node_map.get(&node_id).map(|result| SearchResult {
                    node: result.node.clone(),
                    score: rrf_score,
                })
            })
            .collect()
    }
}

impl Default for ReciprocalRankFusion {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::path::PathBuf;
    use uuid::Uuid;

    fn create_test_node(name: &str) -> CodeNode {
        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: name.to_string(),
            file_path: PathBuf::from("test.py"),
            span: Span {
                start_byte: 0,
                end_byte: 0,
                start_line: 1,
                end_line: 1,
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
        }
    }

    #[test]
    fn test_rrf_basic_fusion() {
        let rrf = ReciprocalRankFusion::new();

        let node1 = create_test_node("func1");
        let node2 = create_test_node("func2");
        let node3 = create_test_node("func3");

        // Vector search: node1 (0.9), node2 (0.7), node3 (0.5)
        let vector_results = vec![
            SearchResult {
                node: node1.clone(),
                score: 0.9,
            },
            SearchResult {
                node: node2.clone(),
                score: 0.7,
            },
            SearchResult {
                node: node3.clone(),
                score: 0.5,
            },
        ];

        // BM25 search: node3 (15.0), node1 (10.0), node2 (5.0)
        let bm25_results = vec![
            SearchResult {
                node: node3.clone(),
                score: 15.0,
            },
            SearchResult {
                node: node1.clone(),
                score: 10.0,
            },
            SearchResult {
                node: node2.clone(),
                score: 5.0,
            },
        ];

        let fused = rrf.fuse_two(vector_results, bm25_results);

        // All three nodes should be present
        assert_eq!(fused.len(), 3);

        // node1 appears at rank 0 in vector (score 1/60) and rank 1 in BM25 (score 1/61)
        // node3 appears at rank 2 in vector (score 1/62) and rank 0 in BM25 (score 1/60)
        // RRF should favor nodes that rank well in both lists
        assert_eq!(fused[0].node.id, node1.id); // Best overall
    }

    #[test]
    fn test_rrf_no_overlap() {
        let rrf = ReciprocalRankFusion::new();

        let node1 = create_test_node("func1");
        let node2 = create_test_node("func2");

        let list1 = vec![SearchResult {
            node: node1.clone(),
            score: 0.9,
        }];
        let list2 = vec![SearchResult {
            node: node2.clone(),
            score: 0.8,
        }];

        let fused = rrf.fuse_two(list1, list2);

        assert_eq!(fused.len(), 2);
    }

    #[test]
    fn test_rrf_weighted() {
        let rrf = ReciprocalRankFusion::new();

        let node1 = create_test_node("func1");
        let node2 = create_test_node("func2");

        let vector_results = vec![
            SearchResult {
                node: node1.clone(),
                score: 0.9,
            },
            SearchResult {
                node: node2.clone(),
                score: 0.5,
            },
        ];

        let bm25_results = vec![
            SearchResult {
                node: node2.clone(),
                score: 10.0,
            },
            SearchResult {
                node: node1.clone(),
                score: 5.0,
            },
        ];

        // Weight vector search 2x more than BM25
        let fused = rrf.fuse_weighted(vec![(2.0, vector_results), (1.0, bm25_results)]);

        assert_eq!(fused.len(), 2);
        // node1 should rank higher due to vector weight
        assert_eq!(fused[0].node.id, node1.id);
    }

    #[test]
    fn test_rrf_custom_k() {
        let rrf = ReciprocalRankFusion::with_k(10.0);

        let node = create_test_node("func");
        let results = vec![SearchResult {
            node: node.clone(),
            score: 1.0,
        }];

        let fused = rrf.fuse(vec![results]);

        // With k=10, rank 0 should give score 1/10 = 0.1
        assert!((fused[0].score - 0.1).abs() < 0.001);
    }
}
