use crate::crag::{
    CorrectiveAction, CragConfig, CragCorrector, CragMetadata, CragResult, CragValidator,
    Retriever as CragRetriever, ValidationStatus,
};
use code_grapher_core::{
    Direction, EdgeKind, Embedder, GraphStore, NodeId, Result, RetrievalResult, SearchResult,
    VectorStore,
};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

pub struct GraphEnhancedRetriever<'a> {
    embedder: &'a dyn Embedder,
    vector_store: &'a dyn VectorStore,
    graph_store: &'a dyn GraphStore,
}

impl<'a> GraphEnhancedRetriever<'a> {
    pub fn new(
        embedder: &'a dyn Embedder,
        vector_store: &'a dyn VectorStore,
        graph_store: &'a dyn GraphStore,
    ) -> Self {
        Self {
            embedder,
            vector_store,
            graph_store,
        }
    }

    pub async fn retrieve(&self, query: &str, k: usize) -> Result<Vec<RetrievalResult>> {
        // 1. Embed query
        let query_embedding = self.embedder.embed(query).await?;

        // 2. Vector search (get 2x candidates for reranking)
        let candidates = self.vector_store.search(&query_embedding, k * 2).await?;

        // 3. Graph expansion: add related nodes
        let mut expanded_ids: HashSet<NodeId> = HashSet::new();
        let mut node_scores: HashMap<NodeId, f32> = HashMap::new();

        for result in &candidates {
            let id = result.node.id;
            expanded_ids.insert(id);
            node_scores.insert(id, result.score);

            // Add parent (containing class/module) with decayed score
            if let Some(parent_id) = self.graph_store.parent(id) {
                expanded_ids.insert(parent_id);
                node_scores.entry(parent_id).or_insert(result.score * 0.7);
            }

            // Add direct callees with decayed score
            for callee_id in
                self.graph_store
                    .neighbors(id, Direction::Outgoing, Some(EdgeKind::Calls))
            {
                expanded_ids.insert(callee_id);
                node_scores.entry(callee_id).or_insert(result.score * 0.5);
            }

            // Add children (contained methods/functions) with decayed score
            for child_id in self.graph_store.children(id) {
                expanded_ids.insert(child_id);
                node_scores.entry(child_id).or_insert(result.score * 0.6);
            }
        }

        // 4. Fetch full nodes for expanded set
        let mut results: Vec<RetrievalResult> = Vec::new();
        for id in expanded_ids {
            if let Some(node) = self.vector_store.get(id).await? {
                let score = node_scores.get(&id).copied().unwrap_or(0.0);
                let is_direct_match = candidates.iter().any(|c| c.node.id == id);
                results.push(RetrievalResult {
                    node,
                    score,
                    is_direct_match,
                });
            }
        }

        // 5. Sort by score and take top k
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        results.truncate(k);

        Ok(results)
    }

    pub async fn retrieve_with_context(
        &self,
        query: &str,
        k: usize,
        include_depth: usize,
    ) -> Result<Vec<RetrievalResult>> {
        let mut results = self.retrieve(query, k).await?;

        // For each direct match, expand context
        if include_depth > 0 {
            let mut additional_nodes = Vec::new();

            for result in &results {
                if result.is_direct_match {
                    let subgraph =
                        self.graph_store
                            .traverse(result.node.id, include_depth, Direction::Both);

                    for node in subgraph.nodes {
                        if !results.iter().any(|r| r.node.id == node.id) {
                            additional_nodes.push(RetrievalResult {
                                node,
                                score: result.score * 0.3, // Lower score for context
                                is_direct_match: false,
                            });
                        }
                    }
                }
            }

            results.extend(additional_nodes);
        }

        // Sort again after adding context
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

        Ok(results)
    }

    /// Retrieve with CRAG (Corrective RAG) validation.
    ///
    /// CRAG validates relevance of results and applies corrective actions:
    /// - Filters irrelevant results
    /// - Refines queries if suggested
    /// - Expands search with synonyms
    /// - Retries with larger k if needed
    ///
    /// # Arguments
    /// * `query` - Search query
    /// * `k` - Number of results to return
    /// * `crag_config` - Optional CRAG configuration (uses defaults if None)
    ///
    /// # Returns
    /// `CragResult` containing validated results, confidence score, and metadata
    pub async fn retrieve_with_crag(
        &self,
        query: &str,
        k: usize,
        crag_config: Option<CragConfig>,
    ) -> Result<CragResult> {
        let config = crag_config.unwrap_or_default();

        // If CRAG disabled, return raw results with full confidence
        if !config.enabled {
            let retrieval_results = self.retrieve(query, k).await?;
            let results = retrieval_results
                .into_iter()
                .map(|r| SearchResult {
                    node: r.node,
                    score: r.score,
                })
                .collect();

            return Ok(CragResult {
                results,
                validation: ValidationStatus::Relevant,
                confidence: 1.0,
                actions_taken: vec![],
                metadata: CragMetadata::default(),
            });
        }

        let start = Instant::now();

        // 1. Initial search (fetch more for filtering headroom)
        let fetch_k = (k * 2).max(10);
        let initial_retrieval = self.retrieve(query, fetch_k).await?;

        // Convert RetrievalResult to SearchResult
        let initial_results: Vec<SearchResult> = initial_retrieval
            .into_iter()
            .map(|r| SearchResult {
                node: r.node,
                score: r.score,
            })
            .collect();

        // Handle empty results
        if initial_results.is_empty() {
            return Ok(CragResult {
                results: vec![],
                validation: ValidationStatus::NotFound,
                confidence: 0.0,
                actions_taken: vec![],
                metadata: CragMetadata {
                    original_count: 0,
                    filtered_count: 0,
                    search_attempts: 1,
                    duration_ms: start.elapsed().as_millis() as u64,
                    ..Default::default()
                },
            });
        }

        // 2. Validate results
        let validator = CragValidator::new(config.clone());
        let validation = validator.validate(query, &initial_results).await;

        // 3. If validation passed, return filtered results
        if !validation.needs_correction {
            let filtered_results: Vec<SearchResult> = validation
                .relevant_indices
                .iter()
                .filter_map(|&i| initial_results.get(i).cloned())
                .take(k)
                .collect();

            let removed_count = initial_results.len().saturating_sub(filtered_results.len());
            let mut actions = vec![];
            if removed_count > 0 {
                actions.push(CorrectiveAction::FilteredResults { removed_count });
            }

            let validation_status = if filtered_results.len() == initial_results.len() {
                ValidationStatus::Relevant
            } else {
                ValidationStatus::PartiallyRelevant
            };

            return Ok(CragResult {
                results: filtered_results.clone(),
                validation: validation_status,
                confidence: validation.confidence,
                actions_taken: actions,
                metadata: CragMetadata {
                    original_count: initial_results.len(),
                    filtered_count: filtered_results.len(),
                    search_attempts: 1,
                    duration_ms: start.elapsed().as_millis() as u64,
                    ..Default::default()
                },
            });
        }

        // 4. Correction needed - use CragCorrector
        let retriever_adapter = GraphEnhancedRetrieverAdapter {
            embedder: self.embedder,
            vector_store: self.vector_store,
            graph_store: self.graph_store,
        };

        let corrector = CragCorrector::new(config, retriever_adapter);
        let mut crag_result = corrector.correct(query, initial_results, validation).await;

        // Truncate to requested k
        crag_result.results.truncate(k);
        crag_result.metadata.duration_ms = start.elapsed().as_millis() as u64;

        Ok(crag_result)
    }
}

/// Adapter to implement CragRetriever trait for GraphEnhancedRetriever
struct GraphEnhancedRetrieverAdapter<'a> {
    embedder: &'a dyn Embedder,
    vector_store: &'a dyn VectorStore,
    graph_store: &'a dyn GraphStore,
}

#[async_trait::async_trait]
impl<'a> CragRetriever for GraphEnhancedRetrieverAdapter<'a> {
    async fn search(&self, query: &str, k: usize) -> anyhow::Result<Vec<SearchResult>> {
        let retriever =
            GraphEnhancedRetriever::new(self.embedder, self.vector_store, self.graph_store);
        let results = retriever.retrieve(query, k).await?;
        Ok(results
            .into_iter()
            .map(|r| SearchResult {
                node: r.node,
                score: r.score,
            })
            .collect())
    }
}
