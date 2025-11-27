use code_grapher_core::{
    Direction, EdgeKind, Embedder, GraphStore, NodeId, Result, RetrievalResult, VectorStore,
};
use std::collections::{HashMap, HashSet};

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
        let candidates = self
            .vector_store
            .search(&query_embedding, k * 2)
            .await?;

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
                node_scores
                    .entry(parent_id)
                    .or_insert(result.score * 0.7);
            }

            // Add direct callees with decayed score
            for callee_id in self
                .graph_store
                .neighbors(id, Direction::Outgoing, Some(EdgeKind::Calls))
            {
                expanded_ids.insert(callee_id);
                node_scores
                    .entry(callee_id)
                    .or_insert(result.score * 0.5);
            }

            // Add children (contained methods/functions) with decayed score
            for child_id in self.graph_store.children(id) {
                expanded_ids.insert(child_id);
                node_scores
                    .entry(child_id)
                    .or_insert(result.score * 0.6);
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
                    let subgraph = self.graph_store.traverse(
                        result.node.id,
                        include_depth,
                        Direction::Both,
                    );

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
}
