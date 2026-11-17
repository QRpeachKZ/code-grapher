use crate::fusion::ReciprocalRankFusion;
use crate::reranker::Reranker;
use code_grapher_core::{BranchTag, Embedder, Result, SearchResult, TextStore, VectorStore};
use std::sync::Arc;

/// Hybrid search combining BM25 lexical search with semantic vector search
///
/// Uses Reciprocal Rank Fusion (RRF) to merge results from both approaches.
/// This provides the best of both worlds:
/// - BM25 excels at exact identifier matches
/// - Vector search excels at semantic similarity
///
/// Optionally includes cross-encoder reranking as a final stage for
/// improved relevance scoring.
pub struct HybridSearch<'a> {
    embedder: &'a dyn Embedder,
    vector_store: &'a dyn VectorStore,
    text_store: &'a dyn TextStore,
    fusion: ReciprocalRankFusion,
    reranker: Option<Arc<dyn Reranker>>,
    vector_weight: f32,
    bm25_weight: f32,
}

impl<'a> HybridSearch<'a> {
    /// Create a new hybrid search with default settings
    ///
    /// Default weights: vector=1.0, BM25=1.0 (equal weight)
    pub fn new(
        embedder: &'a dyn Embedder,
        vector_store: &'a dyn VectorStore,
        text_store: &'a dyn TextStore,
    ) -> Self {
        Self {
            embedder,
            vector_store,
            text_store,
            fusion: ReciprocalRankFusion::new(),
            reranker: None,
            vector_weight: 1.0,
            bm25_weight: 1.0,
        }
    }

    /// Add a reranker to the hybrid search pipeline
    pub fn with_reranker(mut self, reranker: Arc<dyn Reranker>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    /// Create hybrid search with custom RRF k parameter
    pub fn with_rrf_k(
        embedder: &'a dyn Embedder,
        vector_store: &'a dyn VectorStore,
        text_store: &'a dyn TextStore,
        k: f32,
    ) -> Self {
        Self {
            embedder,
            vector_store,
            text_store,
            fusion: ReciprocalRankFusion::with_k(k),
            reranker: None,
            vector_weight: 1.0,
            bm25_weight: 1.0,
        }
    }

    /// Set custom weights for fusion
    ///
    /// # Arguments
    /// * `vector_weight` - Weight for semantic search (default 1.0)
    /// * `bm25_weight` - Weight for BM25 search (default 1.0)
    ///
    /// # Example
    /// ```ignore
    /// // Prefer semantic search 2x over BM25
    /// hybrid.with_weights(2.0, 1.0)
    /// ```
    pub fn with_weights(mut self, vector_weight: f32, bm25_weight: f32) -> Self {
        self.vector_weight = vector_weight;
        self.bm25_weight = bm25_weight;
        self
    }

    /// Perform hybrid search combining BM25 and vector search
    ///
    /// # Arguments
    /// * `query` - Search query string
    /// * `k` - Number of results to return (will retrieve more from each method for fusion)
    ///
    /// # Returns
    /// Top k results after RRF fusion
    pub async fn search(&self, query: &str, k: usize) -> Result<Vec<SearchResult>> {
        // Retrieve more results from each method to ensure good coverage after fusion
        let retrieval_k = (k * 2).max(100);

        // Execute both searches in parallel
        let (vector_results, bm25_results) = tokio::join!(
            self.search_vector(query, retrieval_k),
            self.search_bm25(query, retrieval_k)
        );

        let vector_results = vector_results?;
        let bm25_results = bm25_results?;

        // Fuse results using RRF with custom weights
        let fused = if self.vector_weight == self.bm25_weight {
            // Equal weights - use simple fusion
            self.fusion.fuse_two(vector_results, bm25_results)
        } else {
            // Custom weights - use weighted fusion
            self.fusion.fuse_weighted(vec![
                (self.vector_weight, vector_results),
                (self.bm25_weight, bm25_results),
            ])
        };

        // Apply reranking if available
        if let Some(ref reranker) = self.reranker {
            // Retrieve top 50 for reranking (or 5x k if k > 10)
            let rerank_candidates = fused.into_iter().take((k * 5).max(50)).collect();
            reranker.rerank(query, rerank_candidates, k).await
        } else {
            // Return top k results without reranking
            Ok(fused.into_iter().take(k).collect())
        }
    }

    /// Search using only vector similarity
    async fn search_vector(&self, query: &str, k: usize) -> Result<Vec<SearchResult>> {
        let query_embedding = self.embedder.embed(query).await?;
        self.vector_store.search(&query_embedding, k).await
    }

    /// Search using only BM25
    async fn search_bm25(&self, query: &str, k: usize) -> Result<Vec<SearchResult>> {
        self.text_store.search(query, k).await
    }

    /// Search with separate control over each method's retrieval count
    ///
    /// Useful for tuning the balance when one method produces better results
    pub async fn search_custom(
        &self,
        query: &str,
        vector_k: usize,
        bm25_k: usize,
        final_k: usize,
    ) -> Result<Vec<SearchResult>> {
        let (vector_results, bm25_results) = tokio::join!(
            self.search_vector(query, vector_k),
            self.search_bm25(query, bm25_k)
        );

        let vector_results = vector_results?;
        let bm25_results = bm25_results?;

        let fused = if self.vector_weight == self.bm25_weight {
            self.fusion.fuse_two(vector_results, bm25_results)
        } else {
            self.fusion.fuse_weighted(vec![
                (self.vector_weight, vector_results),
                (self.bm25_weight, bm25_results),
            ])
        };

        Ok(fused.into_iter().take(final_k).collect())
    }

    /// Search with branch tag filtering
    ///
    /// Performs hybrid search and filters results by branch tag.
    ///
    /// # Arguments
    /// * `query` - Search query string
    /// * `branch_tag` - Optional branch tag to filter results (main, develop, local)
    /// * `k` - Number of results to return
    ///
    /// # Returns
    /// Top k results filtered by branch tag (if specified)
    pub async fn search_with_branch(
        &self,
        query: &str,
        branch_tag: Option<BranchTag>,
        k: usize,
    ) -> Result<Vec<SearchResult>> {
        // Fetch more results to account for filtering
        let fetch_k = if branch_tag.is_some() {
            (k * 3).max(50) // Fetch more to ensure enough results after filtering
        } else {
            k
        };

        let results = self.search(query, fetch_k).await?;

        // Filter by branch tag if specified
        let filtered = if let Some(tag) = branch_tag {
            results
                .into_iter()
                .filter(|r| r.node.branch_tag == tag)
                .take(k)
                .collect()
        } else {
            results.into_iter().take(k).collect()
        };

        Ok(filtered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{CodeNode, NodeKind, Span};
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::{Arc, RwLock};
    use uuid::Uuid;

    // Mock embedder for tests
    struct MockEmbedder;

    #[async_trait::async_trait]
    impl Embedder for MockEmbedder {
        fn dimension(&self) -> usize {
            384
        }

        async fn embed(&self, text: &str) -> Result<Vec<f32>> {
            // Simple hash-based embedding for testing
            let hash = text.len() as f32;
            Ok(vec![hash; 384])
        }

        async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            let mut results = Vec::new();
            for text in texts {
                results.push(self.embed(text).await?);
            }
            Ok(results)
        }
    }

    // Mock vector store
    #[allow(clippy::type_complexity)]
    struct MockVectorStore {
        nodes: Arc<RwLock<HashMap<Uuid, (CodeNode, Vec<f32>)>>>,
    }

    impl MockVectorStore {
        fn new() -> Self {
            Self {
                nodes: Arc::new(RwLock::new(HashMap::new())),
            }
        }
    }

    #[async_trait::async_trait]
    impl VectorStore for MockVectorStore {
        async fn upsert(&self, nodes: &[CodeNode], embeddings: &[Vec<f32>]) -> Result<()> {
            let mut store = self.nodes.write().unwrap();
            for (node, emb) in nodes.iter().zip(embeddings.iter()) {
                store.insert(node.id, (node.clone(), emb.clone()));
            }
            Ok(())
        }

        async fn search(&self, _query_embedding: &[f32], k: usize) -> Result<Vec<SearchResult>> {
            let store = self.nodes.read().unwrap();
            let results: Vec<SearchResult> = store
                .values()
                .take(k)
                .map(|(node, _)| SearchResult {
                    node: node.clone(),
                    score: 0.9,
                })
                .collect();
            Ok(results)
        }

        async fn delete(&self, _ids: &[code_grapher_core::NodeId]) -> Result<()> {
            Ok(())
        }

        async fn get(&self, _id: code_grapher_core::NodeId) -> Result<Option<CodeNode>> {
            Ok(None)
        }

        async fn get_all(&self) -> Result<Vec<CodeNode>> {
            Ok(vec![])
        }

        async fn clear(&self, _project_id: &str) -> Result<()> {
            let mut store = self.nodes.write().unwrap();
            store.clear();
            Ok(())
        }

        async fn delete_by_file_paths(&self, _file_paths: &[std::path::PathBuf]) -> Result<usize> {
            Ok(0)
        }
    }

    // Mock text store
    struct MockTextStore {
        nodes: Arc<RwLock<Vec<CodeNode>>>,
    }

    impl MockTextStore {
        fn new() -> Self {
            Self {
                nodes: Arc::new(RwLock::new(Vec::new())),
            }
        }
    }

    #[async_trait::async_trait]
    impl TextStore for MockTextStore {
        async fn index(&self, nodes: &[CodeNode]) -> Result<()> {
            let mut store = self.nodes.write().unwrap();
            store.extend_from_slice(nodes);
            Ok(())
        }

        async fn search(&self, query: &str, k: usize) -> Result<Vec<SearchResult>> {
            let store = self.nodes.read().unwrap();
            let results: Vec<SearchResult> = store
                .iter()
                .filter(|n| n.name.contains(query))
                .take(k)
                .map(|node| SearchResult {
                    node: node.clone(),
                    score: 10.0,
                })
                .collect();
            Ok(results)
        }

        async fn delete(&self, _ids: &[code_grapher_core::NodeId]) -> Result<()> {
            Ok(())
        }

        async fn commit(&self) -> Result<()> {
            Ok(())
        }
    }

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

    #[tokio::test]
    async fn test_hybrid_search_basic() {
        let embedder = MockEmbedder;
        let vector_store = MockVectorStore::new();
        let text_store = MockTextStore::new();

        let node = create_test_node("calculate_tax");
        vector_store
            .upsert(std::slice::from_ref(&node), &[vec![0.5; 384]])
            .await
            .unwrap();
        text_store.index(std::slice::from_ref(&node)).await.unwrap();

        let hybrid = HybridSearch::new(&embedder, &vector_store, &text_store);
        let results = hybrid.search("calculate", 10).await.unwrap();

        assert!(!results.is_empty());
    }

    #[tokio::test]
    async fn test_hybrid_search_with_weights() {
        let embedder = MockEmbedder;
        let vector_store = MockVectorStore::new();
        let text_store = MockTextStore::new();

        let node = create_test_node("test_func");
        vector_store
            .upsert(std::slice::from_ref(&node), &[vec![0.5; 384]])
            .await
            .unwrap();
        text_store.index(std::slice::from_ref(&node)).await.unwrap();

        let hybrid =
            HybridSearch::new(&embedder, &vector_store, &text_store).with_weights(2.0, 1.0);

        let results = hybrid.search("test", 5).await.unwrap();
        assert!(!results.is_empty());
    }
}
