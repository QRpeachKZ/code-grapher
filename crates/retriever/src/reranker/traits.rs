use async_trait::async_trait;
use code_grapher_core::{Result, SearchResult};

/// Reranker trait for scoring and re-ranking search results
///
/// Cross-encoder models provide better relevance scores than bi-encoders
/// by jointly encoding the query and document for pairwise scoring.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Rerank a list of search results based on relevance to the query
    ///
    /// # Arguments
    /// * `query` - The search query string
    /// * `candidates` - List of candidate results from initial retrieval
    /// * `top_k` - Number of top results to return after reranking
    ///
    /// # Returns
    /// Top k results sorted by relevance score (descending)
    async fn rerank(
        &self,
        query: &str,
        candidates: Vec<SearchResult>,
        top_k: usize,
    ) -> Result<Vec<SearchResult>>;

    /// Get the model name/identifier
    fn model_name(&self) -> &str;

    /// Check if the model is loaded and ready
    fn is_loaded(&self) -> bool;
}
