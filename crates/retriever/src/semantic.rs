use code_grapher_core::{Embedder, Result, SearchResult, VectorStore};

pub struct SemanticSearch<'a> {
    embedder: &'a dyn Embedder,
    vector_store: &'a dyn VectorStore,
}

impl<'a> SemanticSearch<'a> {
    pub fn new(embedder: &'a dyn Embedder, vector_store: &'a dyn VectorStore) -> Self {
        Self {
            embedder,
            vector_store,
        }
    }

    pub async fn search(&self, query: &str, k: usize) -> Result<Vec<SearchResult>> {
        // Embed the query
        let query_embedding = self.embedder.embed(query).await?;

        // Search in vector store
        let results = self.vector_store.search(&query_embedding, k).await?;

        Ok(results)
    }

    pub async fn search_with_filter(
        &self,
        query: &str,
        k: usize,
        filter: impl Fn(&SearchResult) -> bool,
    ) -> Result<Vec<SearchResult>> {
        let results = self.search(query, k * 2).await?;

        let filtered: Vec<SearchResult> = results
            .into_iter()
            .filter(|r| filter(r))
            .take(k)
            .collect();

        Ok(filtered)
    }
}
