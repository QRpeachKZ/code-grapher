use async_trait::async_trait;
use code_grapher_core::{CodeNode, NodeId, Result, SearchResult, VectorStore};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

/// In-memory vector store implementation
///
/// NOTE: This is a simplified in-memory implementation for MVP.
/// For production use, integrate with LanceDB when API stabilizes.
///
/// TODO: Integrate with LanceDB for persistent storage and efficient similarity search
pub struct LanceDbVectorStore {
    nodes: Arc<RwLock<HashMap<NodeId, (CodeNode, Vec<f32>)>>>,
}

impl LanceDbVectorStore {
    pub async fn new(_db_path: &Path, _table_name: &str) -> Result<Self> {
        Ok(Self {
            nodes: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    fn cosine_similarity(&self, a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() {
            return 0.0;
        }

        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a * norm_b)
    }
}

#[async_trait]
impl VectorStore for LanceDbVectorStore {
    async fn upsert(&self, nodes: &[CodeNode], embeddings: &[Vec<f32>]) -> Result<()> {
        if nodes.len() != embeddings.len() {
            return Err(code_grapher_core::CodeGrapherError::StorageError(
                "Nodes and embeddings length mismatch".to_string(),
            ));
        }

        let mut store = self.nodes.write().unwrap();
        for (node, embedding) in nodes.iter().zip(embeddings.iter()) {
            store.insert(node.id, (node.clone(), embedding.clone()));
        }

        Ok(())
    }

    async fn search(&self, query_embedding: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        let store = self.nodes.read().unwrap();

        let mut results: Vec<(NodeId, CodeNode, f32)> = store
            .iter()
            .map(|(id, (node, embedding))| {
                let score = self.cosine_similarity(query_embedding, embedding);
                (*id, node.clone(), score)
            })
            .collect();

        // Sort by score descending
        results.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

        // Take top k
        results.truncate(k);

        Ok(results
            .into_iter()
            .map(|(_, node, score)| SearchResult { node, score })
            .collect())
    }

    async fn delete(&self, ids: &[NodeId]) -> Result<()> {
        let mut store = self.nodes.write().unwrap();
        for id in ids {
            store.remove(id);
        }
        Ok(())
    }

    async fn get(&self, id: NodeId) -> Result<Option<CodeNode>> {
        let store = self.nodes.read().unwrap();
        Ok(store.get(&id).map(|(node, _)| node.clone()))
    }

    async fn get_all(&self) -> Result<Vec<CodeNode>> {
        let store = self.nodes.read().unwrap();
        Ok(store.values().map(|(node, _)| node.clone()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{NodeKind, Span};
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
            file_hash: String::new(),
        }
    }

    #[tokio::test]
    async fn test_upsert_and_get() {
        let store = LanceDbVectorStore::new(Path::new("/tmp"), "test")
            .await
            .unwrap();
        let node = create_test_node("test_func");
        let node_id = node.id;
        let embedding = vec![0.1, 0.2, 0.3];

        store.upsert(&[node], &[embedding]).await.unwrap();

        let retrieved = store.get(node_id).await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().name, "test_func");
    }

    #[tokio::test]
    async fn test_search() {
        let store = LanceDbVectorStore::new(Path::new("/tmp"), "test")
            .await
            .unwrap();

        let node1 = create_test_node("func1");
        let node2 = create_test_node("func2");

        let embedding1 = vec![1.0, 0.0, 0.0];
        let embedding2 = vec![0.0, 1.0, 0.0];

        store
            .upsert(&[node1, node2], &[embedding1, embedding2])
            .await
            .unwrap();

        let query = vec![0.9, 0.1, 0.0];
        let results = store.search(&query, 2).await.unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].node.name, "func1"); // Should be closer to query
    }
}
