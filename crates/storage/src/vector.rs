use async_trait::async_trait;
use code_grapher_core::{CodeNode, NodeId, Result, SearchResult, VectorStore};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use tracing::debug;

/// Type alias for node storage: (CodeNode, embedding vector)
type NodeEntry = (CodeNode, Vec<f32>);

/// Vector store with persistent disk storage
///
/// Stores embeddings as JSON for easy inspection and persistence.
/// Uses simple file-based storage: vectors.json alongside other index files.
pub struct LanceDbVectorStore {
    nodes: Arc<RwLock<HashMap<NodeId, NodeEntry>>>,
    db_path: PathBuf,
    /// Expected embedding dimension (for validation)
    expected_dimension: Option<usize>,
    /// Embedding model name (for migration detection)
    model_name: Option<String>,
}

impl LanceDbVectorStore {
    pub async fn new(db_path: &Path, _table_name: &str) -> Result<Self> {
        Self::with_model_info(db_path, _table_name, None, None).await
    }

    /// Create a new vector store with model information
    pub async fn with_model_info(
        db_path: &Path,
        _table_name: &str,
        model_name: Option<String>,
        expected_dimension: Option<usize>,
    ) -> Result<Self> {
        let mut store = Self {
            nodes: Arc::new(RwLock::new(HashMap::new())),
            db_path: db_path.parent().unwrap_or(Path::new(".")).to_path_buf(),
            expected_dimension,
            model_name,
        };

        // Try to load existing vectors from disk
        store.load_from_disk().ok(); // Ignore errors if file doesn't exist yet

        Ok(store)
    }

    /// Get the stored model name (if any)
    pub fn get_model_name(&self) -> Option<String> {
        self.model_name.clone()
    }

    /// Get the embedding dimension
    pub fn get_dimension(&self) -> Option<usize> {
        // If we have expected dimension, return that
        if let Some(dim) = self.expected_dimension {
            return Some(dim);
        }

        // Otherwise, infer from stored embeddings
        let store = self.nodes.read().unwrap();
        store.values().next().map(|(_, embedding)| embedding.len())
    }

    /// Check if the store needs migration (different model or dimension)
    pub fn needs_migration(&self, new_model: &str, new_dimension: usize) -> bool {
        // Check model name
        if let Some(stored_model) = &self.model_name {
            if stored_model != new_model {
                return true;
            }
        }

        // Check dimension
        if let Some(stored_dim) = self.get_dimension() {
            if stored_dim != new_dimension {
                return true;
            }
        }

        false
    }

    fn get_vectors_file(&self) -> PathBuf {
        self.db_path.join("vectors.json")
    }

    fn load_from_disk(&mut self) -> std::io::Result<()> {
        let vectors_file = self.get_vectors_file();
        if !vectors_file.exists() {
            return Ok(());
        }

        let data = fs::read_to_string(&vectors_file)?;
        let stored_data: serde_json::Value = serde_json::from_str(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;

        // Load metadata
        if let Some(model) = stored_data.get("model_name").and_then(|v| v.as_str()) {
            self.model_name = Some(model.to_string());
        }
        if let Some(dim) = stored_data.get("dimension").and_then(|v| v.as_u64()) {
            self.expected_dimension = Some(dim as usize);
        }

        let mut nodes = self.nodes.write().unwrap();

        if let Some(entries) = stored_data.get("vectors").and_then(|v| v.as_array()) {
            for entry in entries {
                if let (Some(node_json), Some(embedding_arr)) = (
                    entry.get("node"),
                    entry.get("embedding").and_then(|e| e.as_array()),
                ) {
                    if let Ok(node) = serde_json::from_value::<CodeNode>(node_json.clone()) {
                        let embedding: Vec<f32> = embedding_arr
                            .iter()
                            .filter_map(|v| v.as_f64().map(|f| f as f32))
                            .collect();

                        nodes.insert(node.id, (node, embedding));
                    }
                }
            }
        }

        Ok(())
    }

    fn save_to_disk(&self) -> std::io::Result<()> {
        let nodes = self.nodes.read().unwrap();

        let mut vectors_data = Vec::new();
        for (_, (node, embedding)) in nodes.iter() {
            vectors_data.push(serde_json::json!({
                "node": node,
                "embedding": embedding
            }));
        }

        let mut data = serde_json::json!({
            "vectors": vectors_data,
            "count": vectors_data.len(),
        });

        // Add metadata
        if let Some(model_name) = &self.model_name {
            data["model_name"] = serde_json::json!(model_name);
        }
        if let Some(dimension) = self.expected_dimension {
            data["dimension"] = serde_json::json!(dimension);
        }

        let vectors_file = self.get_vectors_file();
        let json_str = serde_json::to_string_pretty(&data)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        fs::write(&vectors_file, json_str)?;

        Ok(())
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
        drop(store); // Release lock before saving

        // Persist to disk
        self.save_to_disk().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to save vectors: {}",
                e
            ))
        })?;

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
        drop(store);

        // Persist changes to disk
        self.save_to_disk().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to save vectors: {}",
                e
            ))
        })?;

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

    async fn clear(&self, project_id: &str) -> Result<()> {
        debug!("Clearing LanceDbVectorStore for project '{}'", project_id);

        // Note: LanceDbVectorStore uses separate directories per project,
        // so we clear everything (the storage_dir is already project-specific)
        {
            let mut store = self.nodes.write().map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to acquire write lock: {}",
                    e
                ))
            })?;
            store.clear();
        }

        self.save_to_disk().map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to persist cleared state: {}",
                e
            ))
        })?;

        debug!("LanceDbVectorStore cleared for project '{}'", project_id);
        Ok(())
    }

    async fn delete_by_file_paths(&self, file_paths: &[PathBuf]) -> Result<usize> {
        if file_paths.is_empty() {
            return Ok(0);
        }

        let deleted_count;
        {
            let mut store = self.nodes.write().map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to acquire write lock: {}",
                    e
                ))
            })?;

            // Collect IDs to delete (nodes whose file_path matches any of the input paths)
            let ids_to_delete: Vec<NodeId> = store
                .iter()
                .filter(|(_, (node, _))| file_paths.contains(&node.file_path))
                .map(|(id, _)| *id)
                .collect();

            deleted_count = ids_to_delete.len();

            for id in ids_to_delete {
                store.remove(&id);
            }
        }

        if deleted_count > 0 {
            self.save_to_disk().map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to persist after delete_by_file_paths: {}",
                    e
                ))
            })?;
            debug!(
                "Deleted {} nodes from LanceDbVectorStore for {} files",
                deleted_count,
                file_paths.len()
            );
        }

        Ok(deleted_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{NodeKind, Span};
    use std::path::PathBuf;
    use tempfile::TempDir;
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

    #[tokio::test]
    async fn test_upsert_and_get() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let store = LanceDbVectorStore::new(temp_dir.path(), "test")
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
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let store = LanceDbVectorStore::new(temp_dir.path(), "test")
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

    fn create_test_node_with_file(name: &str, file_path: &str) -> CodeNode {
        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: format!("def {}()", name),
                is_async: false,
                decorators: vec![],
            },
            name: name.to_string(),
            qualified_name: name.to_string(),
            file_path: PathBuf::from(file_path),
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
    async fn test_delete_by_file_paths() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let db_file = temp_dir.path().join("vectors.db");
        let store = LanceDbVectorStore::new(&db_file, "test").await.unwrap();

        // Create nodes from different files
        let node1 = create_test_node_with_file("func1", "src/file1.py");
        let node2 = create_test_node_with_file("func2", "src/file1.py");
        let node3 = create_test_node_with_file("func3", "src/file2.py");
        let node4 = create_test_node_with_file("func4", "src/file3.py");

        let node1_id = node1.id;
        let node2_id = node2.id;
        let node3_id = node3.id;
        let node4_id = node4.id;

        let embedding = vec![0.1, 0.2, 0.3];
        store
            .upsert(
                &[node1, node2, node3, node4],
                &[
                    embedding.clone(),
                    embedding.clone(),
                    embedding.clone(),
                    embedding.clone(),
                ],
            )
            .await
            .unwrap();

        // Verify all nodes exist
        assert!(store.get(node1_id).await.unwrap().is_some());
        assert!(store.get(node2_id).await.unwrap().is_some());
        assert!(store.get(node3_id).await.unwrap().is_some());
        assert!(store.get(node4_id).await.unwrap().is_some());

        // Delete nodes from file1.py only
        let deleted = store
            .delete_by_file_paths(&[PathBuf::from("src/file1.py")])
            .await
            .unwrap();

        assert_eq!(deleted, 2); // Should delete 2 nodes from file1.py

        // Verify file1.py nodes are gone
        assert!(store.get(node1_id).await.unwrap().is_none());
        assert!(store.get(node2_id).await.unwrap().is_none());

        // Verify other files' nodes still exist
        assert!(store.get(node3_id).await.unwrap().is_some());
        assert!(store.get(node4_id).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn test_delete_by_file_paths_multiple_files() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let db_file = temp_dir.path().join("vectors.db");
        let store = LanceDbVectorStore::new(&db_file, "test").await.unwrap();

        let node1 = create_test_node_with_file("func1", "src/a.py");
        let node2 = create_test_node_with_file("func2", "src/b.py");
        let node3 = create_test_node_with_file("func3", "src/c.py");

        let node3_id = node3.id;

        let embedding = vec![0.1, 0.2, 0.3];
        store
            .upsert(
                &[node1, node2, node3],
                &[embedding.clone(), embedding.clone(), embedding.clone()],
            )
            .await
            .unwrap();

        // Delete from multiple files at once
        let deleted = store
            .delete_by_file_paths(&[PathBuf::from("src/a.py"), PathBuf::from("src/b.py")])
            .await
            .unwrap();

        assert_eq!(deleted, 2);

        // Only c.py should remain
        let all = store.get_all().await.unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].id, node3_id);
    }

    #[tokio::test]
    async fn test_delete_by_file_paths_empty() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let db_file = temp_dir.path().join("vectors.db");
        let store = LanceDbVectorStore::new(&db_file, "test").await.unwrap();

        let node = create_test_node("func1");
        let embedding = vec![0.1, 0.2, 0.3];
        store.upsert(&[node], &[embedding]).await.unwrap();

        // Empty file list should do nothing
        let deleted = store.delete_by_file_paths(&[]).await.unwrap();
        assert_eq!(deleted, 0);

        // Node should still exist
        let all = store.get_all().await.unwrap();
        assert_eq!(all.len(), 1);
    }

    #[tokio::test]
    async fn test_delete_by_file_paths_nonexistent() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let db_file = temp_dir.path().join("vectors.db");
        let store = LanceDbVectorStore::new(&db_file, "test").await.unwrap();

        let node = create_test_node_with_file("func1", "src/exists.py");
        let embedding = vec![0.1, 0.2, 0.3];
        store.upsert(&[node], &[embedding]).await.unwrap();

        // Delete non-existent file should do nothing
        let deleted = store
            .delete_by_file_paths(&[PathBuf::from("src/doesnt_exist.py")])
            .await
            .unwrap();
        assert_eq!(deleted, 0);

        // Node should still exist
        let all = store.get_all().await.unwrap();
        assert_eq!(all.len(), 1);
    }
}
