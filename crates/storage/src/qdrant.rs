//! Qdrant vector store implementation
//!
//! High-performance vector store using Qdrant server for similarity search.
//! Provides the same VectorStore interface as LanceDbVectorStore but uses
//! gRPC to communicate with a Qdrant instance.

use async_trait::async_trait;
use code_grapher_core::{CodeNode, NodeId, Result, SearchResult, VectorStore};
use qdrant_client::qdrant::{
    point_id::PointIdOptions, points_selector::PointsSelectorOneOf, Condition,
    CreateCollectionBuilder, DeletePointsBuilder, Distance, Filter, GetPointsBuilder, PointId,
    PointStruct, PointsIdsList, ScrollPointsBuilder, SearchPointsBuilder, UpsertPointsBuilder,
    VectorParamsBuilder,
};
use qdrant_client::Qdrant;
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, warn};

/// Default collection name for code nodes
const DEFAULT_COLLECTION: &str = "code_nodes";

/// Qdrant-based vector store
///
/// Connects to a Qdrant server (gRPC) and provides semantic search
/// capabilities with high performance and scalability.
pub struct QdrantVectorStore {
    client: Arc<Qdrant>,
    collection_name: String,
    dimension: usize,
    /// Project identifier for filtering (set before upsert operations)
    project_id: std::sync::RwLock<Option<String>>,
}

impl QdrantVectorStore {
    /// Create a new Qdrant vector store
    ///
    /// # Arguments
    /// * `url` - Qdrant server URL (e.g., "http://localhost:6334")
    /// * `collection_name` - Name of the collection to use
    /// * `dimension` - Vector dimension (must match embedding model)
    pub async fn new(url: &str, collection_name: Option<&str>, dimension: usize) -> Result<Self> {
        let client = Qdrant::from_url(url)
            .build()
            .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

        let collection = collection_name.unwrap_or(DEFAULT_COLLECTION).to_string();

        let store = Self {
            client: Arc::new(client),
            collection_name: collection,
            dimension,
            project_id: std::sync::RwLock::new(None),
        };

        // Ensure collection exists
        store.ensure_collection().await?;

        Ok(store)
    }

    /// Set the project identifier for subsequent operations
    ///
    /// This must be called before upsert to ensure project_id is stored in payload
    pub fn set_project_id(&self, project_id: &str) {
        let mut guard = self.project_id.write().unwrap();
        *guard = Some(project_id.to_string());
    }

    /// Get the current project identifier
    pub fn get_project_id(&self) -> Option<String> {
        self.project_id.read().unwrap().clone()
    }

    /// Ensure the collection exists, create if not
    async fn ensure_collection(&self) -> Result<()> {
        let collections = self
            .client
            .list_collections()
            .await
            .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

        let exists = collections
            .collections
            .iter()
            .any(|c| c.name == self.collection_name);

        if !exists {
            debug!(
                "Creating Qdrant collection '{}' with dimension {}",
                self.collection_name, self.dimension
            );

            self.client
                .create_collection(
                    CreateCollectionBuilder::new(&self.collection_name).vectors_config(
                        VectorParamsBuilder::new(self.dimension as u64, Distance::Cosine),
                    ),
                )
                .await
                .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

            debug!("Collection '{}' created successfully", self.collection_name);
        }

        Ok(())
    }

    /// Convert CodeNode to Qdrant payload
    fn node_to_payload(node: &CodeNode, project_id: Option<&str>) -> HashMap<String, JsonValue> {
        let mut payload = HashMap::new();

        // Serialize the entire node as JSON
        if let Ok(node_json) = serde_json::to_value(node) {
            payload.insert("node".to_string(), node_json);
        }

        // Add searchable fields for filtering
        payload.insert("name".to_string(), JsonValue::String(node.name.clone()));
        payload.insert(
            "qualified_name".to_string(),
            JsonValue::String(node.qualified_name.clone()),
        );
        payload.insert(
            "file_path".to_string(),
            JsonValue::String(node.file_path.to_string_lossy().to_string()),
        );

        // Add project_id for filtering during clear operations
        if let Some(pid) = project_id {
            payload.insert("project_id".to_string(), JsonValue::String(pid.to_string()));
        }

        payload
    }

    /// Convert Qdrant payload back to CodeNode
    fn payload_to_node(payload: &HashMap<String, JsonValue>) -> Option<CodeNode> {
        payload
            .get("node")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
    }

    /// Convert UUID to Qdrant point ID (using UUID string)
    fn uuid_to_point_id(id: NodeId) -> PointId {
        PointId {
            point_id_options: Some(PointIdOptions::Uuid(id.to_string())),
        }
    }

    /// Extract UUID from Qdrant point ID
    #[allow(dead_code)]
    fn point_id_to_uuid(point_id: &PointId) -> Option<NodeId> {
        match &point_id.point_id_options {
            Some(PointIdOptions::Uuid(uuid_str)) => uuid::Uuid::parse_str(uuid_str).ok(),
            _ => None,
        }
    }

    /// Check connection to Qdrant server
    pub async fn health_check(&self) -> Result<bool> {
        match self.client.health_check().await {
            Ok(_) => Ok(true),
            Err(e) => {
                warn!("Qdrant health check failed: {}", e);
                Ok(false)
            }
        }
    }

    /// Get collection info (for diagnostics)
    /// Returns (points_count, segments_count)
    pub async fn collection_info(&self) -> Result<Option<(u64, u64)>> {
        match self.client.collection_info(&self.collection_name).await {
            Ok(info) => {
                let points_count = info
                    .result
                    .as_ref()
                    .and_then(|r| r.points_count)
                    .unwrap_or(0);
                // Default to 0 if collection info is unavailable
                let segments_count = info.result.as_ref().map(|r| r.segments_count).unwrap_or(0);
                Ok(Some((points_count, segments_count)))
            }
            Err(_) => Ok(None),
        }
    }
}

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn upsert(&self, nodes: &[CodeNode], embeddings: &[Vec<f32>]) -> Result<()> {
        if nodes.len() != embeddings.len() {
            return Err(code_grapher_core::CodeGrapherError::StorageError(
                "Nodes and embeddings length mismatch".to_string(),
            ));
        }

        if nodes.is_empty() {
            return Ok(());
        }

        // Get project_id for payload
        let project_id = self.get_project_id();
        let project_id_ref = project_id.as_deref();

        // Convert to Qdrant points
        let points: Vec<PointStruct> = nodes
            .iter()
            .zip(embeddings.iter())
            .map(|(node, embedding)| {
                PointStruct::new(
                    Self::uuid_to_point_id(node.id),
                    embedding.clone(),
                    Self::node_to_payload(node, project_id_ref),
                )
            })
            .collect();

        // Batch upsert (Qdrant handles batching internally)
        const BATCH_SIZE: usize = 100;
        for chunk in points.chunks(BATCH_SIZE) {
            self.client
                .upsert_points(
                    UpsertPointsBuilder::new(&self.collection_name, chunk.to_vec()).wait(true),
                )
                .await
                .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;
        }

        debug!("Upserted {} points to Qdrant", nodes.len());
        Ok(())
    }

    async fn search(&self, query_embedding: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        let response = self
            .client
            .search_points(
                SearchPointsBuilder::new(&self.collection_name, query_embedding.to_vec(), k as u64)
                    .with_payload(true),
            )
            .await
            .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

        let results = response
            .result
            .into_iter()
            .filter_map(|point| {
                let payload: HashMap<String, JsonValue> = point
                    .payload
                    .into_iter()
                    .map(|(k, v)| {
                        let json_val = qdrant_value_to_json(&v);
                        (k, json_val)
                    })
                    .collect();

                Self::payload_to_node(&payload).map(|node| SearchResult {
                    node,
                    score: point.score,
                })
            })
            .collect();

        Ok(results)
    }

    async fn delete(&self, ids: &[NodeId]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let point_ids: Vec<PointId> = ids.iter().map(|id| Self::uuid_to_point_id(*id)).collect();

        self.client
            .delete_points(
                DeletePointsBuilder::new(&self.collection_name)
                    .points(PointsSelectorOneOf::Points(PointsIdsList {
                        ids: point_ids,
                    }))
                    .wait(true),
            )
            .await
            .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

        debug!("Deleted {} points from Qdrant", ids.len());
        Ok(())
    }

    async fn get(&self, id: NodeId) -> Result<Option<CodeNode>> {
        let point_id = Self::uuid_to_point_id(id);

        let response = self
            .client
            .get_points(
                GetPointsBuilder::new(&self.collection_name, vec![point_id])
                    .with_payload(true)
                    .with_vectors(false),
            )
            .await
            .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

        let node = response.result.first().and_then(|point| {
            let payload: HashMap<String, JsonValue> = point
                .payload
                .iter()
                .map(|(k, v)| {
                    let json_val = qdrant_value_to_json(v);
                    (k.clone(), json_val)
                })
                .collect();

            Self::payload_to_node(&payload)
        });

        Ok(node)
    }

    async fn get_all(&self) -> Result<Vec<CodeNode>> {
        let mut nodes = Vec::new();
        let mut offset: Option<PointId> = None;
        const SCROLL_LIMIT: u32 = 100;

        loop {
            let mut scroll_builder =
                ScrollPointsBuilder::new(&self.collection_name).limit(SCROLL_LIMIT);

            if let Some(ref off) = offset {
                scroll_builder = scroll_builder.offset(off.clone());
            }

            let response = self
                .client
                .scroll(scroll_builder.with_payload(true))
                .await
                .map_err(|e| code_grapher_core::CodeGrapherError::StorageError(e.to_string()))?;

            for point in response.result {
                let payload: HashMap<String, JsonValue> = point
                    .payload
                    .into_iter()
                    .map(|(k, v)| {
                        let json_val = qdrant_value_to_json(&v);
                        (k, json_val)
                    })
                    .collect();

                if let Some(node) = Self::payload_to_node(&payload) {
                    nodes.push(node);
                }
            }

            // Check if there are more results
            match response.next_page_offset {
                Some(next_offset) => offset = Some(next_offset),
                None => break,
            }
        }

        debug!("Retrieved {} nodes from Qdrant", nodes.len());
        Ok(nodes)
    }

    async fn clear(&self, project_id: &str) -> Result<()> {
        debug!(
            "Clearing Qdrant collection '{}' for project '{}'",
            self.collection_name, project_id
        );

        // Delete points matching project_id using filter
        let filter = Filter::must([Condition::matches("project_id", project_id.to_string())]);

        let result = self
            .client
            .delete_points(
                DeletePointsBuilder::new(&self.collection_name)
                    .points(PointsSelectorOneOf::Filter(filter))
                    .wait(true),
            )
            .await;

        match result {
            Ok(response) => {
                debug!(
                    "Deleted points for project '{}' from collection '{}': {:?}",
                    project_id, self.collection_name, response.result
                );
            }
            Err(e) => {
                // Log warning but don't fail - collection might be empty or not exist yet
                warn!(
                    "Failed to delete points for project '{}': {} (this may be expected for new projects)",
                    project_id, e
                );
            }
        }

        Ok(())
    }
}

/// Convert Qdrant Value to serde_json Value
fn qdrant_value_to_json(value: &qdrant_client::qdrant::Value) -> JsonValue {
    use qdrant_client::qdrant::value::Kind;

    match &value.kind {
        Some(Kind::NullValue(_)) => JsonValue::Null,
        Some(Kind::BoolValue(b)) => JsonValue::Bool(*b),
        Some(Kind::IntegerValue(i)) => JsonValue::Number((*i).into()),
        Some(Kind::DoubleValue(d)) => {
            serde_json::Number::from_f64(*d).map_or(JsonValue::Null, JsonValue::Number)
        }
        Some(Kind::StringValue(s)) => JsonValue::String(s.clone()),
        Some(Kind::ListValue(list)) => {
            JsonValue::Array(list.values.iter().map(qdrant_value_to_json).collect())
        }
        Some(Kind::StructValue(s)) => {
            let map: serde_json::Map<String, JsonValue> = s
                .fields
                .iter()
                .map(|(k, v)| (k.clone(), qdrant_value_to_json(v)))
                .collect();
            JsonValue::Object(map)
        }
        None => JsonValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{NodeKind, Span};
    use std::path::PathBuf;

    fn create_test_node(name: &str) -> CodeNode {
        CodeNode {
            id: uuid::Uuid::new_v4(),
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
        }
    }

    #[test]
    fn test_node_serialization() {
        let node = create_test_node("test_func");
        let payload = QdrantVectorStore::node_to_payload(&node, Some("test_project"));

        assert!(payload.contains_key("node"));
        assert!(payload.contains_key("name"));
        assert!(payload.contains_key("project_id"));
        assert_eq!(
            payload.get("name").unwrap(),
            &JsonValue::String("test_func".to_string())
        );
        assert_eq!(
            payload.get("project_id").unwrap(),
            &JsonValue::String("test_project".to_string())
        );

        // Roundtrip test
        let recovered = QdrantVectorStore::payload_to_node(&payload);
        assert!(recovered.is_some());
        assert_eq!(recovered.unwrap().name, "test_func");
    }

    #[test]
    fn test_node_serialization_without_project() {
        let node = create_test_node("test_func");
        let payload = QdrantVectorStore::node_to_payload(&node, None);

        assert!(payload.contains_key("node"));
        assert!(payload.contains_key("name"));
        assert!(!payload.contains_key("project_id"));
    }

    #[test]
    fn test_uuid_conversion() {
        let uuid = uuid::Uuid::new_v4();
        let point_id = QdrantVectorStore::uuid_to_point_id(uuid);
        let recovered = QdrantVectorStore::point_id_to_uuid(&point_id);

        assert!(recovered.is_some());
        assert_eq!(recovered.unwrap(), uuid);
    }

    // Integration tests require running Qdrant instance
    // Run: docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
    #[tokio::test]
    #[ignore = "requires running Qdrant instance"]
    async fn test_qdrant_integration() {
        let store = QdrantVectorStore::new("http://localhost:6334", Some("test_collection"), 384)
            .await
            .expect("Failed to connect to Qdrant");

        // Health check
        assert!(store.health_check().await.unwrap());

        // Upsert
        let node1 = create_test_node("func1");
        let node2 = create_test_node("func2");
        let embedding1 = vec![0.1f32; 384];
        let embedding2 = vec![0.2f32; 384];

        store
            .upsert(
                &[node1.clone(), node2.clone()],
                &[embedding1.clone(), embedding2],
            )
            .await
            .expect("Upsert failed");

        // Get
        let retrieved = store.get(node1.id).await.expect("Get failed");
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().name, "func1");

        // Search
        let results = store.search(&embedding1, 2).await.expect("Search failed");
        assert!(!results.is_empty());

        // Get all
        let all = store.get_all().await.expect("Get all failed");
        assert!(all.len() >= 2);

        // Delete
        store
            .delete(&[node1.id, node2.id])
            .await
            .expect("Delete failed");

        let retrieved_after = store.get(node1.id).await.expect("Get failed");
        assert!(retrieved_after.is_none());
    }
}
