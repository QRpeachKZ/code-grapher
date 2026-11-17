//! Qdrant vector store implementation with hybrid search support
//!
//! High-performance vector store using Qdrant server for similarity search.
//! Provides the same VectorStore interface as LanceDbVectorStore but uses
//! gRPC to communicate with a Qdrant instance.
//!
//! Features:
//! - Hybrid search (dense + sparse vectors with RRF fusion)
//! - Payload indexes for efficient filtering
//! - Chunk-level granularity for fine-grained retrieval
//! - Flat payload structure for indexed filtering

// `qdrant_client` 1.13 marks the inline `data` / `indices` / `vectors_count`
// fields of `Vector` as deprecated in favour of the nested `vector::Vector`
// enum. Constructing through the deprecated fields is intentional here — see
// the "BUG FIX" comments below at the named-vector construction sites where
// the constructor variants caused incorrect serialization. Re-enable the
// deprecation lint when those sites migrate.
#![allow(deprecated)]

use async_trait::async_trait;
use chrono::Utc;
use code_grapher_core::{
    chunking::CodeChunk, CodeGrapherError, CodeNode, NodeId, NodeKind, Result, SearchResult,
    SparseEmbedding, VectorStore,
};
use qdrant_client::config::QdrantConfig;
use qdrant_client::qdrant::{
    point_id::PointIdOptions, points_selector::PointsSelectorOneOf, vectors::VectorsOptions,
    vectors_config::Config, Condition, CountPointsBuilder, CreateCollectionBuilder,
    CreateFieldIndexCollectionBuilder, DeletePointsBuilder, Distance, FieldType, Filter,
    GetPointsBuilder, HnswConfigDiff, NamedVectors, PointId, PointStruct, PointsIdsList,
    PrefetchQueryBuilder, Query, QueryPointsBuilder, ScrollPointsBuilder, SearchPointsBuilder,
    SparseVectorParamsBuilder, SparseVectorsConfigBuilder, UpsertPointsBuilder, Vector,
    VectorParams, VectorParamsBuilder, Vectors, VectorsConfig,
};
use qdrant_client::Qdrant;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{debug, warn};

/// Default collection name for code nodes
const DEFAULT_COLLECTION: &str = "code_nodes";

/// Dense vector name in named vectors
const DENSE_VECTOR_NAME: &str = "dense";

/// Sparse vector name in named vectors
const SPARSE_VECTOR_NAME: &str = "sparse";

// ============================================================================
// Configuration Types
// ============================================================================

/// Configuration for Qdrant collection creation
#[derive(Debug, Clone)]
pub struct QdrantCollectionConfig {
    /// Dimension of dense vectors
    pub dense_dimension: usize,
    /// Whether to enable sparse vectors for hybrid search
    pub enable_sparse: bool,
    /// HNSW M parameter (connections per node)
    pub hnsw_m: u64,
    /// HNSW ef_construct parameter (candidates during construction)
    pub hnsw_ef_construct: u64,
}

impl Default for QdrantCollectionConfig {
    fn default() -> Self {
        Self {
            dense_dimension: 1024,
            enable_sparse: true,
            hnsw_m: 16,
            hnsw_ef_construct: 100,
        }
    }
}

/// Search filters for hybrid search
#[derive(Debug, Default, Clone)]
pub struct SearchFilters {
    /// Filter by programming language
    pub language: Option<String>,
    /// Filter by node kind (function, class, method, etc.)
    pub node_kind: Option<String>,
    /// Filter by file path prefix
    pub file_path_prefix: Option<String>,
    /// Filter by minimum line number
    pub min_line: Option<u32>,
    /// Filter by maximum line number
    pub max_line: Option<u32>,
    /// Filter by branch tag (main, develop, local)
    pub branch_tag: Option<String>,
}

/// Result from hybrid search
#[derive(Debug, Clone)]
pub struct HybridSearchResult {
    /// Unique chunk identifier
    pub chunk_id: String,
    /// Parent node ID
    pub parent_node_id: NodeId,
    /// Chunk content
    pub content: String,
    /// Similarity score
    pub score: f32,
    /// File path
    pub file_path: String,
    /// Qualified name of parent
    pub qualified_name: String,
    /// Start line number
    pub start_line: u32,
    /// End line number
    pub end_line: u32,
}

// ============================================================================
// Payload Types
// ============================================================================

/// Payload for a single code chunk (flat structure for indexing)
#[derive(Debug, Serialize, Deserialize)]
struct ChunkPayload {
    // Identifiers
    chunk_id: String,
    parent_node_id: String,
    project_id: String,

    // Filterable (indexed)
    file_path: String,
    language: String,
    node_kind: String,
    chunk_kind: String,
    qualified_name: String,
    name: String,
    start_line: u32,
    end_line: u32,

    // Content (not indexed)
    content: String,
    signature: Option<String>,
    docstring: Option<String>,
    llm_description: Option<String>,

    // Context
    parent_class: Option<String>,
    imports: Vec<String>,

    // Metadata
    token_count: u32,
    file_hash: String,
    indexed_at: String,

    // Remote indexing metadata
    branch_tag: String,
    commit_sha: Option<String>,
    remote_url: Option<String>,
}

// ============================================================================
// Input Types
// ============================================================================

/// Input for chunk upsert operation
pub struct UpsertInput {
    /// Code node containing chunks
    pub node: CodeNode,
    /// Embeddings for each chunk
    pub chunk_embeddings: Vec<ChunkEmbedding>,
}

/// Embeddings for a single chunk
pub struct ChunkEmbedding {
    /// Index of chunk in node.chunks
    pub chunk_index: usize,
    /// Dense embedding vector
    pub dense: Vec<f32>,
    /// Optional sparse embedding for hybrid search
    pub sparse: Option<SparseEmbedding>,
}

// ============================================================================
// QdrantVectorStore
// ============================================================================

/// Qdrant-based vector store with hybrid search support
///
/// Connects to a Qdrant server (gRPC) and provides semantic search
/// capabilities with high performance and scalability.
pub struct QdrantVectorStore {
    client: Arc<Qdrant>,
    collection_name: String,
    dimension: usize,
    /// Project identifier for filtering (set before upsert operations)
    project_id: std::sync::RwLock<Option<String>>,
    /// Whether sparse vectors are enabled for this collection
    sparse_enabled: bool,
}

impl QdrantVectorStore {
    /// Create a new Qdrant vector store
    ///
    /// # Arguments
    /// * `url` - Qdrant server URL (e.g., "http://localhost:6334")
    /// * `collection_name` - Name of the collection to use
    /// * `dimension` - Vector dimension (must match embedding model)
    pub async fn new(url: &str, collection_name: Option<&str>, dimension: usize) -> Result<Self> {
        let config = QdrantConfig::from_url(url).skip_compatibility_check();

        let client =
            Qdrant::new(config).map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        let collection = collection_name.unwrap_or(DEFAULT_COLLECTION).to_string();

        let store = Self {
            client: Arc::new(client),
            collection_name: collection,
            dimension,
            project_id: std::sync::RwLock::new(None),
            sparse_enabled: false, // Will be updated in ensure_collection
        };

        // Ensure collection exists
        store.ensure_collection().await?;

        Ok(store)
    }

    /// Create a new Qdrant vector store with custom configuration
    pub async fn with_config(
        url: &str,
        collection_name: Option<&str>,
        config: QdrantCollectionConfig,
    ) -> Result<Self> {
        let qdrant_config = QdrantConfig::from_url(url).skip_compatibility_check();

        let client = Qdrant::new(qdrant_config)
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        let collection = collection_name.unwrap_or(DEFAULT_COLLECTION).to_string();

        let store = Self {
            client: Arc::new(client),
            collection_name: collection,
            dimension: config.dense_dimension,
            project_id: std::sync::RwLock::new(None),
            sparse_enabled: config.enable_sparse,
        };

        // Ensure collection exists with custom config
        store.ensure_collection_with_config(&config).await?;

        Ok(store)
    }

    /// Set the project identifier for subsequent operations
    ///
    /// This must be called before upsert to ensure project_id is stored in payload
    pub fn set_project_id(&self, project_id: &str) {
        if let Ok(mut guard) = self.project_id.write() {
            *guard = Some(project_id.to_string());
        }
    }

    /// Get the current project identifier
    pub fn get_project_id(&self) -> Option<String> {
        self.project_id.read().ok()?.clone()
    }

    /// Check if sparse vectors are enabled
    pub fn supports_sparse(&self) -> bool {
        self.sparse_enabled
    }

    // ========================================================================
    // Collection Management
    // ========================================================================

    /// Ensure the collection exists, create if not
    async fn ensure_collection(&self) -> Result<()> {
        let collections = self
            .client
            .list_collections()
            .await
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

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
                .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

            debug!("Collection '{}' created successfully", self.collection_name);
        } else {
            debug!("Collection '{}' already exists", self.collection_name);
        }

        Ok(())
    }

    /// Create collection with hybrid search support
    async fn ensure_collection_with_config(&self, config: &QdrantCollectionConfig) -> Result<()> {
        let collections = self
            .client
            .list_collections()
            .await
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        let exists = collections
            .collections
            .iter()
            .any(|c| c.name == self.collection_name);

        if exists {
            debug!(
                "Collection '{}' already exists, skipping creation",
                self.collection_name
            );
            return Ok(());
        }

        debug!(
            "Creating Qdrant collection '{}' with hybrid search support (dim={}, sparse={})",
            self.collection_name, config.dense_dimension, config.enable_sparse
        );

        // Build dense vector config with HNSW optimization
        let dense_config = VectorParams {
            size: config.dense_dimension as u64,
            distance: Distance::Cosine.into(),
            hnsw_config: Some(HnswConfigDiff {
                m: Some(config.hnsw_m),
                ef_construct: Some(config.hnsw_ef_construct),
                ..Default::default()
            }),
            ..Default::default()
        };

        // Create vectors config map for named vectors
        let mut vectors_map = std::collections::HashMap::new();
        vectors_map.insert(DENSE_VECTOR_NAME.to_string(), dense_config);

        let vectors_config = VectorsConfig {
            config: Some(Config::ParamsMap(qdrant_client::qdrant::VectorParamsMap {
                map: vectors_map,
            })),
        };

        // Build collection creation request
        let mut create_builder =
            CreateCollectionBuilder::new(&self.collection_name).vectors_config(vectors_config);

        // Add sparse vectors config if enabled
        if config.enable_sparse {
            let mut sparse_builder = SparseVectorsConfigBuilder::default();
            sparse_builder
                .add_named_vector_params(SPARSE_VECTOR_NAME, SparseVectorParamsBuilder::default());
            let sparse_config: qdrant_client::qdrant::SparseVectorConfig = sparse_builder.into();

            create_builder = create_builder.sparse_vectors_config(sparse_config);
        }

        self.client
            .create_collection(create_builder)
            .await
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        // Create payload indexes after collection is created
        self.create_payload_indexes().await?;

        debug!(
            "Collection '{}' created successfully with hybrid search",
            self.collection_name
        );

        Ok(())
    }

    /// Create payload indexes for efficient filtering
    async fn create_payload_indexes(&self) -> Result<()> {
        debug!(
            "Creating payload indexes for collection '{}'",
            self.collection_name
        );

        // Define indexes to create
        let keyword_indexes = vec![
            ("project_id", true),  // is_tenant=true for multi-tenancy
            ("file_path", false),  // frequent filter
            ("language", false),   // frequent filter
            ("node_kind", false),  // frequent filter
            ("chunk_kind", false), // occasional filter
            ("branch_tag", false), // for filtering by branch (main/develop/local)
        ];

        // Create keyword indexes
        for (field_name, _is_tenant) in keyword_indexes {
            let result = self
                .client
                .create_field_index(
                    CreateFieldIndexCollectionBuilder::new(
                        &self.collection_name,
                        field_name,
                        FieldType::Keyword,
                    )
                    .wait(true),
                )
                .await;

            match result {
                Ok(_) => debug!("Created keyword index for '{}'", field_name),
                Err(e) => {
                    // Index might already exist, log warning but continue
                    warn!(
                        "Failed to create keyword index for '{}': {} (may already exist)",
                        field_name, e
                    );
                }
            }
        }

        // Create integer index for start_line (for range queries)
        let result = self
            .client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    &self.collection_name,
                    "start_line",
                    FieldType::Integer,
                )
                .wait(true),
            )
            .await;

        match result {
            Ok(_) => debug!("Created integer index for 'start_line'"),
            Err(e) => {
                warn!(
                    "Failed to create integer index for 'start_line': {} (may already exist)",
                    e
                );
            }
        }

        // Create text index for qualified_name (for full-text search)
        let result = self
            .client
            .create_field_index(
                CreateFieldIndexCollectionBuilder::new(
                    &self.collection_name,
                    "qualified_name",
                    FieldType::Text,
                )
                .wait(true),
            )
            .await;

        match result {
            Ok(_) => debug!("Created text index for 'qualified_name'"),
            Err(e) => {
                warn!(
                    "Failed to create text index for 'qualified_name': {} (may already exist)",
                    e
                );
            }
        }

        Ok(())
    }

    // ========================================================================
    // Legacy Node-Level Operations (for VectorStore trait compatibility)
    // ========================================================================

    /// Convert CodeNode to Qdrant payload (legacy format with JSON blob)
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

    // ========================================================================
    // Chunk-Level Operations (new hybrid search API)
    // ========================================================================

    /// Convert CodeChunk + CodeNode to flat ChunkPayload
    fn chunk_to_payload(
        chunk: &CodeChunk,
        node: &CodeNode,
        project_id: &str,
        chunk_index: usize,
    ) -> ChunkPayload {
        // Extract language from file extension
        let language = node
            .file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| match s {
                "py" => "python",
                "rs" => "rust",
                "md" => "markdown",
                "js" => "javascript",
                "ts" => "typescript",
                _ => s,
            })
            .unwrap_or("unknown")
            .to_string();

        // Extract signature from NodeKind
        let signature = match &node.kind {
            NodeKind::Function { signature, .. } | NodeKind::Method { signature, .. } => {
                Some(signature.clone())
            }
            NodeKind::Class { bases, .. } if !bases.is_empty() => {
                Some(format!("class {}({})", node.name, bases.join(", ")))
            }
            _ => None,
        };

        // Extract parent_class from chunk context
        let parent_class = chunk
            .context
            .as_ref()
            .and_then(|ctx| ctx.parent.as_ref())
            .map(|p| p.name.clone());

        // Extract imports from chunk context
        let imports = chunk
            .context
            .as_ref()
            .map(|ctx| ctx.imports.iter().map(|i| i.statement.clone()).collect())
            .unwrap_or_default();

        // Generate unique chunk ID
        let chunk_id = format!("{}_{}", node.id, chunk_index);

        ChunkPayload {
            chunk_id,
            parent_node_id: node.id.to_string(),
            project_id: project_id.to_string(),
            file_path: node.file_path.to_string_lossy().to_string(),
            language,
            node_kind: node.kind.as_str().to_string(),
            chunk_kind: format!("{:?}", chunk.kind),
            qualified_name: node.qualified_name.clone(),
            name: node.name.clone(),
            start_line: chunk.span.start_line as u32,
            end_line: chunk.span.end_line as u32,
            content: chunk.content.clone(),
            signature,
            docstring: node.docstring.clone(),
            llm_description: chunk.llm_description.clone(),
            parent_class,
            imports,
            token_count: estimate_tokens(&chunk.content),
            file_hash: node.file_hash.clone(),
            indexed_at: Utc::now().to_rfc3339(),
            branch_tag: node.branch_tag.to_string(),
            commit_sha: node.commit_sha.clone(),
            remote_url: node.remote_url.clone(),
        }
    }

    /// Upsert chunks with hybrid embeddings
    ///
    /// # Arguments
    /// * `inputs` - Vector of UpsertInput containing nodes and their chunk embeddings
    ///
    /// # Returns
    /// Number of points upserted
    pub async fn upsert_chunks(&self, inputs: &[UpsertInput]) -> Result<usize> {
        if inputs.is_empty() {
            return Ok(0);
        }

        let project_id = self.get_project_id().ok_or_else(|| {
            CodeGrapherError::StorageError(
                "Project ID must be set before upsert_chunks".to_string(),
            )
        })?;

        let mut points = Vec::new();

        for input in inputs {
            let node = &input.node;

            // If node has chunks, use them; otherwise create a fallback chunk
            let chunks: Vec<&CodeChunk> = if !node.chunks.is_empty() {
                node.chunks.iter().collect()
            } else {
                // Fallback: create a single chunk from source_code
                continue; // Skip nodes without chunks in chunk-level API
            };

            for chunk_emb in &input.chunk_embeddings {
                if chunk_emb.chunk_index >= chunks.len() {
                    warn!(
                        "Chunk index {} out of bounds for node {} (has {} chunks)",
                        chunk_emb.chunk_index,
                        node.name,
                        chunks.len()
                    );
                    continue;
                }

                let chunk = chunks[chunk_emb.chunk_index];
                let payload =
                    Self::chunk_to_payload(chunk, node, &project_id, chunk_emb.chunk_index);

                // Generate point ID from chunk_id
                let point_id = PointId {
                    point_id_options: Some(PointIdOptions::Uuid(payload.chunk_id.clone())),
                };

                // Build named vectors
                let mut named_vectors = HashMap::new();
                // BUG FIX: Use 'data' field directly instead of new_dense()
                named_vectors.insert(
                    DENSE_VECTOR_NAME.to_string(),
                    Vector {
                        data: chunk_emb.dense.clone(),
                        indices: None,
                        vectors_count: None,
                        vector: None,
                    },
                );

                // Add sparse vector if available and enabled
                if self.sparse_enabled {
                    if let Some(sparse) = &chunk_emb.sparse {
                        let (indices, values) = sparse.to_qdrant_indices_values();
                        named_vectors.insert(
                            SPARSE_VECTOR_NAME.to_string(),
                            Vector::new_sparse(indices, values),
                        );
                    }
                }

                // Serialize payload to JSON
                let payload_json = serde_json::to_value(&payload)
                    .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

                let payload_map: HashMap<String, JsonValue> = match payload_json {
                    JsonValue::Object(map) => map.into_iter().collect(),
                    _ => HashMap::new(),
                };

                let point = PointStruct {
                    id: Some(point_id),
                    payload: payload_map
                        .into_iter()
                        .map(|(k, v)| (k, json_to_qdrant_value(&v)))
                        .collect(),
                    vectors: Some(qdrant_client::qdrant::Vectors {
                        vectors_options: Some(VectorsOptions::Vectors(NamedVectors {
                            vectors: named_vectors,
                        })),
                    }),
                };

                points.push(point);
            }
        }

        if points.is_empty() {
            return Ok(0);
        }

        // Batch upsert
        const BATCH_SIZE: usize = 100;
        let total_points = points.len();

        for chunk in points.chunks(BATCH_SIZE) {
            self.client
                .upsert_points(
                    UpsertPointsBuilder::new(&self.collection_name, chunk.to_vec()).wait(true),
                )
                .await
                .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;
        }

        debug!("Upserted {} chunk points to Qdrant", total_points);
        Ok(total_points)
    }

    /// Hybrid search combining dense and sparse vectors
    ///
    /// Uses Qdrant's Query API with RRF fusion for combining results.
    pub async fn hybrid_search(
        &self,
        query_dense: &[f32],
        query_sparse: Option<&SparseEmbedding>,
        k: usize,
        filters: Option<SearchFilters>,
    ) -> Result<Vec<HybridSearchResult>> {
        // Build filter conditions
        let mut conditions = Vec::new();

        // Always filter by project_id if set
        if let Some(project_id) = self.get_project_id() {
            conditions.push(Condition::matches("project_id", project_id));
        }

        // Add optional filters
        if let Some(ref f) = filters {
            if let Some(ref lang) = f.language {
                conditions.push(Condition::matches("language", lang.clone()));
            }
            if let Some(ref kind) = f.node_kind {
                conditions.push(Condition::matches("node_kind", kind.clone()));
            }
            if let Some(ref prefix) = f.file_path_prefix {
                // Use Match with prefix for file path filtering
                conditions.push(Condition::matches("file_path", prefix.clone()));
            }
            if let Some(ref tag) = f.branch_tag {
                conditions.push(Condition::matches("branch_tag", tag.clone()));
            }
            // Range filter for start_line would require FieldCondition with Range
            // Skipping for now - can be added if needed
        }

        let filter = if conditions.is_empty() {
            None
        } else {
            Some(Filter::must(conditions))
        };

        // Determine if we should use hybrid search
        let use_hybrid = self.sparse_enabled && query_sparse.is_some();

        if use_hybrid {
            // Hybrid search with RRF fusion
            self.execute_hybrid_query(query_dense, query_sparse.unwrap(), k, filter)
                .await
        } else {
            // Dense-only search (fallback)
            self.execute_dense_query(query_dense, k, filter).await
        }
    }

    /// Execute hybrid query with RRF fusion
    async fn execute_hybrid_query(
        &self,
        query_dense: &[f32],
        query_sparse: &SparseEmbedding,
        k: usize,
        filter: Option<Filter>,
    ) -> Result<Vec<HybridSearchResult>> {
        let (sparse_indices, sparse_values) = query_sparse.to_qdrant_indices_values();

        // Build prefetch queries for dense and sparse
        let prefetch_k = k * 2; // Prefetch more for better fusion results

        let dense_prefetch = PrefetchQueryBuilder::default()
            .query(Query::new_nearest(query_dense.to_vec()))
            .using(DENSE_VECTOR_NAME)
            .limit(prefetch_k as u64);

        let sparse_prefetch = PrefetchQueryBuilder::default()
            .query(Query::new_nearest(
                qdrant_client::qdrant::VectorInput::new_sparse(
                    sparse_indices.clone(),
                    sparse_values.clone(),
                ),
            ))
            .using(SPARSE_VECTOR_NAME)
            .limit(prefetch_k as u64);

        // Build query with RRF fusion
        let mut query_builder = QueryPointsBuilder::new(&self.collection_name)
            .add_prefetch(dense_prefetch)
            .add_prefetch(sparse_prefetch)
            .query(Query::new_fusion(qdrant_client::qdrant::Fusion::Rrf))
            .limit(k as u64)
            .with_payload(true);

        if let Some(f) = filter {
            query_builder = query_builder.filter(f);
        }

        let response = self
            .client
            .query(query_builder)
            .await
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        // Parse results
        let results = response
            .result
            .into_iter()
            .filter_map(|point| self.scored_point_to_hybrid_result(&point))
            .collect();

        Ok(results)
    }

    /// Execute dense-only query
    async fn execute_dense_query(
        &self,
        query_dense: &[f32],
        k: usize,
        filter: Option<Filter>,
    ) -> Result<Vec<HybridSearchResult>> {
        let mut search_builder =
            SearchPointsBuilder::new(&self.collection_name, query_dense.to_vec(), k as u64)
                .with_payload(true);

        if let Some(f) = filter {
            search_builder = search_builder.filter(f);
        }

        let response = self
            .client
            .search_points(search_builder)
            .await
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        let results = response
            .result
            .into_iter()
            .filter_map(|point| {
                // Convert ScoredPoint to HybridSearchResult
                let payload: HashMap<String, JsonValue> = point
                    .payload
                    .into_iter()
                    .map(|(k, v)| (k, qdrant_value_to_json(&v)))
                    .collect();

                self.payload_to_hybrid_result(&payload, point.score)
            })
            .collect();

        Ok(results)
    }

    /// Convert ScoredPoint to HybridSearchResult
    fn scored_point_to_hybrid_result(
        &self,
        point: &qdrant_client::qdrant::ScoredPoint,
    ) -> Option<HybridSearchResult> {
        let payload: HashMap<String, JsonValue> = point
            .payload
            .iter()
            .map(|(k, v)| (k.clone(), qdrant_value_to_json(v)))
            .collect();

        self.payload_to_hybrid_result(&payload, point.score)
    }

    /// Convert payload to HybridSearchResult
    fn payload_to_hybrid_result(
        &self,
        payload: &HashMap<String, JsonValue>,
        score: f32,
    ) -> Option<HybridSearchResult> {
        let chunk_id = get_payload_string(payload, "chunk_id")?;
        let parent_node_id_str = get_payload_string(payload, "parent_node_id")?;
        let parent_node_id = uuid::Uuid::parse_str(&parent_node_id_str).ok()?;
        let content = get_payload_string(payload, "content")?;
        let file_path = get_payload_string(payload, "file_path")?;
        let qualified_name = get_payload_string(payload, "qualified_name")?;
        let start_line = get_payload_u32(payload, "start_line").unwrap_or(0);
        let end_line = get_payload_u32(payload, "end_line").unwrap_or(0);

        Some(HybridSearchResult {
            chunk_id,
            parent_node_id,
            content,
            score,
            file_path,
            qualified_name,
            start_line,
            end_line,
        })
    }

    // ========================================================================
    // Diagnostic Methods
    // ========================================================================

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

    /// Search with branch tag filter
    ///
    /// Convenience method for searching within a specific branch tag.
    /// This is a wrapper around `hybrid_search` that simplifies branch filtering.
    ///
    /// # Arguments
    /// * `query_dense` - Dense embedding vector for the query
    /// * `query_sparse` - Optional sparse embedding for hybrid search
    /// * `branch_tag` - Optional branch tag to filter by (main, develop, local)
    /// * `k` - Number of results to return
    ///
    /// # Returns
    /// Vector of `HybridSearchResult` matching the query and branch filter
    pub async fn search_with_branch(
        &self,
        query_dense: &[f32],
        query_sparse: Option<&SparseEmbedding>,
        branch_tag: Option<code_grapher_core::BranchTag>,
        k: usize,
    ) -> Result<Vec<HybridSearchResult>> {
        let filters = branch_tag.map(|tag| SearchFilters {
            branch_tag: Some(tag.to_string()),
            ..Default::default()
        });

        self.hybrid_search(query_dense, query_sparse, k, filters)
            .await
    }
}

// ============================================================================
// VectorStore Trait Implementation (Legacy API)
// ============================================================================

#[async_trait]
impl VectorStore for QdrantVectorStore {
    async fn upsert(&self, nodes: &[CodeNode], embeddings: &[Vec<f32>]) -> Result<()> {
        if nodes.len() != embeddings.len() {
            return Err(CodeGrapherError::StorageError(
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
                // BUG FIX: Vector::new_dense() has bug where it populates 'vector' field
                // but Qdrant reads 'data' field. We must populate 'data' directly.
                let vectors = Vectors {
                    vectors_options: Some(VectorsOptions::Vector(Vector {
                        data: embedding.clone(),
                        indices: None,
                        vectors_count: None,
                        vector: None,
                    })),
                };
                PointStruct::new(
                    Self::uuid_to_point_id(node.id),
                    vectors,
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
                .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;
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
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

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
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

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
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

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
                .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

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

    async fn delete_by_file_paths(&self, file_paths: &[PathBuf]) -> Result<usize> {
        if file_paths.is_empty() {
            return Ok(0);
        }

        // Convert PathBufs to strings for Qdrant filter
        let path_strings: Vec<String> = file_paths
            .iter()
            .filter_map(|p| p.to_str().map(|s| s.to_string()))
            .collect();

        if path_strings.is_empty() {
            return Ok(0);
        }

        // Build filter: file_path IN [path1, path2, ...]
        // Using should (OR) condition for multiple paths
        let conditions: Vec<Condition> = path_strings
            .iter()
            .map(|path| Condition::matches("file_path", path.clone()))
            .collect();

        let filter = Filter::should(conditions);

        // Count points before deletion (for accurate count)
        let count_before = self
            .client
            .count(
                CountPointsBuilder::new(&self.collection_name)
                    .filter(filter.clone())
                    .exact(true),
            )
            .await
            .map(|r| r.result.map(|c| c.count).unwrap_or(0))
            .unwrap_or(0) as usize;

        if count_before == 0 {
            return Ok(0);
        }

        // Delete points matching the filter
        self.client
            .delete_points(
                DeletePointsBuilder::new(&self.collection_name)
                    .points(PointsSelectorOneOf::Filter(filter))
                    .wait(true),
            )
            .await
            .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

        debug!(
            "Deleted {} points from Qdrant for {} files",
            count_before,
            file_paths.len()
        );

        Ok(count_before)
    }
}

// ============================================================================
// HybridVectorStore Trait Implementation
// ============================================================================

#[async_trait]
impl code_grapher_core::HybridVectorStore for QdrantVectorStore {
    async fn upsert_chunks(
        &self,
        inputs: &[code_grapher_core::HybridUpsertInput],
    ) -> Result<usize> {
        if inputs.is_empty() {
            return Ok(0);
        }

        let project_id = self.get_project_id().ok_or_else(|| {
            CodeGrapherError::StorageError(
                "Project ID must be set before upsert_chunks. Call set_project_id() first."
                    .to_string(),
            )
        })?;

        let mut points = Vec::new();

        for input in inputs {
            let node = &input.node;

            // Skip nodes without chunks in chunk-level API
            if node.chunks.is_empty() {
                continue;
            }

            let chunks: Vec<&CodeChunk> = node.chunks.iter().collect();

            for chunk_emb in &input.chunk_embeddings {
                if chunk_emb.chunk_index >= chunks.len() {
                    warn!(
                        "Chunk index {} out of bounds for node {} (has {} chunks)",
                        chunk_emb.chunk_index,
                        node.name,
                        chunks.len()
                    );
                    continue;
                }

                let chunk = chunks[chunk_emb.chunk_index];
                let payload =
                    Self::chunk_to_payload(chunk, node, &project_id, chunk_emb.chunk_index);

                // Generate point ID from chunk_id
                let point_id = PointId {
                    point_id_options: Some(PointIdOptions::Uuid(payload.chunk_id.clone())),
                };

                // Build named vectors
                let mut named_vectors = HashMap::new();
                // BUG FIX: Use 'data' field directly instead of new_dense()
                named_vectors.insert(
                    DENSE_VECTOR_NAME.to_string(),
                    Vector {
                        data: chunk_emb.dense.clone(),
                        indices: None,
                        vectors_count: None,
                        vector: None,
                    },
                );

                // Add sparse vector if available and enabled
                if self.sparse_enabled {
                    if let Some(sparse) = &chunk_emb.sparse {
                        let (indices, values) = sparse.to_qdrant_indices_values();
                        named_vectors.insert(
                            SPARSE_VECTOR_NAME.to_string(),
                            Vector::new_sparse(indices, values),
                        );
                    }
                }

                // Serialize payload to JSON
                let payload_json = serde_json::to_value(&payload)
                    .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;

                let payload_map: HashMap<String, JsonValue> = match payload_json {
                    JsonValue::Object(map) => map.into_iter().collect(),
                    _ => HashMap::new(),
                };

                let point = PointStruct {
                    id: Some(point_id),
                    payload: payload_map
                        .into_iter()
                        .map(|(k, v)| (k, json_to_qdrant_value(&v)))
                        .collect(),
                    vectors: Some(qdrant_client::qdrant::Vectors {
                        vectors_options: Some(VectorsOptions::Vectors(NamedVectors {
                            vectors: named_vectors,
                        })),
                    }),
                };

                points.push(point);
            }
        }

        if points.is_empty() {
            return Ok(0);
        }

        // Batch upsert
        const BATCH_SIZE: usize = 100;
        let total_points = points.len();

        for chunk in points.chunks(BATCH_SIZE) {
            self.client
                .upsert_points(
                    UpsertPointsBuilder::new(&self.collection_name, chunk.to_vec()).wait(true),
                )
                .await
                .map_err(|e| CodeGrapherError::StorageError(e.to_string()))?;
        }

        debug!(
            "Upserted {} chunk points to Qdrant (HybridVectorStore)",
            total_points
        );
        Ok(total_points)
    }

    async fn hybrid_search(
        &self,
        query_dense: &[f32],
        query_sparse: Option<&SparseEmbedding>,
        k: usize,
        filters: Option<code_grapher_core::HybridSearchFilters>,
    ) -> Result<Vec<code_grapher_core::HybridChunkResult>> {
        // Build filter conditions
        let mut conditions = Vec::new();

        // Always filter by project_id if set
        if let Some(project_id) = self.get_project_id() {
            conditions.push(Condition::matches("project_id", project_id));
        }

        // Add optional filters
        if let Some(ref f) = filters {
            if let Some(ref lang) = f.language {
                conditions.push(Condition::matches("language", lang.clone()));
            }
            if let Some(ref kind) = f.node_kind {
                conditions.push(Condition::matches("node_kind", kind.clone()));
            }
            if let Some(ref prefix) = f.file_path_prefix {
                conditions.push(Condition::matches("file_path", prefix.clone()));
            }
            if let Some(ref tag) = f.branch_tag {
                conditions.push(Condition::matches("branch_tag", tag.clone()));
            }
        }

        let filter = if conditions.is_empty() {
            None
        } else {
            Some(Filter::must(conditions))
        };

        // Determine if we should use hybrid search
        let use_hybrid = self.sparse_enabled && query_sparse.is_some();

        let internal_results = if use_hybrid {
            self.execute_hybrid_query(query_dense, query_sparse.unwrap(), k, filter)
                .await?
        } else {
            self.execute_dense_query(query_dense, k, filter).await?
        };

        // Convert internal results to trait results
        Ok(internal_results
            .into_iter()
            .map(|r| code_grapher_core::HybridChunkResult {
                chunk_id: r.chunk_id,
                parent_node_id: r.parent_node_id,
                content: r.content,
                score: r.score,
                file_path: r.file_path,
                qualified_name: r.qualified_name,
                start_line: r.start_line,
                end_line: r.end_line,
            })
            .collect())
    }

    fn supports_sparse(&self) -> bool {
        self.sparse_enabled
    }

    fn set_project_id(&self, project_id: &str) {
        if let Ok(mut guard) = self.project_id.write() {
            *guard = Some(project_id.to_string());
        }
    }

    fn get_project_id(&self) -> Option<String> {
        self.project_id.read().ok()?.clone()
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Estimate token count from text (approximately 4 chars per token)
fn estimate_tokens(text: &str) -> u32 {
    (text.len() / 4) as u32
}

/// Extract string from payload
fn get_payload_string(payload: &HashMap<String, JsonValue>, key: &str) -> Option<String> {
    payload.get(key).and_then(|v| v.as_str()).map(String::from)
}

/// Extract u32 from payload
fn get_payload_u32(payload: &HashMap<String, JsonValue>, key: &str) -> Option<u32> {
    payload.get(key).and_then(|v| v.as_u64()).map(|n| n as u32)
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

/// Convert serde_json Value to Qdrant Value
fn json_to_qdrant_value(value: &JsonValue) -> qdrant_client::qdrant::Value {
    use qdrant_client::qdrant::value::Kind;
    use qdrant_client::qdrant::{ListValue, Struct, Value};

    let kind = match value {
        JsonValue::Null => Kind::NullValue(0),
        JsonValue::Bool(b) => Kind::BoolValue(*b),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                Kind::IntegerValue(i)
            } else if let Some(f) = n.as_f64() {
                Kind::DoubleValue(f)
            } else {
                Kind::NullValue(0)
            }
        }
        JsonValue::String(s) => Kind::StringValue(s.clone()),
        JsonValue::Array(arr) => Kind::ListValue(ListValue {
            values: arr.iter().map(json_to_qdrant_value).collect(),
        }),
        JsonValue::Object(obj) => Kind::StructValue(Struct {
            fields: obj
                .iter()
                .map(|(k, v)| (k.clone(), json_to_qdrant_value(v)))
                .collect(),
        }),
    };

    Value { kind: Some(kind) }
}

// ============================================================================
// Tests
// ============================================================================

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
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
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

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("test"), 1);
        assert_eq!(estimate_tokens("hello world"), 2);
        assert_eq!(
            estimate_tokens("This is a longer text for testing token estimation"),
            12
        );
    }

    #[test]
    fn test_collection_config_default() {
        let config = QdrantCollectionConfig::default();
        assert_eq!(config.dense_dimension, 1024);
        assert!(config.enable_sparse);
        assert_eq!(config.hnsw_m, 16);
        assert_eq!(config.hnsw_ef_construct, 100);
    }

    #[test]
    fn test_search_filters_default() {
        let filters = SearchFilters::default();
        assert!(filters.language.is_none());
        assert!(filters.node_kind.is_none());
        assert!(filters.file_path_prefix.is_none());
        assert!(filters.min_line.is_none());
        assert!(filters.max_line.is_none());
        assert!(filters.branch_tag.is_none());
    }

    #[test]
    fn test_search_filters_with_branch_tag() {
        let filters = SearchFilters {
            branch_tag: Some("main".to_string()),
            ..Default::default()
        };
        assert_eq!(filters.branch_tag, Some("main".to_string()));
        assert!(filters.language.is_none());
    }

    #[test]
    fn test_chunk_payload_has_branch_fields() {
        use code_grapher_core::BranchTag;

        let mut node = create_test_node("test_func");
        node.branch_tag = BranchTag::Main;
        node.commit_sha = Some("abc123".to_string());
        node.remote_url = Some("https://github.com/test/repo".to_string());
        node.chunks.push(code_grapher_core::chunking::CodeChunk {
            content: "def test_func(): pass".to_string(),
            span: Span {
                start_byte: 0,
                end_byte: 21,
                start_line: 1,
                end_line: 1,
            },
            kind: code_grapher_core::chunking::ChunkType::Definition,
            parent_id: node.id,
            llm_description: None,
            context: None,
        });

        let payload =
            QdrantVectorStore::chunk_to_payload(&node.chunks[0], &node, "test_project", 0);

        assert_eq!(payload.branch_tag, "main");
        assert_eq!(payload.commit_sha, Some("abc123".to_string()));
        assert_eq!(
            payload.remote_url,
            Some("https://github.com/test/repo".to_string())
        );
    }

    #[test]
    fn test_chunk_payload_default_branch_tag() {
        let node = create_test_node("test_func");
        // Default BranchTag is Local (via Default trait)
        assert_eq!(node.branch_tag, code_grapher_core::BranchTag::default());
    }

    #[test]
    fn test_json_to_qdrant_value_roundtrip() {
        let json_values = vec![
            JsonValue::Null,
            JsonValue::Bool(true),
            JsonValue::Number(42.into()),
            JsonValue::String("test".to_string()),
            JsonValue::Array(vec![
                JsonValue::Number(1.into()),
                JsonValue::Number(2.into()),
            ]),
        ];

        for json in json_values {
            let qdrant_val = json_to_qdrant_value(&json);
            let back = qdrant_value_to_json(&qdrant_val);
            assert_eq!(json, back);
        }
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

    #[tokio::test]
    #[ignore = "requires running Qdrant instance"]
    async fn test_qdrant_hybrid_search() {
        let config = QdrantCollectionConfig {
            dense_dimension: 384,
            enable_sparse: true,
            hnsw_m: 16,
            hnsw_ef_construct: 100,
        };

        let store =
            QdrantVectorStore::with_config("http://localhost:6334", Some("test_hybrid"), config)
                .await
                .expect("Failed to connect to Qdrant");

        store.set_project_id("test_project");

        // Create test node with chunks
        let mut node = create_test_node("hybrid_func");
        node.chunks.push(code_grapher_core::chunking::CodeChunk {
            content: "def hybrid_func(): pass".to_string(),
            span: Span {
                start_byte: 0,
                end_byte: 23,
                start_line: 1,
                end_line: 1,
            },
            kind: code_grapher_core::chunking::ChunkType::Definition,
            parent_id: node.id,
            llm_description: Some("A hybrid test function".to_string()),
            context: None,
        });

        // Create embeddings
        let input = UpsertInput {
            node: node.clone(),
            chunk_embeddings: vec![ChunkEmbedding {
                chunk_index: 0,
                dense: vec![0.1f32; 384],
                sparse: Some(SparseEmbedding::new(vec![
                    code_grapher_core::SparseEntry {
                        token_id: 1,
                        weight: 0.5,
                    },
                    code_grapher_core::SparseEntry {
                        token_id: 10,
                        weight: 0.3,
                    },
                ])),
            }],
        };

        // Upsert chunks
        let count = store
            .upsert_chunks(&[input])
            .await
            .expect("Upsert chunks failed");
        assert_eq!(count, 1);

        // Hybrid search
        let results = store
            .hybrid_search(
                &vec![0.1f32; 384],
                Some(&SparseEmbedding::new(vec![
                    code_grapher_core::SparseEntry {
                        token_id: 1,
                        weight: 0.5,
                    },
                ])),
                10,
                None,
            )
            .await
            .expect("Hybrid search failed");

        assert!(!results.is_empty());
        assert!(results[0].content.contains("hybrid_func"));

        // Cleanup
        store.clear("test_project").await.expect("Clear failed");
    }
}
