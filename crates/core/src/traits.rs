use async_trait::async_trait;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::chunking::CodeChunk;
use crate::entities::*;
use crate::error::Result;

/// A symbol declared as exported from a module in a project-level manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredSymbol {
    pub name: String,
    pub kind: String,
}

/// A module declared in a project-level manifest such as `docs/knowledge-graph.xml`.
#[derive(Debug, Clone)]
pub struct DeclaredModule {
    pub qname: String,
    pub path: PathBuf,
    pub language: String,
    pub exports: Vec<DeclaredSymbol>,
    pub contract: Option<String>,
}

/// A dependency edge declared in a project-level manifest.
#[derive(Debug, Clone)]
pub struct DeclaredEdge {
    pub from: String,
    pub to: String,
    pub kind: EdgeKind,
}

/// Project-level graph and contract data sourced from manifests outside the source tree.
#[derive(Debug, Clone, Default)]
pub struct ProjectGraph {
    pub declared_modules: Vec<DeclaredModule>,
    pub declared_edges: Vec<DeclaredEdge>,
    pub contracts_by_file_path: HashMap<PathBuf, String>,
}

/// Source of project-level declared graph data (e.g. `docs/knowledge-graph.xml`).
///
/// Called once per index/verify run to load declarations that are not available
/// at the per-file level. Implementations must be idempotent and side-effect free.
pub trait ProjectGraphSource: Send + Sync {
    /// Read the manifest at `project_root` and return the declared graph.
    fn ingest(&self, project_root: &Path) -> Result<ProjectGraph>;
}

/// Parser trait for extracting code structure from source files
pub trait Parser: Send + Sync {
    /// Parse a single file and extract all code nodes
    fn parse_file(&self, path: &Path, content: &str) -> Result<Vec<CodeNode>>;

    /// Extract edges between nodes (call relationships, imports, etc.)
    fn extract_edges(
        &self,
        nodes: &[CodeNode],
        file_contents: &[(PathBuf, String)],
    ) -> Result<Vec<CodeEdge>>;

    /// Check if this parser supports the given file extension
    fn supports(&self, extension: &str) -> bool;
}

/// Embedder trait for generating vector embeddings
#[async_trait]
pub trait Embedder: Send + Sync {
    /// Embedding dimension (384 for bge-small-en-v1.5)
    fn dimension(&self) -> usize;

    /// Generate embedding for a single text
    async fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Batch embedding for efficiency
    async fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

/// Vector store trait for similarity search
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Insert or update nodes with their embeddings
    async fn upsert(&self, nodes: &[CodeNode], embeddings: &[Vec<f32>]) -> Result<()>;

    /// Search for similar nodes
    async fn search(&self, query_embedding: &[f32], k: usize) -> Result<Vec<SearchResult>>;

    /// Delete nodes by ID
    async fn delete(&self, ids: &[NodeId]) -> Result<()>;

    /// Get node by ID
    async fn get(&self, id: NodeId) -> Result<Option<CodeNode>>;

    /// Get all nodes (useful for iteration)
    async fn get_all(&self) -> Result<Vec<CodeNode>>;

    /// Clear all vectors for a specific project (used for force re-indexing)
    ///
    /// # Arguments
    /// * `project_id` - The project identifier to clear vectors for
    async fn clear(&self, project_id: &str) -> Result<()>;

    /// Delete all nodes belonging to specific files
    ///
    /// Used for incremental indexing to clean up old chunks before re-indexing modified files.
    ///
    /// # Arguments
    /// * `file_paths` - List of file paths whose nodes should be deleted
    ///
    /// # Returns
    /// Number of nodes deleted
    async fn delete_by_file_paths(&self, file_paths: &[PathBuf]) -> Result<usize>;
}

/// Text search store trait for BM25/lexical search
#[async_trait]
pub trait TextStore: Send + Sync {
    /// Index nodes for text search
    async fn index(&self, nodes: &[CodeNode]) -> Result<()>;

    /// Search using BM25 scoring
    async fn search(&self, query: &str, k: usize) -> Result<Vec<SearchResult>>;

    /// Delete nodes by ID
    async fn delete(&self, ids: &[NodeId]) -> Result<()>;

    /// Commit pending changes (for Tantivy)
    async fn commit(&self) -> Result<()>;
}

/// LLM description generator trait for code chunks.
///
/// Generates semantic descriptions that bridge the gap between code syntax
/// and natural language queries, improving vector search quality.
#[async_trait]
pub trait DescriptionGenerator: Send + Sync {
    /// Generate semantic description for a single code chunk.
    ///
    /// Returns a concise 1-2 sentence description of what the code does.
    async fn generate(&self, chunk: &CodeChunk, context: Option<&str>) -> Result<String>;

    /// Batch generate descriptions for multiple chunks.
    ///
    /// More efficient than calling generate() multiple times due to
    /// batched API calls and reduced overhead.
    async fn generate_batch(
        &self,
        chunks: &[&CodeChunk],
        contexts: &[Option<&str>],
    ) -> Result<Vec<String>>;

    /// Check if the generator is available and properly configured.
    async fn health_check(&self) -> bool;
}

/// Graph store trait for dependency graph operations
pub trait GraphStore: Send + Sync {
    /// Add a node to the graph
    fn add_node(&mut self, node: CodeNode) -> Result<()>;

    /// Add an edge between two nodes
    fn add_edge(&mut self, from: NodeId, to: NodeId, kind: EdgeKind) -> Result<()>;

    /// Remove a node and all its edges
    fn remove_node(&mut self, id: NodeId) -> Result<()>;

    /// Get a node by ID
    fn get_node(&self, id: NodeId) -> Result<Option<CodeNode>>;

    /// Get all nodes from a specific file
    fn nodes_by_file(&self, path: &Path) -> Vec<NodeId>;

    /// Get direct neighbors (callers or callees)
    fn neighbors(
        &self,
        id: NodeId,
        direction: Direction,
        edge_kind: Option<EdgeKind>,
    ) -> Vec<NodeId>;

    /// Get parent node (containing module/class)
    fn parent(&self, id: NodeId) -> Option<NodeId>;

    /// Get children nodes (contained functions/methods/classes)
    fn children(&self, id: NodeId) -> Vec<NodeId>;

    /// Traverse graph up to N levels deep
    fn traverse(&self, start: NodeId, depth: usize, direction: Direction) -> SubGraph;

    /// Serialize graph to bytes (MessagePack)
    fn serialize(&self) -> Result<Vec<u8>>;

    /// Get all nodes in the graph
    fn all_nodes(&self) -> Vec<CodeNode>;

    /// Get all edges in the graph
    fn all_edges(&self) -> Vec<CodeEdge>;
}

// ============================================================================
// Hybrid Search Types (for Qdrant modernization)
// ============================================================================

/// Search filters for hybrid vector search
#[derive(Debug, Default, Clone)]
pub struct HybridSearchFilters {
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

/// Result from hybrid chunk-level search
#[derive(Debug, Clone)]
pub struct HybridChunkResult {
    /// Unique chunk identifier
    pub chunk_id: String,
    /// Parent node ID
    pub parent_node_id: NodeId,
    /// Chunk content
    pub content: String,
    /// Similarity score (combined dense + sparse)
    pub score: f32,
    /// File path
    pub file_path: String,
    /// Qualified name of parent node
    pub qualified_name: String,
    /// Start line number
    pub start_line: u32,
    /// End line number
    pub end_line: u32,
}

/// Input for hybrid upsert operation
pub struct HybridUpsertInput {
    /// Code node containing chunks
    pub node: CodeNode,
    /// Embeddings for each chunk (dense + optional sparse)
    pub chunk_embeddings: Vec<HybridChunkEmbedding>,
}

/// Embeddings for a single chunk in hybrid mode
pub struct HybridChunkEmbedding {
    /// Index of chunk in node.chunks
    pub chunk_index: usize,
    /// Dense embedding vector
    pub dense: Vec<f32>,
    /// Optional sparse embedding for hybrid search
    pub sparse: Option<SparseEmbedding>,
}

/// Extended vector store trait with hybrid search support
///
/// This trait extends VectorStore with chunk-level operations and
/// hybrid search capabilities (dense + sparse vectors with RRF fusion).
///
/// Designed for Qdrant backend but can be implemented by other stores.
#[async_trait]
pub trait HybridVectorStore: VectorStore {
    /// Upsert chunks with hybrid embeddings (dense + sparse)
    ///
    /// # Arguments
    /// * `inputs` - Vector of nodes with their chunk embeddings
    ///
    /// # Returns
    /// Number of chunk points upserted
    async fn upsert_chunks(&self, inputs: &[HybridUpsertInput]) -> Result<usize>;

    /// Hybrid search combining dense and sparse vectors
    ///
    /// Uses RRF (Reciprocal Rank Fusion) to combine results from
    /// dense semantic search and sparse keyword matching.
    ///
    /// # Arguments
    /// * `query_dense` - Dense query embedding
    /// * `query_sparse` - Optional sparse query embedding
    /// * `k` - Number of results to return
    /// * `filters` - Optional search filters
    async fn hybrid_search(
        &self,
        query_dense: &[f32],
        query_sparse: Option<&SparseEmbedding>,
        k: usize,
        filters: Option<HybridSearchFilters>,
    ) -> Result<Vec<HybridChunkResult>>;

    /// Check if sparse vectors are enabled for this store
    fn supports_sparse(&self) -> bool;

    /// Set project ID for multi-tenancy filtering
    fn set_project_id(&self, project_id: &str);

    /// Get current project ID
    fn get_project_id(&self) -> Option<String>;
}
