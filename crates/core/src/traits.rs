use async_trait::async_trait;
use std::path::{Path, PathBuf};

use crate::chunking::CodeChunk;
use crate::entities::*;
use crate::error::Result;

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
