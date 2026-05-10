use crate::chunking::CodeChunk;
use crate::comments::{CommentCollection, DocType, FrontMatter, MarkdownSection};
use crate::docstring::ParsedDocstring;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Unique identifier for a node (UUID v4)
pub type NodeId = uuid::Uuid;

/// Byte range in source file
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Span {
    pub start_byte: usize,
    pub end_byte: usize,
    pub start_line: usize,
    pub end_line: usize,
}

/// Method kind for class methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum MethodKind {
    Instance,
    Class,    // @classmethod
    Static,   // @staticmethod
    Property, // @property
    Dunder,   // __init__, __str__, etc.
}

/// Kind of code node with type-specific metadata
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum NodeKind {
    /// Module node (file-level)
    Module,
    /// Class definition
    Class {
        /// Parent class names
        bases: Vec<String>,
        /// Decorators (@dataclass, @abstractmethod, etc.)
        decorators: Vec<String>,
    },
    /// Function definition
    Function {
        /// Full signature: "def foo(a: int, b: str) -> bool"
        signature: String,
        /// Whether function is async
        is_async: bool,
        /// Decorators
        decorators: Vec<String>,
    },
    /// Method definition (within a class)
    Method {
        /// Full signature
        signature: String,
        /// Method kind (instance, class, static, property)
        kind: MethodKind,
        /// Decorators
        decorators: Vec<String>,
    },
    /// Documentation file node
    Documentation {
        /// Type of documentation
        doc_type: DocType,
        /// Parsed sections (headings)
        sections: Vec<MarkdownSection>,
        /// Front matter (YAML/TOML at start of file)
        front_matter: Option<FrontMatter>,
        /// Word count for relevance scoring
        word_count: usize,
    },
    /// Project-level node (Phase 3)
    Project(ProjectNodeInfo),
}

impl NodeKind {
    /// Get the kind as a string for display purposes.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Module => "module",
            Self::Class { .. } => "class",
            Self::Function { .. } => "function",
            Self::Method { .. } => "method",
            Self::Documentation { .. } => "documentation",
            Self::Project(_) => "project",
        }
    }

    /// Check if this is a project node.
    #[must_use]
    pub const fn is_project(&self) -> bool {
        matches!(self, Self::Project(_))
    }

    /// Get project info if this is a project node.
    #[must_use]
    pub fn as_project(&self) -> Option<&ProjectNodeInfo> {
        match self {
            Self::Project(info) => Some(info),
            _ => None,
        }
    }
}

/// Branch tag for filtering indexed code by branch type.
///
/// This allows searching code from specific branch categories
/// (main branch, development branch, or local indexing).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum BranchTag {
    /// Main branch (main or master)
    #[default]
    Main,
    /// Development branch (develop, dev, development)
    Develop,
    /// Local indexing (current branch, whatever it is)
    Local,
}

impl BranchTag {
    /// Returns possible branch names for this tag.
    #[must_use]
    pub const fn branch_names(&self) -> &[&str] {
        match self {
            Self::Main => &["main", "master"],
            Self::Develop => &["develop", "dev", "development"],
            Self::Local => &[],
        }
    }

    /// Determines tag from branch name.
    #[must_use]
    pub fn from_branch_name(name: &str) -> Self {
        match name {
            "main" | "master" => Self::Main,
            "develop" | "dev" | "development" => Self::Develop,
            _ => Self::Local,
        }
    }
}

impl std::fmt::Display for BranchTag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Main => write!(f, "main"),
            Self::Develop => write!(f, "develop"),
            Self::Local => write!(f, "local"),
        }
    }
}

impl std::str::FromStr for BranchTag {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "main" | "master" => Ok(Self::Main),
            "develop" | "dev" | "development" => Ok(Self::Develop),
            "local" => Ok(Self::Local),
            _ => Err(format!("Unknown branch tag: {}", s)),
        }
    }
}

/// A node in the code graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeNode {
    pub id: NodeId,
    pub kind: NodeKind,
    pub name: String,           // "MyClass", "my_function"
    pub qualified_name: String, // "mypackage.module.MyClass"
    pub file_path: PathBuf,
    pub span: Span,
    pub source_code: String, // Full source code of the node
    pub docstring: Option<String>,
    pub parsed_docstring: Option<ParsedDocstring>, // Structured docstring parsing
    pub file_hash: String, // SHA256 of containing file (for incremental indexing)
    pub comments: Option<CommentCollection>, // Parsed comments (Phase 2)

    /// AST-based chunks of the source code
    #[serde(default)]
    pub chunks: Vec<CodeChunk>,

    /// Branch tag for filtering (main/develop/local)
    /// Default is Local for local indexing
    #[serde(default)]
    pub branch_tag: BranchTag,

    /// Commit SHA (for remote repositories)
    #[serde(default)]
    pub commit_sha: Option<String>,

    /// Remote URL (if indexed from remote repository)
    #[serde(default)]
    pub remote_url: Option<String>,

    /// GRACE module contract text (when supplied via MODULE_CONTRACT or knowledge-graph.xml)
    #[serde(default)]
    pub contract: Option<String>,
}

impl CodeNode {
    /// Create embedding text from node (combines name, signature, docstring, and LLM descriptions)
    pub fn to_embedding_text(&self) -> String {
        let mut parts = Vec::new();

        // Add qualified_name only if non-empty
        if !self.qualified_name.trim().is_empty() {
            parts.push(self.qualified_name.clone());
        }

        if let Some(ref contract) = self.contract {
            if !contract.trim().is_empty() {
                parts.push(contract.clone());
            }
        }

        if let Some(ref doc) = self.docstring {
            parts.push(doc.clone());
        }

        match &self.kind {
            NodeKind::Function { signature, .. } | NodeKind::Method { signature, .. } => {
                parts.push(signature.clone());
            }
            NodeKind::Class { bases, .. } if !bases.is_empty() => {
                parts.push(format!("inherits from {}", bases.join(", ")));
            }
            NodeKind::Module => {
                // Add module marker for better embedding semantics
                parts.push(format!("module {}", self.name));
            }
            _ => {}
        }

        // Include LLM-generated descriptions from chunks if available
        // This bridges the semantic gap between code and natural language queries
        for chunk in &self.chunks {
            if let Some(ref desc) = chunk.llm_description {
                if !desc.is_empty() {
                    parts.push(desc.clone());
                }
            }
        }

        let result = parts.join("\n");

        // Fallback: if result is empty, use minimal representation
        // This prevents empty embedding vectors that cause dimension errors
        if result.trim().is_empty() {
            format!("{}:{}", self.kind.as_str(), self.name)
        } else {
            result
        }
    }
}

/// Edge types in the dependency graph
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// Module A imports Module B
    Imports,
    /// Function/Method A calls Function/Method B
    Calls,
    /// Module/Class contains Function/Method/Class
    Contains,
    /// Class A inherits from Class B
    Inherits,
    /// Function/Method uses variable/constant
    Uses,
    /// Documentation describes a code element (Documentation -> Code)
    Documents,
    /// Code element is referenced in documentation (Code -> Documentation)
    ReferencedIn,
    /// Cross-project integration (Phase 3)
    IntegratesWith {
        /// Type of integration (HTTP, gRPC, etc.)
        integration_type: IntegrationType,
        /// Source annotation text
        annotation_source: Option<String>,
    },
    /// Symbol belongs to project (Phase 3)
    BelongsToProject,
}

impl EdgeKind {
    /// Get the kind as a string for display purposes.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Imports => "imports",
            Self::Calls => "calls",
            Self::Contains => "contains",
            Self::Inherits => "inherits",
            Self::Uses => "uses",
            Self::Documents => "documents",
            Self::ReferencedIn => "referenced_in",
            Self::IntegratesWith { .. } => "integrates_with",
            Self::BelongsToProject => "belongs_to_project",
        }
    }

    /// Check if this is a cross-project edge.
    #[must_use]
    pub const fn is_cross_project(&self) -> bool {
        matches!(self, Self::IntegratesWith { .. } | Self::BelongsToProject)
    }
}

/// An edge in the code graph
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CodeEdge {
    pub from_id: NodeId,
    pub to_id: NodeId,
    pub kind: EdgeKind,
}

/// Search result with score
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub node: CodeNode,
    pub score: f32, // Cosine similarity [0, 1]
}

/// Retrieval result with additional metadata
#[derive(Debug, Clone)]
pub struct RetrievalResult {
    pub node: CodeNode,
    pub score: f32,
    pub is_direct_match: bool,
}

/// Direction for graph traversal
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    Incoming, // Who calls me?
    Outgoing, // Who do I call?
    Both,
}

/// Subgraph result from traversal
#[derive(Debug, Clone)]
pub struct SubGraph {
    pub nodes: Vec<CodeNode>,
    pub edges: Vec<CodeEdge>,
}

/// Statistics from indexing operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexingStats {
    pub added: usize,
    pub modified: usize,
    pub deleted: usize,
    pub total_nodes: usize,
    pub total_edges: usize,
}

// ============================================================================
// Phase 3: Project Graph & Cross-Project Edges
// ============================================================================

/// Integration type between projects.
///
/// Describes how one project communicates with another.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash, Default)]
pub enum IntegrationType {
    /// HTTP/REST API call
    Http {
        /// HTTP method (GET, POST, etc.)
        method: Option<String>,
        /// API endpoint path
        endpoint: Option<String>,
    },
    /// gRPC call
    Grpc {
        /// gRPC service name
        service: Option<String>,
        /// gRPC method name
        method: Option<String>,
    },
    /// Message queue (Kafka, RabbitMQ, etc.)
    MessageQueue {
        /// Queue system type (kafka, rabbitmq, sqs)
        queue_type: Option<String>,
        /// Topic or queue name
        topic: Option<String>,
    },
    /// Database dependency
    Database {
        /// Database type (postgres, mongodb, redis)
        db_type: Option<String>,
    },
    /// Library/package import
    Library,
    /// Generic/unspecified integration
    #[default]
    Generic,
}

/// Detected project type with build system details.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ProjectType {
    /// Python project
    Python {
        /// Has pyproject.toml
        has_pyproject: bool,
        /// Has requirements.txt
        has_requirements: bool,
        /// Has setup.py
        has_setup_py: bool,
    },
    /// Rust project
    Rust {
        /// Is a Cargo workspace
        is_workspace: bool,
        /// Has src/lib.rs
        has_lib: bool,
        /// Has src/main.rs or src/bin/
        has_bin: bool,
    },
    /// TypeScript/JavaScript project
    TypeScript {
        /// Has package.json
        has_package_json: bool,
        /// Is a monorepo (has packages/ or apps/)
        is_monorepo: bool,
    },
    /// Unknown project type
    #[default]
    Unknown,
}

/// Project-level metadata for graph node.
///
/// Contains information about a project as a whole,
/// enabling project-level graph nodes.
///
/// Note: This is distinct from `ProjectInfo` in `project_registry` which
/// is used for registry metadata. This struct is used within `NodeKind::Project`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectNodeInfo {
    /// Project name (from directory or config)
    pub name: String,
    /// Root path of the project
    pub root_path: PathBuf,
    /// Detected project type
    pub project_type: ProjectType,
    /// Main programming language
    pub language: String,
    /// Version from config file (pyproject.toml, Cargo.toml, package.json)
    pub version: Option<String>,
    /// Description from config file
    pub description: Option<String>,
    /// Entry points (main.py, src/main.rs, etc.)
    pub entry_points: Vec<PathBuf>,
    /// Detected framework (FastAPI, Django, Actix, etc.)
    pub framework: Option<String>,
}

/// A cross-project reference found in docstring.
///
/// Parsed from annotations like `[project-name]` or
/// `Integrates with: [user-service] via HTTP GET /api/users`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProjectReference {
    /// Referenced project name (from [brackets])
    pub project_name: String,
    /// Integration type if specified
    pub integration_type: IntegrationType,
    /// Raw annotation text
    pub raw_annotation: String,
    /// Line number in docstring (1-indexed)
    pub line: usize,
}

// ============================================================================
// Phase 5: Type Flow Tracking
// ============================================================================

/// A type reference in code.
///
/// Represents a type annotation like `User`, `Dict[str, Any]`, etc.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct TypeRef {
    /// Type name (e.g., "User", "Dict[str, Any]")
    pub name: String,
    /// Fully qualified name if resolvable
    pub qualified_name: Option<String>,
    /// Where this type is defined
    pub defined_in: Option<TypeOrigin>,
    /// Is this a generic/parameterized type
    pub is_generic: bool,
    /// Generic parameters if any
    pub parameters: Vec<TypeRef>,
}

/// Origin of a type definition.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct TypeOrigin {
    /// Module/file where defined
    pub module: String,
    /// Library if external
    pub library: Option<String>,
    /// Is from standard library
    pub is_stdlib: bool,
}

/// How a type transformation occurs.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum TransformMechanism {
    /// Constructor call: User(**data)
    Construction,
    /// Method call: user.to_dict()
    MethodCall {
        /// Method name
        method: String,
    },
    /// Attribute access: user.id
    AttributeAccess {
        /// Attribute name
        attribute: String,
    },
    /// Type casting: cast(User, data)
    Cast,
    /// Collection mapping: [x.to_dto() for x in users]
    Mapping,
    /// Serialization: json.dumps(user)
    Serialization,
    /// Deserialization: User.parse_obj(data)
    Deserialization,
    /// Other/unknown
    Unknown,
}

// ============================================================================
// Phase 5: Change Impact Analysis
// ============================================================================

/// Risk level for a change.
#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash, Default,
)]
pub enum RiskLevel {
    /// Low risk - safe to change
    #[default]
    Low,
    /// Medium risk - review recommended
    Medium,
    /// High risk - careful review required
    High,
    /// Critical risk - breaking change likely
    Critical,
}

impl RiskLevel {
    /// Get emoji-prefixed string representation.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "🟢 Low",
            Self::Medium => "🟡 Medium",
            Self::High => "🟠 High",
            Self::Critical => "🔴 Critical",
        }
    }

    /// Get plain string representation.
    #[must_use]
    pub const fn as_plain_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// How a symbol is used by another.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum SymbolUsageType {
    /// Directly calls the symbol
    Calls,
    /// Imports the symbol
    Imports,
    /// Inherits from the symbol (class inheritance)
    Inherits,
    /// Overrides the symbol (method override)
    OverridesMethod,
    /// Uses the symbol as a type annotation
    UsesAsType,
}

// ============================================================================
// BGE-M3 Multi-Vector Embeddings Support
// ============================================================================

/// Sparse embedding entry (token ID -> weight).
///
/// Used by BGE-M3 for lexical matching (BM25-like).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SparseEntry {
    /// Token ID from vocabulary
    pub token_id: u32,
    /// Weight/importance of this token
    pub weight: f32,
}

/// Sparse embedding vector.
///
/// Represents lexical features for hybrid search.
/// Complementary to dense embeddings for keyword matching.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SparseEmbedding {
    /// Non-zero entries sorted by token_id
    pub entries: Vec<SparseEntry>,
}

impl SparseEmbedding {
    /// Create a new sparse embedding from entries
    pub fn new(entries: Vec<SparseEntry>) -> Self {
        Self { entries }
    }

    /// Create empty sparse embedding
    pub fn empty() -> Self {
        Self::default()
    }

    /// Check if embedding is empty
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of non-zero entries
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Convert to Qdrant sparse vector format (indices, values).
    ///
    /// Returns a tuple of (indices, values) suitable for Qdrant's sparse vector API.
    pub fn to_qdrant_indices_values(&self) -> (Vec<u32>, Vec<f32>) {
        let indices: Vec<u32> = self.entries.iter().map(|e| e.token_id).collect();
        let values: Vec<f32> = self.entries.iter().map(|e| e.weight).collect();
        (indices, values)
    }

    /// Compute dot product with another sparse embedding
    pub fn dot(&self, other: &SparseEmbedding) -> f32 {
        let mut score = 0.0f32;
        let mut i = 0;
        let mut j = 0;

        while i < self.entries.len() && j < other.entries.len() {
            if self.entries[i].token_id == other.entries[j].token_id {
                score += self.entries[i].weight * other.entries[j].weight;
                i += 1;
                j += 1;
            } else if self.entries[i].token_id < other.entries[j].token_id {
                i += 1;
            } else {
                j += 1;
            }
        }

        score
    }
}

/// ColBERT token-level embeddings.
///
/// Each token gets its own embedding vector, enabling
/// late-interaction retrieval with MaxSim scoring.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ColBERTEmbedding {
    /// Token embeddings (num_tokens x dimension)
    pub token_embeddings: Vec<Vec<f32>>,
    /// Token mask (1 for real tokens, 0 for padding)
    pub mask: Vec<bool>,
}

impl ColBERTEmbedding {
    /// Create a new ColBERT embedding
    pub fn new(token_embeddings: Vec<Vec<f32>>, mask: Vec<bool>) -> Self {
        Self {
            token_embeddings,
            mask,
        }
    }

    /// Number of tokens
    pub fn len(&self) -> usize {
        self.token_embeddings.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.token_embeddings.is_empty()
    }

    /// Compute MaxSim score with another ColBERT embedding
    pub fn max_sim(&self, other: &ColBERTEmbedding) -> f32 {
        if self.is_empty() || other.is_empty() {
            return 0.0;
        }

        let mut total_score = 0.0f32;
        let mut count = 0;

        for (emb_q, &mask_q) in self.token_embeddings.iter().zip(&self.mask) {
            if !mask_q {
                continue;
            }

            let mut max_score = f32::NEG_INFINITY;
            for (emb_d, &mask_d) in other.token_embeddings.iter().zip(&other.mask) {
                if !mask_d {
                    continue;
                }

                let score = cosine_similarity(emb_q, emb_d);
                if score > max_score {
                    max_score = score;
                }
            }

            if max_score > f32::NEG_INFINITY {
                total_score += max_score;
                count += 1;
            }
        }

        if count > 0 {
            total_score / count as f32
        } else {
            0.0
        }
    }
}

/// Helper function for cosine similarity
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a > 0.0 && norm_b > 0.0 {
        dot / (norm_a * norm_b)
    } else {
        0.0
    }
}

/// Multi-vector embedding result from BGE-M3.
///
/// Contains dense, sparse, and optionally ColBERT embeddings.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MultiVectorEmbedding {
    /// Dense embedding (default: 1024 dims for BGE-M3)
    pub dense: Vec<f32>,
    /// Sparse/lexical embedding for keyword matching
    pub sparse: Option<SparseEmbedding>,
    /// ColBERT token embeddings for MaxSim retrieval
    pub colbert: Option<ColBERTEmbedding>,
}

impl MultiVectorEmbedding {
    /// Create with just dense embedding
    pub fn dense_only(dense: Vec<f32>) -> Self {
        Self {
            dense,
            sparse: None,
            colbert: None,
        }
    }

    /// Create with dense and sparse embeddings
    pub fn with_sparse(dense: Vec<f32>, sparse: SparseEmbedding) -> Self {
        Self {
            dense,
            sparse: Some(sparse),
            colbert: None,
        }
    }

    /// Create with all embedding types
    pub fn full(dense: Vec<f32>, sparse: SparseEmbedding, colbert: ColBERTEmbedding) -> Self {
        Self {
            dense,
            sparse: Some(sparse),
            colbert: Some(colbert),
        }
    }

    /// Get dimension of dense embedding
    pub fn dimension(&self) -> usize {
        self.dense.len()
    }
}

// ============================================================================
// Context Injection for Chunk Embeddings
// ============================================================================

/// Kind of parent container for a code chunk.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ParentKind {
    Class,
    Module,
    Impl,
    Trait,
}

impl std::fmt::Display for ParentKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Class => write!(f, "class"),
            Self::Module => write!(f, "module"),
            Self::Impl => write!(f, "impl"),
            Self::Trait => write!(f, "trait"),
        }
    }
}

/// Field information extracted from a class or struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldInfo {
    pub name: String,
    pub type_annotation: Option<String>,
}

/// Context about the parent container of a code chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParentContext {
    pub kind: ParentKind,
    pub name: String,
    pub signature: Option<String>,
    pub relevant_fields: Vec<FieldInfo>,
}

/// Import statement with used names.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportInfo {
    pub statement: String,
    pub used_names: Vec<String>,
}

/// Context information for a code chunk.
///
/// Used to inject relevant context (imports, parent class/module, type refs)
/// into chunk content before embedding, improving search quality.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChunkContext {
    pub file_path: String,
    pub imports: Vec<ImportInfo>,
    pub parent: Option<ParentContext>,
    pub type_refs: Vec<TypeRef>,
}

impl ChunkContext {
    /// Generates header comments for injection into chunk content.
    ///
    /// The header is formatted as comments (# for Python, // for Rust)
    /// and includes file path, imports, parent context, and relevant fields.
    pub fn format_header(&self, is_rust: bool) -> String {
        let comment = if is_rust { "//" } else { "#" };
        let mut header = String::new();

        // File path
        if !self.file_path.is_empty() {
            header.push_str(&format!("{} file: {}\n", comment, self.file_path));
        }

        // Imports
        for import in &self.imports {
            header.push_str(&format!("{} import: {}\n", comment, import.statement));
        }

        // Parent context
        if let Some(parent) = &self.parent {
            if let Some(sig) = &parent.signature {
                header.push_str(&format!("{} {}: {}\n", comment, parent.kind, sig));
            } else {
                header.push_str(&format!("{} {}: {}\n", comment, parent.kind, parent.name));
            }
            for field in &parent.relevant_fields {
                let type_str = field.type_annotation.as_deref().unwrap_or("?");
                header.push_str(&format!("{}   {}: {}\n", comment, field.name, type_str));
            }
        }

        if !header.is_empty() {
            header.push('\n');
        }

        header
    }
}

// ============================================================================
// Phase 8: HTTP Integration Detection Types
// ============================================================================

use std::collections::HashMap;

/// HTTP methods for integration detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HttpMethod {
    Get,
    Post,
    Put,
    Patch,
    Delete,
}

impl HttpMethod {
    /// Get HTTP method as uppercase string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
            Self::Put => "PUT",
            Self::Patch => "PATCH",
            Self::Delete => "DELETE",
        }
    }

    /// Parse HTTP method from string (case-insensitive).
    ///
    /// Returns `None` for unrecognized methods.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_uppercase().as_str() {
            "GET" => Some(Self::Get),
            "POST" => Some(Self::Post),
            "PUT" => Some(Self::Put),
            "PATCH" => Some(Self::Patch),
            "DELETE" => Some(Self::Delete),
            _ => None,
        }
    }
}

impl std::str::FromStr for HttpMethod {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("unknown HTTP method: {}", s))
    }
}

impl std::fmt::Display for HttpMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Role in HTTP integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IntegrationRole {
    /// Provides an endpoint (e.g., FastAPI route handler)
    Provider,
    /// Consumes an endpoint (e.g., httpx/requests call)
    Consumer,
}

impl IntegrationRole {
    /// Get role as string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::Consumer => "consumer",
        }
    }
}

impl std::fmt::Display for IntegrationRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// Source location in a file.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceLocation {
    /// File path
    pub file_path: String,
    /// Line number (1-indexed)
    pub line: usize,
    /// Column number (1-indexed)
    pub column: usize,
}

impl SourceLocation {
    /// Create a new source location.
    pub fn new(file_path: impl Into<String>, line: usize, column: usize) -> Self {
        Self {
            file_path: file_path.into(),
            line,
            column,
        }
    }
}

/// Field type in a JSON schema.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FieldType {
    /// Type name (e.g., "str", "int", "UUID", "list[OrderItem]")
    pub type_name: String,
    /// Whether this field is optional
    pub is_optional: bool,
}

impl FieldType {
    /// Create a required field type.
    pub fn required(type_name: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            is_optional: false,
        }
    }

    /// Create an optional field type.
    pub fn optional(type_name: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            is_optional: true,
        }
    }
}

/// Simplified JSON Schema representation (for Pydantic models).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct JsonSchema {
    /// Schema/model name (e.g., "UserCreate")
    pub name: String,
    /// Fields with their types
    pub fields: HashMap<String, FieldType>,
    /// Required field names
    pub required: Vec<String>,
    /// Where the model is defined
    pub source_location: Option<SourceLocation>,
}

impl JsonSchema {
    /// Create a new empty schema.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            fields: HashMap::new(),
            required: Vec::new(),
            source_location: None,
        }
    }

    /// Add a required field.
    pub fn with_required_field(
        mut self,
        name: impl Into<String>,
        type_name: impl Into<String>,
    ) -> Self {
        let field_name = name.into();
        self.fields
            .insert(field_name.clone(), FieldType::required(type_name));
        self.required.push(field_name);
        self
    }

    /// Add an optional field.
    pub fn with_optional_field(
        mut self,
        name: impl Into<String>,
        type_name: impl Into<String>,
    ) -> Self {
        let field_name = name.into();
        self.fields
            .insert(field_name, FieldType::optional(type_name));
        self
    }

    /// Set source location.
    pub fn with_location(mut self, location: SourceLocation) -> Self {
        self.source_location = Some(location);
        self
    }
}

/// HTTP signature for matching providers and consumers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HttpSignature {
    /// HTTP method
    pub method: HttpMethod,
    /// Normalized path pattern (e.g., "/users/{id}")
    pub path_pattern: String,
    /// Request body schema
    pub request_schema: Option<JsonSchema>,
    /// Response body schema
    pub response_schema: Option<JsonSchema>,
    /// Semantic embedding for fuzzy matching
    pub embedding: Option<Vec<f32>>,
}

impl HttpSignature {
    /// Create a new HTTP signature.
    pub fn new(method: HttpMethod, path_pattern: impl Into<String>) -> Self {
        Self {
            method,
            path_pattern: path_pattern.into(),
            request_schema: None,
            response_schema: None,
            embedding: None,
        }
    }

    /// Set request schema.
    pub fn with_request_schema(mut self, schema: JsonSchema) -> Self {
        self.request_schema = Some(schema);
        self
    }

    /// Set response schema.
    pub fn with_response_schema(mut self, schema: JsonSchema) -> Self {
        self.response_schema = Some(schema);
        self
    }

    /// Set embedding.
    pub fn with_embedding(mut self, embedding: Vec<f32>) -> Self {
        self.embedding = Some(embedding);
        self
    }
}

/// Link from an integration point to a specific code node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntegrationLink {
    /// Project identifier
    pub project_id: String,
    /// Node ID in the code graph
    pub node_id: uuid::Uuid,
    /// Function/handler name
    pub function_name: String,
    /// File path where the code is located
    pub file_path: String,
    /// Match confidence score (0.0 - 1.0)
    pub confidence: f32,
    /// Schema used by this endpoint/call
    pub schema: Option<JsonSchema>,
    /// Role (provider or consumer)
    pub role: IntegrationRole,
}

impl IntegrationLink {
    /// Create a new integration link.
    pub fn new(
        project_id: impl Into<String>,
        node_id: uuid::Uuid,
        function_name: impl Into<String>,
        file_path: impl Into<String>,
        role: IntegrationRole,
    ) -> Self {
        Self {
            project_id: project_id.into(),
            node_id,
            function_name: function_name.into(),
            file_path: file_path.into(),
            confidence: 1.0,
            schema: None,
            role,
        }
    }

    /// Set confidence score.
    pub fn with_confidence(mut self, confidence: f32) -> Self {
        self.confidence = confidence.clamp(0.0, 1.0);
        self
    }

    /// Set schema.
    pub fn with_schema(mut self, schema: JsonSchema) -> Self {
        self.schema = Some(schema);
        self
    }
}

/// Shared integration point (reference node for matching providers/consumers).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntegrationPoint {
    /// Unique identifier
    pub id: uuid::Uuid,
    /// HTTP method
    pub method: HttpMethod,
    /// Normalized path pattern
    pub path_pattern: String,
    /// Canonical schema (merged from providers)
    pub canonical_schema: Option<JsonSchema>,
    /// Provider endpoints
    pub providers: Vec<IntegrationLink>,
    /// Consumer calls
    pub consumers: Vec<IntegrationLink>,
    /// Creation timestamp
    pub created_at: chrono::DateTime<chrono::Utc>,
    /// Last update timestamp
    pub updated_at: chrono::DateTime<chrono::Utc>,
}

impl IntegrationPoint {
    /// Create a new integration point.
    pub fn new(method: HttpMethod, path_pattern: impl Into<String>) -> Self {
        let now = chrono::Utc::now();
        Self {
            id: uuid::Uuid::new_v4(),
            method,
            path_pattern: path_pattern.into(),
            canonical_schema: None,
            providers: Vec::new(),
            consumers: Vec::new(),
            created_at: now,
            updated_at: now,
        }
    }

    /// Add a provider link.
    pub fn add_provider(&mut self, link: IntegrationLink) {
        self.providers.push(link);
        self.updated_at = chrono::Utc::now();
    }

    /// Add a consumer link.
    pub fn add_consumer(&mut self, link: IntegrationLink) {
        self.consumers.push(link);
        self.updated_at = chrono::Utc::now();
    }

    /// Check if this integration point has any links.
    pub fn is_linked(&self) -> bool {
        !self.providers.is_empty() || !self.consumers.is_empty()
    }

    /// Get total number of links.
    pub fn link_count(&self) -> usize {
        self.providers.len() + self.consumers.len()
    }
}

/// Reference to a Pydantic model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PydanticModelRef {
    /// Model class name
    pub name: String,
    /// Module path (e.g., "app.models.user")
    pub module_path: String,
    /// Extracted schema
    pub schema: JsonSchema,
}

impl PydanticModelRef {
    /// Create a new Pydantic model reference.
    pub fn new(
        name: impl Into<String>,
        module_path: impl Into<String>,
        schema: JsonSchema,
    ) -> Self {
        Self {
            name: name.into(),
            module_path: module_path.into(),
            schema,
        }
    }
}

/// Result of detecting an HTTP endpoint (provider).
#[derive(Debug, Clone)]
pub struct DetectedHttpEndpoint {
    /// HTTP method
    pub method: HttpMethod,
    /// Route path (e.g., "/users/{user_id}")
    pub path: String,
    /// Handler function node ID
    pub handler_node_id: uuid::Uuid,
    /// Handler function name
    pub handler_name: String,
    /// File where handler is defined
    pub file_path: String,
    /// Line number of handler definition
    pub line_number: usize,
    /// Request body model
    pub request_model: Option<PydanticModelRef>,
    /// Response model
    pub response_model: Option<PydanticModelRef>,
    /// Docstring/description
    pub docstring: Option<String>,
}

impl DetectedHttpEndpoint {
    /// Create a new detected endpoint.
    pub fn new(
        method: HttpMethod,
        path: impl Into<String>,
        handler_node_id: uuid::Uuid,
        handler_name: impl Into<String>,
        file_path: impl Into<String>,
        line_number: usize,
    ) -> Self {
        Self {
            method,
            path: path.into(),
            handler_node_id,
            handler_name: handler_name.into(),
            file_path: file_path.into(),
            line_number,
            request_model: None,
            response_model: None,
            docstring: None,
        }
    }

    /// Convert to integration link.
    pub fn to_integration_link(&self, project_id: impl Into<String>) -> IntegrationLink {
        IntegrationLink::new(
            project_id,
            self.handler_node_id,
            &self.handler_name,
            &self.file_path,
            IntegrationRole::Provider,
        )
    }
}

/// Result of detecting an HTTP call (consumer).
#[derive(Debug, Clone)]
pub struct DetectedHttpCall {
    /// HTTP method
    pub method: HttpMethod,
    /// URL pattern (may include variables)
    pub url_pattern: String,
    /// Caller function node ID
    pub caller_node_id: uuid::Uuid,
    /// Caller function name
    pub caller_name: String,
    /// File where call is made
    pub file_path: String,
    /// Line number of call
    pub line_number: usize,
    /// Request body model (if any)
    pub request_model: Option<PydanticModelRef>,
    /// Base URL variable name (e.g., "USER_SERVICE_URL")
    pub base_url_var: Option<String>,
}

impl DetectedHttpCall {
    /// Create a new detected HTTP call.
    pub fn new(
        method: HttpMethod,
        url_pattern: impl Into<String>,
        caller_node_id: uuid::Uuid,
        caller_name: impl Into<String>,
        file_path: impl Into<String>,
        line_number: usize,
    ) -> Self {
        Self {
            method,
            url_pattern: url_pattern.into(),
            caller_node_id,
            caller_name: caller_name.into(),
            file_path: file_path.into(),
            line_number,
            request_model: None,
            base_url_var: None,
        }
    }

    /// Convert to integration link.
    pub fn to_integration_link(&self, project_id: impl Into<String>) -> IntegrationLink {
        IntegrationLink::new(
            project_id,
            self.caller_node_id,
            &self.caller_name,
            &self.file_path,
            IntegrationRole::Consumer,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn create_test_node(
        kind: NodeKind,
        name: &str,
        qualified_name: &str,
        file_path: &str,
    ) -> CodeNode {
        CodeNode {
            id: uuid::Uuid::new_v4(),
            kind,
            name: name.to_string(),
            qualified_name: qualified_name.to_string(),
            file_path: PathBuf::from(file_path),
            span: Span {
                start_byte: 0,
                end_byte: 0,
                start_line: 0,
                end_line: 0,
            },
            source_code: String::new(),
            docstring: None,
            parsed_docstring: None,
            file_hash: String::new(),
            comments: None,
            chunks: vec![],
            branch_tag: BranchTag::Local,
            commit_sha: None,
            remote_url: None,
            contract: None,
        }
    }

    #[test]
    fn test_to_embedding_text_with_fallback() {
        // Test that empty node with no module marker produces fallback text
        let node = create_test_node(
            NodeKind::Documentation {
                doc_type: DocType::Readme,
                sections: vec![],
                front_matter: None,
                word_count: 0,
            },
            "test_doc",
            "", // Empty qualified_name
            "README.md",
        );

        let text = node.to_embedding_text();
        // Should use fallback format: "kind:name"
        assert_eq!(text, "documentation:test_doc");
    }

    #[test]
    fn test_to_embedding_text_with_whitespace_only() {
        // Test that whitespace-only qualified_name produces fallback
        let node = create_test_node(
            NodeKind::Documentation {
                doc_type: DocType::Readme,
                sections: vec![],
                front_matter: None,
                word_count: 0,
            },
            "test_doc",
            "   \n\t  ", // Only whitespace
            "README.md",
        );

        let text = node.to_embedding_text();
        // Should use fallback format
        assert_eq!(text, "documentation:test_doc");
    }

    #[test]
    fn test_to_embedding_text_module_with_marker() {
        // Test that Module nodes get the "module {name}" marker
        let node = create_test_node(NodeKind::Module, "my_module", "my_module", "my_module.py");

        let text = node.to_embedding_text();
        // Should include "module my_module"
        assert!(text.contains("my_module"));
        assert!(text.contains("module my_module"));
    }

    #[test]
    fn test_to_embedding_text_normal_case() {
        // Test normal case with docstring and signature
        let node = CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def foo(a: int) -> bool".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "foo".to_string(),
            qualified_name: "module.foo".to_string(),
            file_path: PathBuf::from("module.py"),
            span: Span {
                start_byte: 0,
                end_byte: 100,
                start_line: 1,
                end_line: 5,
            },
            source_code: "def foo(a: int) -> bool: pass".to_string(),
            docstring: Some("Test function".to_string()),
            parsed_docstring: None,
            file_hash: String::new(),
            comments: None,
            chunks: vec![],
            branch_tag: BranchTag::Local,
            commit_sha: None,
            remote_url: None,
            contract: None,
        };

        let text = node.to_embedding_text();
        assert!(text.contains("module.foo"));
        assert!(text.contains("Test function"));
        assert!(text.contains("def foo(a: int) -> bool"));
    }
}
