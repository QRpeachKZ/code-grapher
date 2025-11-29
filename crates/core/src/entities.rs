use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use crate::docstring::ParsedDocstring;
use crate::comments::{CommentCollection, DocType, FrontMatter, MarkdownSection};
use crate::chunking::CodeChunk;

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
    Class,      // @classmethod
    Static,     // @staticmethod
    Property,   // @property
    Dunder,     // __init__, __str__, etc.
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

/// A node in the code graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeNode {
    pub id: NodeId,
    pub kind: NodeKind,
    pub name: String,                 // "MyClass", "my_function"
    pub qualified_name: String,       // "mypackage.module.MyClass"
    pub file_path: PathBuf,
    pub span: Span,
    pub source_code: String,          // Full source code of the node
    pub docstring: Option<String>,
    pub parsed_docstring: Option<ParsedDocstring>,  // Structured docstring parsing
    pub file_hash: String,            // SHA256 of containing file (for incremental indexing)
    pub comments: Option<CommentCollection>,  // Parsed comments (Phase 2)
    
    /// AST-based chunks of the source code
    #[serde(default)]
    pub chunks: Vec<CodeChunk>,
}

impl CodeNode {
    /// Create embedding text from node (combines name, signature, docstring)
    pub fn to_embedding_text(&self) -> String {
        let mut parts = vec![self.qualified_name.clone()];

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
            _ => {}
        }

        parts.join("\n")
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
    pub score: f32,  // Cosine similarity [0, 1]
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
    Incoming,  // Who calls me?
    Outgoing,  // Who do I call?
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
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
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
