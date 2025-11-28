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
    Module,
    Class {
        bases: Vec<String>,           // Parent class names
        decorators: Vec<String>,      // @dataclass, @abstractmethod, etc.
    },
    Function {
        signature: String,            // "def foo(a: int, b: str) -> bool"
        is_async: bool,
        decorators: Vec<String>,
    },
    Method {
        signature: String,
        kind: MethodKind,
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
}

impl NodeKind {
    /// Get the kind as a string for display purposes
    pub fn as_str(&self) -> &'static str {
        match self {
            NodeKind::Module => "module",
            NodeKind::Class { .. } => "class",
            NodeKind::Function { .. } => "function",
            NodeKind::Method { .. } => "method",
            NodeKind::Documentation { .. } => "documentation",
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
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash, Copy)]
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
}

impl EdgeKind {
    /// Get the kind as a string for display purposes
    pub fn as_str(&self) -> &'static str {
        match self {
            EdgeKind::Imports => "imports",
            EdgeKind::Calls => "calls",
            EdgeKind::Contains => "contains",
            EdgeKind::Inherits => "inherits",
            EdgeKind::Uses => "uses",
            EdgeKind::Documents => "documents",
            EdgeKind::ReferencedIn => "referenced_in",
        }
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
