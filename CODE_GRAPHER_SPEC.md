# CODE-GRAPHER: Technical Specification

<project_overview>
code-grapher is a local Graph RAG application for semantic code indexing with dependency graph construction. It provides an MCP interface for LLM integration to improve code generation accuracy by providing relevant project context.

Key constraints:
- Language: Rust (strict requirement)
- Must work completely offline (no external API calls for inference)
- MVP scope: Python projects only
- Architecture: Modular monolith with Cargo workspace
</project_overview>

<core_features>
1. Local semantic code indexing using bge-small-en-v1.5 via ONNX Runtime
2. Dependency graph construction (nodes: modules/classes/functions/methods, edges: imports/calls/contains/inherits/uses)
3. MCP server with stdio and HTTP transport
4. Incremental indexing (only re-index changed files)
5. Support for indexing project dependencies (site-packages) via config flag
6. Centralized storage in ~/.local/share/code-grapher/
</core_features>

---

## 1. PROJECT STRUCTURE

```
code-grapher/
├── Cargo.toml                    # Workspace manifest
├── crates/
│   ├── core/                     # Domain entities, traits, errors
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── entities.rs       # CodeNode, CodeEdge, NodeKind, EdgeKind
│   │       ├── traits.rs         # Parser, Embedder, VectorStore, GraphStore
│   │       └── error.rs          # Error types using thiserror
│   │
│   ├── parser/                   # tree-sitter integration
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── python.rs         # Python-specific parsing logic
│   │       └── extractors.rs     # AST node extractors
│   │
│   ├── embedder/                 # ONNX Runtime + embedding
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── onnx.rs           # ONNX model loading and inference
│   │       └── tokenizer.rs      # Text tokenization for bge-small
│   │
│   ├── storage/                  # LanceDB + petgraph
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── vector.rs         # LanceDB vector store implementation
│   │       ├── graph.rs          # petgraph wrapper
│   │       └── persistence.rs    # Save/load graph to disk
│   │
│   ├── retriever/                # Search logic
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── semantic.rs       # Vector similarity search
│   │       ├── graph_enhanced.rs # Graph-augmented retrieval
│   │       └── ranking.rs        # Result ranking/reranking
│   │
│   ├── mcp-server/               # MCP protocol implementation
│   │   ├── Cargo.toml
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── protocol.rs       # MCP JSON-RPC handling
│   │       ├── tools.rs          # Tool implementations
│   │       ├── stdio.rs          # stdio transport
│   │       └── http.rs           # HTTP transport (axum)
│   │
│   └── cli/                      # Terminal interface
│       ├── Cargo.toml
│       └── src/
│           ├── main.rs
│           └── commands/
│               ├── mod.rs
│               ├── index.rs      # `code-grapher index`
│               ├── serve.rs      # `code-grapher serve`
│               ├── query.rs      # `code-grapher query`
│               └── start.rs      # `code-grapher start` (index + serve)
│
├── models/                       # ONNX models (gitignored, downloaded on first run)
└── tests/                        # Integration tests
    ├── fixtures/                 # Sample Python projects for testing
    └── integration/
```

---

## 2. DATA MODEL

### 2.1 Node Types

```rust
// crates/core/src/entities.rs

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Unique identifier for a node (UUID v4)
pub type NodeId = uuid::Uuid;

/// Byte range in source file
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Span {
    pub start_byte: usize,
    pub end_byte: usize,
    pub start_line: usize,
    pub end_line: usize,
}

/// Method kind for class methods
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum MethodKind {
    Instance,
    Class,      // @classmethod
    Static,     // @staticmethod
    Property,   // @property
    Dunder,     // __init__, __str__, etc.
}

/// Kind of code node with type-specific metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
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
    pub file_hash: String,            // SHA256 of containing file (for incremental indexing)
}

/// Edge types in the dependency graph
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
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
}

/// An edge in the code graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeEdge {
    pub from_id: NodeId,
    pub to_id: NodeId,
    pub kind: EdgeKind,
}
```

### 2.2 Storage Schema

```
~/.local/share/code-grapher/
├── config.toml                     # Global configuration
├── models/
│   └── bge-small-en-v1.5/
│       ├── model.onnx              # ONNX model file (~130MB)
│       └── tokenizer.json          # Tokenizer config
└── projects/
    └── {project_hash}/             # SHA256(absolute_path)[:16]
        ├── metadata.json           # Project metadata
        ├── vectors.lance/          # LanceDB directory
        ├── graph.msgpack           # Serialized petgraph (MessagePack)
        └── file_hashes.json        # {file_path: sha256_hash}
```

**metadata.json schema:**
```json
{
  "name": "my-project",
  "root_path": "/home/user/projects/my-project",
  "created_at": "2025-01-15T10:30:00Z",
  "last_indexed_at": "2025-01-15T12:00:00Z",
  "node_count": 1234,
  "edge_count": 5678,
  "indexed_files": 89,
  "config": {
    "include_dependencies": false,
    "exclude_patterns": ["__pycache__", ".git", "venv"]
  }
}
```

---

## 3. CORE TRAITS (INTERFACES)

```rust
// crates/core/src/traits.rs

use async_trait::async_trait;
use std::path::Path;
use crate::entities::*;
use crate::error::Result;

/// Parser trait for extracting code structure from source files
pub trait Parser: Send + Sync {
    /// Parse a single file and extract all code nodes
    fn parse_file(&self, path: &Path, content: &str) -> Result<Vec<CodeNode>>;
    
    /// Extract edges between nodes (call relationships, imports, etc.)
    fn extract_edges(&self, nodes: &[CodeNode], file_contents: &[(PathBuf, String)]) -> Result<Vec<CodeEdge>>;
    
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
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub node: CodeNode,
    pub score: f32,  // Cosine similarity [0, 1]
}

/// Graph store trait for dependency graph operations
pub trait GraphStore: Send + Sync {
    /// Add a node to the graph, returns internal index
    fn add_node(&mut self, node: CodeNode) -> petgraph::graph::NodeIndex;
    
    /// Add an edge between two nodes
    fn add_edge(&mut self, from: NodeId, to: NodeId, kind: EdgeKind) -> Result<()>;
    
    /// Remove a node and all its edges
    fn remove_node(&mut self, id: NodeId) -> Result<()>;
    
    /// Get all nodes from a specific file
    fn nodes_by_file(&self, path: &Path) -> Vec<NodeId>;
    
    /// Get direct neighbors (callers or callees)
    fn neighbors(&self, id: NodeId, direction: Direction, edge_kind: Option<EdgeKind>) -> Vec<NodeId>;
    
    /// Get parent node (containing module/class)
    fn parent(&self, id: NodeId) -> Option<NodeId>;
    
    /// Get children nodes (contained functions/methods/classes)
    fn children(&self, id: NodeId) -> Vec<NodeId>;
    
    /// Traverse graph up to N levels deep
    fn traverse(&self, start: NodeId, depth: usize, direction: Direction) -> SubGraph;
    
    /// Serialize graph to bytes (MessagePack)
    fn serialize(&self) -> Result<Vec<u8>>;
    
    /// Deserialize graph from bytes
    fn deserialize(data: &[u8]) -> Result<Self> where Self: Sized;
}

pub enum Direction {
    Incoming,  // Who calls me?
    Outgoing,  // Who do I call?
    Both,
}

pub struct SubGraph {
    pub nodes: Vec<CodeNode>,
    pub edges: Vec<CodeEdge>,
}
```

---

## 4. MCP TOOLS SPECIFICATION

The MCP server exposes these tools to LLM clients:

### 4.1 search_code

Semantic search across the codebase.

```json
{
  "name": "search_code",
  "description": "Search for code snippets semantically similar to the query",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "Natural language description of what you're looking for"
      },
      "k": {
        "type": "integer",
        "description": "Number of results to return (default: 5, max: 20)",
        "default": 5
      },
      "filter_kind": {
        "type": "string",
        "enum": ["module", "class", "function", "method"],
        "description": "Filter results by node type"
      }
    },
    "required": ["query"]
  }
}
```

**Response format:**
```
Found {n} results for "{query}":

1. {qualified_name} ({kind}) - {file_path}:{line}
   Score: {score:.3f}
   ```python
   {source_code}
   ```

2. ...
```

### 4.2 get_definition

Get the full definition of a symbol.

```json
{
  "name": "get_definition",
  "description": "Get the complete source code definition of a symbol (function, class, method)",
  "inputSchema": {
    "type": "object",
    "properties": {
      "symbol": {
        "type": "string",
        "description": "Symbol name or qualified name (e.g., 'MyClass' or 'mypackage.module.MyClass')"
      }
    },
    "required": ["symbol"]
  }
}
```

### 4.3 get_callers

Find all locations that call a given symbol.

```json
{
  "name": "get_callers",
  "description": "Find all functions/methods that call the specified symbol",
  "inputSchema": {
    "type": "object",
    "properties": {
      "symbol": {
        "type": "string",
        "description": "Symbol name to find callers for"
      },
      "max_results": {
        "type": "integer",
        "default": 10
      }
    },
    "required": ["symbol"]
  }
}
```

### 4.4 get_callees

Find all symbols called by a given function/method.

```json
{
  "name": "get_callees",
  "description": "Find all functions/methods called by the specified symbol",
  "inputSchema": {
    "type": "object",
    "properties": {
      "symbol": {
        "type": "string"
      },
      "max_results": {
        "type": "integer",
        "default": 10
      }
    },
    "required": ["symbol"]
  }
}
```

### 4.5 get_related

Get the dependency subgraph around a symbol.

```json
{
  "name": "get_related",
  "description": "Get the dependency graph around a symbol (callers, callees, parent class/module)",
  "inputSchema": {
    "type": "object",
    "properties": {
      "symbol": {
        "type": "string"
      },
      "depth": {
        "type": "integer",
        "description": "How many levels deep to traverse (default: 1, max: 3)",
        "default": 1
      },
      "include_source": {
        "type": "boolean",
        "description": "Include full source code for each node",
        "default": false
      }
    },
    "required": ["symbol"]
  }
}
```

### 4.6 get_file_structure

Get the structure of a specific file.

```json
{
  "name": "get_file_structure",
  "description": "Get an outline of classes, functions, and methods in a file",
  "inputSchema": {
    "type": "object",
    "properties": {
      "path": {
        "type": "string",
        "description": "Relative path to the file from project root"
      },
      "include_source": {
        "type": "boolean",
        "default": false
      }
    },
    "required": ["path"]
  }
}
```

### 4.7 list_symbols

List all symbols in the project.

```json
{
  "name": "list_symbols",
  "description": "List all symbols (classes, functions) in the project",
  "inputSchema": {
    "type": "object",
    "properties": {
      "kind": {
        "type": "string",
        "enum": ["module", "class", "function", "method"]
      },
      "pattern": {
        "type": "string",
        "description": "Filter by name pattern (glob-style: *Service, test_*)"
      },
      "limit": {
        "type": "integer",
        "default": 50
      }
    }
  }
}
```

---

## 5. ALGORITHMS

### 5.1 Incremental Indexing

```rust
/// Incremental indexing algorithm
async fn incremental_index(
    project_path: &Path,
    parser: &dyn Parser,
    embedder: &dyn Embedder,
    vector_store: &dyn VectorStore,
    graph_store: &mut dyn GraphStore,
) -> Result<IndexingStats> {
    // 1. Load stored file hashes
    let stored_hashes: HashMap<PathBuf, String> = load_file_hashes(project_path)?;
    
    // 2. Scan current files and compute hashes
    let current_files = discover_python_files(project_path)?;
    let current_hashes: HashMap<PathBuf, String> = current_files
        .iter()
        .map(|p| (p.clone(), compute_sha256(p)))
        .collect();
    
    // 3. Diff to find changes
    let added: Vec<_> = current_hashes.keys()
        .filter(|p| !stored_hashes.contains_key(*p))
        .collect();
    
    let modified: Vec<_> = current_hashes.iter()
        .filter(|(p, h)| stored_hashes.get(*p).map(|sh| sh != *h).unwrap_or(false))
        .map(|(p, _)| p)
        .collect();
    
    let deleted: Vec<_> = stored_hashes.keys()
        .filter(|p| !current_hashes.contains_key(*p))
        .collect();
    
    // 4. Remove outdated nodes
    for path in deleted.iter().chain(modified.iter()) {
        let node_ids = graph_store.nodes_by_file(path);
        vector_store.delete(&node_ids).await?;
        for id in node_ids {
            graph_store.remove_node(id)?;
        }
    }
    
    // 5. Parse and index new/modified files
    let files_to_index: Vec<_> = added.iter().chain(modified.iter()).collect();
    let mut all_nodes = Vec::new();
    let mut file_contents = Vec::new();
    
    for path in &files_to_index {
        let content = fs::read_to_string(path)?;
        let nodes = parser.parse_file(path, &content)?;
        file_contents.push(((*path).clone(), content));
        all_nodes.extend(nodes);
    }
    
    // 6. Generate embeddings (batch for efficiency)
    let texts: Vec<String> = all_nodes.iter()
        .map(|n| create_embedding_text(n))
        .collect();
    let embeddings = embedder.embed_batch(&texts).await?;
    
    // 7. Store in vector DB
    vector_store.upsert(&all_nodes, &embeddings).await?;
    
    // 8. Add to graph
    for node in &all_nodes {
        graph_store.add_node(node.clone());
    }
    
    // 9. Extract and add edges
    let edges = parser.extract_edges(&all_nodes, &file_contents)?;
    for edge in edges {
        graph_store.add_edge(edge.from_id, edge.to_id, edge.kind)?;
    }
    
    // 10. Save updated hashes
    save_file_hashes(project_path, &current_hashes)?;
    
    Ok(IndexingStats {
        added: added.len(),
        modified: modified.len(),
        deleted: deleted.len(),
        total_nodes: all_nodes.len(),
    })
}

/// Create text for embedding (combines name, signature, docstring)
fn create_embedding_text(node: &CodeNode) -> String {
    let mut parts = vec![node.qualified_name.clone()];
    
    if let Some(ref doc) = node.docstring {
        parts.push(doc.clone());
    }
    
    match &node.kind {
        NodeKind::Function { signature, .. } | 
        NodeKind::Method { signature, .. } => {
            parts.push(signature.clone());
        }
        NodeKind::Class { bases, .. } if !bases.is_empty() => {
            parts.push(format!("inherits from {}", bases.join(", ")));
        }
        _ => {}
    }
    
    parts.join("\n")
}
```

### 5.2 Graph-Enhanced Retrieval

```rust
/// Retrieve relevant code with graph augmentation
async fn retrieve(
    query: &str,
    k: usize,
    embedder: &dyn Embedder,
    vector_store: &dyn VectorStore,
    graph_store: &dyn GraphStore,
) -> Result<Vec<RetrievalResult>> {
    // 1. Embed query
    let query_embedding = embedder.embed(query).await?;
    
    // 2. Vector search (get 2x candidates for reranking)
    let candidates = vector_store.search(&query_embedding, k * 2).await?;
    
    // 3. Graph expansion: add related nodes
    let mut expanded_ids: HashSet<NodeId> = HashSet::new();
    let mut node_scores: HashMap<NodeId, f32> = HashMap::new();
    
    for result in &candidates {
        let id = result.node.id;
        expanded_ids.insert(id);
        node_scores.insert(id, result.score);
        
        // Add parent (containing class/module) with decayed score
        if let Some(parent_id) = graph_store.parent(id) {
            expanded_ids.insert(parent_id);
            node_scores.entry(parent_id)
                .or_insert(result.score * 0.7);
        }
        
        // Add direct callees with decayed score
        for callee_id in graph_store.neighbors(id, Direction::Outgoing, Some(EdgeKind::Calls)) {
            expanded_ids.insert(callee_id);
            node_scores.entry(callee_id)
                .or_insert(result.score * 0.5);
        }
    }
    
    // 4. Fetch full nodes for expanded set
    let mut results: Vec<RetrievalResult> = Vec::new();
    for id in expanded_ids {
        if let Some(node) = vector_store.get(id).await? {
            let score = node_scores.get(&id).copied().unwrap_or(0.0);
            let is_direct_match = candidates.iter().any(|c| c.node.id == id);
            results.push(RetrievalResult {
                node,
                score,
                is_direct_match,
            });
        }
    }
    
    // 5. Sort by score and take top k
    results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    results.truncate(k);
    
    Ok(results)
}
```

---

## 6. CONFIGURATION

### 6.1 Global Config (~/.local/share/code-grapher/config.toml)

```toml
[embedding]
model = "bge-small-en-v1.5"
batch_size = 32
# Model will be auto-downloaded from HuggingFace on first run

[storage]
data_dir = "~/.local/share/code-grapher"

[mcp]
default_transport = "stdio"  # "stdio" | "http"
http_port = 3000
http_host = "127.0.0.1"

[indexing]
include_dependencies = false
exclude_patterns = [
    "__pycache__",
    ".git",
    ".venv",
    "venv",
    "*.pyc",
    "*.pyo",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    "dist",
    "build",
    "*.egg-info"
]

[logging]
level = "info"  # "trace" | "debug" | "info" | "warn" | "error"
format = "pretty"  # "pretty" | "json"
```

### 6.2 Project Config (.code-grapher.toml in project root)

```toml
[project]
name = "my-project"  # Override auto-detected name

[indexing]
include_dependencies = true  # Override global setting for this project
extra_exclude = ["tests/fixtures", "examples"]
entry_points = ["src/main.py"]  # Hint for better edge detection
```

### 6.3 CLI Interface

```
code-grapher - Local Graph RAG for code indexing

USAGE:
    code-grapher <COMMAND>

COMMANDS:
    index    Index the current project
    serve    Start the MCP server
    start    Index and start server (convenience command)
    query    Quick search without starting server
    status   Show project indexing status
    config   Manage configuration
    help     Print help information

---

code-grapher index [OPTIONS]

OPTIONS:
    --include-deps       Index dependencies from site-packages
    --force              Force full re-index (ignore cache)
    --project <PATH>     Project path (default: current directory)
    -v, --verbose        Verbose output

---

code-grapher serve [OPTIONS]

OPTIONS:
    --transport <MODE>   Transport mode: stdio | http (default: stdio)
    --port <PORT>        HTTP port (default: 3000)
    --project <PATH>     Project path (default: current directory)

---

code-grapher query <QUERY> [OPTIONS]

OPTIONS:
    -k <NUM>             Number of results (default: 5)
    --json               Output as JSON
    --project <PATH>     Project path

---

code-grapher status [OPTIONS]

OPTIONS:
    --project <PATH>     Project path
    --json               Output as JSON
```

---

## 7. DEPENDENCIES (Cargo.toml)

### Workspace Cargo.toml

```toml
[workspace]
resolver = "2"
members = [
    "crates/core",
    "crates/parser",
    "crates/embedder",
    "crates/storage",
    "crates/retriever",
    "crates/mcp-server",
    "crates/cli",
]

[workspace.package]
version = "0.1.0"
edition = "2021"
rust-version = "1.75"
license = "MIT"
repository = "https://github.com/user/code-grapher"

[workspace.dependencies]
# Async
tokio = { version = "1.35", features = ["full"] }
async-trait = "0.1"

# Serialization
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
rmp-serde = "1.1"  # MessagePack

# Error handling
thiserror = "1.0"
anyhow = "1.0"

# Logging
tracing = "0.1"
tracing-subscriber = { version = "0.3", features = ["env-filter", "json"] }

# CLI
clap = { version = "4.4", features = ["derive", "env"] }

# Config
figment = { version = "0.10", features = ["toml", "env"] }

# IDs
uuid = { version = "1.6", features = ["v4", "serde"] }

# Parsing
tree-sitter = "0.20"
tree-sitter-python = "0.20"

# Embeddings
ort = { version = "2.0", features = ["load-dynamic"] }  # ONNX Runtime
tokenizers = "0.15"  # HuggingFace tokenizers

# Storage
lancedb = "0.4"
arrow = "50.0"
petgraph = { version = "0.6", features = ["serde-1"] }

# HTTP (for MCP HTTP transport)
axum = "0.7"
tower = "0.4"
tower-http = { version = "0.5", features = ["cors", "trace"] }

# Utilities
walkdir = "2.4"
sha2 = "0.10"
glob = "0.3"
directories = "5.0"
```

---

## 8. PROJECT DETECTION

The CLI detects Python projects by looking for these files (in order of priority):

1. `pyproject.toml` - Modern Python projects (PEP 517/518)
2. `setup.py` - Legacy setuptools projects  
3. `setup.cfg` - Declarative setuptools config
4. `requirements.txt` - Simple dependency file
5. `Pipfile` - Pipenv projects
6. `poetry.lock` - Poetry projects

Project name is extracted from:
1. `pyproject.toml` → `[project].name` or `[tool.poetry].name`
2. `setup.py` → `name` argument in `setup()`
3. Directory name as fallback

---

## 9. TESTING STRATEGY

### Unit Tests
- Each crate has its own `tests/` module
- Mock traits for isolation (mockall crate)
- Property-based tests for parsing edge cases (proptest)

### Integration Tests
- `tests/fixtures/` contains sample Python projects
- Test full indexing → search → retrieval pipeline
- Test MCP protocol compliance

### Benchmark Projects
For quality evaluation, test against:
1. FastAPI (~50k lines)
2. httpx (~20k lines)
3. Pydantic (~30k lines)

### Metrics to Track
- Indexing time (seconds per 1000 lines)
- Search latency (p50, p95, p99)
- Memory usage during indexing
- Retrieval precision@k and recall@k

---

## 10. DEVELOPMENT PHASES

### Phase 1: MVP (v0.1.0) - 4-6 weeks
- [x] Core entities and traits
- [ ] tree-sitter Python parser
- [ ] ONNX embedder with bge-small-en-v1.5
- [ ] LanceDB vector store
- [ ] Basic petgraph implementation
- [ ] MCP stdio server with search_code tool
- [ ] CLI with index/serve/query commands

### Phase 2: v0.2.0
- [ ] Incremental indexing
- [ ] HTTP MCP transport
- [ ] All 7 MCP tools
- [ ] site-packages indexing
- [ ] Improved ranking

### Phase 3: v0.3.0+
- [ ] TypeScript/JavaScript support
- [ ] Rust support
- [ ] Watch mode (file watcher)
- [ ] LSP integration
- [ ] Multiple embedding model options

---

## 11. ERROR HANDLING

```rust
// crates/core/src/error.rs

use thiserror::Error;

#[derive(Error, Debug)]
pub enum CodeGrapherError {
    #[error("Project not found at {path}")]
    ProjectNotFound { path: String },
    
    #[error("No Python files found in project")]
    EmptyProject,
    
    #[error("Failed to parse file {path}: {reason}")]
    ParseError { path: String, reason: String },
    
    #[error("Embedding model error: {0}")]
    EmbeddingError(String),
    
    #[error("Storage error: {0}")]
    StorageError(String),
    
    #[error("Symbol not found: {symbol}")]
    SymbolNotFound { symbol: String },
    
    #[error("Configuration error: {0}")]
    ConfigError(String),
    
    #[error("MCP protocol error: {0}")]
    McpError(String),
    
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CodeGrapherError>;
```

---

## 12. USAGE EXAMPLES

### Basic Usage

```bash
# Navigate to Python project
cd ~/projects/my-fastapi-app

# Index the project
code-grapher index
# Output: Indexed 1,234 symbols from 89 files in 12.3s

# Start MCP server for Claude Desktop
code-grapher serve

# Or do both in one command
code-grapher start
```

### Claude Desktop Integration

Add to `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "code-grapher": {
      "command": "code-grapher",
      "args": ["serve", "--project", "/path/to/project"]
    }
  }
}
```

### Claude Code Integration

```bash
# In project directory
claude --mcp-server "code-grapher serve"
```

### Quick Search (without MCP)

```bash
code-grapher query "database connection pool"
# Output:
# 1. db.pool.ConnectionPool (class) - src/db/pool.py:15
#    Score: 0.892
#    ```python
#    class ConnectionPool:
#        """Manages database connection pooling."""
#        ...
#    ```
```