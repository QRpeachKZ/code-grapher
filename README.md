# code-grapher

Local Graph RAG for semantic code indexing with MCP integration.

<p align="center">
  <img src="https://img.shields.io/badge/rust-1.75+-orange.svg" alt="Rust 1.75+">
  <img src="https://img.shields.io/badge/python-supported-blue.svg" alt="Python Support">
  <img src="https://img.shields.io/badge/rust--lang-supported-orange.svg" alt="Rust Support">
  <img src="https://img.shields.io/badge/MCP-compatible-green.svg" alt="MCP Compatible">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="MIT License">
</p>

**code-grapher** indexes your codebase locally, builds a dependency graph, and exposes it via [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) — giving LLMs like Claude deep understanding of your project structure.

## Why?

LLMs generate better code when they understand your project. code-grapher provides:

- **Semantic search** — find code by meaning, not just keywords
- **Dependency graph** — understand how functions, classes, and modules connect
- **Impact analysis** — assess risk before refactoring
- **Relevant context** — automatically include related code in LLM prompts

All running **100% locally** — your code never leaves your machine.

## Features

- 🔍 **Semantic Code Search** — powered by `nomic-embed-text-v1.5` embeddings via ONNX Runtime
- 🕸️ **Graph RAG** — combines vector search with dependency graph traversal
- 📊 **Call Graph Visualization** — ASCII trees, Mermaid diagrams, Graphviz DOT
- 🔎 **Similarity Detection** — find duplicate and similar code patterns
- 📈 **Impact Analysis** — assess refactoring risk with dependency tracking
- ⚡ **Incremental Indexing** — only re-index changed files
- 🔌 **MCP Server** — works with Claude Desktop, Claude Code, and any MCP client
- 🦀 **Written in Rust** — fast, reliable, single binary

## Quick Start

```bash
# Install
cargo install code-grapher

# Navigate to your Python project
cd ~/projects/my-app

# Index and start MCP server
code-grapher start
```

### Claude Desktop Integration

Add to your Claude Desktop config (`~/Library/Application Support/Claude/claude_desktop_config.json` on macOS):

```json
{
  "mcpServers": {
    "code-grapher": {
      "command": "code-grapher",
      "args": ["serve", "--project", "/path/to/your/project"]
    }
  }
}
```

Now Claude can search your codebase, find definitions, trace call graphs, and more.

## MCP Tools

### Core Tools

| Tool | Description |
|------|-------------|
| `search_code` | Semantic search with detail levels (minimal/summary/full) |
| `get_definition` | Get full source of a symbol by name or UUID |
| `get_callers` | Find what calls a function |
| `get_callees` | Find what a function calls |
| `get_related` | Get dependency subgraph around a symbol |

### Analysis Tools

| Tool | Description |
|------|-------------|
| `get_call_graph` | Visualize call graph (tree/mermaid/dot formats) |
| `find_similar_code` | Detect duplicate and similar code patterns |
| `analyze_types` | Analyze type flow for functions |
| `analyze_impact` | Assess refactoring risk with dependency analysis |
| `get_dependencies` | Analyze symbol dependencies |

### Navigation Tools

| Tool | Description |
|------|-------------|
| `get_file_structure` | Outline of classes/functions in a file |
| `list_symbols` | List all project symbols with filtering |
| `list_projects` | Show all indexed projects |
| `select_project` | Switch between indexed projects |
| `get_status` | Current status and quick start hints |
| `get_context7_card` | Get Context7 library info card |

## CLI Commands

```bash
code-grapher index              # Index current project
code-grapher serve              # Start MCP server (stdio)
code-grapher serve --transport http --port 3000  # HTTP mode
code-grapher start              # Index + serve
code-grapher query "auth logic" # Quick search
code-grapher status             # Show index stats
```

## How It Works

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Parser    │────▶│  Embedder   │────▶│   Storage   │
│ tree-sitter │     │ ONNX+Nomic  │     │LanceDB+Graph│
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│     LLM     │◀───▶│ MCP Server  │◀───▶│  Retriever  │
│Claude/Other │     │ stdio/HTTP  │     │Hybrid Search│
└─────────────┘     └─────────────┘     └─────────────┘
```

1. **Parser** extracts functions, classes, methods using tree-sitter (Python, Rust, Markdown)
2. **Embedder** generates vector embeddings (nomic-embed-text-v1.5, 768-dim)
3. **Storage** persists vectors (LanceDB), text (Tantivy BM25), and graph (petgraph)
4. **Retriever** hybrid search combining vector similarity, BM25, and graph traversal
5. **MCP Server** exposes 16 tools to LLM clients

## Configuration

Global config: `~/.local/share/code-grapher/config.toml`

```toml
[embedding]
model = "nomic-coderank"  # or "bge-small"
device = "metal"          # "metal", "cpu", or "auto"
batch_size = 32

[indexing]
include_dependencies = false
exclude_patterns = ["node_modules/**", "target/**", ".git/**"]
show_progress = true

[mcp]
default_transport = "stdio"
http_port = 3000
```

Project override: `.code-grapher.toml` in project root

```toml
[project]
name = "my-project"

[indexing]
include_dependencies = true
```

## Supported Languages

- ✅ Python — full AST parsing with docstring extraction
- ✅ Rust — functions, structs, impls, traits, modules
- ✅ Markdown — documentation indexing with front matter support
- 🔜 TypeScript/JavaScript

## Requirements

- Rust 1.75+
- ~200MB disk space (for embedding model)

## Hardware Acceleration

- **Apple Silicon**: Uses Metal (CoreML) via ONNX Runtime for embeddings and Candle for reranking
- **Other platforms**: Falls back to CPU

## Building from Source

```bash
git clone https://github.com/QRpeachKZ/code-grapher
cd code-grapher
cargo build --release
```

## License

MIT

---

<p align="center">
  Built with 🦀 by developers, for developers
</p>
