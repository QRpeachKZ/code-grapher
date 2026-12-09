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

- 🔍 **Semantic Code Search** — powered by BGE/Nomic embeddings via ONNX Runtime
- 🕸️ **Graph RAG** — combines vector search with dependency graph traversal
- 📊 **Call Graph Visualization** — ASCII trees, Mermaid diagrams, Graphviz DOT
- 🔎 **Similarity Detection** — find duplicate and similar code patterns
- 📈 **Impact Analysis** — assess refactoring risk with dependency tracking
- 🌐 **HTTP Integration Detection** — analyze microservice dependencies
- 💀 **Dead Code Detection** — find unused functions/methods
- 🎯 **TOON Format** — token-optimized output (~60% smaller)
- 📦 **Vector Backends** — LanceDB or Qdrant support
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

> ⚠️ **Stdio mode reloads ONNX models on every MCP session** (~600 MB per
> client). If you use Claude Desktop, Claude Code, and Cursor at the same
> time, that triples. The next section walks you through the recommended
> setup — a single shared daemon plus a tiny stdio proxy.

### HTTP Daemon + Stdio Proxy (recommended)

The preferred topology is one long-running daemon that loads the embedder
and vector index once, plus a thin `code-grapher-mcp-proxy` binary that each
MCP client launches per session.

```
Claude Desktop ┐
Claude Code   ─┼─► code-grapher-mcp-proxy (stdio)  ─►  code-grapher daemon (HTTP)
Cursor        ─┘                                       (warm ONNX + vector index)
```

#### 1. Start the daemon

```bash
code-grapher daemon --port 3000
```

For permanent installation on macOS, drop the example launchd plist in
`examples/com.code-grapher.daemon.plist` into `~/Library/LaunchAgents/` and
load it:

```bash
cp examples/com.code-grapher.daemon.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.code-grapher.daemon.plist
```

The daemon also exposes a liveness probe at `GET /health` and a readiness
probe at `GET /ready`.

#### 2. Point your MCP client at the proxy

```json
{
  "mcpServers": {
    "code-grapher": {
      "command": "code-grapher-mcp-proxy",
      "args": [],
      "env": {
        "CODE_GRAPHER_URL": "http://127.0.0.1:3000"
      }
    }
  }
}
```

A complete copy lives in `examples/claude_desktop_config_proxy.json`.

The proxy weighs in at a few MB of memory, starts in milliseconds, and
forwards JSON-RPC frames verbatim — so any MCP client that knows how to
spawn a stdio server keeps working unchanged.

> **Caveat:** the daemon currently keeps a single global "selected project"
> across all clients. If multiple clients are pointed at different projects
> simultaneously, each session should call `select_project` at start-up.

## MCP Tools

**22 tools** for code understanding and analysis.

### Core Tools (8 tools)

| Tool | Description |
|------|-------------|
| `search_code` | Semantic search with detail levels and TOON format support |
| `get_definition` | Get full source of a symbol with context lines |
| `get_callers` | Find what calls a function (supports TOON format) |
| `get_callees` | Find what a function calls (supports TOON format) |
| `get_related` | Get dependency subgraph (supports TOON format) |
| `get_status` | Current project status and quick start hints |
| `list_projects` | Show all indexed projects with fuzzy matching |
| `select_project` | Switch between projects (supports aliases) |

### Analysis Tools (6 tools)

| Tool | Description |
|------|-------------|
| `get_call_graph` | Visualize call graph (tree/mermaid/dot) |
| `find_similar_code` | Detect duplicate code patterns |
| `analyze_types` | Analyze type flow for functions |
| `analyze_impact` | Assess refactoring risk |
| `get_dependencies` | Analyze symbol dependencies |
| `find_dead_code` | **NEW** Detect unused code with confidence levels |

### HTTP Integration Tools (5 tools)

| Tool | Description |
|------|-------------|
| `list_integrations` | Show all HTTP endpoints and calls |
| `get_api_consumers` | Find callers of an HTTP endpoint |
| `get_api_provider` | Find handler for HTTP endpoint |
| `analyze_api_impact` | Assess API change risk |
| `get_service_graph` | Visualize service dependencies |

### Navigation Tools (3 tools)

| Tool | Description |
|------|-------------|
| `get_file_structure` | Outline of classes/functions in a file |
| `list_symbols` | List all project symbols with filtering |
| `get_context7_card` | Get Context7 library info card |

## Output Formats

Tools support multiple output formats for optimal token efficiency:

| Format | Description | Token Efficiency |
|--------|-------------|------------------|
| **text** (default) | Human-readable Markdown | Baseline |
| **json** | Structured JSON | -20% |
| **toon** | Token-Optimized Object Notation | **-60%** |

**Supported in:** `search_code`, `get_callers`, `get_callees`, `get_related`

Example:
```bash
# TOON format for minimal token usage
code-grapher query "auth" --format toon
```

## Vector Backends

Choose the right backend for your use case:

| Backend | Description | Use Case |
|---------|-------------|----------|
| **qdrant** (default) | Qdrant Vector Search | Production, multi-project |
| **lance** | LanceDB (Arrow/Parquet) | Single-project, embedded |

### Qdrant Setup

```bash
# Start Qdrant with Docker
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant

# Index with Qdrant backend
code-grapher index --db qdrant
```

### Backend Migration

```bash
# Migrate existing data from LanceDB to Qdrant
code-grapher migrate --from lance --to qdrant

# Benchmark all backends
code-grapher benchmark --db all
```

## CLI Commands

```bash
code-grapher index                    # Index current project
code-grapher index --db qdrant        # Use Qdrant backend
code-grapher serve                    # Start MCP server (stdio, legacy)
code-grapher serve --transport http --port 3000  # HTTP mode (legacy)
code-grapher daemon --port 3000       # Long-running HTTP daemon (preferred)
code-grapher-mcp-proxy                # Thin stdio↔HTTP bridge for MCP clients
code-grapher start                    # Index + serve
code-grapher query "auth logic"       # Quick search
code-grapher query "auth" --hybrid --rerank  # Hybrid search with reranking
code-grapher projects list            # List indexed projects
code-grapher benchmark --db all       # Benchmark vector backends
code-grapher migrate --from lance --to qdrant  # Migrate data
code-grapher remote index owner/repo --branch main  # Index a remote branch
code-grapher remote sync              # Re-index changed tracked branches
code-grapher remote sync --provider github  # Sync only GitHub repositories
code-grapher remote sync --force      # Re-index even unchanged commits
```

Successful `remote index` runs track the provider, repository, branch, tag,
credential-free clone URL, cloned commit SHA, and index timestamp in
`indexed_remotes.json` beside `providers.json` in the platform config directory
(`~/.config/code-grapher` on Linux). Existing indexes are not discovered
automatically: run `remote index` once to register each branch.

`remote sync` checks each tracked branch's head through its provider API and
skips unchanged commits unless `--force` is set. It uses the same shallow clone
and indexing flow as `remote index`, including the local embedding model and
Qdrant at `http://localhost:6334`. Configure provider credentials with
`remote add` or the provider environment variables first. Missing or corrupt
manifests warn and start empty. Sync continues after individual failures,
prints synced/skipped/failed counts, and exits non-zero if any repository failed.

## How It Works

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Parser    │────▶│  Embedder   │────▶│   Storage   │
│ tree-sitter │     │  ONNX+BGE   │     │ Qdrant+Graph│
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│     LLM     │◀───▶│ MCP Server  │◀───▶│  Retriever  │
│Claude/Other │     │ stdio/HTTP  │     │Hybrid Search│
└─────────────┘     └─────────────┘     └─────────────┘
```

1. **Parser** extracts functions, classes, methods using tree-sitter (Python, Rust, Markdown)
2. **Embedder** generates vector embeddings (BGE/Nomic models, 384-1024 dims)
3. **Storage** persists vectors (Qdrant/LanceDB), text (Tantivy BM25), and graph (petgraph)
4. **Retriever** hybrid search combining vector similarity, BM25, and graph traversal
5. **MCP Server** exposes 22 tools to LLM clients

## Embedding Models

| Model | Dims | Max Tokens | Acceleration |
|-------|------|------------|--------------|
| `bge-small` | 384 | 512 | CoreML (macOS) |
| `bge-base` | 768 | 512 | CoreML (macOS) |
| `bge-m3` | 1024 | **8192** | CoreML (macOS) |
| `nomic-coderank` | 768 | 512 | CPU |

**Recommendation:** Use `bge-m3` for long context or `bge-small` for speed.

## Configuration

Global config: `~/.local/share/code-grapher/config.toml`

```toml
[embedding]
model = "bge-small"       # bge-small, bge-base, bge-m3, nomic-coderank
batch_size = 32

[indexing]
include_dependencies = false
exclude_patterns = ["node_modules/**", "target/**", ".git/**"]
show_progress = true
vector_backend = "qdrant"  # lance or qdrant
qdrant_url = "http://localhost:6334"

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

## Requirements

- Rust 1.75+
- ~400MB disk space (for embedding models)
- Optional: Docker for Qdrant backend

## Hardware Acceleration

- **Apple Silicon**: Uses CoreML via ONNX Runtime for embeddings and Candle for reranking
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
