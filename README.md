# code-grapher

Local Graph RAG for semantic code indexing with MCP integration.

<p align="center">
  <img src="https://img.shields.io/badge/rust-1.75+-orange.svg" alt="Rust 1.75+">
  <img src="https://img.shields.io/badge/python-supported-blue.svg" alt="Python Support">
  <img src="https://img.shields.io/badge/MCP-compatible-green.svg" alt="MCP Compatible">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="MIT License">
</p>

**code-grapher** indexes your codebase locally, builds a dependency graph, and exposes it via [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) — giving LLMs like Claude deep understanding of your project structure.

## Why?

LLMs generate better code when they understand your project. code-grapher provides:

- **Semantic search** — find code by meaning, not just keywords
- **Dependency graph** — understand how functions, classes, and modules connect
- **Relevant context** — automatically include related code in LLM prompts

All running **100% locally** — your code never leaves your machine.

## Features

- 🔍 **Semantic Code Search** — powered by `bge-small-en-v1.5` embeddings via ONNX Runtime
- 🕸️ **Graph RAG** — combines vector search with dependency graph traversal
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

| Tool | Description |
|------|-------------|
| `search_code` | Semantic search across codebase |
| `get_definition` | Get full source of a symbol |
| `get_callers` | Find what calls a function |
| `get_callees` | Find what a function calls |
| `get_related` | Get dependency subgraph |
| `get_file_structure` | Outline of a file |
| `list_symbols` | List all project symbols |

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
│ tree-sitter │     │ ONNX + BGE  │     │LanceDB+Graph│
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                                              ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│     LLM     │◀───▶│ MCP Server  │◀───▶│  Retriever  │
│Claude/Other │     │ stdio/HTTP  │     │ Graph RAG   │
└─────────────┘     └─────────────┘     └─────────────┘
```

1. **Parser** extracts functions, classes, methods, and their relationships using tree-sitter
2. **Embedder** generates vector embeddings for semantic search
3. **Storage** persists vectors (LanceDB) and dependency graph (petgraph)
4. **Retriever** combines vector similarity with graph traversal
5. **MCP Server** exposes tools to LLM clients

## Configuration

Global config: `~/.local/share/code-grapher/config.toml`

```toml
[indexing]
include_dependencies = false  # Index site-packages
exclude_patterns = ["__pycache__", ".git", "venv"]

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

- ✅ Python (MVP)
- 🔜 TypeScript/JavaScript
- 🔜 Rust

## Requirements

- Rust 1.75+
- ~200MB disk space (for embedding model)

## Building from Source

```bash
git clone https://github.com/yourusername/code-grapher
cd code-grapher
cargo build --release
```

## License

MIT

---

<p align="center">
  Built with 🦀 by developers, for developers
</p>
