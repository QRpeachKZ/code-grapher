# code-grapher — Map for AI Assistants

## What this is

A Rust workspace that indexes a codebase into a hybrid retrieval system
(graph + dense + sparse) so that an LLM can answer "where, why, what depends
on this" questions about the project. Tree-sitter parses Python and Rust
into a structural graph; embeddings provide semantic search; an MCP server
exposes the result to clients.

## Crate layout

| Crate | Purpose |
|---|---|
| `crates/core` | Shared traits (`Parser`, `Embedder`, `VectorStore`, `TextStore`, `GraphStore`, `ProjectGraphSource`), entity types (`CodeNode`, `CodeEdge`, `NodeKind`, `EdgeKind`, `ProjectGraph`), error types. |
| `crates/parser` | Tree-sitter parsers (Python, Rust), markdown parser, the GRACE backend (`grace::`), and shared utilities. |
| `crates/embedder` | ONNX-based embedding pipeline (BGE family, nomic). |
| `crates/storage` | Persistent graph (`PetGraphStore`), vector store (Lance, Qdrant), text store (Tantivy). |
| `crates/retriever` | Hybrid search + reranker (Candle / HTTP). |
| `crates/llm` | LLM description generator. |
| `crates/git-provider` | Remote-repository git operations. |
| `crates/mcp-server` | MCP tools (search, graph traversal, drift detection); stdio + HTTP transports. |
| `crates/mcp-proxy` | Binary `code-grapher-mcp-proxy`: thin stdio↔HTTP bridge so MCP clients share one warm daemon (no per-session ONNX/index reload). |
| `crates/cli` | Binary `code-grapher` with subcommands `index`, `serve`, `daemon`, `query`, `projects`, `benchmark`, `semantic-benchmark`, `migrate`, `remote`, `verify`, `start`. |

## Key traits

- **`Parser`** (sync, per-file): `parse_file`, `extract_edges`, `supports`. Implemented by `PythonParser`, `RustParser`, `GraceParser`.
- **`ProjectGraphSource`** (sync, project-level): `ingest(project_root) -> ProjectGraph`. Implemented by `GraceProjectSource`. Use this rather than the `Parser` trait when graph data lives outside the source tree (XML manifests, build files, …).
- **`GraphStore`**, **`VectorStore`**, **`TextStore`**, **`Embedder`**: as described in `core/src/traits.rs`.

## Runtime topology

- **stdio mode** (default): `code-grapher serve` speaks the MCP protocol over
  stdio. Cold start reloads ONNX models / vector indices each session.
- **Daemon mode**: `code-grapher daemon` (alias for `serve --transport http`)
  runs one long-lived HTTP process. MCP clients connect through
  `code-grapher-mcp-proxy`, a per-session stdio shim that forwards JSON-RPC
  frames (one per line) to the warm daemon. See
  `examples/claude_desktop_config_proxy.json` and
  `examples/com.code-grapher.daemon.plist`.
- **Remote repositories**: `code-grapher remote <add|list|repos|index|sync>`
  drives `crates/git-provider` (GitHub / GitLab / Bitbucket) to clone and
  index repos that are not on the local filesystem, with branch filtering.

## GRACE backend

GRACE is auto-detected by the presence of `docs/knowledge-graph.xml` at the
project root. When absent, behaviour is identical to a non-GRACE project.
When present:

1. `GraceProjectSource::ingest` parses the XML once per index/verify run via
   `quick-xml` (no regex). Returns declared modules, declared edges
   (module→module imports), and a contracts-by-file-path map.
2. For every source file, `GraceParser::parse_file` synthesizes a single
   `NodeKind::Module` node carrying:
   - the `MODULE_CONTRACT:` text from line comments (extracted via
     tree-sitter `comment` nodes — never raw text — so markers in string
     literals are ignored), or, as a fallback, the manifest's `<contract>`;
   - any `START_BLOCK name=… … END_BLOCK` ranges as `CodeChunk`s.
   The synthetic Module fills the gap left by `PythonParser` (which does not
   emit a Module per file) and `RustParser` (which only emits Module for
   inline `mod foo {}`).
3. `Contains` edges are wired from the synthetic Module to every
   tree-sitter-emitted node from the same file.
4. The `contract` field is included in `CodeNode::to_embedding_text()` so
   declared semantics flow into search.
5. **Declared XML edges are *not* added to the persisted graph** — they are
   re-read on demand by `verify`. This sidesteps edge provenance entirely
   and keeps non-GRACE storage round-trips bit-identical to before.

### `verify` and drift detection

`verify` re-parses fresh from disk, never the persisted graph. It diffs:

| Bucket | Meaning |
|---|---|
| `missing_modules` | declared in XML, no matching source file |
| `undeclared_modules` | source file present, not declared in XML |
| `renamed_modules` | likely renames (filename Levenshtein ≥ 0.7) |
| `missing_edges` | declared module→module import, not present in code |
| `undeclared_edges` | import present in code, not declared |
| `export_mismatches` | per-module symbol drift (declared exports vs Class/Function/Method nodes the file actually defines) |

**Edge lifting rule.** Tree-sitter `Imports` edges are function-to-target
(see `python.rs` and `rust.rs`). `verify` lifts them to module level by
projecting `(from_id, to_id)` to `(from_id.file_path, to_id.file_path)`
before comparing against declared module-to-module imports.

CLI:

```
cargo run -- verify --project examples/grace-sample           # human summary
cargo run -- verify --project examples/grace-sample --json    # GraphDiff JSON
cargo run -- verify --project . --strict                      # exit 1 on drift
```

The MCP tool `verify_graph_consistency` returns the same `GraphDiff` as JSON
and accepts `{ "project": "<path>" }` (defaults to the currently loaded
project).

## Annotation grammar

Source-level GRACE annotations (Python `#`, Rust `//` line comments only —
block comments and triple-quoted strings are not scanned in v1):

```python
# MODULE_CONTRACT: Provides REST endpoints for user CRUD.
# Depends on `models` for the User type.

# START_BLOCK name=user_validation
def _validate(user: User) -> None: ...
# END_BLOCK
```

- `MODULE_CONTRACT:` opens at the first comment matching the marker;
  consumes consecutive subsequent comment lines on adjacent rows.
- `START_BLOCK name=<ident>` … `END_BLOCK` delimits a named block. Block
  names are unique per file. Unclosed blocks and unmatched `END_BLOCK`s
  are dropped silently. Markers inside string literals are ignored
  (extraction reads tree-sitter `comment` nodes, never raw text).

## Manifest schema

`docs/knowledge-graph.xml` (Phase 1):

```xml
<knowledge-graph version="1">
  <module qname="…" path="…" language="python|rust">
    <contract><![CDATA[…]]></contract>
    <exports>
      <symbol name="…" kind="function|class|method"/>
    </exports>
    <imports>
      <module ref="…"/>
    </imports>
  </module>
</knowledge-graph>
```

`<development-plan>` parsing is not implemented in this iteration; the
schema there is deliberately left open until the use case is clear.

## Adding a new parser backend

1. Add a submodule under `crates/parser/src/` (e.g. `cpp.rs`) implementing
   `Parser`. Emit `CodeNode` and `CodeEdge` from per-file content.
2. Re-export it from `crates/parser/src/lib.rs`.
3. Add the extension match arm in `crates/cli/src/parser_factory.rs`
   (`create_parser`, `is_supported`).
4. If the backend has project-level data outside source files, also
   implement `ProjectGraphSource` and wire it into
   `ParserFactory::create_for_project` (alongside `GraceProjectSource`).
5. Add unit tests in the new submodule and an integration test under
   `crates/parser/tests/`.

## Sample project

`examples/grace-sample/` contains a small two-language project (Python +
Rust) with a complete `docs/knowledge-graph.xml`, in-source
`MODULE_CONTRACT` and `START_BLOCK` annotations, and a deliberately
undeclared import in `api/users.py` so `verify` produces a non-empty diff.
The integration test at `crates/parser/tests/grace_integration.rs` pins
that drift item; if you edit the sample, update the test or rerun
`cargo run -- verify --project examples/grace-sample` to discover the new
drift state.
