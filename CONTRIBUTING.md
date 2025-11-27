# Contributing to code-grapher

Thank you for your interest in contributing to code-grapher!

## Development Setup

### Prerequisites

- Rust 1.75 or higher
- Git

### Clone and Build

```bash
git clone https://github.com/QRpeachKZ/code-grapher
cd code-grapher
cargo build
```

### Running Tests

```bash
cargo test
```

### Project Structure

```
code-grapher/
├── crates/
│   ├── core/           # Domain entities, traits, errors
│   ├── parser/         # tree-sitter integration for Python
│   ├── embedder/       # ONNX Runtime embedding
│   ├── storage/        # LanceDB + petgraph
│   ├── retriever/      # Search logic
│   ├── mcp-server/     # MCP protocol implementation
│   └── cli/            # CLI commands
├── tests/              # Integration tests
└── models/             # ONNX models (gitignored)
```

## Development Workflow

1. **Create a branch**: `git checkout -b feature/my-feature`
2. **Make changes**: Follow Rust conventions and add tests
3. **Run tests**: `cargo test`
4. **Format code**: `cargo fmt`
5. **Lint**: `cargo clippy`
6. **Commit**: Write clear commit messages
7. **Push**: `git push origin feature/my-feature`
8. **Open PR**: Submit a pull request with description

## Code Style

- Follow Rust standard style (enforced by `rustfmt`)
- Write tests for new functionality
- Add documentation for public APIs
- Keep functions focused and modular

## Adding Support for New Languages

To add support for a new language (e.g., TypeScript):

1. Add tree-sitter dependency in `crates/parser/Cargo.toml`
2. Create `crates/parser/src/typescript.rs`
3. Implement the `Parser` trait
4. Add tests in `crates/parser/tests/`
5. Update CLI to detect TypeScript projects

## MCP Tool Development

To add a new MCP tool:

1. Add tool definition in `crates/mcp-server/src/tools.rs`
2. Implement the tool execution logic
3. Update the tool registry
4. Add integration test
5. Document in README.md

## Testing

### Unit Tests

Each crate has unit tests:

```bash
cargo test --package code-grapher-core
cargo test --package code-grapher-parser
```

### Integration Tests

Integration tests are in `tests/`:

```bash
cargo test --test integration
```

## Commit Messages

Follow conventional commits:

- `feat: add TypeScript parser support`
- `fix: correct edge detection for nested classes`
- `docs: update installation instructions`
- `test: add parser edge cases`

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for design questions
- Check existing issues before creating new ones

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
