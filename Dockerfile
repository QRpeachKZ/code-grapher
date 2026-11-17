# ============================================
# Stage 1: Build
# ============================================
# Pin to Debian bookworm so glibc matches the runtime stage. `rust:latest`
# floats forward (currently Trixie / glibc 2.39) and produces binaries that
# fail to start on `debian:bookworm-slim` (glibc 2.36) with:
#   "version `GLIBC_2.39' not found".
FROM rust:1-bookworm AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    cmake \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*

# Cache dependencies by copying only Cargo files first
COPY Cargo.toml Cargo.lock ./
COPY crates/core/Cargo.toml crates/core/
COPY crates/parser/Cargo.toml crates/parser/
COPY crates/embedder/Cargo.toml crates/embedder/
COPY crates/storage/Cargo.toml crates/storage/
COPY crates/retriever/Cargo.toml crates/retriever/
COPY crates/mcp-server/Cargo.toml crates/mcp-server/
COPY crates/mcp-proxy/Cargo.toml crates/mcp-proxy/
COPY crates/llm/Cargo.toml crates/llm/
COPY crates/cli/Cargo.toml crates/cli/
COPY crates/git-provider/Cargo.toml crates/git-provider/

# Create stub source files so the dependency layer can compile.
RUN mkdir -p crates/core/src         && echo "pub fn _dummy() {}" > crates/core/src/lib.rs && \
    mkdir -p crates/parser/src       && echo "pub fn _dummy() {}" > crates/parser/src/lib.rs && \
    mkdir -p crates/embedder/src     && echo "pub fn _dummy() {}" > crates/embedder/src/lib.rs && \
    mkdir -p crates/storage/src      && echo "pub fn _dummy() {}" > crates/storage/src/lib.rs && \
    mkdir -p crates/retriever/src    && echo "pub fn _dummy() {}" > crates/retriever/src/lib.rs && \
    mkdir -p crates/mcp-server/src   && echo "pub fn _dummy() {}" > crates/mcp-server/src/lib.rs && \
    mkdir -p crates/mcp-proxy/src    && echo "pub fn _dummy() {}" > crates/mcp-proxy/src/lib.rs && \
    echo "fn main() {}" > crates/mcp-proxy/src/main.rs && \
    mkdir -p crates/llm/src          && echo "pub fn _dummy() {}" > crates/llm/src/lib.rs && \
    mkdir -p crates/git-provider/src && echo "pub fn _dummy() {}" > crates/git-provider/src/lib.rs && \
    mkdir -p crates/cli/src          && echo "fn main() {}" > crates/cli/src/main.rs

# Pre-build dependencies (no local ML — Docker image talks to HTTP backends)
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --no-default-features 2>/dev/null || true

# Copy actual source code
COPY crates/ crates/

# Touch source files to ensure rebuild
RUN find crates -name "*.rs" -exec touch {} \;

# Build the daemon binary (no local ML features) AND the standalone proxy.
# The proxy is shipped in the image so users can `docker exec` it for
# debugging or run a fully-containerized stdio-MCP setup.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --no-default-features \
        -p code-grapher \
        -p code-grapher-mcp-proxy && \
    cp /app/target/release/code-grapher           /app/code-grapher && \
    cp /app/target/release/code-grapher-mcp-proxy /app/code-grapher-mcp-proxy

# ============================================
# Stage 2: Runtime
# ============================================
FROM debian:bookworm-slim AS runtime

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    ca-certificates \
    curl \
    git \
    openssh-client \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 appuser

WORKDIR /app

# Copy binaries from builder
COPY --from=builder /app/code-grapher           /usr/local/bin/code-grapher
COPY --from=builder /app/code-grapher-mcp-proxy /usr/local/bin/code-grapher-mcp-proxy

# Create directories
RUN mkdir -p /app/data /app/config && \
    chown -R appuser:appuser /app

# Copy default configuration (if exists)
COPY application.yml.example /app/config/application.yml

# Switch to non-root user
USER appuser

# Environment variables
ENV CODE_GRAPHER_CONFIG=/app/config/application.yml
ENV RUST_LOG=info

# Expose HTTP port (daemon JSON-RPC + health endpoints)
EXPOSE 3000

# Health check — hits the same /health endpoint the proxy uses.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:3000/health || exit 1

# Entrypoint — long-running HTTP daemon. MCP clients on the host should
# launch `code-grapher-mcp-proxy` (locally or via `docker exec`) and
# point it at this container's published port.
ENTRYPOINT ["code-grapher"]
CMD ["daemon", "--host", "0.0.0.0", "--port", "3000"]
