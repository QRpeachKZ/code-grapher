# ============================================
# Stage 1: Build
# ============================================
FROM rust:latest AS builder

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
COPY crates/llm/Cargo.toml crates/llm/
COPY crates/cli/Cargo.toml crates/cli/

# Create empty lib.rs files for dependency caching
RUN mkdir -p crates/core/src && echo "pub fn _dummy() {}" > crates/core/src/lib.rs && \
    mkdir -p crates/parser/src && echo "pub fn _dummy() {}" > crates/parser/src/lib.rs && \
    mkdir -p crates/embedder/src && echo "pub fn _dummy() {}" > crates/embedder/src/lib.rs && \
    mkdir -p crates/storage/src && echo "pub fn _dummy() {}" > crates/storage/src/lib.rs && \
    mkdir -p crates/retriever/src && echo "pub fn _dummy() {}" > crates/retriever/src/lib.rs && \
    mkdir -p crates/mcp-server/src && echo "pub fn _dummy() {}" > crates/mcp-server/src/lib.rs && \
    mkdir -p crates/llm/src && echo "pub fn _dummy() {}" > crates/llm/src/lib.rs && \
    mkdir -p crates/cli/src && echo "fn main() {}" > crates/cli/src/main.rs

# Build dependencies only (this layer is cached, without local ML features)
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --no-default-features 2>/dev/null || true

# Copy actual source code
COPY crates/ crates/

# Touch source files to ensure rebuild
RUN find crates -name "*.rs" -exec touch {} \;

# Build the actual binary (without local ML features for Docker)
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/app/target \
    cargo build --release --bin code-grapher --no-default-features && \
    cp /app/target/release/code-grapher /app/code-grapher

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

# Copy binary from builder
COPY --from=builder /app/code-grapher /usr/local/bin/code-grapher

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

# Expose HTTP port
EXPOSE 3000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:3000/health || exit 1

# Entrypoint
ENTRYPOINT ["code-grapher"]
CMD ["serve", "--transport", "http", "--host", "0.0.0.0", "--port", "3000"]
