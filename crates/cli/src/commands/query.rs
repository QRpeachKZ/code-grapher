use anyhow::Result;
use clap::{Args, ValueEnum};
use code_grapher_core::{Embedder, VectorBackend, VectorStore};
#[cfg(feature = "local")]
use code_grapher_embedder::create_embedder;
use code_grapher_embedder::EmbeddingModel;
use code_grapher_retriever::{HybridSearch, MockReranker, SemanticSearch};
use code_grapher_storage::{LanceDbVectorStore, QdrantVectorStore, TantivyTextStore};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use tracing::info;

/// Detail level for search results
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
pub enum DetailLevel {
    /// Names + signatures only (~50 tokens/result)
    Minimal,
    /// Names + signatures + docstrings + preview (~150 tokens/result)
    #[default]
    Summary,
    /// Full source code (~400 tokens/result)
    Full,
}

/// Filter by symbol kind
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
pub enum SymbolKind {
    #[default]
    All,
    Function,
    Class,
    Method,
    Module,
}

#[derive(Args)]
pub struct QueryCommand {
    /// Search query
    pub query: String,

    /// Number of results (default: 10, max: 50)
    #[arg(short = 'k', long, default_value = "10")]
    pub limit: usize,

    /// Detail level: minimal, summary, or full
    #[arg(short, long, default_value = "summary", value_enum)]
    pub detail: DetailLevel,

    /// Output as JSON
    #[arg(long)]
    pub json: bool,

    /// Use hybrid search (BM25 + vector)
    #[arg(long)]
    pub hybrid: bool,

    /// Enable cross-encoder reranking
    #[arg(long)]
    pub rerank: bool,

    /// Project path (default: current directory)
    #[arg(long, default_value = ".")]
    pub project: PathBuf,

    /// Embedding model to use (bge-small, bge-base, nomic-coderank)
    #[arg(long, default_value = "bge-small")]
    pub model: String,

    /// Maximum source lines per result (for detail=full)
    #[arg(long, default_value = "30")]
    pub max_lines: usize,

    /// Filter by symbol kind
    #[arg(long, default_value = "all", value_enum)]
    pub kind: SymbolKind,

    /// Filter by file pattern (glob)
    #[arg(long)]
    pub file: Option<String>,

    /// Vector database backend (lance, qdrant)
    #[arg(long, default_value = "lance")]
    pub db: String,

    /// Qdrant server URL (only used with --db qdrant)
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant_url: String,
}

impl QueryCommand {
    pub async fn execute(&self) -> Result<()> {
        info!("Searching for: {}", self.query);

        // Get storage directory
        let storage_dir = self.get_storage_dir()?;

        if !storage_dir.exists() {
            anyhow::bail!("Project not indexed. Run 'code-grapher index' first.");
        }

        // Sanitize limit
        let limit = self.limit.clamp(1, 50);

        // Load components
        let embedding_model = EmbeddingModel::from_str(&self.model)?;
        let embedder = self.create_embedder(embedding_model).await?;

        // Parse vector backend
        let vector_backend =
            VectorBackend::from_str(&self.db).map_err(|e| anyhow::anyhow!("{}", e))?;

        // Create vector store based on backend
        let vector_store: Arc<dyn VectorStore> = match vector_backend {
            VectorBackend::Lance => {
                let store =
                    LanceDbVectorStore::new(&storage_dir.join("vectors.lance"), "code_nodes")
                        .await?;
                Arc::new(store)
            }
            VectorBackend::Qdrant => {
                let store = QdrantVectorStore::new(
                    &self.qdrant_url,
                    Some("code_nodes"),
                    embedding_model.dimension(),
                )
                .await
                .map_err(|e| anyhow::anyhow!("Failed to connect to Qdrant: {}", e))?;
                Arc::new(store)
            }
        };

        // Perform search (hybrid or semantic only)
        let results = if self.hybrid {
            info!("Using hybrid search (BM25 + vector)");
            let text_store = TantivyTextStore::new(&storage_dir.join("tantivy_index"))?;
            let mut hybrid =
                HybridSearch::new(embedder.as_ref(), vector_store.as_ref(), &text_store);

            // Add reranker if requested
            if self.rerank {
                info!("Enabling cross-encoder reranking");
                let reranker = Arc::new(MockReranker::new());
                hybrid = hybrid.with_reranker(reranker);
            }

            hybrid.search(&self.query, limit * 2).await?
        } else {
            info!("Using semantic search only");
            let search = SemanticSearch::new(embedder.as_ref(), vector_store.as_ref());
            search.search(&self.query, limit * 2).await?
        };

        // Apply filters
        let filtered: Vec<_> = results
            .into_iter()
            .filter(|r| self.matches_kind_filter(&r.node))
            .filter(|r| self.matches_file_pattern(&r.node))
            .take(limit)
            .collect();

        // Output results
        if self.json {
            let json_results: Vec<_> = filtered
                .iter()
                .map(|r| self.format_json_result(r))
                .collect();

            println!("{}", serde_json::to_string_pretty(&json_results)?);
        } else {
            println!(
                "Found {} results for \"{}\" (detail: {:?}):\n",
                filtered.len(),
                self.query,
                self.detail
            );

            for (i, result) in filtered.iter().enumerate() {
                self.print_result(i, result);
            }

            // Print hint
            match self.detail {
                DetailLevel::Minimal => {
                    println!("---");
                    println!(
                        "💡 Use --detail=summary for docstrings/preview, or --detail=full for source"
                    );
                }
                DetailLevel::Summary => {
                    println!("---");
                    println!("💡 Use --detail=full to see complete source code");
                }
                DetailLevel::Full => {}
            }
        }

        Ok(())
    }

    fn matches_kind_filter(&self, node: &code_grapher_core::CodeNode) -> bool {
        match self.kind {
            SymbolKind::All => true,
            SymbolKind::Function => {
                matches!(node.kind, code_grapher_core::NodeKind::Function { .. })
            }
            SymbolKind::Class => matches!(node.kind, code_grapher_core::NodeKind::Class { .. }),
            SymbolKind::Method => matches!(node.kind, code_grapher_core::NodeKind::Method { .. }),
            SymbolKind::Module => matches!(node.kind, code_grapher_core::NodeKind::Module),
        }
    }

    fn matches_file_pattern(&self, node: &code_grapher_core::CodeNode) -> bool {
        let Some(ref pattern) = self.file else {
            return true;
        };

        let path_str = node.file_path.to_string_lossy();

        if let Ok(glob) = glob::Pattern::new(pattern) {
            glob.matches(&path_str)
        } else {
            path_str.contains(pattern)
        }
    }

    fn format_json_result(&self, r: &code_grapher_core::SearchResult) -> serde_json::Value {
        let mut result = serde_json::json!({
            "name": r.node.name,
            "qualified_name": r.node.qualified_name,
            "kind": r.node.kind.as_str(),
            "file": r.node.file_path,
            "line": r.node.span.start_line,
            "score": r.score,
            "node_id": r.node.id.to_string(),
            "signature": self.extract_signature(&r.node),
        });

        match self.detail {
            DetailLevel::Minimal => {}
            DetailLevel::Summary => {
                if let Some(ref doc) = r.node.docstring {
                    result["docstring"] =
                        serde_json::Value::String(doc.chars().take(200).collect::<String>());
                }
                result["preview"] = serde_json::Value::String(
                    r.node
                        .source_code
                        .lines()
                        .take(5)
                        .collect::<Vec<_>>()
                        .join("\n"),
                );
            }
            DetailLevel::Full => {
                if let Some(ref doc) = r.node.docstring {
                    result["docstring"] = serde_json::Value::String(doc.clone());
                }
                let lines: Vec<_> = r.node.source_code.lines().take(self.max_lines).collect();
                result["source"] = serde_json::Value::String(lines.join("\n"));
                if r.node.source_code.lines().count() > self.max_lines {
                    result["truncated"] = serde_json::Value::Bool(true);
                    result["total_lines"] =
                        serde_json::Value::Number(r.node.source_code.lines().count().into());
                }
            }
        }

        result
    }

    fn print_result(&self, i: usize, result: &code_grapher_core::SearchResult) {
        let language = match result
            .node
            .file_path
            .extension()
            .and_then(|ext| ext.to_str())
        {
            Some("py") => "python",
            Some("rs") => "rust",
            Some(ext) => ext,
            None => "text",
        };

        println!(
            "{}. {} ({}) - {}:{}",
            i + 1,
            result.node.qualified_name,
            result.node.kind.as_str(),
            result.node.file_path.display(),
            result.node.span.start_line
        );
        println!("   ID: {}", result.node.id);
        println!("   Score: {:.3}", result.score);
        println!("   Signature: {}", self.extract_signature(&result.node));

        match self.detail {
            DetailLevel::Minimal => {
                // Just the basics above
            }
            DetailLevel::Summary => {
                if let Some(ref doc) = result.node.docstring {
                    let truncated: String = doc.chars().take(200).collect();
                    if doc.len() > 200 {
                        println!("   Docstring: {}...", truncated);
                    } else {
                        println!("   Docstring: {}", doc);
                    }
                }
                println!("   Preview:");
                for line in result.node.source_code.lines().take(5) {
                    println!("      {}", line);
                }
                let total_lines = result.node.source_code.lines().count();
                if total_lines > 5 {
                    println!("      ... ({} more lines)", total_lines - 5);
                }
            }
            DetailLevel::Full => {
                if let Some(ref doc) = result.node.docstring {
                    println!("   Docstring: {}", doc);
                }
                println!("   ```{}", language);
                for line in result.node.source_code.lines().take(self.max_lines) {
                    println!("   {}", line);
                }
                let total_lines = result.node.source_code.lines().count();
                if total_lines > self.max_lines {
                    println!("   // ... ({} more lines)", total_lines - self.max_lines);
                }
                println!("   ```");
            }
        }

        println!();
    }

    fn extract_signature(&self, node: &code_grapher_core::CodeNode) -> String {
        match &node.kind {
            code_grapher_core::NodeKind::Function {
                signature,
                is_async,
                ..
            } => {
                if *is_async {
                    format!("async {}", signature)
                } else {
                    signature.clone()
                }
            }
            code_grapher_core::NodeKind::Method { signature, .. } => signature.clone(),
            code_grapher_core::NodeKind::Class { bases, .. } => {
                if bases.is_empty() {
                    format!("class {}", node.name)
                } else {
                    format!("class {}({})", node.name, bases.join(", "))
                }
            }
            code_grapher_core::NodeKind::Module => format!("module {}", node.name),
            code_grapher_core::NodeKind::Documentation { doc_type, .. } => {
                format!("{:?}: {}", doc_type, node.name)
            }
            code_grapher_core::NodeKind::Project(info) => {
                format!("project {} ({})", info.name, info.language)
            }
        }
    }

    fn get_storage_dir(&self) -> Result<PathBuf> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let data_dir = dirs.data_dir();

        // Create hash of project path
        let project_abs = self.project.canonicalize()?;
        let mut hasher = Sha256::new();
        hasher.update(project_abs.to_string_lossy().as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        let project_hash = &hash[..16];

        Ok(data_dir.join("projects").join(project_hash))
    }

    #[cfg(feature = "local")]
    async fn create_embedder(&self, model: EmbeddingModel) -> Result<Arc<dyn Embedder>> {
        create_embedder(model).await.map_err(|e| anyhow::anyhow!(e))
    }

    #[cfg(not(feature = "local"))]
    async fn create_embedder(&self, _model: EmbeddingModel) -> Result<Arc<dyn Embedder>> {
        Err(anyhow::anyhow!(
            "Query command requires local ML features. Build with 'cargo build --features local'."
        ))
    }
}
