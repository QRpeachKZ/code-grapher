use anyhow::Result;
use clap::Args;
use code_grapher_core::Embedder;
use code_grapher_embedder::{create_embedder, EmbeddingModel};
use code_grapher_retriever::{SemanticSearch, HybridSearch, MockReranker};
use code_grapher_storage::{LanceDbVectorStore, TantivyTextStore};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Arc;
use tracing::info;

#[derive(Args)]
pub struct QueryCommand {
    /// Search query
    pub query: String,

    /// Number of results (default: 5)
    #[arg(short = 'k', long, default_value = "5")]
    pub limit: usize,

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
    
    /// Embedding model to use (default: nomic-coderank)
    #[arg(long, default_value = "nomic-coderank")]
    pub model: String,
}

impl QueryCommand {
    pub async fn execute(&self) -> Result<()> {
        info!("Searching for: {}", self.query);

        // Get storage directory
        let storage_dir = self.get_storage_dir()?;

        if !storage_dir.exists() {
            anyhow::bail!(
                "Project not indexed. Run 'code-grapher index' first."
            );
        }

        // Load components
        let embedding_model = EmbeddingModel::from_str(&self.model)?;
        let embedder = self.create_embedder(embedding_model).await?;
        
        let vector_store = LanceDbVectorStore::new(
            &storage_dir.join("vectors.lance"),
            "code_nodes",
        )
        .await?;

        // Perform search (hybrid or semantic only)
        let results = if self.hybrid {
            info!("Using hybrid search (BM25 + vector)");
            let text_store = TantivyTextStore::new(&storage_dir.join("tantivy_index"))?;
            let mut hybrid = HybridSearch::new(embedder.as_ref(), &vector_store, &text_store);

            // Add reranker if requested
            if self.rerank {
                info!("Enabling cross-encoder reranking");
                let reranker = Arc::new(MockReranker::new());
                hybrid = hybrid.with_reranker(reranker);
            }

            hybrid.search(&self.query, self.limit).await?
        } else {
            info!("Using semantic search only");
            let search = SemanticSearch::new(embedder.as_ref(), &vector_store);
            search.search(&self.query, self.limit).await?
        };

        // Output results
        if self.json {
            let json_results: Vec<_> = results
                .iter()
                .map(|r| {
                    serde_json::json!({
                        "name": r.node.name,
                        "qualified_name": r.node.qualified_name,
                        "kind": r.node.kind.as_str(),
                        "file": r.node.file_path,
                        "line": r.node.span.start_line,
                        "score": r.score,
                        "source": r.node.source_code,
                    })
                })
                .collect();

            println!("{}", serde_json::to_string_pretty(&json_results)?);
        } else {
            println!("Found {} results for \"{}\":\n", results.len(), self.query);

            for (i, result) in results.iter().enumerate() {
                // Determine language from file extension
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
                println!("   Score: {:.3}", result.score);
                println!("   ```{}", language);
                for line in result.node.source_code.lines().take(10) {
                    println!("   {}", line);
                }
                if result.node.source_code.lines().count() > 10 {
                    println!("   ...");
                }
                println!("   ```\n");
            }
        }

        Ok(())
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

    async fn create_embedder(&self, model: EmbeddingModel) -> Result<Arc<dyn Embedder>> {
        create_embedder(model).await.map_err(|e| anyhow::anyhow!(e))
    }
}
