//! Migrate command for transferring data between vector database backends
//!
//! Supports migration from LanceDB (JSON format) to Qdrant and vice versa.
//! The LanceDB store uses vectors.json format which includes embeddings,
//! so we can migrate without re-computing embeddings.

use anyhow::Result;
use clap::Args;
use code_grapher_core::{CodeNode, VectorBackend, VectorStore};
use code_grapher_storage::QdrantVectorStore;
use indicatif::{ProgressBar, ProgressStyle};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

/// Structure for reading vectors.json format
#[derive(Deserialize)]
struct VectorsJson {
    vectors: Vec<VectorEntry>,
    #[allow(dead_code)]
    count: usize,
    dimension: usize,
    model_name: String,
}

#[derive(Deserialize)]
struct VectorEntry {
    node: CodeNode,
    embedding: Vec<f32>,
}

/// Result of reading lance JSON data
struct LanceReadResult {
    nodes: Vec<CodeNode>,
    embeddings: Vec<Vec<f32>>,
    model_name: String,
    dimension: usize,
}

#[derive(Args)]
pub struct MigrateCommand {
    /// Source backend (lance, qdrant)
    #[arg(long)]
    pub from: String,

    /// Target backend (lance, qdrant)
    #[arg(long)]
    pub to: String,

    /// Project path (default: current directory)
    #[arg(long, default_value = ".")]
    pub project: PathBuf,

    /// Qdrant server URL
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant_url: String,

    /// Collection name for Qdrant
    #[arg(long, default_value = "code_nodes")]
    pub collection: String,

    /// Batch size for migration
    #[arg(long, default_value = "100")]
    pub batch_size: usize,
}

impl MigrateCommand {
    pub async fn execute(&self) -> Result<()> {
        let start = Instant::now();

        // Parse backends
        let from_backend =
            VectorBackend::from_str(&self.from).map_err(|e| anyhow::anyhow!("{}", e))?;
        let to_backend = VectorBackend::from_str(&self.to).map_err(|e| anyhow::anyhow!("{}", e))?;

        if from_backend == to_backend {
            anyhow::bail!("Source and target backends must be different");
        }

        println!("═══════════════════════════════════════════════════════════════");
        println!("  Vector Database Migration");
        println!("═══════════════════════════════════════════════════════════════");
        println!("  From: {} → To: {}", from_backend, to_backend);
        println!("═══════════════════════════════════════════════════════════════\n");

        // Get storage directory
        let storage_dir = self.get_storage_dir()?;
        if !storage_dir.exists() {
            anyhow::bail!("Project not indexed. Run 'code-grapher index' first.");
        }

        // Read source data with embeddings
        let lance_result = match from_backend {
            VectorBackend::Lance => {
                let pb = self.create_spinner("Reading vectors.json...");
                let result = self.read_lance_json(&storage_dir)?;
                pb.finish_and_clear();
                result
            }
            VectorBackend::Qdrant => {
                anyhow::bail!(
                    "Migration from Qdrant is not yet supported. \
                    Use --from lance --to qdrant for now."
                );
            }
        };

        if lance_result.nodes.is_empty() {
            println!("⚠️  No nodes found in source. Nothing to migrate.");
            return Ok(());
        }

        println!(
            "✓ Loaded {} nodes from {} (model: {}, {} dims)",
            lance_result.nodes.len(),
            from_backend,
            lance_result.model_name,
            lance_result.dimension
        );

        // Connect to target
        let target_store: Arc<dyn VectorStore> = match to_backend {
            VectorBackend::Qdrant => {
                let pb =
                    self.create_spinner(&format!("Connecting to Qdrant ({})...", self.qdrant_url));

                let store = QdrantVectorStore::new(
                    &self.qdrant_url,
                    Some(&self.collection),
                    lance_result.dimension,
                )
                .await
                .map_err(|e| anyhow::anyhow!("Failed to connect to Qdrant: {}", e))?;

                if !store.health_check().await.unwrap_or(false) {
                    pb.finish_and_clear();
                    anyhow::bail!(
                        "Cannot connect to Qdrant at {}. \
                        Start with: docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant",
                        self.qdrant_url
                    );
                }

                pb.finish_and_clear();
                println!("✓ Connected to Qdrant at {}", self.qdrant_url);
                Arc::new(store)
            }
            VectorBackend::Lance => {
                anyhow::bail!(
                    "Migration to Lance is not yet supported. \
                    Use --from lance --to qdrant for now."
                );
            }
        };

        // Migrate in batches
        let pb = self.create_progress_bar(lance_result.nodes.len() as u64, "Migrating");
        let mut migrated = 0;

        for (nodes_chunk, embeddings_chunk) in lance_result
            .nodes
            .chunks(self.batch_size)
            .zip(lance_result.embeddings.chunks(self.batch_size))
        {
            target_store.upsert(nodes_chunk, embeddings_chunk).await?;
            migrated += nodes_chunk.len();
            pb.set_position(migrated as u64);
        }
        pb.finish_and_clear();

        let duration = start.elapsed();

        println!("\n═══════════════════════════════════════════════════════════════");
        println!(
            "✓ Migration complete: {} nodes in {:.1}s",
            lance_result.nodes.len(),
            duration.as_secs_f64()
        );
        println!(
            "  {:.0} nodes/sec",
            lance_result.nodes.len() as f64 / duration.as_secs_f64()
        );
        println!("═══════════════════════════════════════════════════════════════");

        Ok(())
    }

    /// Read nodes and embeddings from vectors.json (Lance/JSON format)
    fn read_lance_json(&self, storage_dir: &Path) -> Result<LanceReadResult> {
        let vectors_file = storage_dir.join("vectors.json");
        if !vectors_file.exists() {
            anyhow::bail!(
                "vectors.json not found at {}. Project may not be indexed.",
                vectors_file.display()
            );
        }

        let data = fs::read_to_string(&vectors_file)?;
        let vectors_data: VectorsJson = serde_json::from_str(&data)
            .map_err(|e| anyhow::anyhow!("Failed to parse vectors.json: {}", e))?;

        let nodes: Vec<CodeNode> = vectors_data
            .vectors
            .iter()
            .map(|v| v.node.clone())
            .collect();
        let embeddings: Vec<Vec<f32>> = vectors_data
            .vectors
            .iter()
            .map(|v| v.embedding.clone())
            .collect();

        Ok(LanceReadResult {
            nodes,
            embeddings,
            model_name: vectors_data.model_name,
            dimension: vectors_data.dimension,
        })
    }

    fn get_storage_dir(&self) -> Result<PathBuf> {
        use sha2::{Digest, Sha256};

        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let data_dir = dirs.data_dir();

        let project_abs = self.project.canonicalize()?;
        let mut hasher = Sha256::new();
        hasher.update(project_abs.to_string_lossy().as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        let project_hash = &hash[..16];

        Ok(data_dir.join("projects").join(project_hash))
    }

    fn create_spinner(&self, msg: &str) -> ProgressBar {
        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::default_spinner()
                .template("{spinner:.cyan} {msg}")
                .expect("static spinner template is valid"),
        );
        pb.set_message(msg.to_string());
        pb.enable_steady_tick(std::time::Duration::from_millis(100));
        pb
    }

    fn create_progress_bar(&self, len: u64, prefix: &str) -> ProgressBar {
        let pb = ProgressBar::new(len);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{prefix:.cyan} [{bar:30.cyan/dim}] {pos}/{len}")
                .expect("static progress template is valid")
                .progress_chars("█▓░"),
        );
        pb.set_prefix(prefix.to_string());
        pb
    }
}
