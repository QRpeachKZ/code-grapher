use anyhow::Result;
use clap::Args;
use code_grapher_embedder::OnnxEmbedder;
use code_grapher_mcp_server::{StdioServer, ToolRegistry};
use code_grapher_storage::{LanceDbVectorStore, load_graph};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::info;

#[derive(Args)]
pub struct ServeCommand {
    /// Project path (default: current directory)
    #[arg(long, default_value = ".")]
    pub project: PathBuf,

    /// Transport mode: stdio | http
    #[arg(long, default_value = "stdio")]
    pub transport: String,

    /// HTTP port (default: 3000)
    #[arg(long, default_value = "3000")]
    pub port: u16,
}

impl ServeCommand {
    pub async fn execute(&self) -> Result<()> {
        info!("Starting MCP server for project: {}", self.project.display());

        // Get storage directory
        let storage_dir = self.get_storage_dir()?;

        if !storage_dir.exists() {
            anyhow::bail!(
                "Project not indexed. Run 'code-grapher index' first."
            );
        }

        // Load components
        let embedder = self.create_embedder().await?;
        let vector_store = LanceDbVectorStore::new(
            &storage_dir.join("vectors.lance"),
            "code_nodes",
        )
        .await?;

        let graph_file = storage_dir.join("graph.msgpack");
        let graph_store = if graph_file.exists() {
            load_graph(&graph_file)?
        } else {
            code_grapher_storage::PetGraphStore::new()
        };

        // Create tool registry
        let tool_registry = Arc::new(ToolRegistry::new(
            Arc::new(embedder),
            Arc::new(RwLock::new(vector_store)),
            Arc::new(RwLock::new(graph_store)),
        ));

        match self.transport.as_str() {
            "stdio" => {
                info!("Starting stdio transport");
                let server = StdioServer::new(tool_registry);
                server.run().await?;
            }
            "http" => {
                info!("HTTP transport not yet implemented");
                anyhow::bail!("HTTP transport is not yet implemented in this version");
            }
            _ => {
                anyhow::bail!("Unknown transport: {}", self.transport);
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

    async fn create_embedder(&self) -> Result<OnnxEmbedder> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let models_dir = dirs.data_dir().join("models").join("bge-small-en-v1.5");
        let model_path = models_dir.join("model.onnx");
        let tokenizer_path = models_dir.join("tokenizer.json");

        if !model_path.exists() || !tokenizer_path.exists() {
            anyhow::bail!(
                "Model files not found at {:?}. Please download bge-small-en-v1.5 model first.",
                models_dir
            );
        }

        Ok(OnnxEmbedder::new(&model_path, &tokenizer_path)?)
    }
}
