use anyhow::Result;
use clap::Args;
use code_grapher_core::{ProjectRegistry, HardwareProfile};
use code_grapher_embedder::{OnnxEmbedder, HardwareProfileExt};
use code_grapher_mcp_server::{StdioServer, ToolRegistry, ProjectManager};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;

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
        eprintln!("Starting MCP server");

        // Load project registry first
        let project_registry = match ProjectRegistry::load() {
            Ok(registry) => {
                eprintln!("Loaded {} projects from registry", registry.len());
                registry
            }
            Err(e) => {
                eprintln!("Failed to load project registry: {}, using empty registry", e);
                ProjectRegistry::new()
            }
        };

        let project_registry_arc = Arc::new(RwLock::new(project_registry));

        // Create ProjectManager for multi-project support
        let embedder = self.create_embedder().await?;
        let project_manager = ProjectManager::new(
            project_registry_arc.clone(),
            Arc::new(embedder),
            3, // max 3 projects loaded at once
        );

        // Select project by path
        eprintln!("Selecting project from path: {}", self.project.display());

        let project_path_canonical = if self.project.to_string_lossy() == "." {
            std::env::current_dir()?
        } else {
            self.project.clone().canonicalize()?
        };

        // Try to find matching project in registry
        let matching_project = {
            let registry_read = project_registry_arc.read().await;
            registry_read.projects.values()
                .cloned()
                .find(|p| p.root_path == project_path_canonical)
        };

        if let Some(project_info) = matching_project {
            eprintln!("Found registered project: {} ({})", project_info.name, project_info.id);
            project_manager.select_project(&project_info.name).await?;
        } else {
            // Project not in registry, try to index it
            eprintln!("Project not found in registry. Indexing...");

            use crate::commands::IndexCommand;
            let index_cmd = IndexCommand {
                project: self.project.clone(),
                force: false,
                include_deps: false,
                model: "nomic-coderank".to_string(),
                verbose: false,
            };
            index_cmd.execute().await?;

            // Reload registry and try again
            let reloaded_registry = ProjectRegistry::load()?;
            {
                let mut registry_write = project_registry_arc.write().await;
                *registry_write = reloaded_registry;
            }

            // Now select the project
            let matching_project = {
                let registry_read = project_registry_arc.read().await;
                registry_read.projects.values()
                    .cloned()
                    .find(|p| p.root_path == project_path_canonical)
            };

            if let Some(project_info) = matching_project {
                eprintln!("Project indexed and selected: {}", project_info.name);
                project_manager.select_project(&project_info.name).await?;
            } else {
                anyhow::bail!("Failed to register project after indexing");
            }
        }

        // Create ProjectManager Arc
        let project_manager_arc = Arc::new(project_manager);

        // Create tool registry with ProjectManager (new multi-project architecture)
        let tool_registry = Arc::new(ToolRegistry::new(
            Arc::new(self.create_embedder().await?),
            project_manager_arc.clone(),
            project_registry_arc,
        ));

        eprintln!("Tool registry initialized with multi-project support");

        match self.transport.as_str() {
            "stdio" => {
                eprintln!("Starting stdio transport");
                let server = StdioServer::new(tool_registry);
                server.run().await?;
            }
            "http" => {
                eprintln!("HTTP transport not yet implemented");
                anyhow::bail!("HTTP transport is not yet implemented in this version");
            }
            _ => {
                anyhow::bail!("Unknown transport: {}", self.transport);
            }
        }

        Ok(())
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

        // Use Air profile config for bge-small-en-v1.5
        let config = HardwareProfile::Air.embedder_config();
        Ok(OnnxEmbedder::new(&model_path, &tokenizer_path, config)?)
    }
}
