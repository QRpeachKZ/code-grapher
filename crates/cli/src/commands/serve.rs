use anyhow::Result;
use axum::Router;
use clap::Args;
use code_grapher_core::config::AppConfig;
use code_grapher_core::ProjectRegistry;
#[cfg(feature = "local")]
use code_grapher_embedder::create_embedder;
use code_grapher_embedder::{create_embedder_from_config, EmbeddingModel};
use code_grapher_mcp_server::{
    health_router, mcp_router, HealthChecker, ProjectManager, StdioServer, ToolRegistry,
};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;

#[derive(Args)]
pub struct ServeCommand {
    /// Project path (default: current directory)
    #[arg(long, default_value = ".")]
    pub project: PathBuf,

    /// Path to configuration file (application.yml)
    /// If not specified, searches in standard locations
    #[arg(long, short = 'c', env = "CODE_GRAPHER_CONFIG")]
    pub config: Option<PathBuf>,

    /// Transport mode: stdio | http
    #[arg(long, default_value = "stdio")]
    pub transport: String,

    /// HTTP host to bind to (overrides config)
    #[arg(long)]
    pub host: Option<String>,

    /// HTTP port (overrides config)
    #[arg(long, short = 'p')]
    pub port: Option<u16>,

    /// Embedding model to use (bge-small, bge-base, bge-m3, nomic-coderank)
    #[arg(long, default_value = "bge-m3")]
    pub model: String,

    /// [DEPRECATED] Legacy mode flag is no longer used - all tools are always exposed.
    /// Kept for backward compatibility with existing configurations.
    #[arg(long, default_value = "false", hide = true)]
    pub legacy: bool,
}

impl ServeCommand {
    pub async fn execute(&self) -> Result<()> {
        eprintln!("Starting MCP server");

        // HTTP transport can work without local ML features (health-only mode)
        if self.transport == "http" {
            return self.run_http_server().await;
        }

        // STDIO transport requires local ML features for embeddings
        #[cfg(not(feature = "local"))]
        return Err(anyhow::anyhow!(
            "STDIO transport requires local ML features. Build with 'cargo build --features local' or use --transport http for health-only mode."
        ));

        #[cfg(feature = "local")]
        self.run_stdio_server().await
    }

    /// HTTP server with health endpoints (works without local ML features)
    async fn run_http_server(&self) -> Result<()> {
        // Load AppConfig from file or standard locations
        let app_config = if let Some(ref config_path) = self.config {
            match AppConfig::load_from_file(config_path) {
                Ok(config) => {
                    eprintln!("Loaded config from {:?}", config_path);
                    config
                }
                Err(e) => {
                    eprintln!("Failed to load config from {:?}: {}", config_path, e);
                    eprintln!("Using default configuration");
                    AppConfig::default()
                }
            }
        } else {
            match AppConfig::load() {
                Ok(config) => {
                    eprintln!("Loaded application config");
                    config
                }
                Err(e) => {
                    eprintln!("Failed to load config: {}", e);
                    eprintln!("Using default configuration");
                    AppConfig::default()
                }
            }
        };

        // CLI flags override config values
        let host = self.host.clone().unwrap_or(app_config.server.host.clone());
        let port = self.port.unwrap_or(app_config.server.port);

        eprintln!("Starting HTTP transport on {}:{}", host, port);

        // Validate config
        if let Err(e) = app_config.validate() {
            eprintln!("Warning: configuration validation failed: {}", e);
        }

        let app_config = Arc::new(app_config);

        // Load project registry
        let project_registry = match ProjectRegistry::load() {
            Ok(registry) => {
                eprintln!("Loaded {} projects from registry", registry.len());
                registry
            }
            Err(e) => {
                eprintln!(
                    "Failed to load project registry: {}, using empty registry",
                    e
                );
                ProjectRegistry::new()
            }
        };

        let project_registry_arc = Arc::new(RwLock::new(project_registry));

        // Create embedder from config (supports both local and HTTP backends)
        let embedder = create_embedder_from_config(&app_config.embedding).await?;

        eprintln!(
            "Embedder created: {} ({} dimensions)",
            app_config.embedding.model.as_str(),
            embedder.dimension()
        );

        // Create ProjectManager for multi-project support
        let project_manager = ProjectManager::new(
            project_registry_arc.clone(),
            embedder.clone(),
            3, // max 3 projects loaded at once
        );

        let project_manager_arc = Arc::new(project_manager);

        // Create tool registry with ProjectManager
        let tool_registry = Arc::new(ToolRegistry::new(
            embedder,
            project_manager_arc.clone(),
            project_registry_arc,
        ));

        eprintln!(
            "Tool registry initialized with {} tools",
            tool_registry.list_tools().len()
        );

        // Create health checker
        let health_checker = Arc::new(HealthChecker::new(app_config.clone()));

        // Build router with health endpoints AND MCP tools
        let app = Router::new()
            // Health endpoints: /health, /ready
            .merge(health_router(health_checker))
            // MCP JSON-RPC endpoint: POST /mcp
            .merge(mcp_router(tool_registry))
            // Middleware
            .layer(TraceLayer::new_for_http())
            .layer(
                CorsLayer::new()
                    .allow_origin(Any)
                    .allow_methods(Any)
                    .allow_headers(Any),
            );

        // Bind and serve
        let addr = format!("{}:{}", host, port);
        let listener = tokio::net::TcpListener::bind(&addr).await?;

        eprintln!("HTTP server listening on http://{}", addr);
        eprintln!("Endpoints:");
        eprintln!("  GET  http://{}:{}/health - Liveness probe", host, port);
        eprintln!("  GET  http://{}:{}/ready  - Readiness probe", host, port);
        eprintln!(
            "  POST http://{}:{}/mcp    - MCP JSON-RPC endpoint",
            host, port
        );

        axum::serve(listener, app).await?;
        Ok(())
    }

    /// STDIO server with full MCP support (requires local ML features)
    #[cfg(feature = "local")]
    async fn run_stdio_server(&self) -> Result<()> {
        // Load project registry first
        let project_registry = match ProjectRegistry::load() {
            Ok(registry) => {
                eprintln!("Loaded {} projects from registry", registry.len());
                registry
            }
            Err(e) => {
                eprintln!(
                    "Failed to load project registry: {}, using empty registry",
                    e
                );
                ProjectRegistry::new()
            }
        };

        let project_registry_arc = Arc::new(RwLock::new(project_registry));

        // Parse embedding model
        let embedding_model = EmbeddingModel::from_str(&self.model)
            .map_err(|e| anyhow::anyhow!("Invalid embedding model: {}", e))?;

        eprintln!(
            "Using embedding model: {} ({} dimensions)",
            embedding_model.as_str(),
            embedding_model.dimension()
        );

        // Create ProjectManager for multi-project support
        let embedder = create_embedder(embedding_model).await?;
        let project_manager = ProjectManager::new(
            project_registry_arc.clone(),
            embedder.clone(),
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
            registry_read
                .projects
                .values()
                .find(|p| p.root_path == project_path_canonical)
                .cloned()
        };

        if let Some(project_info) = matching_project {
            eprintln!(
                "Found registered project: {} ({})",
                project_info.name, project_info.id
            );
            project_manager.select_project(&project_info.name).await?;
        } else {
            // Project not in registry, try to index it
            eprintln!("Project not found in registry. Indexing...");

            // Check if path looks like a system directory
            let path_str = project_path_canonical.to_string_lossy();
            let is_system_path = path_str.contains("/usr/")
                || path_str.contains("/etc/")
                || path_str.contains("/var/")
                || path_str.contains("/sys/")
                || path_str.contains("/proc/")
                || path_str.contains("/System/")
                || path_str.contains("/Library/");

            if is_system_path {
                eprintln!(
                    "⚠️  Path looks like a system directory: {}",
                    project_path_canonical.display()
                );
                eprintln!("   Skipping auto-indexing to avoid permission issues.");
                eprintln!("   MCP server will start without project selection.");
            } else {
                use crate::commands::IndexCommand;
                let index_cmd = IndexCommand {
                    project: self.project.clone(),
                    force: false,
                    include_deps: false,
                    model: self.model.clone(),
                    db: "qdrant".to_string(),
                    qdrant_url: "http://localhost:6334".to_string(),
                    debug: false,
                    verbose: false,
                    llm: false,
                };

                match index_cmd.execute().await {
                    Ok(_) => {
                        // Reload registry and try again
                        let reloaded_registry = ProjectRegistry::load()?;
                        {
                            let mut registry_write = project_registry_arc.write().await;
                            *registry_write = reloaded_registry;
                        }

                        // Now select the project
                        let matching_project = {
                            let registry_read = project_registry_arc.read().await;
                            registry_read
                                .projects
                                .values()
                                .find(|p| p.root_path == project_path_canonical)
                                .cloned()
                        };

                        if let Some(project_info) = matching_project {
                            eprintln!("Project indexed and selected: {}", project_info.name);
                            project_manager.select_project(&project_info.name).await?;
                        } else {
                            anyhow::bail!("Failed to register project after indexing");
                        }
                    }
                    Err(e) => {
                        eprintln!("⚠️  Auto-indexing failed: {}", e);
                        eprintln!("   MCP server will start without project selection.");
                        eprintln!("   You can manually index and select a project later.");
                    }
                }
            }
        }

        // Create ProjectManager Arc
        let project_manager_arc = Arc::new(project_manager);

        // Create tool registry with ProjectManager (new multi-project architecture)
        let tool_registry = Arc::new(ToolRegistry::new(
            embedder,
            project_manager_arc.clone(),
            project_registry_arc,
        ));

        eprintln!("Tool registry initialized with multi-project support");

        // STDIO server with MCP tools
        eprintln!("Starting stdio transport (all tools enabled)");
        // legacy flag is ignored - all tools are always exposed
        let server = StdioServer::new(tool_registry, true);
        server.run().await?;

        Ok(())
    }
}
