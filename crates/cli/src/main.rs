mod commands;

use anyhow::Result;
use clap::{Parser, Subcommand};
use commands::{IndexCommand, QueryCommand, ServeCommand};
use tracing_subscriber::{fmt, EnvFilter};

#[derive(Parser)]
#[command(name = "code-grapher")]
#[command(about = "Local Graph RAG for code indexing", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index the current project
    Index(IndexCommand),

    /// Start the MCP server
    Serve(ServeCommand),

    /// Quick search without starting server
    Query(QueryCommand),

    /// Index and start server (convenience command)
    Start {
        /// Project path (default: current directory)
        #[arg(long, default_value = ".")]
        project: std::path::PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize logging
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info"));

    fmt()
        .with_env_filter(filter)
        .with_target(false)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Index(cmd) => cmd.execute().await,
        Commands::Serve(cmd) => cmd.execute().await,
        Commands::Query(cmd) => cmd.execute().await,
        Commands::Start { project } => {
            // First index
            let index_cmd = IndexCommand {
                project: project.clone(),
                force: false,
                include_deps: false,
                verbose: false,
            };
            index_cmd.execute().await?;

            // Then serve
            let serve_cmd = ServeCommand {
                project,
                transport: "stdio".to_string(),
                port: 3000,
            };
            serve_cmd.execute().await
        }
    }
}
