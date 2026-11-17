mod commands;
mod parser_factory;

use anyhow::Result;
use clap::{Parser, Subcommand};
use commands::{
    BenchmarkCommand, DaemonCommand, IndexCommand, MigrateCommand, ProjectsCommand, QueryCommand,
    RemoteCommand, SemanticBenchmarkCommand, ServeCommand, VerifyCommand,
};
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

    /// Start the MCP server (stdio by default; pass --transport http for daemon mode)
    Serve(ServeCommand),

    /// Start the long-running HTTP daemon (alias for `serve --transport http`).
    ///
    /// Pair with `code-grapher-mcp-proxy` so MCP clients share a single
    /// warm process and avoid reloading ONNX models per session.
    Daemon(DaemonCommand),

    /// Quick search without starting server
    Query(QueryCommand),

    /// Manage indexed projects
    Projects(ProjectsCommand),

    /// Benchmark vector database backends
    Benchmark(BenchmarkCommand),

    /// Benchmark semantic search quality (precision, recall, MRR)
    SemanticBenchmark(SemanticBenchmarkCommand),

    /// Migrate data between vector database backends
    Migrate(MigrateCommand),

    /// Manage remote repositories
    Remote(RemoteCommand),

    /// Verify the GRACE-declared graph against actual code structure
    Verify(VerifyCommand),

    /// Index and start server (convenience command)
    Start {
        /// Project path (default: current directory)
        #[arg(long, default_value = ".")]
        project: std::path::PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Initialize logging (route serve/daemon logs to stderr so they never
    // collide with MCP JSON-RPC frames on stdout).
    match &cli.command {
        Commands::Serve(_) | Commands::Daemon(_) => {
            let filter =
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));

            fmt()
                .with_env_filter(filter)
                .with_target(false)
                .with_writer(std::io::stderr)
                .with_ansi(false)
                .init();
        }
        Commands::Index(ref cmd) => {
            // For index command, respect --debug flag
            // Always use stderr to avoid interfering with MCP protocol when called from serve
            let default_level = if cmd.debug || cmd.verbose {
                "debug"
            } else {
                "warn"
            };
            let filter =
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(default_level));

            fmt()
                .with_env_filter(filter)
                .with_target(false)
                .with_writer(std::io::stderr)
                .init();
        }
        _ => {
            // For other commands, use normal logging with colors
            let filter =
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));

            fmt().with_env_filter(filter).with_target(false).init();
        }
    }

    match cli.command {
        Commands::Index(cmd) => cmd.execute().await,
        Commands::Serve(cmd) => cmd.execute().await,
        Commands::Daemon(cmd) => cmd.execute().await,
        Commands::Query(cmd) => cmd.execute().await,
        Commands::Projects(cmd) => cmd.execute().await,
        Commands::Benchmark(cmd) => cmd.execute().await,
        Commands::SemanticBenchmark(cmd) => cmd.execute().await,
        Commands::Migrate(cmd) => cmd.execute().await,
        Commands::Remote(cmd) => cmd.execute().await,
        Commands::Verify(cmd) => cmd.execute().await,
        Commands::Start { project } => {
            // First index (use bge-small for best CoreML performance on macOS)
            let index_cmd = IndexCommand {
                project: project.clone(),
                force: false,
                include_deps: false,
                model: "bge-small".to_string(),
                db: "lance".to_string(),
                qdrant_url: "http://localhost:6334".to_string(),
                debug: false,
                verbose: false,
                llm: false,
            };
            index_cmd.execute().await?;

            // Then serve
            let serve_cmd = ServeCommand {
                project,
                config: None,
                transport: "stdio".to_string(),
                host: None,
                port: None,
                model: "bge-small".to_string(),
                legacy: false,
            };
            serve_cmd.execute().await
        }
    }
}
