//! `code-grapher daemon` — convenience alias for `serve --transport http`.
//!
//! The daemon is the long-running process that loads ONNX models and the
//! vector index once and serves all MCP clients (Claude Desktop, Claude
//! Code, …) over HTTP. Pair it with `code-grapher-mcp-proxy` so each MCP
//! client still spawns a tiny stdio process but the heavy state lives in
//! the daemon.
//!
//! `serve` is preserved for backward compatibility — anything you used to
//! launch it for (stdio mode in particular) still works the same way.

use std::path::PathBuf;

use anyhow::Result;
use clap::Args;

use crate::commands::ServeCommand;

/// Default model used when launching the daemon. Mirrors `ServeCommand`'s
/// default so users don't get surprising changes when switching commands.
const DEFAULT_MODEL: &str = "bge-m3";

/// Run the code-grapher HTTP daemon.
///
/// Internally this builds a [`ServeCommand`] with `transport = "http"` and
/// delegates to it — there is no logic duplication.
#[derive(Args)]
pub struct DaemonCommand {
    /// Path to the configuration file (`application.yml`). When omitted,
    /// the standard search path is used.
    #[arg(long, short = 'c', env = "CODE_GRAPHER_CONFIG")]
    pub config: Option<PathBuf>,

    /// Host to bind the HTTP server to (overrides the value in the config
    /// file). Use `0.0.0.0` to listen on every interface.
    #[arg(long)]
    pub host: Option<String>,

    /// TCP port to listen on (overrides the value in the config file).
    #[arg(long, short = 'p')]
    pub port: Option<u16>,

    /// Embedding model used to back semantic search.
    #[arg(long, default_value = DEFAULT_MODEL)]
    pub model: String,
}

impl DaemonCommand {
    pub async fn execute(&self) -> Result<()> {
        let serve = ServeCommand {
            // The daemon is project-agnostic; clients pick their project at
            // runtime via the `select_project` MCP tool. We pass `.` only
            // because `ServeCommand` requires a value, and the HTTP path
            // does not auto-index based on it.
            project: PathBuf::from("."),
            config: self.config.clone(),
            transport: "http".to_string(),
            host: self.host.clone(),
            port: self.port,
            model: self.model.clone(),
            legacy: false,
        };
        serve.execute().await
    }
}
