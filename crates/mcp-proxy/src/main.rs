//! Binary entry point for `code-grapher-mcp-proxy`.
//!
//! The proxy is meant to be configured as the `command` for a stdio MCP
//! client (Claude Desktop, Claude Code, …). It does **not** load any of the
//! heavyweight code-grapher pieces — no ONNX models, no vector indices —
//! so it spins up in milliseconds and stays small in memory. All real work
//! happens in the long-running `code-grapher daemon` process it talks to.

use std::process::ExitCode;

use anyhow::Result;
use clap::Parser;
use code_grapher_mcp_proxy::{run_proxy, ProxyConfig, DEFAULT_URL, ENV_URL};
use tokio::io::{stdin, stdout, BufReader};
use tracing_subscriber::EnvFilter;

#[derive(Parser, Debug)]
#[command(name = "code-grapher-mcp-proxy")]
#[command(
    about = "Thin stdio↔HTTP bridge for the code-grapher MCP daemon",
    long_about = "Reads JSON-RPC frames from stdin, forwards them to a long-running\n\
                  code-grapher HTTP daemon, and writes responses to stdout.\n\
                  Configure your MCP client (Claude Desktop, Claude Code) to launch\n\
                  this binary instead of `code-grapher serve` so multiple sessions\n\
                  share a single warm daemon."
)]
#[command(version)]
struct Cli {
    /// Base URL of the code-grapher daemon.
    ///
    /// Falls back to the `CODE_GRAPHER_URL` environment variable, then to
    /// the bundled default (`http://127.0.0.1:3000`).
    #[arg(long, env = ENV_URL, default_value = DEFAULT_URL)]
    url: String,

    /// Per-request timeout in seconds. Indexing-style tools can be slow,
    /// so the default is generous.
    #[arg(long, default_value_t = 120)]
    request_timeout_secs: u64,

    /// Connect timeout in seconds. Kept short so the initial health probe
    /// fails quickly when the daemon is not running.
    #[arg(long, default_value_t = 5)]
    connect_timeout_secs: u64,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> ExitCode {
    // All logs go to stderr — stdout is reserved for JSON-RPC frames the
    // MCP client reads. Default level is `warn` so the proxy is quiet
    // unless something goes wrong; `RUST_LOG=info` turns on the per-request
    // chatter.
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();

    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            // Print the full chain so users see the actual cause — anyhow's
            // alternate format unfolds `with_context` calls onto separate
            // lines. We use eprintln because tracing might be filtered out.
            eprintln!("code-grapher-mcp-proxy: {err:#}");
            ExitCode::from(1)
        }
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();

    let cfg = ProxyConfig {
        url: cli.url,
        request_timeout: std::time::Duration::from_secs(cli.request_timeout_secs),
        connect_timeout: std::time::Duration::from_secs(cli.connect_timeout_secs),
    };

    let reader = BufReader::new(stdin());
    let writer = stdout();
    run_proxy(reader, writer, cfg).await
}
