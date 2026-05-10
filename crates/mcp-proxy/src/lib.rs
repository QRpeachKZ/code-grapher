//! Library half of `code-grapher-mcp-proxy`.
//!
//! The proxy is a thin bridge: it reads JSON-RPC frames (one per line) from
//! its stdin, forwards them to a long-running `code-grapher` HTTP daemon,
//! and writes responses back to stdout. It exists so that MCP clients
//! (Claude Desktop, Claude Code, etc.) — which only know how to spawn a
//! stdio MCP server — can share a single, warm daemon process and avoid
//! reloading ONNX models / vector indices on every session.
//!
//! The library exposes the building blocks (`ProxyConfig`, `forward_request`,
//! `run_proxy`, …) so they can be exercised by unit and integration tests
//! without spawning the actual binary.

#![warn(clippy::all)]

use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::{Client, StatusCode};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};
use tracing::{debug, error, warn};

/// Default daemon URL — matches the default in `code-grapher daemon`.
pub const DEFAULT_URL: &str = "http://127.0.0.1:3000";

/// Environment variable consulted when `--url` is not given.
pub const ENV_URL: &str = "CODE_GRAPHER_URL";

/// Configuration for one proxy invocation.
#[derive(Debug, Clone)]
pub struct ProxyConfig {
    /// Base URL of the daemon, without trailing slash (e.g. `http://127.0.0.1:3000`).
    pub url: String,
    /// Per-request timeout. MCP tools (like indexing) can take a while, so
    /// the default is generous — callers may shorten it for testing.
    pub request_timeout: Duration,
    /// TCP connect timeout. Kept tight so health checks fail fast.
    pub connect_timeout: Duration,
}

impl ProxyConfig {
    /// Build a proxy config with sensible defaults for the given daemon URL.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            request_timeout: Duration::from_secs(120),
            connect_timeout: Duration::from_secs(5),
        }
    }

    /// URL of the JSON-RPC endpoint exposed by the daemon.
    pub fn mcp_endpoint(&self) -> String {
        format!("{}/mcp", self.url.trim_end_matches('/'))
    }

    /// URL of the daemon's liveness probe.
    pub fn health_endpoint(&self) -> String {
        format!("{}/health", self.url.trim_end_matches('/'))
    }
}

/// Build the [`reqwest::Client`] used by the proxy.
///
/// Kept as a separate function so tests can construct an equivalent client.
pub fn build_http_client(cfg: &ProxyConfig) -> Result<Client> {
    Client::builder()
        .connect_timeout(cfg.connect_timeout)
        .timeout(cfg.request_timeout)
        .build()
        .context("failed to build HTTP client")
}

/// Verify that the daemon is reachable and answers `GET /health` with 2xx.
///
/// # Errors
/// Returns an error if the request fails, times out, or the response status
/// is not successful.
pub async fn check_daemon_health(client: &Client, cfg: &ProxyConfig) -> Result<()> {
    let url = cfg.health_endpoint();
    let resp = client
        .get(&url)
        .send()
        .await
        .with_context(|| format!("failed to reach daemon at {url}"))?;

    if !resp.status().is_success() {
        anyhow::bail!(
            "daemon health check at {url} returned HTTP {}",
            resp.status()
        );
    }

    Ok(())
}

/// Outcome of forwarding a single JSON-RPC frame.
#[derive(Debug)]
pub enum ForwardOutcome {
    /// Daemon answered with a JSON-RPC response body.
    Response(String),
    /// Daemon answered with HTTP 204 — appropriate for notifications, no
    /// response should be written back to the MCP client.
    NoContent,
}

/// Forward a single JSON-RPC frame to the daemon.
///
/// `body` is sent verbatim as the POST body, so the proxy never has to
/// understand the JSON-RPC payload. The only thing it cares about is the
/// HTTP envelope: `2xx` ≠ `204` means "write the body to stdout"; `204`
/// means "swallow this, it was a notification".
pub async fn forward_request(
    client: &Client,
    cfg: &ProxyConfig,
    body: &str,
) -> Result<ForwardOutcome> {
    let endpoint = cfg.mcp_endpoint();
    let resp = client
        .post(&endpoint)
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .body(body.to_owned())
        .send()
        .await
        .with_context(|| format!("failed to POST to {endpoint}"))?;

    let status = resp.status();
    if status == StatusCode::NO_CONTENT {
        return Ok(ForwardOutcome::NoContent);
    }

    if !status.is_success() {
        // Try to surface the daemon's error body — it's small and helpful.
        let snippet = resp.text().await.unwrap_or_default();
        let snippet = snippet.chars().take(512).collect::<String>();
        anyhow::bail!("daemon returned HTTP {status}: {snippet}");
    }

    let text = resp
        .text()
        .await
        .context("failed to read daemon response body")?;
    Ok(ForwardOutcome::Response(text))
}

/// Try to extract the JSON-RPC `id` field from a raw request frame.
///
/// Used so that, when forwarding fails mid-session, the proxy can synthesize
/// a JSON-RPC error response with the correct id instead of leaving the MCP
/// client waiting forever.
fn extract_request_id(line: &str) -> Option<Value> {
    let parsed: Value = serde_json::from_str(line).ok()?;
    parsed.get("id").cloned()
}

/// Build a JSON-RPC error response with the standard `-32603` "internal
/// error" code, used when the daemon hop fails for transport reasons.
fn synth_error_response(id: Option<Value>, message: impl Into<String>) -> String {
    let body = serde_json::json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": -32603,
            "message": message.into(),
        },
    });
    body.to_string()
}

/// Run the proxy event loop: read lines from `reader`, forward each to the
/// daemon, write responses to `writer`. The function returns once `reader`
/// reaches EOF (i.e. the MCP client closed stdin).
///
/// # Errors
/// Returns an error if the initial daemon health check fails. After that,
/// per-request errors are reported to the client as JSON-RPC errors and the
/// loop continues — the assumption being that a transient hiccup is better
/// than tearing the whole MCP session down.
pub async fn run_proxy<R, W>(reader: R, mut writer: W, cfg: ProxyConfig) -> Result<()>
where
    R: AsyncBufReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let client = build_http_client(&cfg)?;

    // Fail fast (non-zero exit) if the daemon is not running. This is the
    // single most useful piece of feedback for someone setting up the
    // launchd plist — the alternative ("Claude Desktop says nothing works")
    // is far harder to debug.
    check_daemon_health(&client, &cfg).await.with_context(|| {
        format!(
            "code-grapher daemon is not reachable at {}. \
             Start it with `code-grapher daemon` or check CODE_GRAPHER_URL.",
            cfg.url
        )
    })?;

    let mut lines = reader.lines();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }

        match forward_request(&client, &cfg, &line).await {
            Ok(ForwardOutcome::Response(body)) => {
                write_frame(&mut writer, &body).await?;
            }
            Ok(ForwardOutcome::NoContent) => {
                debug!("daemon returned 204 — notification swallowed");
            }
            Err(err) => {
                let id = extract_request_id(&line);
                if id.is_none() {
                    // It was a notification (or unparseable). No response
                    // to send back; just log and keep going.
                    warn!(error = %err, "failed to forward notification");
                    continue;
                }
                error!(error = %err, "failed to forward request");
                let synth = synth_error_response(id, format!("code-grapher daemon error: {err:#}"));
                write_frame(&mut writer, &synth).await?;
            }
        }
    }

    Ok(())
}

/// Write a single line-delimited JSON frame to the writer.
async fn write_frame<W>(writer: &mut W, body: &str) -> Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    let trimmed = body.trim_end_matches('\n');
    writer.write_all(trimmed.as_bytes()).await?;
    writer.write_all(b"\n").await?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proxy_config_endpoints_strip_trailing_slash() {
        let cfg = ProxyConfig::new("http://localhost:3000/");
        assert_eq!(cfg.mcp_endpoint(), "http://localhost:3000/mcp");
        assert_eq!(cfg.health_endpoint(), "http://localhost:3000/health");
    }

    #[test]
    fn proxy_config_endpoints_handle_no_trailing_slash() {
        let cfg = ProxyConfig::new("http://localhost:3000");
        assert_eq!(cfg.mcp_endpoint(), "http://localhost:3000/mcp");
    }

    #[test]
    fn extract_request_id_pulls_id_from_request() {
        let id = extract_request_id(r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#);
        assert_eq!(id, Some(Value::from(7)));
    }

    #[test]
    fn extract_request_id_returns_none_for_notifications() {
        let id = extract_request_id(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
        assert!(id.is_none());
    }

    #[test]
    fn extract_request_id_returns_none_for_garbage() {
        assert!(extract_request_id("not json").is_none());
    }

    #[test]
    fn synth_error_response_has_correct_shape() {
        let raw = synth_error_response(Some(Value::from(42)), "boom");
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["jsonrpc"], "2.0");
        assert_eq!(parsed["id"], 42);
        assert_eq!(parsed["error"]["code"], -32603);
        assert_eq!(parsed["error"]["message"], "boom");
    }
}
