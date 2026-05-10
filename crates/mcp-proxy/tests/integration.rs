//! Integration tests for `code-grapher-mcp-proxy`.
//!
//! These tests stand up a real HTTP server (via `wiremock` for the unit-ish
//! tests and a hand-rolled `axum` server for the end-to-end test) and drive
//! the proxy against it through `run_proxy`.

use std::time::Duration;

use code_grapher_mcp_proxy::{
    build_http_client, check_daemon_health, forward_request, run_proxy, ForwardOutcome, ProxyConfig,
};
use serde_json::{json, Value};
use tokio::io::BufReader;
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn cfg(url: String) -> ProxyConfig {
    ProxyConfig {
        url,
        request_timeout: Duration::from_secs(2),
        connect_timeout: Duration::from_secs(1),
    }
}

#[tokio::test]
async fn health_check_succeeds_when_daemon_is_healthy() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let cfg = cfg(server.uri());
    let client = build_http_client(&cfg).unwrap();
    check_daemon_health(&client, &cfg).await.expect("health ok");
}

#[tokio::test]
async fn health_check_fails_on_non_2xx() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(503))
        .mount(&server)
        .await;

    let cfg = cfg(server.uri());
    let client = build_http_client(&cfg).unwrap();
    let err = check_daemon_health(&client, &cfg)
        .await
        .expect_err("expected failure");
    assert!(format!("{err:#}").contains("503"));
}

#[tokio::test]
async fn forward_request_returns_body_for_2xx() {
    let server = MockServer::start().await;
    let body = json!({"jsonrpc":"2.0","id":1,"result":{"tools":[]}});
    Mock::given(method("POST"))
        .and(path("/mcp"))
        .and(header("content-type", "application/json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body.clone()))
        .mount(&server)
        .await;

    let cfg = cfg(server.uri());
    let client = build_http_client(&cfg).unwrap();
    let req = json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}).to_string();
    let outcome = forward_request(&client, &cfg, &req).await.unwrap();
    match outcome {
        ForwardOutcome::Response(resp) => {
            let parsed: Value = serde_json::from_str(&resp).unwrap();
            assert_eq!(parsed, body);
        }
        ForwardOutcome::NoContent => panic!("expected response, got 204"),
    }
}

#[tokio::test]
async fn forward_request_returns_no_content_for_204() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/mcp"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;

    let cfg = cfg(server.uri());
    let client = build_http_client(&cfg).unwrap();
    let req = json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string();
    let outcome = forward_request(&client, &cfg, &req).await.unwrap();
    matches!(outcome, ForwardOutcome::NoContent);
}

#[tokio::test]
async fn run_proxy_fails_when_daemon_unreachable() {
    // Use a port we're confident nothing is listening on. ProxyConfig with a
    // 1s connect timeout keeps the test fast.
    let cfg = cfg("http://127.0.0.1:1".to_string());
    let stdin: &[u8] = b"";
    let mut stdout = Vec::new();
    let err = run_proxy(BufReader::new(stdin), &mut stdout, cfg)
        .await
        .expect_err("expected unreachable daemon to fail");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("daemon is not reachable"),
        "unexpected error: {msg}"
    );
}

/// End-to-end: drive `run_proxy` against a real `axum` server that mimics
/// the daemon answering one `list_symbols` MCP call.
#[tokio::test]
async fn end_to_end_list_symbols_through_proxy() {
    use axum::extract::Json as AxumJson;
    use axum::http::StatusCode as AxumStatus;
    use axum::routing::{get, post};
    use axum::Router;

    async fn health() -> AxumStatus {
        AxumStatus::OK
    }

    async fn mcp(AxumJson(req): AxumJson<Value>) -> AxumJson<Value> {
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let result = match method {
            "tools/call" => {
                let name = req
                    .get("params")
                    .and_then(|p| p.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                assert_eq!(name, "list_symbols", "unexpected tool: {name}");
                json!({
                    "content": [{"type": "text", "text": "main, parse_args, run"}]
                })
            }
            other => panic!("unexpected method: {other}"),
        };
        AxumJson(json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result,
        }))
    }

    let app = Router::new()
        .route("/health", get(health))
        .route("/mcp", post(mcp));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // Construct a stdin frame that calls the `list_symbols` tool, plus an
    // `initialized` notification we expect the proxy to swallow silently.
    let request = json!({
        "jsonrpc": "2.0",
        "id": 17,
        "method": "tools/call",
        "params": {"name": "list_symbols", "arguments": {}}
    });
    let notification = json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    });
    let stdin_buf = format!("{notification}\n{request}\n");

    let mut stdout = Vec::<u8>::new();
    let cfg = cfg(format!("http://{addr}"));
    run_proxy(BufReader::new(stdin_buf.as_bytes()), &mut stdout, cfg)
        .await
        .expect("proxy run ok");

    // Exactly one response line — for the request, not the notification.
    let output = String::from_utf8(stdout).unwrap();
    let lines: Vec<&str> = output.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), 1, "got: {output:?}");
    let parsed: Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(parsed["jsonrpc"], "2.0");
    assert_eq!(parsed["id"], 17);
    assert_eq!(
        parsed["result"]["content"][0]["text"],
        "main, parse_args, run"
    );
}

#[tokio::test]
async fn run_proxy_synthesizes_error_when_daemon_returns_500_mid_session() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/health"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/mcp"))
        .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
        .mount(&server)
        .await;

    let request = json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "list_symbols"}
    });
    let stdin_buf = format!("{request}\n");
    let mut stdout = Vec::<u8>::new();

    run_proxy(
        BufReader::new(stdin_buf.as_bytes()),
        &mut stdout,
        cfg(server.uri()),
    )
    .await
    .expect("proxy keeps running through transient errors");

    let output = String::from_utf8(stdout).unwrap();
    let parsed: Value = serde_json::from_str(output.lines().next().unwrap()).unwrap();
    assert_eq!(parsed["id"], 9);
    assert_eq!(parsed["error"]["code"], -32603);
    let msg = parsed["error"]["message"].as_str().unwrap();
    assert!(msg.contains("500"), "unexpected message: {msg}");
}
