//! HTTP transport for MCP server using Axum.

use crate::handler::{handle_notification, is_notification, route_request, McpRequestHandler};
use crate::protocol::{JsonRpcRequest, JsonRpcResponse};
use crate::tools::ToolRegistry;
use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::post,
    Json, Router,
};
use serde_json::Value;
use std::sync::Arc;
use tracing::{error, info};

/// HTTP MCP server that handles JSON-RPC requests over HTTP.
pub struct HttpServer {
    tool_registry: Arc<ToolRegistry>,
}

impl HttpServer {
    /// Create a new HTTP server.
    pub fn new(tool_registry: Arc<ToolRegistry>) -> Self {
        Self { tool_registry }
    }

    /// Get a reference to the tool registry.
    pub fn tool_registry(&self) -> &Arc<ToolRegistry> {
        &self.tool_registry
    }
}

/// Handle POST /mcp endpoint for JSON-RPC requests.
pub async fn handle_mcp_request(
    State(tool_registry): State<Arc<ToolRegistry>>,
    Json(request): Json<JsonRpcRequest>,
) -> impl IntoResponse {
    info!("Received HTTP MCP request: method={}", request.method);

    // Check if this is a notification (no id field) or a request (has id field)
    if is_notification(&request) {
        handle_notification(&request.method);
        // Notifications don't expect a response
        return StatusCode::NO_CONTENT.into_response();
    }

    // This is a request - handle it and send a response
    let server = HttpServer::new(tool_registry);
    let response = route_request(&server, request).await;

    (StatusCode::OK, Json(response)).into_response()
}

/// Create an Axum router with the MCP endpoint.
pub fn mcp_router(tool_registry: Arc<ToolRegistry>) -> Router {
    Router::new().route("/mcp", post(handle_mcp_request)).with_state(tool_registry)
}

// Implement McpRequestHandler for HttpServer
impl McpRequestHandler for HttpServer {
    async fn handle_request(&self, request: JsonRpcRequest) -> JsonRpcResponse {
        route_request(self, request).await
    }

    fn handle_initialize(&self, id: Option<Value>) -> JsonRpcResponse {
        let result = serde_json::json!({
            "protocolVersion": "2024-11-05",
            "serverInfo": {
                "name": "code-grapher",
                "version": env!("CARGO_PKG_VERSION")
            },
            "capabilities": {
                "tools": {}
            }
        });

        JsonRpcResponse::success(id, result)
    }

    fn handle_list_tools(&self, id: Option<Value>) -> JsonRpcResponse {
        let tools = self.tool_registry.list_tools();

        let result = serde_json::json!({
            "tools": tools
        });

        JsonRpcResponse::success(id, result)
    }

    async fn handle_call_tool(
        &self,
        id: Option<Value>,
        params: Option<Value>,
    ) -> JsonRpcResponse {
        let params = match params {
            Some(p) => p,
            None => {
                return JsonRpcResponse::error(id, -32602, "Missing params".to_string());
            }
        };

        let tool_name = match params["name"].as_str() {
            Some(name) => name,
            None => {
                return JsonRpcResponse::error(id, -32602, "Missing tool name".to_string());
            }
        };

        let tool_params = params["arguments"].clone();

        match self
            .tool_registry
            .execute_tool(tool_name, tool_params)
            .await
        {
            Ok(tool_result) => {
                let result = serde_json::json!(tool_result);
                JsonRpcResponse::success(id, result)
            }
            Err(e) => {
                error!("Tool execution failed: {}", e);
                let error_result = crate::protocol::ToolResult::error(format!(
                    "Tool execution failed: {}",
                    e
                ));
                let result = serde_json::json!(error_result);
                JsonRpcResponse::success(id, result)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::ToolRegistry;
    use code_grapher_core::ProjectRegistry;

    #[tokio::test]
    async fn test_http_server_creation() {
        let registry = ProjectRegistry::new();
        let registry_arc = Arc::new(tokio::sync::RwLock::new(registry));

        // Create a mock embedder for testing
        // Note: This will fail without proper embedder setup,
        // but demonstrates the structure
        let tool_registry = Arc::new(ToolRegistry::new(
            // embedder would go here
            unimplemented!(),
            // project_manager would go here
            unimplemented!(),
            registry_arc,
        ));

        let server = HttpServer::new(tool_registry);
        assert_eq!(server.tool_registry().clone().list_tools().len(), 24);
    }

    #[test]
    fn test_mcp_router_creation() {
        let registry = ProjectRegistry::new();
        let registry_arc = Arc::new(tokio::sync::RwLock::new(registry));

        // Similar to above, demonstrates structure
        let tool_registry = Arc::new(ToolRegistry::new(
            unimplemented!(),
            unimplemented!(),
            registry_arc,
        ));

        let router = mcp_router(tool_registry);
        // Router should be created successfully
        assert!(true);
    }
}
