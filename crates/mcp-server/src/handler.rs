//! Shared MCP request handler trait for reusing logic between stdio and HTTP transports.

use crate::protocol::{JsonRpcRequest, JsonRpcResponse};
use serde_json::Value;
use tracing::info;

/// Shared trait for MCP request handlers.
///
/// This trait allows reusing the same request handling logic for both
/// stdio and HTTP transports.
pub trait McpRequestHandler: Send + Sync {
    /// Handle an incoming JSON-RPC request.
    async fn handle_request(&self, request: JsonRpcRequest) -> JsonRpcResponse;

    /// Handle the initialize handshake.
    fn handle_initialize(&self, id: Option<Value>) -> JsonRpcResponse;

    /// Handle the tools/list request.
    fn handle_list_tools(&self, id: Option<Value>) -> JsonRpcResponse;

    /// Handle the tools/call request.
    async fn handle_call_tool(
        &self,
        id: Option<Value>,
        params: Option<Value>,
    ) -> JsonRpcResponse;
}

/// Utility function to route requests to the appropriate handler.
pub async fn route_request<H: McpRequestHandler + ?Sized>(
    handler: &H,
    request: JsonRpcRequest,
) -> JsonRpcResponse {
    match request.method.as_str() {
        "initialize" => handler.handle_initialize(request.id),
        "tools/list" => handler.handle_list_tools(request.id),
        "tools/call" => handler.handle_call_tool(request.id, request.params).await,
        _ => JsonRpcResponse::error(
            request.id,
            -32601,
            format!("Method not found: {}", request.method),
        ),
    }
}

/// Check if a request is a notification (no id field) or a request (has id field).
///
/// Returns `true` if the request is a notification, `false` if it's a request.
pub fn is_notification(request: &JsonRpcRequest) -> bool {
    request.id.is_none()
}

/// Log and handle a notification.
pub fn handle_notification(method: &str) {
    match method {
        "notifications/initialized" => {
            info!("Client initialized successfully");
        }
        _ => {
            info!("Unknown notification: {}", method);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_notification() {
        let request = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: Some(Value::Number(1.into())),
            method: "tools/list".to_string(),
            params: None,
        };
        assert!(!is_notification(&request));

        let notification = JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: None,
            method: "notifications/initialized".to_string(),
            params: None,
        };
        assert!(is_notification(&notification));
    }
}
