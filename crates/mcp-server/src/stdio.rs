use crate::protocol::{JsonRpcRequest, JsonRpcResponse, ToolResult};
use crate::tools::ToolRegistry;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::sync::Arc;
use tracing::{error, info};

pub struct StdioServer {
    tool_registry: Arc<ToolRegistry>,
    /// When false (default), only minimal tools are exposed (list_tools, get_status).
    /// When true, all tools (17+) are exposed for backward compatibility.
    legacy_mode: bool,
}

impl StdioServer {
    pub fn new(tool_registry: Arc<ToolRegistry>, legacy_mode: bool) -> Self {
        Self {
            tool_registry,
            legacy_mode,
        }
    }

    pub async fn run(&self) -> io::Result<()> {
        info!("MCP stdio server started");

        let stdin = io::stdin();
        let mut stdout = io::stdout();

        for line in stdin.lock().lines() {
            let line = line?;

            if line.trim().is_empty() {
                continue;
            }

            let request: JsonRpcRequest = match serde_json::from_str(&line) {
                Ok(req) => req,
                Err(e) => {
                    error!("Failed to parse request: {}", e);
                    let error_response =
                        JsonRpcResponse::error(None, -32700, format!("Parse error: {}", e));
                    writeln!(stdout, "{}", serde_json::to_string(&error_response)?)?;
                    stdout.flush()?;
                    continue;
                }
            };

            // Check if this is a notification (no id field) or a request (has id)
            if request.id.is_none() {
                // This is a notification - handle it but don't send a response
                info!("Received notification: {}", request.method);
                match request.method.as_str() {
                    "notifications/initialized" => {
                        info!("Client initialized successfully");
                    }
                    _ => {
                        info!("Unknown notification: {}", request.method);
                    }
                }
                continue;
            }

            // This is a request - handle it and send a response
            let response = self.handle_request(request).await;

            let response_json = serde_json::to_string(&response)?;
            writeln!(stdout, "{}", response_json)?;
            stdout.flush()?;
        }

        Ok(())
    }

    async fn handle_request(&self, request: JsonRpcRequest) -> JsonRpcResponse {
        match request.method.as_str() {
            "initialize" => self.handle_initialize(request.id),
            "tools/list" => self.handle_list_tools(request.id),
            "tools/call" => self.handle_call_tool(request.id, request.params).await,
            _ => JsonRpcResponse::error(
                request.id,
                -32601,
                format!("Method not found: {}", request.method),
            ),
        }
    }

    fn handle_initialize(&self, id: Option<Value>) -> JsonRpcResponse {
        let result = json!({
            "protocolVersion": "2024-11-05",
            "serverInfo": {
                "name": "code-grapher",
                "version": "0.1.0"
            },
            "capabilities": {
                "tools": {}
            }
        });

        JsonRpcResponse::success(id, result)
    }

    fn handle_list_tools(&self, id: Option<Value>) -> JsonRpcResponse {
        let tools = if self.legacy_mode {
            // Legacy mode: return all tools (17+)
            self.tool_registry.list_tools()
        } else {
            // Default mode: return minimal toolset (list_tools, get_status)
            self.tool_registry.metadata_registry().get_initial_tools()
        };

        let result = json!({
            "tools": tools
        });

        JsonRpcResponse::success(id, result)
    }

    async fn handle_call_tool(&self, id: Option<Value>, params: Option<Value>) -> JsonRpcResponse {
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
                let result = json!(tool_result);
                JsonRpcResponse::success(id, result)
            }
            Err(e) => {
                let error_result = ToolResult::error(format!("Tool execution failed: {}", e));
                let result = json!(error_result);
                JsonRpcResponse::success(id, result)
            }
        }
    }
}
