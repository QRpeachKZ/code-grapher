use code_grapher_core::{Embedder, GraphStore, NodeKind, Result, VectorStore, Direction};
use code_grapher_retriever::{GraphEnhancedRetriever, ResultRanker, SemanticSearch};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::protocol::{ToolDefinition, ToolResult};

pub struct ToolRegistry {
    embedder: Arc<dyn Embedder>,
    vector_store: Arc<RwLock<dyn VectorStore>>,
    graph_store: Arc<RwLock<dyn GraphStore>>,
}

impl ToolRegistry {
    pub fn new(
        embedder: Arc<dyn Embedder>,
        vector_store: Arc<RwLock<dyn VectorStore>>,
        graph_store: Arc<RwLock<dyn GraphStore>>,
    ) -> Self {
        Self {
            embedder,
            vector_store,
            graph_store,
        }
    }

    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![
            self.search_code_tool(),
            self.get_definition_tool(),
            self.get_callers_tool(),
            self.get_callees_tool(),
            self.get_related_tool(),
            self.get_file_structure_tool(),
            self.list_symbols_tool(),
        ]
    }

    fn search_code_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "search_code".to_string(),
            description: "Search for code snippets semantically similar to the query".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language description of what you're looking for"
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 5, max: 20)",
                        "default": 5
                    },
                    "filter_kind": {
                        "type": "string",
                        "enum": ["module", "class", "function", "method"],
                        "description": "Filter results by node type"
                    }
                },
                "required": ["query"]
            }),
        }
    }

    fn get_definition_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_definition".to_string(),
            description: "Get the complete source code definition of a symbol (function, class, method)".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Symbol name or qualified name (e.g., 'MyClass' or 'mypackage.module.MyClass')"
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_callers_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_callers".to_string(),
            description: "Find all functions/methods that call the specified symbol".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Symbol name to find callers for"
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_callees_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_callees".to_string(),
            description: "Find all functions/methods called by the specified symbol".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string"
                    },
                    "max_results": {
                        "type": "integer",
                        "default": 10
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_related_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_related".to_string(),
            description: "Get the dependency graph around a symbol (callers, callees, parent class/module)".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string"
                    },
                    "depth": {
                        "type": "integer",
                        "description": "How many levels deep to traverse (default: 1, max: 3)",
                        "default": 1
                    },
                    "include_source": {
                        "type": "boolean",
                        "description": "Include full source code for each node",
                        "default": false
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_file_structure_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_file_structure".to_string(),
            description: "Get an outline of classes, functions, and methods in a file".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the file from project root"
                    },
                    "include_source": {
                        "type": "boolean",
                        "default": false
                    }
                },
                "required": ["path"]
            }),
        }
    }

    fn list_symbols_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_symbols".to_string(),
            description: "List all symbols (classes, functions) in the project".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["module", "class", "function", "method"]
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Filter by name pattern (glob-style: *Service, test_*)"
                    },
                    "limit": {
                        "type": "integer",
                        "default": 50
                    }
                }
            }),
        }
    }

    pub async fn execute_tool(&self, name: &str, params: Value) -> Result<ToolResult> {
        match name {
            "search_code" => self.search_code(params).await,
            "get_definition" => self.get_definition(params).await,
            "get_callers" => self.get_callers(params).await,
            "get_callees" => self.get_callees(params).await,
            "get_related" => self.get_related(params).await,
            "get_file_structure" => self.get_file_structure(params).await,
            "list_symbols" => self.list_symbols(params).await,
            _ => Ok(ToolResult::error(format!("Unknown tool: {}", name))),
        }
    }

    async fn search_code(&self, params: Value) -> Result<ToolResult> {
        let query = params["query"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing query parameter".to_string())
            })?;

        let k = params["k"].as_u64().unwrap_or(5) as usize;
        let filter_kind = params["filter_kind"].as_str();

        let vector_store = self.vector_store.read().await;
        let graph_store = self.graph_store.read().await;

        let retriever = GraphEnhancedRetriever::new(
            self.embedder.as_ref(),
            vector_store.as_ref(),
            graph_store.as_ref(),
        );

        let mut results = retriever.retrieve(query, k).await?;

        // Apply filter if specified
        if let Some(kind) = filter_kind {
            results = ResultRanker::filter_by_kind(&results, kind);
        }

        // Format results
        let mut output = format!("Found {} results for \"{}\":\n\n", results.len(), query);

        for (i, result) in results.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} ({}) - {}:{}\n",
                i + 1,
                result.node.qualified_name,
                result.node.kind.as_str(),
                result.node.file_path.display(),
                result.node.span.start_line
            ));
            output.push_str(&format!("   Score: {:.3}\n", result.score));
            output.push_str("   ```python\n");
            output.push_str(&format!("   {}\n", result.node.source_code.replace('\n', "\n   ")));
            output.push_str("   ```\n\n");
        }

        Ok(ToolResult::success(output))
    }

    async fn get_definition(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
            })?;

        let graph_store = self.graph_store.read().await;

        // Find node by name or qualified name
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::SymbolNotFound {
                    symbol: symbol.to_string(),
                }
            })?;

        let mut output = format!("Definition of {}:\n\n", node.qualified_name);
        output.push_str(&format!("File: {}:{}\n", node.file_path.display(), node.span.start_line));
        output.push_str(&format!("Type: {}\n\n", node.kind.as_str()));

        if let Some(ref docstring) = node.docstring {
            output.push_str(&format!("Docstring:\n{}\n\n", docstring));
        }

        output.push_str("Source:\n```python\n");
        output.push_str(&node.source_code);
        output.push_str("\n```\n");

        Ok(ToolResult::success(output))
    }

    async fn get_callers(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
            })?;

        let max_results = params["max_results"].as_u64().unwrap_or(10) as usize;

        let graph_store = self.graph_store.read().await;
        let vector_store = self.vector_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::SymbolNotFound {
                    symbol: symbol.to_string(),
                }
            })?;

        // Get callers (incoming Calls edges)
        let caller_ids = graph_store.neighbors(
            node.id,
            Direction::Incoming,
            Some(code_grapher_core::EdgeKind::Calls),
        );

        let mut output = format!("Callers of {} ({} found):\n\n", node.qualified_name, caller_ids.len());

        for (i, caller_id) in caller_ids.iter().take(max_results).enumerate() {
            if let Some(caller) = vector_store.get(*caller_id).await? {
                output.push_str(&format!(
                    "{}. {} - {}:{}\n",
                    i + 1,
                    caller.qualified_name,
                    caller.file_path.display(),
                    caller.span.start_line
                ));
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn get_callees(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
            })?;

        let max_results = params["max_results"].as_u64().unwrap_or(10) as usize;

        let graph_store = self.graph_store.read().await;
        let vector_store = self.vector_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::SymbolNotFound {
                    symbol: symbol.to_string(),
                }
            })?;

        // Get callees (outgoing Calls edges)
        let callee_ids = graph_store.neighbors(
            node.id,
            Direction::Outgoing,
            Some(code_grapher_core::EdgeKind::Calls),
        );

        let mut output = format!("Callees of {} ({} found):\n\n", node.qualified_name, callee_ids.len());

        for (i, callee_id) in callee_ids.iter().take(max_results).enumerate() {
            if let Some(callee) = vector_store.get(*callee_id).await? {
                output.push_str(&format!(
                    "{}. {} - {}:{}\n",
                    i + 1,
                    callee.qualified_name,
                    callee.file_path.display(),
                    callee.span.start_line
                ));
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn get_related(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
            })?;

        let depth = params["depth"].as_u64().unwrap_or(1) as usize;
        let include_source = params["include_source"].as_bool().unwrap_or(false);

        let graph_store = self.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::SymbolNotFound {
                    symbol: symbol.to_string(),
                }
            })?;

        // Get subgraph
        let subgraph = graph_store.traverse(node.id, depth.min(3), Direction::Both);

        let mut output = format!("Related symbols for {} (depth {}):\n\n", node.qualified_name, depth);
        output.push_str(&format!("Found {} nodes and {} edges\n\n", subgraph.nodes.len(), subgraph.edges.len()));

        output.push_str("Nodes:\n");
        for (i, n) in subgraph.nodes.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} ({}) - {}:{}\n",
                i + 1,
                n.qualified_name,
                n.kind.as_str(),
                n.file_path.display(),
                n.span.start_line
            ));

            if include_source {
                output.push_str("   ```python\n");
                output.push_str(&format!("   {}\n", n.source_code.replace('\n', "\n   ")));
                output.push_str("   ```\n");
            }
        }

        output.push_str("\nEdges:\n");
        for (i, edge) in subgraph.edges.iter().enumerate() {
            let from = subgraph.nodes.iter().find(|n| n.id == edge.from_id);
            let to = subgraph.nodes.iter().find(|n| n.id == edge.to_id);

            if let (Some(from), Some(to)) = (from, to) {
                output.push_str(&format!(
                    "{}. {} {} {}\n",
                    i + 1,
                    from.name,
                    edge.kind.as_str(),
                    to.name
                ));
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn get_file_structure(&self, params: Value) -> Result<ToolResult> {
        let path = params["path"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing path parameter".to_string())
            })?;

        let include_source = params["include_source"].as_bool().unwrap_or(false);

        let graph_store = self.graph_store.read().await;

        // Get all nodes from the file
        let file_path = std::path::Path::new(path);
        let node_ids = graph_store.nodes_by_file(file_path);

        let mut nodes: Vec<_> = node_ids
            .iter()
            .filter_map(|id| graph_store.get_node(*id).ok().flatten())
            .collect();

        // Sort by line number
        nodes.sort_by_key(|n| n.span.start_line);

        let mut output = format!("Structure of {}:\n\n", path);

        for node in nodes {
            let indent = match node.kind {
                NodeKind::Module => "",
                NodeKind::Class { .. } => "  ",
                NodeKind::Function { .. } | NodeKind::Method { .. } => "    ",
            };

            output.push_str(&format!(
                "{}{} {} (line {})\n",
                indent,
                node.kind.as_str(),
                node.name,
                node.span.start_line
            ));

            if include_source {
                output.push_str(&format!("{}```python\n", indent));
                output.push_str(&format!("{}{}\n", indent, node.source_code.replace('\n', &format!("\n{}", indent))));
                output.push_str(&format!("{}```\n", indent));
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn list_symbols(&self, params: Value) -> Result<ToolResult> {
        let kind_filter = params["kind"].as_str();
        let pattern = params["pattern"].as_str();
        let limit = params["limit"].as_u64().unwrap_or(50) as usize;

        let graph_store = self.graph_store.read().await;
        let mut nodes = graph_store.all_nodes();

        // Apply filters
        if let Some(kind) = kind_filter {
            nodes.retain(|n| n.kind.as_str() == kind);
        }

        if let Some(pat) = pattern {
            let pattern_lower = pat.to_lowercase().replace('*', "");
            nodes.retain(|n| {
                let name_lower = n.name.to_lowercase();
                if pat.starts_with('*') && pat.ends_with('*') {
                    name_lower.contains(&pattern_lower)
                } else if pat.starts_with('*') {
                    name_lower.ends_with(&pattern_lower)
                } else if pat.ends_with('*') {
                    name_lower.starts_with(&pattern_lower)
                } else {
                    name_lower == pattern_lower
                }
            });
        }

        nodes.truncate(limit);

        let mut output = format!("Found {} symbols:\n\n", nodes.len());

        for (i, node) in nodes.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} ({}) - {}:{}\n",
                i + 1,
                node.qualified_name,
                node.kind.as_str(),
                node.file_path.display(),
                node.span.start_line
            ));
        }

        Ok(ToolResult::success(output))
    }
}
