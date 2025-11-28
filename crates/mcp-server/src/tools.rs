use code_grapher_core::{Embedder, NodeKind, Result, Direction, ProjectRegistry};
use code_grapher_retriever::{GraphEnhancedRetriever, ResultRanker};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::protocol::{ToolDefinition, ToolResult};
use crate::project_manager::ProjectManager;

pub struct ToolRegistry {
    embedder: Arc<dyn Embedder>,
    project_registry: Arc<RwLock<ProjectRegistry>>,
    // Primary multi-project manager
    project_manager: Arc<ProjectManager>,
}

impl ToolRegistry {
    /// Create a new ToolRegistry with multi-project support
    pub fn new(
        embedder: Arc<dyn Embedder>,
        project_manager: Arc<ProjectManager>,
        project_registry: Arc<RwLock<ProjectRegistry>>,
    ) -> Self {
        Self {
            embedder,
            project_registry,
            project_manager,
        }
    }

    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![
            self.list_projects_tool(),
            self.select_project_tool(),
            self.search_code_tool(),
            self.get_definition_tool(),
            self.get_callers_tool(),
            self.get_callees_tool(),
            self.get_related_tool(),
            self.get_file_structure_tool(),
            self.list_symbols_tool(),
        ]
    }

    fn list_projects_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_projects".to_string(),
            description: "List all indexed projects available".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        }
    }

    fn select_project_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "select_project".to_string(),
            description: "Select a project to search in".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project_name": {
                        "type": "string",
                        "description": "Name of the project to select"
                    }
                },
                "required": ["project_name"]
            }),
        }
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
            "list_projects" => self.list_projects(params).await,
            "select_project" => self.select_project(params).await,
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

    async fn list_projects(&self, _params: Value) -> Result<ToolResult> {
        let registry = self.project_registry.read().await;
        let projects = registry.list_all();

        if projects.is_empty() {
            return Ok(ToolResult::success(
                "No projects indexed yet.\n\nIndex a project using: code-grapher index --project /path/to/project".to_string()
            ));
        }

        let mut output = format!("Found {} indexed projects:\n\n", projects.len());

        for (i, project) in projects.iter().enumerate() {
            output.push_str(&format!("{}. {} (ID: {})\n", i + 1, project.name, project.id));

            if !project.aliases.is_empty() {
                output.push_str(&format!("   Aliases: {}\n", project.aliases.join(", ")));
            }

            if let Some(desc) = &project.description {
                output.push_str(&format!("   Description: {}\n", desc));
            }

            output.push_str(&format!("   Languages: {}\n", project.languages.join(", ")));
            output.push_str(&format!("   Nodes indexed: {}\n", project.node_count));
            output.push_str(&format!("   Path: {}\n\n", project.root_path.display()));
        }

        Ok(ToolResult::success(output))
    }

    async fn select_project(&self, params: Value) -> Result<ToolResult> {
        let project_name = params["project_name"]
            .as_str()
            .ok_or_else(|| {
                code_grapher_core::CodeGrapherError::McpError("Missing project_name parameter".to_string())
            })?;

        // Use ProjectManager for selection with fuzzy matching
        match self.project_manager.select_project(project_name).await {
            Ok(project) => {
                let mut output = format!("✓ Selected project: {}\n\n", project.name);
                output.push_str(&format!("ID: {}\n", project.id));
                output.push_str(&format!("Path: {}\n", project.root_path.display()));

                if !project.aliases.is_empty() {
                    output.push_str(&format!("Aliases: {}\n", project.aliases.join(", ")));
                }

                output.push_str(&format!("Languages: {}\n", project.languages.join(", ")));
                output.push_str(&format!("Indexed nodes: {}\n", project.node_count));
                output.push_str(&format!("Edges: {}\n", project.edge_count));

                if let Some(desc) = &project.description {
                    output.push_str(&format!("\nDescription: {}\n", desc));
                }

                output.push_str("\nAll search operations will now use this project's index.\n");

                Ok(ToolResult::success(output))
            }
            Err(e) => {
                let registry = self.project_registry.read().await;
                let available = registry.list_all();
                let mut output = format!("✗ Could not select project: {}\n\n", e);
                output.push_str("Available projects:\n");
                for project in available {
                    output.push_str(&format!("  - {} (aliases: {})\n",
                        project.name,
                        if project.aliases.is_empty() { "none".to_string() } else { project.aliases.join(", ") }
                    ));
                }
                Ok(ToolResult::error(output))
            }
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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let vector_store = loaded_project.vector_store.read().await;
        let graph_store = loaded_project.graph_store.read().await;

        let retriever = GraphEnhancedRetriever::new(
            self.embedder.as_ref(),
            &*vector_store,
            &*graph_store,
        );

        let mut results = retriever.retrieve(query, k).await?;

        // Apply filter if specified
        if let Some(kind) = filter_kind {
            results = ResultRanker::filter_by_kind(&results, kind);
        }

        // Format results
        let mut output = format!("🔍 Searching in project: {}\n", loaded_project.info.name);
        output.push_str(&format!("Found {} results for \"{}\":\n\n", results.len(), query));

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

            // Detect language from file extension
            let lang = detect_language_from_path(&result.node.file_path);

            output.push_str(&format!("   ```{}\n", lang));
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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let graph_store = loaded_project.graph_store.read().await;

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

        let mut output = format!("📖 Definition of {} (in project: {})\n\n", node.qualified_name, loaded_project.info.name);
        output.push_str(&format!("File: {}:{}\n", node.file_path.display(), node.span.start_line));
        output.push_str(&format!("Type: {}\n\n", node.kind.as_str()));

        if let Some(ref docstring) = node.docstring {
            output.push_str(&format!("Docstring:\n{}\n\n", docstring));
        }

        // Detect language
        let lang = detect_language_from_path(&node.file_path);

        output.push_str(&format!("Source:\n```{}\n", lang));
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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let graph_store = loaded_project.graph_store.read().await;
        let vector_store = loaded_project.vector_store.read().await;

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

        let mut output = format!("📞 Callers of {} in project: {}\n", node.qualified_name, loaded_project.info.name);
        output.push_str(&format!("Found {} callers:\n\n", caller_ids.len()));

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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let graph_store = loaded_project.graph_store.read().await;
        let vector_store = loaded_project.vector_store.read().await;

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

        let mut output = format!("📤 Callees of {} in project: {}\n", node.qualified_name, loaded_project.info.name);
        output.push_str(&format!("Found {} callees:\n\n", callee_ids.len()));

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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let graph_store = loaded_project.graph_store.read().await;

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

        let mut output = format!("🔗 Related symbols for {} in project: {} (depth {})\n\n", node.qualified_name, loaded_project.info.name, depth);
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
                let lang = detect_language_from_path(&n.file_path);
                output.push_str(&format!("   ```{}\n", lang));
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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let graph_store = loaded_project.graph_store.read().await;

        // Get all nodes from the file
        let file_path = std::path::Path::new(path);
        let node_ids = graph_store.nodes_by_file(file_path);

        let mut nodes: Vec<_> = node_ids
            .iter()
            .filter_map(|id| graph_store.get_node(*id).ok().flatten())
            .collect();

        // Sort by line number
        nodes.sort_by_key(|n| n.span.start_line);

        let mut output = format!("📄 Structure of {} in project: {}\n\n", path, loaded_project.info.name);

        for node in nodes {
            let indent = match node.kind {
                NodeKind::Module => "",
                NodeKind::Class { .. } => "  ",
                NodeKind::Function { .. } | NodeKind::Method { .. } => "    ",
                NodeKind::Documentation { .. } => "",
            };

            output.push_str(&format!(
                "{}{} {} (line {})\n",
                indent,
                node.kind.as_str(),
                node.name,
                node.span.start_line
            ));

            if include_source {
                let lang = detect_language_from_path(&node.file_path);
                output.push_str(&format!("{}```{}\n", indent, lang));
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

        // Get current project from ProjectManager
        let loaded_project = self.project_manager.get_current_loaded().await
            .map_err(|_| code_grapher_core::CodeGrapherError::NoProjectSelected)?;

        let graph_store = loaded_project.graph_store.read().await;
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

        let mut output = format!("📚 Symbols in project: {}\n", loaded_project.info.name);
        output.push_str(&format!("Found {} symbols:\n\n", nodes.len()));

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

/// Helper function to detect language from file extension
fn detect_language_from_path(file_path: &std::path::Path) -> &'static str {
    match file_path.extension().and_then(|s| s.to_str()) {
        Some("rs") => "rust",
        Some("py") => "python",
        Some("js") => "javascript",
        Some("ts") => "typescript",
        Some("jsx") => "javascript",
        Some("tsx") => "typescript",
        Some("go") => "go",
        Some("java") => "java",
        Some("cpp") | Some("cc") | Some("cxx") => "cpp",
        Some("c") => "c",
        Some("h") | Some("hpp") => "cpp",
        _ => "",
    }
}
