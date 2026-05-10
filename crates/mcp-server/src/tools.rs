use code_grapher_core::{
    BranchTag, CodeGrapherError, DependencyInfo, Direction, Embedder, NodeKind, ProjectRegistry,
    Result, UsageType,
};
use code_grapher_retriever::{
    GraphEnhancedRetriever, HybridSearch, RerankDecision, RetrievalFeedback, SimplePipeline,
};
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::debug;
use uuid::Uuid;

use crate::call_graph::{CallDirection, CallGraphVisualizer, GraphStyle};
use crate::dead_code::DeadCodeDetector;
use crate::integration_tools::IntegrationToolRegistry;
use crate::project_manager::ProjectManager;
use crate::protocol::{ToolDefinition, ToolResult};
use crate::remote_tools::{is_remote_tool, RemoteToolRegistry};
use crate::search_formatter::{auto_select_format, SearchFormatter, SearchParams};
use crate::serialization;
use crate::similarity::{SimilarityDetector, SimilarityThreshold};
use crate::tool_filtering::{ListToolsParams, ToolMetadataRegistry};
use crate::toon_format::{self, OutputFormat, RelationRow};

pub struct ToolRegistry {
    embedder: Arc<dyn Embedder>,
    project_registry: Arc<RwLock<ProjectRegistry>>,
    // Primary multi-project manager
    project_manager: Arc<ProjectManager>,
    // Optional integration tools (for HTTP integration detection)
    integration_tools: Option<IntegrationToolRegistry>,
    // Optional remote tools (for Git provider operations)
    remote_tools: Option<RemoteToolRegistry>,
    // Tool metadata for filtering and discovery
    metadata_registry: ToolMetadataRegistry,
}

impl ToolRegistry {
    /// Create a new ToolRegistry with multi-project support
    pub fn new(
        embedder: Arc<dyn Embedder>,
        project_manager: Arc<ProjectManager>,
        project_registry: Arc<RwLock<ProjectRegistry>>,
    ) -> Self {
        // Try to create remote tools registry with default config
        let remote_tools = RemoteToolRegistry::with_default_config().ok();

        Self {
            embedder,
            project_registry,
            project_manager,
            integration_tools: None,
            remote_tools,
            metadata_registry: ToolMetadataRegistry::new(),
        }
    }

    /// Create ToolRegistry with HTTP integration tools enabled.
    ///
    /// # Arguments
    ///
    /// * `embedder` - Embedding model
    /// * `project_manager` - Project manager
    /// * `project_registry` - Project registry
    /// * `data_dir` - Global data directory for integration store
    pub async fn with_integration_tools(
        embedder: Arc<dyn Embedder>,
        project_manager: Arc<ProjectManager>,
        project_registry: Arc<RwLock<ProjectRegistry>>,
        data_dir: PathBuf,
    ) -> Result<Self> {
        let integration_tools =
            IntegrationToolRegistry::from_data_dir(data_dir, Arc::clone(&project_registry)).await?;

        // Try to create remote tools registry with default config
        let remote_tools = RemoteToolRegistry::with_default_config().ok();

        Ok(Self {
            embedder,
            project_registry,
            project_manager,
            integration_tools: Some(integration_tools),
            remote_tools,
            metadata_registry: ToolMetadataRegistry::new(),
        })
    }

    /// Create ToolRegistry with a pre-configured IntegrationToolRegistry.
    pub fn with_integration_registry(
        embedder: Arc<dyn Embedder>,
        project_manager: Arc<ProjectManager>,
        project_registry: Arc<RwLock<ProjectRegistry>>,
        integration_tools: IntegrationToolRegistry,
    ) -> Self {
        // Try to create remote tools registry with default config
        let remote_tools = RemoteToolRegistry::with_default_config().ok();

        Self {
            embedder,
            project_registry,
            project_manager,
            integration_tools: Some(integration_tools),
            remote_tools,
            metadata_registry: ToolMetadataRegistry::new(),
        }
    }

    /// Get the current loaded project or return a helpful ToolResult error.
    ///
    /// Instead of returning a cryptic error, this provides guidance on:
    /// - How to index a project
    /// - How to select from available projects
    async fn require_project(
        &self,
    ) -> std::result::Result<crate::project_manager::LoadedProject, ToolResult> {
        match self.project_manager.get_current_loaded().await {
            Ok(project) => Ok(project),
            Err(_) => {
                // Build a helpful error message
                let registry = self.project_registry.read().await;
                let projects = registry.list_all();

                let mut msg = String::from("⚠️ No project selected.\n\n");

                if projects.is_empty() {
                    msg.push_str("No projects have been indexed yet.\n\n");
                    msg.push_str("To index the current directory:\n");
                    msg.push_str("  code-grapher index\n\n");
                    msg.push_str("Or index a specific path:\n");
                    msg.push_str("  code-grapher index --project /path/to/project\n");
                } else {
                    msg.push_str("Available projects:\n");
                    for project in projects.iter().take(5) {
                        msg.push_str(&format!(
                            "  • {} ({} nodes)\n",
                            project.name, project.node_count
                        ));
                    }
                    if projects.len() > 5 {
                        msg.push_str(&format!("  ... and {} more\n", projects.len() - 5));
                    }
                    msg.push_str("\nTo select a project, use:\n");
                    msg.push_str("  select_project({\"project_name\": \"<name>\"})\n");
                }

                Err(ToolResult::error(msg))
            }
        }
    }

    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        let mut tools = vec![
            self.list_tools_tool(), // New: Tool discovery meta-tool
            self.get_status_tool(),
            self.list_projects_tool(),
            self.select_project_tool(),
            self.search_code_tool(),
            self.get_definition_tool(),
            self.get_callers_tool(),
            self.get_callees_tool(),
            self.get_related_tool(),
            self.get_call_graph_tool(),
            self.find_similar_code_tool(),
            self.analyze_types_tool(),
            self.analyze_impact_tool(),
            self.get_file_structure_tool(),
            self.list_symbols_tool(),
            self.get_dependencies_tool(),
            self.get_context7_card_tool(),
            self.find_dead_code_tool(),
            self.verify_graph_consistency_tool(),
        ];

        // Add integration tools if available
        if let Some(ref integration_tools) = self.integration_tools {
            tools.extend(integration_tools.list_tools());
        }

        // Add remote tools if available
        if let Some(ref remote_tools) = self.remote_tools {
            tools.extend(remote_tools.list_tools());
        }

        tools
    }

    /// Get metadata registry for tool filtering.
    pub fn metadata_registry(&self) -> &ToolMetadataRegistry {
        &self.metadata_registry
    }

    fn list_tools_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_tools".to_string(),
            description: r#"List available tools filtered by category or search query. Use this first to discover relevant tools before calling them.

Categories:
- project: get_status, list_projects, select_project
- search: search_code, get_definition, find_similar_code
- graph: get_callers, get_callees, get_related, get_call_graph
- analysis: analyze_types, analyze_impact, get_file_structure, list_symbols, get_dependencies, find_dead_code
- http: list_integrations, get_api_consumers, get_api_provider, analyze_api_impact

Detail levels:
- name: Just tool names (~10 tokens)
- summary: Names + short descriptions (~30 tokens/tool)
- full: Complete descriptions + input schemas (~150 tokens/tool)"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["all", "project", "search", "graph", "analysis", "http"],
                        "description": "Filter tools by category"
                    },
                    "query": {
                        "type": "string",
                        "description": "Search tools by name or description"
                    },
                    "detail": {
                        "type": "string",
                        "enum": ["name", "summary", "full"],
                        "default": "summary",
                        "description": "Level of detail: name only, name+description, or full schema"
                    }
                }
            }),
        }
    }

    fn get_status_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_status".to_string(),
            description: r#"Get current code-grapher status.

Returns:
- Currently selected project (if any)
- Number of indexed projects
- Whether current directory is indexed
- Quick start hints if needed

Use this first to understand the current state."#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {}
            }),
        }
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
            description: r#"Semantic search across the codebase with optional reranking.

Returns symbols (functions, classes, methods) matching the query.

**Detail levels:**
- "minimal": names + signatures (~50 tokens/result) - best for discovery
- "summary": adds docstrings + preview (~150 tokens/result) - default
- "full": complete source code (~400 tokens/result) - for detailed analysis

**Reranking strategy:**
- "auto" (default): Smart heuristics decide based on query complexity
- "always": Force reranking for maximum precision (adds ~150-300ms latency)
- "never": Skip reranking for fastest response

Auto-reranking is enabled for:
- Complex queries (5+ words)
- Conceptual searches ("how to", "pattern for", "similar to")
- Small k (≤7) where precision matters
- Questions ("how", "why", "what")

Auto-reranking is disabled for:
- Exact symbol names (snake_case, CamelCase)
- File patterns (*.py, src/*)
- Large k (>15) for speed
- Code syntax patterns (::, (), ->)

**Recommended workflow:**
1. search_code(query, k=20, detail="minimal") - discover relevant symbols
2. get_definition(node_id) - get full source for specific symbols"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language description of what you're looking for"
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of results to return (default: 10, max: 50)",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 50
                    },
                    "detail": {
                        "type": "string",
                        "enum": ["minimal", "summary", "full"],
                        "default": "summary",
                        "description": "Response detail level. minimal: ~50 tokens/result, summary: ~150, full: ~400"
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "json", "toon"],
                        "description": "Output format (default: text)"
                    },
                    "rerank": {
                        "type": "string",
                        "enum": ["auto", "always", "never"],
                        "default": "auto",
                        "description": "Reranking strategy: auto (smart heuristics), always (max precision), never (fastest)"
                    },
                    "max_source_lines": {
                        "type": "integer",
                        "default": 30,
                        "minimum": 5,
                        "maximum": 200,
                        "description": "Max lines of source per result (only for detail=full)"
                    },
                    "max_tokens": {
                        "type": "integer",
                        "default": 4000,
                        "minimum": 500,
                        "maximum": 20000,
                        "description": "Approximate max tokens in response"
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["all", "function", "class", "method", "module", "documentation"],
                        "default": "all",
                        "description": "Filter by symbol type"
                    },
                    "file_pattern": {
                        "type": "string",
                        "description": "Filter by file path (glob pattern, e.g., 'src/api/*.py')"
                    },
                    "branch": {
                        "type": "string",
                        "enum": ["main", "develop", "local"],
                        "description": "Filter by branch tag. Default priority: main > develop > local"
                    }
                },
                "required": ["query"]
            }),
        }
    }

    fn get_definition_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_definition".to_string(),
            description: r#"Get the full source code of a symbol.

Accepts either:
- Symbol name (e.g., "process_order")
- Qualified name (e.g., "api.handlers.process_order")
- node_id from search_code results (UUID format)

Use this after search_code(detail="minimal") to get full source for specific symbols."#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Symbol name, qualified name, or node_id (UUID from search results)"
                    },
                    "context_lines": {
                        "type": "integer",
                        "default": 0,
                        "minimum": 0,
                        "maximum": 50,
                        "description": "Include N lines before/after the definition for context"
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
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "json", "toon"],
                        "description": "Output format (default: text)"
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
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "json", "toon"],
                        "description": "Output format (default: text)"
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_related_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_related".to_string(),
            description:
                "Get the dependency graph around a symbol (callers, callees, parent class/module)"
                    .to_string(),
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
                    },
                    "format": {
                        "type": "string",
                        "enum": ["text", "json", "toon"],
                        "description": "Output format (default: text)"
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_call_graph_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_call_graph".to_string(),
            description: r#"Visualize the call graph for a function or method.

Shows callers (who calls this) and callees (what this calls) in various formats:
- tree: ASCII tree visualization (default)
- indented: Simple indented list
- mermaid: Mermaid diagram (for rendering in markdown)
- dot: Graphviz DOT format

Use direction to focus on:
- outgoing: What this function calls (callees)
- incoming: What calls this function (callers)
- both: Show both directions

Example usage:
- get_call_graph(symbol="process_request", direction="both", depth=2)
- get_call_graph(symbol="main", style="mermaid")"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Function or method name to visualize"
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["incoming", "outgoing", "both"],
                        "description": "Direction of call graph (default: outgoing)",
                        "default": "outgoing"
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Maximum depth of traversal (1-5, default: 2)",
                        "default": 2
                    },
                    "style": {
                        "type": "string",
                        "enum": ["tree", "indented", "mermaid", "dot"],
                        "description": "Output format (default: tree)",
                        "default": "tree"
                    },
                    "show_location": {
                        "type": "boolean",
                        "description": "Include file:line info",
                        "default": true
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn find_similar_code_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "find_similar_code".to_string(),
            description: r#"Find code similar to a given function, method, or class.

Detects potential duplicates, similar implementations, and related code patterns using semantic similarity.

Similarity levels:
- near_duplicate (>95%): Almost identical code - strong refactoring candidate
- high (>85%): Very similar implementation - consider consolidation
- medium (>70%): Similar structure/pattern - may share interface
- low (>50%): Conceptually related - useful for understanding

Example usage:
- find_similar_code(symbol="validate_user", threshold="high")
- find_similar_code(symbol="process_data", include_source=true)"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Name of function, method, or class to find similar code for"
                    },
                    "threshold": {
                        "type": "string",
                        "enum": ["near_duplicate", "high", "medium", "low"],
                        "description": "Similarity threshold (default: high)",
                        "default": "high"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results (default: 10, max: 25)",
                        "default": 10
                    },
                    "include_source": {
                        "type": "boolean",
                        "description": "Include source code preview",
                        "default": false
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn analyze_types_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "analyze_types".to_string(),
            description: r#"Analyze type flow for a function or method.

Shows:
- Input parameter types
- Return type
- Type transformations within the function
- Type compatibility information

Useful for understanding:
- What types a function accepts/returns
- Type transformations (e.g., User -> Dict)
- Type compatibility between functions

Example usage:
- analyze_types(symbol="process_user")
- analyze_types(symbol="MyClass.validate")"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Name of function or method to analyze"
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn analyze_impact_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "analyze_impact".to_string(),
            description: r#"Analyze the potential impact of changing a function, method, or class.

Shows:
- Risk level assessment (Low/Medium/High/Critical)
- Direct callers that would be affected
- Transitive impacts (callers of callers)
- Number of files affected
- Recommendations for safe refactoring

Risk levels:
- 🟢 Low: Few dependents, safe to change
- 🟡 Medium: Some dependents, review recommended
- 🟠 High: Many dependents or public API
- 🔴 Critical: Base class with inheritors, breaking change

Example usage:
- analyze_impact(symbol="process_user")
- analyze_impact(symbol="BaseModel", depth=3)"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Name of function, method, or class to analyze"
                    },
                    "depth": {
                        "type": "integer",
                        "description": "Maximum depth for transitive impact analysis (1-5, default: 2)",
                        "default": 2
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

    fn get_dependencies_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_dependencies".to_string(),
            description: "Analyze the dependencies of a specific symbol".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "symbol": {
                        "type": "string",
                        "description": "Symbol name to analyze"
                    },
                    "include_transitive": {
                        "type": "boolean",
                        "description": "Include transitive dependencies (not implemented yet)",
                        "default": false
                    }
                },
                "required": ["symbol"]
            }),
        }
    }

    fn get_context7_card_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_context7_card".to_string(),
            description: "Get the Context7 information card for a library or ID".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "context7_id": {
                        "type": "string",
                        "description": "Context7 ID (e.g., /pypi/requests) or library name"
                    },
                    "language": {
                        "type": "string",
                        "description": "Language (if context7_id is just a library name)"
                    }
                },
                "required": ["context7_id"]
            }),
        }
    }

    fn find_dead_code_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "find_dead_code".to_string(),
            description:
                r#"Find potentially unused functions and methods (dead code) in the project.

Uses call graph analysis to identify code with no incoming calls.

Filters:
- kind: "function", "method", or "all" (default: "all")
- confidence: "high", "medium", or "low" (default: "high")
  - high: definitely unused (private, no callers)
  - medium: probably unused (some indicators)
  - low: possibly unused (minimal evidence)
- include_tests: include test files (default: false)

Automatically excludes:
- Entry points (main, __main__, run, etc.)
- Framework hooks (__init__, on_*, handle_*, etc.)
- Decorated methods (property, staticmethod, etc.)

Example:
- find_dead_code() - find high-confidence dead code
- find_dead_code(confidence="medium", limit=20)"#
                    .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": ["function", "method", "all"],
                        "default": "all",
                        "description": "Filter by symbol kind"
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["high", "medium", "low"],
                        "default": "high",
                        "description": "Minimum confidence threshold"
                    },
                    "include_tests": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include test files in analysis"
                    },
                    "limit": {
                        "type": "integer",
                        "default": 50,
                        "minimum": 1,
                        "maximum": 200,
                        "description": "Maximum results to return"
                    }
                }
            }),
        }
    }

    fn verify_graph_consistency_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "verify_graph_consistency".to_string(),
            description: r#"Compare the GRACE-declared graph at docs/knowledge-graph.xml with the actual code structure and report drift.

Returns a JSON `GraphDiff` containing:
- missing_modules: declared modules with no matching source file
- undeclared_modules: source files not declared in the manifest
- renamed_modules: likely renames detected via filename similarity
- missing_edges: declared imports not observed in the code
- undeclared_edges: imports in the code not declared in the manifest
- export_mismatches: per-module symbol drift (declared vs actually defined)

Parameters:
- project: optional absolute project path. Defaults to the currently loaded project.

Errors when no `docs/knowledge-graph.xml` exists at the project root."#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Absolute project path (defaults to the currently loaded project)"
                    }
                }
            }),
        }
    }

    pub async fn execute_tool(&self, name: &str, params: Value) -> Result<ToolResult> {
        // Check if this is an integration tool first
        if let Some(ref integration_tools) = self.integration_tools {
            if matches!(
                name,
                "list_integrations"
                    | "get_api_consumers"
                    | "get_api_provider"
                    | "analyze_api_impact"
                    | "get_service_graph"
            ) {
                return integration_tools.execute_tool(name, params).await;
            }
        }

        // Check if this is a remote tool
        if let Some(ref remote_tools) = self.remote_tools {
            if is_remote_tool(name) {
                return remote_tools.execute_tool(name, params).await;
            }
        }

        match name {
            "list_tools" => self.execute_list_tools(params).await,
            "get_status" => self.get_status(params).await,
            "list_projects" => self.list_projects(params).await,
            "select_project" => self.select_project(params).await,
            "search_code" => self.search_code(params).await,
            "get_definition" => self.get_definition(params).await,
            "get_callers" => self.get_callers(params).await,
            "get_callees" => self.get_callees(params).await,
            "get_related" => self.get_related(params).await,
            "get_call_graph" => self.get_call_graph(params).await,
            "find_similar_code" => self.find_similar_code(params).await,
            "analyze_types" => self.analyze_types(params).await,
            "analyze_impact" => self.analyze_impact(params).await,
            "get_file_structure" => self.get_file_structure(params).await,
            "list_symbols" => self.list_symbols(params).await,
            "get_dependencies" => self.get_dependencies(params).await,
            "get_context7_card" => self.get_context7_card(params).await,
            "find_dead_code" => self.find_dead_code(params).await,
            "verify_graph_consistency" => self.verify_graph_consistency(params).await,
            _ => Ok(ToolResult::error(format!("Unknown tool: {}", name))),
        }
    }

    async fn execute_list_tools(&self, params: Value) -> Result<ToolResult> {
        let list_params: ListToolsParams = serde_json::from_value(params).unwrap_or_default();
        let response = self.metadata_registry.execute_list_tools(list_params);

        // Format output as text
        let mut output = format!("🔧 Available Tools ({} found)\n", response.total);
        output.push_str("═".repeat(40).as_str());
        output.push('\n');

        for tool in &response.tools {
            output.push_str(&format!("\n• {}", tool.name));

            if let Some(ref cat) = tool.category {
                output.push_str(&format!(" [{}]", cat));
            }
            output.push('\n');

            if let Some(ref desc) = tool.description {
                output.push_str(&format!("  {}\n", desc));
            }

            if let Some(ref schema) = tool.input_schema {
                if let Some(props) = schema.get("properties") {
                    if let Some(obj) = props.as_object() {
                        if !obj.is_empty() {
                            output.push_str("  Parameters:\n");
                            for (key, val) in obj {
                                let type_str =
                                    val.get("type").and_then(|t| t.as_str()).unwrap_or("any");
                                let desc_str = val
                                    .get("description")
                                    .and_then(|d| d.as_str())
                                    .unwrap_or("");
                                output.push_str(&format!(
                                    "    - {}: {} {}\n",
                                    key,
                                    type_str,
                                    if desc_str.is_empty() {
                                        String::new()
                                    } else {
                                        format!("({})", desc_str)
                                    }
                                ));
                            }
                        }
                    }
                }
            }
        }

        if let Some(hint) = response.hint {
            output.push_str(&format!("\n💡 {}\n", hint));
        }

        Ok(ToolResult::success(output))
    }

    async fn get_status(&self, _params: Value) -> Result<ToolResult> {
        let registry = self.project_registry.read().await;
        let projects = registry.list_all();
        let project_count = projects.len();

        // Check current working directory
        let cwd = std::env::current_dir().ok();
        let cwd_project = cwd
            .as_ref()
            .and_then(|dir| projects.iter().find(|p| p.root_path == *dir));

        // Check if we have a selected project
        let current_project = self.project_manager.get_current_loaded().await.ok();

        let mut output = String::from("📊 Code Grapher Status\n");
        output.push_str("═════════════════════\n\n");

        // Current selection
        if let Some(ref loaded) = current_project {
            output.push_str(&format!("✓ Active project: {}\n", loaded.info.name));
            output.push_str(&format!("  Path: {}\n", loaded.info.root_path.display()));
            output.push_str(&format!(
                "  Nodes: {} | Edges: {}\n\n",
                loaded.info.node_count, loaded.info.edge_count
            ));
        } else {
            output.push_str("✗ No project selected\n\n");
        }

        // Current directory status
        if let Some(ref dir) = cwd {
            if cwd_project.is_some() {
                output.push_str(&format!(
                    "📁 Current directory is indexed: {}\n",
                    dir.display()
                ));
            } else {
                output.push_str(&format!(
                    "📁 Current directory not indexed: {}\n",
                    dir.display()
                ));
                output.push_str("   Run: code-grapher index\n");
            }
        }
        output.push('\n');

        // Project summary
        output.push_str(&format!("📚 {} project(s) indexed\n", project_count));

        if project_count == 0 {
            output.push_str("\n💡 Quick start:\n");
            output
                .push_str("   1. Index a project: code-grapher index --project /path/to/project\n");
            output.push_str("   2. Select it: select_project({\"project_name\": \"name\"})\n");
            output.push_str("   3. Search: search_code({\"query\": \"your search\"})\n");
        } else if current_project.is_none() {
            output.push_str("\n💡 Select a project to begin:\n");
            for p in projects.iter().take(3) {
                output.push_str(&format!(
                    "   select_project({{\"project_name\": \"{}\"}})\n",
                    p.name
                ));
            }
            if project_count > 3 {
                output.push_str(&format!(
                    "   ... and {} more (use list_projects)\n",
                    project_count - 3
                ));
            }
        } else {
            output.push_str("\n💡 Ready to search:\n");
            output.push_str(
                "   search_code({\"query\": \"your search\", \"detail\": \"minimal\"})\n",
            );
        }

        Ok(ToolResult::success(output))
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
            output.push_str(&format!(
                "{}. {} (ID: {})\n",
                i + 1,
                project.name,
                project.id
            ));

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
        let project_name = params["project_name"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError(
                "Missing project_name parameter".to_string(),
            )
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
                    output.push_str(&format!(
                        "  - {} (aliases: {})\n",
                        project.name,
                        if project.aliases.is_empty() {
                            "none".to_string()
                        } else {
                            project.aliases.join(", ")
                        }
                    ));
                }
                Ok(ToolResult::error(output))
            }
        }
    }

    async fn search_code(&self, params: Value) -> Result<ToolResult> {
        let search_params = SearchParams::from_json(&params);
        let format_arg = params["format"].as_str().map(OutputFormat::from_str);

        // Parse branch filter if provided
        let branch_filter: Option<BranchTag> =
            params["branch"].as_str().and_then(|s| s.parse().ok());

        if search_params.query.is_empty() {
            return Err(code_grapher_core::CodeGrapherError::McpError(
                "Missing query parameter".to_string(),
            ));
        }

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let vector_store = loaded_project.vector_store.read().await;
        let graph_store = loaded_project.graph_store.read().await;

        // Get more results than requested for filtering
        let fetch_k = search_params.k * 2;

        // Use hybrid search if text store is available, otherwise fall back to vector-only
        let (results, feedback) = if let Some(ref text_store_arc) = loaded_project.text_store {
            let text_store = text_store_arc.read().await;
            debug!(
                "Using hybrid search (vector + BM25) with RRF fusion, rerank strategy: {:?}",
                search_params.rerank
            );

            let hybrid = HybridSearch::new(self.embedder.as_ref(), &*vector_store, &*text_store);

            // Use SimplePipeline for now (reranking support can be enabled later when CandleReranker is stable)
            // The decision logic still runs to provide feedback
            let decision =
                RerankDecision::decide(search_params.rerank, &search_params.query, search_params.k);

            let simple = SimplePipeline::new(&hybrid);
            let (search_results, mut feedback) =
                simple.search(&search_params.query, fetch_k).await?;

            // Update feedback with the actual strategy decision info
            feedback.strategy = decision.strategy.as_str().to_string();
            feedback.rerank_reason = decision.reason.clone();
            feedback.signal_score = decision.signal_score;

            // Log the decision for debugging
            debug!(
                "Rerank decision: should_rerank={}, reason={}",
                decision.should_rerank, decision.reason
            );

            // Convert SearchResult to RetrievalResult format
            let results = search_results
                .into_iter()
                .map(|sr| code_grapher_core::RetrievalResult {
                    node: sr.node,
                    score: sr.score,
                    is_direct_match: true,
                })
                .collect();

            (results, Some(feedback))
        } else {
            debug!("Using vector-only search (text store not available)");
            let retriever =
                GraphEnhancedRetriever::new(self.embedder.as_ref(), &*vector_store, &*graph_store);
            let results = retriever.retrieve(&search_params.query, fetch_k).await?;

            // Still compute decision info for feedback
            let decision =
                RerankDecision::decide(search_params.rerank, &search_params.query, search_params.k);

            let feedback = RetrievalFeedback {
                reranked: false,
                strategy: decision.strategy.as_str().to_string(),
                rerank_reason: decision.reason,
                signal_score: decision.signal_score,
                top_score: results.first().map(|r| r.score).unwrap_or(0.0),
                score_improvement: None,
                avg_score: if results.is_empty() {
                    0.0
                } else {
                    results.iter().map(|r| r.score).sum::<f32>() / results.len() as f32
                },
                score_std_dev: 0.0, // Simplified for now
                latency_ms: 0,      // Not tracked in this path
                hybrid_latency_ms: 0,
                rerank_latency_ms: None,
                candidates_count: results.len(),
                results_count: results.len(),
            };

            (results, Some(feedback))
        };

        // Filter by branch tag if specified
        let results = if let Some(tag) = branch_filter {
            debug!("Filtering results by branch tag: {}", tag);
            results
                .into_iter()
                .filter(|r| r.node.branch_tag == tag)
                .collect()
        } else {
            results
        };

        // Format results with the formatter (handles filtering, budget, etc.)
        let response =
            SearchFormatter::format_results_with_feedback(&results, &search_params, feedback);

        // Select output format
        let output_format = format_arg
            .unwrap_or_else(|| auto_select_format(response.returned, search_params.detail));

        let output = match output_format {
            OutputFormat::Json => serialization::to_compact_json(&response)
                .map_err(|e| CodeGrapherError::McpError(e.to_string()))?,
            OutputFormat::Toon => SearchFormatter::format_toon(
                &response,
                &search_params.query,
                &loaded_project.info.name,
            ),
            OutputFormat::Text => response.to_text(&loaded_project.info.name, &search_params.query),
        };

        Ok(ToolResult::success(output))
    }

    async fn get_definition(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let context_lines = params["context_lines"].as_u64().unwrap_or(0) as usize;
        let context_lines = context_lines.min(50); // Cap at 50 lines

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;
        let all_nodes = graph_store.all_nodes();

        // Try parsing as UUID (node_id) first
        let node = if let Ok(uuid) = Uuid::parse_str(symbol) {
            all_nodes.iter().find(|n| n.id == uuid)
        } else {
            // Fall back to name/qualified name search
            all_nodes
                .iter()
                .find(|n| n.name == symbol || n.qualified_name == symbol)
        };

        let node = node.ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
            symbol: symbol.to_string(),
        })?;

        let mut output = format!(
            "📖 Definition of {} (in project: {})\n\n",
            node.qualified_name, loaded_project.info.name
        );
        output.push_str(&format!("ID: {}\n", node.id));
        output.push_str(&format!(
            "File: {}:{}-{}\n",
            node.file_path.display(),
            node.span.start_line,
            node.span.end_line
        ));
        output.push_str(&format!("Type: {}\n", node.kind.as_str()));
        output.push_str(&format!(
            "Signature: {}\n\n",
            SearchFormatter::extract_signature(node)
        ));

        if let Some(ref docstring) = node.docstring {
            output.push_str(&format!("Docstring:\n{}\n\n", docstring));
        }

        // Detect language
        let lang = detect_language_from_path(&node.file_path);

        // If context_lines > 0, try to add surrounding context
        let source_with_context = if context_lines > 0 {
            Self::get_source_with_context(node, context_lines)
        } else {
            node.source_code.clone()
        };

        output.push_str(&format!("Source:\n```{}\n", lang));
        output.push_str(&source_with_context);
        output.push_str("\n```\n");

        Ok(ToolResult::success(output))
    }

    /// Get source code with surrounding context lines.
    fn get_source_with_context(node: &code_grapher_core::CodeNode, context_lines: usize) -> String {
        // Try to read the file and extract context
        if let Ok(file_content) = std::fs::read_to_string(&node.file_path) {
            let lines: Vec<&str> = file_content.lines().collect();
            let start = node.span.start_line.saturating_sub(context_lines + 1);
            let end = (node.span.end_line + context_lines).min(lines.len());

            let mut result = String::new();
            if start < node.span.start_line.saturating_sub(1) {
                result.push_str(&format!("// ... context from line {} ...\n", start + 1));
            }

            for (i, line) in lines[start..end].iter().enumerate() {
                let line_num = start + i + 1;
                let prefix = if line_num >= node.span.start_line && line_num <= node.span.end_line {
                    "  "
                } else {
                    "│ "
                };
                result.push_str(&format!("{:4}{}{}\n", line_num, prefix, line));
            }

            if end < lines.len() {
                result.push_str(&format!("// ... {} more lines ...\n", lines.len() - end));
            }

            result
        } else {
            // Fall back to just the node's source code
            node.source_code.clone()
        }
    }

    async fn get_callers(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let max_results = params["max_results"].as_u64().unwrap_or(10) as usize;

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;
        let vector_store = loaded_project.vector_store.read().await;

        let format = params["format"]
            .as_str()
            .map(OutputFormat::from_str)
            .unwrap_or_default();

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Get callers (incoming Calls edges)
        let caller_ids = graph_store.neighbors(
            node.id,
            Direction::Incoming,
            Some(code_grapher_core::EdgeKind::Calls),
        );

        let mut rows = Vec::new();
        for caller_id in caller_ids.iter().take(max_results) {
            if let Some(caller) = vector_store.get(*caller_id).await? {
                rows.push(RelationRow {
                    name: caller.qualified_name.clone(),
                    file: caller.file_path.display().to_string(),
                    line: caller.span.start_line,
                    edge: "calls".to_string(),
                });
            }
        }

        let output = match format {
            OutputFormat::Json => serialization::to_compact_json(&rows)
                .map_err(|e| CodeGrapherError::McpError(e.to_string()))?,
            OutputFormat::Toon => {
                toon_format::relations_to_toon(&node.qualified_name, "callers", &rows)
            }
            OutputFormat::Text => {
                let mut output = format!(
                    "📞 Callers of {} in project: {}\n",
                    node.qualified_name, loaded_project.info.name
                );
                output.push_str(&format!("Found {} callers:\n\n", caller_ids.len()));

                for (i, row) in rows.iter().enumerate() {
                    output.push_str(&format!(
                        "{}. {} - {}:{}\n",
                        i + 1,
                        row.name,
                        row.file,
                        row.line
                    ));
                }
                output
            }
        };

        Ok(ToolResult::success(output))
    }

    async fn get_callees(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let max_results = params["max_results"].as_u64().unwrap_or(10) as usize;

        let format = params["format"]
            .as_str()
            .map(OutputFormat::from_str)
            .unwrap_or_default();

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;
        let vector_store = loaded_project.vector_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Get callees (outgoing Calls edges)
        let callee_ids = graph_store.neighbors(
            node.id,
            Direction::Outgoing,
            Some(code_grapher_core::EdgeKind::Calls),
        );

        let mut rows = Vec::new();
        for callee_id in callee_ids.iter().take(max_results) {
            if let Some(callee) = vector_store.get(*callee_id).await? {
                rows.push(RelationRow {
                    name: callee.qualified_name.clone(),
                    file: callee.file_path.display().to_string(),
                    line: callee.span.start_line,
                    edge: "calls".to_string(),
                });
            }
        }

        let output = match format {
            OutputFormat::Json => serialization::to_compact_json(&rows)
                .map_err(|e| CodeGrapherError::McpError(e.to_string()))?,
            OutputFormat::Toon => {
                toon_format::relations_to_toon(&node.qualified_name, "callees", &rows)
            }
            OutputFormat::Text => {
                let mut output = format!(
                    "📤 Callees of {} in project: {}\n",
                    node.qualified_name, loaded_project.info.name
                );
                output.push_str(&format!("Found {} callees:\n\n", callee_ids.len()));

                for (i, row) in rows.iter().enumerate() {
                    output.push_str(&format!(
                        "{}. {} - {}:{}\n",
                        i + 1,
                        row.name,
                        row.file,
                        row.line
                    ));
                }
                output
            }
        };

        Ok(ToolResult::success(output))
    }

    async fn get_related(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let depth = params["depth"].as_u64().unwrap_or(1) as usize;
        let include_source = params["include_source"].as_bool().unwrap_or(false);

        let format = params["format"]
            .as_str()
            .map(OutputFormat::from_str)
            .unwrap_or_default();

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Get subgraph
        let subgraph = graph_store.traverse(node.id, depth.min(3), Direction::Both);

        let mut caller_rows = Vec::new();
        let mut callee_rows = Vec::new();

        for edge in &subgraph.edges {
            if edge.kind != code_grapher_core::EdgeKind::Calls {
                continue;
            }

            if edge.to_id == node.id {
                if let Some(from) = subgraph.nodes.iter().find(|n| n.id == edge.from_id) {
                    caller_rows.push(RelationRow {
                        name: from.qualified_name.clone(),
                        file: from.file_path.display().to_string(),
                        line: from.span.start_line,
                        edge: "calls".to_string(),
                    });
                }
            } else if edge.from_id == node.id {
                if let Some(to) = subgraph.nodes.iter().find(|n| n.id == edge.to_id) {
                    callee_rows.push(RelationRow {
                        name: to.qualified_name.clone(),
                        file: to.file_path.display().to_string(),
                        line: to.span.start_line,
                        edge: "calls".to_string(),
                    });
                }
            }
        }

        let parent_row = if let Some(parent_id) = graph_store.parent(node.id) {
            match graph_store.get_node(parent_id)? {
                Some(parent) => Some(RelationRow {
                    name: parent.qualified_name,
                    file: parent.file_path.display().to_string(),
                    line: parent.span.start_line,
                    edge: "parent".to_string(),
                }),
                None => None,
            }
        } else {
            None
        };

        let output = match format {
            OutputFormat::Json => {
                #[derive(Serialize)]
                struct RelatedPayload {
                    symbol: String,
                    depth: usize,
                    callers: Vec<RelationRow>,
                    callees: Vec<RelationRow>,
                    parent: Option<RelationRow>,
                }

                let payload = RelatedPayload {
                    symbol: node.qualified_name.clone(),
                    depth,
                    callers: caller_rows,
                    callees: callee_rows,
                    parent: parent_row,
                };

                serialization::to_compact_json(&payload)
                    .map_err(|e| CodeGrapherError::McpError(e.to_string()))?
            }
            OutputFormat::Toon => toon_format::related_to_toon(
                &node.qualified_name,
                depth,
                &caller_rows,
                &callee_rows,
                parent_row.as_ref(),
            ),
            OutputFormat::Text => {
                let mut output = format!(
                    "🔗 Related symbols for {} in project: {} (depth {})\n\n",
                    node.qualified_name, loaded_project.info.name, depth
                );
                output.push_str(&format!(
                    "Found {} nodes and {} edges\n\n",
                    subgraph.nodes.len(),
                    subgraph.edges.len()
                ));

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
                output
            }
        };

        Ok(ToolResult::success(output))
    }

    async fn get_call_graph(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let direction_str = params["direction"].as_str().unwrap_or("outgoing");
        let depth = params["depth"].as_u64().unwrap_or(2) as usize;
        let style_str = params["style"].as_str().unwrap_or("tree");
        let show_location = params["show_location"].as_bool().unwrap_or(true);

        // Clamp depth to reasonable limits
        let depth = depth.clamp(1, 5);

        let direction = CallDirection::from_str(direction_str);
        let style = GraphStyle::from_str(style_str);

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Build call graph
        let call_graph =
            CallGraphVisualizer::build_call_graph(&*graph_store, node.id, direction, depth);

        let Some(call_graph) = call_graph else {
            return Ok(ToolResult::error(format!(
                "Could not build call graph for {}",
                symbol
            )));
        };

        // Get stats
        let stats = call_graph.stats();

        // Build output
        let mut output = format!(
            "📊 Call Graph for {} (project: {})\n",
            node.qualified_name, loaded_project.info.name
        );
        output.push_str(&format!(
            "Direction: {:?}, Depth: {}, Style: {:?}\n",
            direction, depth, style
        ));
        output.push_str(&format!(
            "Stats: {} nodes, {} edges, {} callers, {} callees\n\n",
            stats.total_nodes, stats.total_edges, stats.callers_count, stats.callees_count
        ));

        // Render the graph
        output.push_str(&CallGraphVisualizer::render(
            &call_graph,
            style,
            show_location,
        ));

        Ok(ToolResult::success(output))
    }

    async fn find_similar_code(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let threshold_str = params["threshold"].as_str().unwrap_or("high");
        let limit = params["limit"].as_u64().unwrap_or(10) as usize;
        let include_source = params["include_source"].as_bool().unwrap_or(false);

        // Clamp limit
        let limit = limit.clamp(1, 25);

        let threshold = SimilarityThreshold::from_str(threshold_str);

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let vector_store = loaded_project.vector_store.read().await;
        let graph_store = loaded_project.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Generate embedding for the target node
        let embedding_text = node.to_embedding_text();
        let embedding = self.embedder.embed(&embedding_text).await?;

        // Find similar code
        let detector = SimilarityDetector::new(&*vector_store, threshold);
        let mut similar = detector.find_similar_to(&embedding, node.id, limit).await;

        // Update node_a in each pair with the actual source node
        for pair in &mut similar {
            pair.node_a = node.clone();
        }

        // Format output
        let output =
            SimilarityDetector::<code_grapher_storage::LanceDbVectorStore>::format_similar_to(
                node,
                &similar,
                include_source,
            );

        Ok(ToolResult::success(output))
    }

    async fn analyze_types(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Analyze types
        let analysis = code_grapher_core::TypeFlowAnalyzer::analyze_node(node);

        // Format output
        let output = code_grapher_core::TypeFlowAnalyzer::format_analysis(node, &analysis);

        Ok(ToolResult::success(output))
    }

    async fn analyze_impact(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        let depth = params["depth"].as_u64().unwrap_or(2) as usize;
        let depth = depth.clamp(1, 5);

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Analyze impact
        let analysis = code_grapher_core::ImpactAnalyzer::analyze(&*graph_store, node.id, depth);

        let Some(analysis) = analysis else {
            return Ok(ToolResult::error(format!(
                "Could not analyze impact for {}",
                symbol
            )));
        };

        // Format output
        let output = code_grapher_core::ImpactAnalyzer::format_analysis(&analysis);

        Ok(ToolResult::success(output))
    }

    async fn get_file_structure(&self, params: Value) -> Result<ToolResult> {
        let path = params["path"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing path parameter".to_string())
        })?;

        let include_source = params["include_source"].as_bool().unwrap_or(false);

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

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

        let mut output = format!(
            "📄 Structure of {} in project: {}\n\n",
            path, loaded_project.info.name
        );

        for node in nodes {
            let indent = match node.kind {
                NodeKind::Module => "",
                NodeKind::Class { .. } => "  ",
                NodeKind::Function { .. } | NodeKind::Method { .. } => "    ",
                NodeKind::Documentation { .. } => "",
                NodeKind::Project(_) => "",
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
                output.push_str(&format!(
                    "{}{}\n",
                    indent,
                    node.source_code.replace('\n', &format!("\n{}", indent))
                ));
                output.push_str(&format!("{}```\n", indent));
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn list_symbols(&self, params: Value) -> Result<ToolResult> {
        let kind_filter = params["kind"].as_str();
        let pattern = params["pattern"].as_str();
        let limit = params["limit"].as_u64().unwrap_or(50) as usize;

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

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

    async fn get_dependencies(&self, params: Value) -> Result<ToolResult> {
        let symbol = params["symbol"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing symbol parameter".to_string())
        })?;

        // Get current project from ProjectManager (with graceful error)
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;

        // Find the node
        let all_nodes = graph_store.all_nodes();
        let node = all_nodes
            .iter()
            .find(|n| n.name == symbol || n.qualified_name == symbol)
            .ok_or_else(|| code_grapher_core::CodeGrapherError::SymbolNotFound {
                symbol: symbol.to_string(),
            })?;

        // Try to read file content for analysis
        let file_content = if node.file_path.exists() {
            std::fs::read_to_string(&node.file_path).unwrap_or_default()
        } else {
            String::new()
        };

        let dependencies = analyze_dependencies(node, &file_content);

        let mut output = format!(
            "📦 Dependencies for {} in project: {}\n",
            node.qualified_name, loaded_project.info.name
        );

        if dependencies.is_empty() {
            output.push_str("\nNo external dependencies detected.\n");
        } else {
            output.push_str(&format!("\nFound {} dependencies:\n\n", dependencies.len()));

            for dep in dependencies {
                output.push_str(&format!("- **{}**", dep.library));
                if let Some(v) = &dep.version {
                    output.push_str(&format!(" (v{})", v));
                }
                output.push('\n');

                output.push_str(&format!("  Imports: {}\n", dep.imports.join(", ")));

                let usages: Vec<String> =
                    dep.usage_types.iter().map(|u| format!("{:?}", u)).collect();
                output.push_str(&format!("  Usage: {}\n", usages.join(", ")));

                if let Some(url) = &dep.doc_url {
                    output.push_str(&format!("  Docs: {}\n", url));
                }

                if let Some(cid) = &dep.context7_id {
                    output.push_str(&format!("  Context7 ID: {}\n", cid));
                }
                output.push('\n');
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn get_context7_card(&self, params: Value) -> Result<ToolResult> {
        let id_or_lib = params["context7_id"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError(
                "Missing context7_id parameter".to_string(),
            )
        })?;

        let language = params["language"].as_str();

        // Parse or infer ID
        let (library, lang, id) = if id_or_lib.starts_with('/') {
            // Assume format /lang_manager/lib
            let parts: Vec<&str> = id_or_lib.split('/').collect();
            if parts.len() >= 3 {
                let l = match parts[1] {
                    "pypi" => "python",
                    "crates" => "rust",
                    "npm" => "javascript",
                    _ => "unknown",
                };
                (parts[2], l, id_or_lib.to_string())
            } else {
                (id_or_lib, "unknown", id_or_lib.to_string())
            }
        } else {
            let l = language.unwrap_or("unknown");
            let id = DependencyInfo::infer_context7_id(id_or_lib, l)
                .unwrap_or_else(|| format!("/unknown/{}", id_or_lib));
            (id_or_lib, l, id)
        };

        let doc_url = DependencyInfo::infer_doc_url(library, lang);

        let mut output = format!("🏷️ Context7 Card: {}\n\n", id);
        output.push_str(&format!("Library: {}\n", library));
        output.push_str(&format!("Language: {}\n", lang));

        if let Some(url) = doc_url {
            output.push_str(&format!("Documentation: {}\n", url));
        }

        // In a real implementation, this would fetch data from Context7 API
        // For now, we return a placeholder structure
        output.push_str("\nContext7 Metadata:\n");
        output.push_str("- Status: Placeholder\n");
        output.push_str("- Capabilities: [documentation, examples]\n");

        Ok(ToolResult::success(output))
    }

    async fn find_dead_code(&self, params: Value) -> Result<ToolResult> {
        let kind = params["kind"].as_str().unwrap_or("all");
        let confidence = params["confidence"].as_str().unwrap_or("high");
        let include_tests = params["include_tests"].as_bool().unwrap_or(false);
        let limit = params["limit"].as_u64().unwrap_or(50) as usize;

        // Get current project
        let loaded_project = match self.require_project().await {
            Ok(p) => p,
            Err(tool_result) => return Ok(tool_result),
        };

        let graph_store = loaded_project.graph_store.read().await;

        // Run dead code detection
        let result =
            DeadCodeDetector::find_dead_code(&*graph_store, kind, confidence, include_tests, limit);

        // Format output
        let mut output = format!("🔍 Dead Code Analysis for {}\n\n", loaded_project.info.name);
        output.push_str(&format!(
            "Analyzed: {} functions/methods\n",
            result.total_analyzed
        ));
        output.push_str(&format!(
            "Found: {} potentially unused\n\n",
            result.results.len()
        ));
        output.push_str(&format!(
            "Statistics:\n\
             - High confidence: {}\n\
             - Medium confidence: {}\n\
             - Low confidence: {}\n\
             - Excluded (entry points): {}\n\
             - Excluded (tests): {}\n\
             - Excluded (hooks): {}\n\n",
            result.stats.high_confidence,
            result.stats.medium_confidence,
            result.stats.low_confidence,
            result.stats.excluded_entry_points,
            result.stats.excluded_tests,
            result.stats.excluded_hooks,
        ));

        if result.results.is_empty() {
            output.push_str("No dead code found with the specified criteria.\n");
            output.push_str("\nTry:\n");
            output.push_str("- find_dead_code(confidence=\"medium\") for more results\n");
            output.push_str("- find_dead_code(include_tests=true) to include test files\n");
        } else {
            output.push_str("Results:\n");
            output.push_str("─".repeat(60).as_str());
            output.push('\n');

            for r in &result.results {
                output.push_str(&format!(
                    "\n[{}] {}\n",
                    r.confidence.to_uppercase(),
                    r.qualified_name
                ));
                output.push_str(&format!("  ID: {}\n", r.node_id));
                output.push_str(&format!("  File: {}:{}\n", r.file, r.line));
                output.push_str(&format!("  Kind: {}\n", r.kind));

                if !r.reasons.is_empty() {
                    output.push_str("  Reasons:\n");
                    for reason in &r.reasons {
                        output.push_str(&format!("    - {}\n", reason));
                    }
                }

                if !r.caveats.is_empty() {
                    output.push_str("  Caveats:\n");
                    for caveat in &r.caveats {
                        output.push_str(&format!("    ⚠ {}\n", caveat));
                    }
                }
            }
        }

        Ok(ToolResult::success(output))
    }

    async fn verify_graph_consistency(&self, params: Value) -> Result<ToolResult> {
        use code_grapher_core::{
            CodeEdge, CodeNode, NodeKind, Parser as ParserTrait, ProjectGraphSource,
        };
        use code_grapher_parser::grace::merge::{synthesize_file_module, wire_contains_edges};
        use code_grapher_parser::grace::project::GraceProjectSource;
        use code_grapher_parser::grace::verify::diff_graphs;
        use code_grapher_parser::{GraceParser, PythonParser, RustParser};
        use std::path::PathBuf;
        use walkdir::WalkDir;

        let project_root = if let Some(p) = params.get("project").and_then(|v| v.as_str()) {
            PathBuf::from(p)
        } else {
            match self.require_project().await {
                Ok(p) => p.info.root_path.clone(),
                Err(tool_result) => return Ok(tool_result),
            }
        };

        if !GraceProjectSource::is_present(&project_root) {
            return Ok(ToolResult::error(format!(
                "no GRACE configuration found at {}/docs/knowledge-graph.xml",
                project_root.display()
            )));
        }

        let project_graph = match GraceProjectSource::new().ingest(&project_root) {
            Ok(g) => g,
            Err(e) => {
                return Ok(ToolResult::error(format!(
                    "failed to read GRACE manifest: {}",
                    e
                )));
            }
        };

        let grace = GraceParser::new(project_root.clone()).map_err(|e| {
            code_grapher_core::CodeGrapherError::ParseError {
                path: "GraceParser".into(),
                reason: e.to_string(),
            }
        })?;

        let mut all_nodes: Vec<CodeNode> = Vec::new();
        let mut all_edges: Vec<CodeEdge> = Vec::new();
        let mut file_contents: Vec<(PathBuf, String)> = Vec::new();
        let mut files_by_ext: std::collections::HashMap<String, Vec<PathBuf>> =
            std::collections::HashMap::new();

        for entry in WalkDir::new(&project_root)
            .follow_links(false)
            .into_iter()
            .filter_entry(|e| {
                e.file_name()
                    .to_str()
                    .map(|s| !s.starts_with('.'))
                    .unwrap_or(true)
            })
        {
            let entry = match entry {
                Ok(e) => e,
                Err(_) => continue,
            };
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path().to_path_buf();
            let ext = match path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_string())
            {
                Some(e) if matches!(e.as_str(), "py" | "rs") => e,
                _ => continue,
            };
            let content = match std::fs::read_to_string(&path) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let parser_box: Box<dyn ParserTrait> = match ext.as_str() {
                "py" => match PythonParser::new() {
                    Ok(p) => Box::new(p),
                    Err(_) => continue,
                },
                "rs" => match RustParser::new() {
                    Ok(p) => Box::new(p),
                    Err(_) => continue,
                },
                _ => continue,
            };
            let mut nodes = parser_box.parse_file(&path, &content).unwrap_or_default();

            let grace_nodes = grace.parse_file(&path, &content).unwrap_or_default();
            let module = grace_nodes
                .into_iter()
                .find(|n| matches!(n.kind, NodeKind::Module))
                .unwrap_or_else(|| {
                    synthesize_file_module(&project_root, &path, &content, None, &[])
                });
            let edges = wire_contains_edges(module.id, &path, &nodes);
            all_edges.extend(edges);
            nodes.push(module);

            files_by_ext
                .entry(ext.clone())
                .or_default()
                .push(path.clone());
            file_contents.push((path, content));
            all_nodes.extend(nodes);
        }

        for ext in files_by_ext.keys() {
            let parser_box: Box<dyn ParserTrait> = match ext.as_str() {
                "py" => match PythonParser::new() {
                    Ok(p) => Box::new(p),
                    Err(_) => continue,
                },
                "rs" => match RustParser::new() {
                    Ok(p) => Box::new(p),
                    Err(_) => continue,
                },
                _ => continue,
            };
            if let Ok(edges) = parser_box.extract_edges(&all_nodes, &file_contents) {
                all_edges.extend(edges);
            }
        }

        let diff = diff_graphs(&project_root, &project_graph, &all_nodes, &all_edges);
        let json = serde_json::to_string_pretty(&diff).unwrap_or_else(|_| "{}".to_string());
        Ok(ToolResult::success(json))
    }
}

fn analyze_dependencies(
    node: &code_grapher_core::CodeNode,
    file_content: &str,
) -> Vec<DependencyInfo> {
    let lang = detect_language_from_path(&node.file_path);
    let mut deps = Vec::new();
    let mut added_libs = std::collections::HashSet::new();

    if lang == "python" {
        // Regex for "import x" or "from x import y"
        // Captures: 1=from_lib, 2=import_lib
        let import_re = Regex::new(r"(?m)^(?:from\s+([a-zA-Z0-9_]+)(?:\.[a-zA-Z0-9_]+)*\s+import\s+.*|import\s+([a-zA-Z0-9_]+))").unwrap();

        for cap in import_re.captures_iter(file_content) {
            let lib = if let Some(m) = cap.get(1) {
                m.as_str()
            } else if let Some(m) = cap.get(2) {
                m.as_str()
            } else {
                continue;
            };

            // Filter standard library (heuristic - not exhaustive)
            if matches!(
                lib,
                "os" | "sys"
                    | "typing"
                    | "collections"
                    | "datetime"
                    | "json"
                    | "math"
                    | "re"
                    | "time"
                    | "abc"
                    | "functools"
                    | "itertools"
                    | "logging"
                    | "pathlib"
            ) {
                continue;
            }

            // If the node source code contains the library name (heuristic for usage)
            // Or if it's a common alias usage (e.g. pd, np) - harder to detect without parsing aliases
            // We just check if lib name is in source
            if !added_libs.contains(lib) && node.source_code.contains(lib) {
                deps.push(DependencyInfo {
                    library: lib.to_string(),
                    version: None,
                    imports: vec![lib.to_string()],
                    usage_types: vec![UsageType::DirectCall], // Assuming direct call/usage
                    doc_url: DependencyInfo::infer_doc_url(lib, "python"),
                    package_url: None,
                    context7_id: DependencyInfo::infer_context7_id(lib, "python"),
                });
                added_libs.insert(lib.to_string());
            }
        }
    } else if lang == "rust" {
        // Regex for "use x::y"
        let use_re = Regex::new(r"(?m)^use\s+([a-zA-Z0-9_]+)(?:::[a-zA-Z0-9_]+)*").unwrap();

        for cap in use_re.captures_iter(file_content) {
            if let Some(lib) = cap.get(1) {
                let lib_str = lib.as_str();
                if matches!(lib_str, "std" | "crate" | "super" | "self") {
                    continue;
                }

                if !added_libs.contains(lib_str) && node.source_code.contains(lib_str) {
                    deps.push(DependencyInfo {
                        library: lib_str.to_string(),
                        version: None,
                        imports: vec![lib_str.to_string()],
                        usage_types: vec![UsageType::DirectCall],
                        doc_url: DependencyInfo::infer_doc_url(lib_str, "rust"),
                        package_url: None,
                        context7_id: DependencyInfo::infer_context7_id(lib_str, "rust"),
                    });
                    added_libs.insert(lib_str.to_string());
                }
            }
        }
    }

    deps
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
