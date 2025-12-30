//! Tool filtering and discovery for MCP server.
//!
//! Provides lazy loading and filtering of MCP tools to reduce context usage
//! and improve agent focus. Instead of loading all 17+ tools upfront,
//! agents can discover tools by category or search query.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

use crate::protocol::ToolDefinition;

/// Tool category for filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolCategory {
    /// Project management: get_status, list_projects, select_project
    Project,
    /// Code search: search_code, get_definition, find_similar_code
    Search,
    /// Graph traversal: get_callers, get_callees, get_related, get_call_graph
    Graph,
    /// Code analysis: analyze_types, analyze_impact, get_file_structure, etc.
    Analysis,
    /// HTTP integrations: list_integrations, get_api_consumers, etc.
    Http,
    /// Meta tools: list_tools itself
    Meta,
}

impl ToolCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Search => "search",
            Self::Graph => "graph",
            Self::Analysis => "analysis",
            Self::Http => "http",
            Self::Meta => "meta",
        }
    }

    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "project" => Some(Self::Project),
            "search" => Some(Self::Search),
            "graph" => Some(Self::Graph),
            "analysis" => Some(Self::Analysis),
            "http" => Some(Self::Http),
            "meta" => Some(Self::Meta),
            "all" => None, // "all" means no filter
            _ => None,
        }
    }

    pub fn all() -> &'static [ToolCategory] {
        &[
            Self::Project,
            Self::Search,
            Self::Graph,
            Self::Analysis,
            Self::Http,
            Self::Meta,
        ]
    }
}

/// Metadata about a tool for filtering and discovery.
#[derive(Debug, Clone, Serialize)]
pub struct ToolMetadata {
    pub name: String,
    pub category: ToolCategory,
    pub description: String,
    pub short_description: String,
    pub input_schema: Value,
    pub keywords: Vec<String>,
}

impl ToolMetadata {
    pub fn new(
        name: impl Into<String>,
        category: ToolCategory,
        description: impl Into<String>,
        short_description: impl Into<String>,
        input_schema: Value,
        keywords: Vec<&str>,
    ) -> Self {
        Self {
            name: name.into(),
            category,
            description: description.into(),
            short_description: short_description.into(),
            input_schema,
            keywords: keywords.into_iter().map(String::from).collect(),
        }
    }

    /// Convert to MCP ToolDefinition.
    pub fn to_definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.name.clone(),
            description: self.description.clone(),
            input_schema: self.input_schema.clone(),
        }
    }
}

/// Detail level for list_tools responses.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DetailLevel {
    /// Only tool names
    Name,
    /// Names + short descriptions + categories
    #[default]
    Summary,
    /// Full descriptions + input schemas
    Full,
}

impl DetailLevel {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "name" => Self::Name,
            "summary" => Self::Summary,
            "full" => Self::Full,
            _ => Self::Summary,
        }
    }
}

/// Tool info returned by list_tools.
#[derive(Debug, Clone, Serialize)]
pub struct ToolInfo {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<Value>,
}

/// Response from list_tools.
#[derive(Debug, Clone, Serialize)]
pub struct ListToolsResponse {
    pub tools: Vec<ToolInfo>,
    pub total: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

/// Parameters for list_tools.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ListToolsParams {
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
}

/// Registry of tool metadata for filtering.
pub struct ToolMetadataRegistry {
    tools: HashMap<String, ToolMetadata>,
}

impl Default for ToolMetadataRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolMetadataRegistry {
    pub fn new() -> Self {
        let mut registry = Self {
            tools: HashMap::new(),
        };
        registry.register_all_tools();
        registry
    }

    fn register_all_tools(&mut self) {
        // Meta tools
        self.register(ToolMetadata::new(
            "list_tools",
            ToolCategory::Meta,
            "List available tools filtered by category or search query. Use this first to discover relevant tools before calling them.",
            "Discover available tools by category or query",
            json!({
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
            vec!["list", "tools", "discover", "find", "search", "help", "available"],
        ));

        // Project tools
        self.register(ToolMetadata::new(
            "get_status",
            ToolCategory::Project,
            "Get current code-grapher status including selected project, indexed projects count, and quick start hints. Use this first to understand the current state.",
            "Get code-grapher status and current project",
            json!({"type": "object", "properties": {}}),
            vec!["status", "project", "init", "current", "state"],
        ));

        self.register(ToolMetadata::new(
            "list_projects",
            ToolCategory::Project,
            "List all indexed projects available",
            "List all indexed projects",
            json!({"type": "object", "properties": {}}),
            vec!["projects", "list", "available", "indexed"],
        ));

        self.register(ToolMetadata::new(
            "select_project",
            ToolCategory::Project,
            "Select a project to search in",
            "Switch to a different indexed project",
            json!({
                "type": "object",
                "properties": {
                    "project_name": {
                        "type": "string",
                        "description": "Name of the project to select"
                    }
                },
                "required": ["project_name"]
            }),
            vec!["select", "project", "switch", "choose"],
        ));

        // Search tools
        self.register(ToolMetadata::new(
            "search_code",
            ToolCategory::Search,
            r#"Semantic search across the codebase with optional reranking.

Returns symbols (functions, classes, methods) matching the query.

**Detail levels:**
- "minimal": names + signatures (~50 tokens/result) - best for discovery
- "summary": adds docstrings + preview (~150 tokens/result) - default
- "full": complete source code (~400 tokens/result) - for detailed analysis

**Recommended workflow:**
1. search_code(query, k=20, detail="minimal") - discover relevant symbols
2. get_definition(node_id) - get full source for specific symbols"#,
            "Search code by natural language query",
            json!({
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language description of what you're looking for"},
                    "k": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
                    "detail": {"type": "string", "enum": ["minimal", "summary", "full"], "default": "summary"},
                    "rerank": {"type": "string", "enum": ["auto", "always", "never"], "default": "auto"}
                },
                "required": ["query"]
            }),
            vec!["search", "find", "query", "code", "function", "class", "symbol"],
        ));

        self.register(ToolMetadata::new(
            "get_definition",
            ToolCategory::Search,
            r#"Get the full source code of a symbol.

Accepts either:
- Symbol name (e.g., "process_order")
- Qualified name (e.g., "api.handlers.process_order")
- node_id from search_code results (UUID format)

Use this after search_code(detail="minimal") to get full source for specific symbols."#,
            "Get full source code of a symbol",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Symbol name, qualified name, or node_id"},
                    "context_lines": {"type": "integer", "default": 0, "minimum": 0, "maximum": 50}
                },
                "required": ["symbol"]
            }),
            vec!["definition", "source", "code", "symbol", "get"],
        ));

        self.register(ToolMetadata::new(
            "find_similar_code",
            ToolCategory::Search,
            r#"Find code similar to a given function, method, or class.

Detects potential duplicates, similar implementations, and related code patterns using semantic similarity.

Similarity levels:
- near_duplicate (>95%): Almost identical code
- high (>85%): Very similar implementation
- medium (>70%): Similar structure/pattern
- low (>50%): Conceptually related"#,
            "Find similar code patterns and potential duplicates",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "threshold": {"type": "string", "enum": ["near_duplicate", "high", "medium", "low"], "default": "high"},
                    "limit": {"type": "integer", "default": 10},
                    "include_source": {"type": "boolean", "default": false}
                },
                "required": ["symbol"]
            }),
            vec!["similar", "duplicate", "clone", "pattern", "refactor"],
        ));

        // Graph tools
        self.register(ToolMetadata::new(
            "get_callers",
            ToolCategory::Graph,
            "Find all functions/methods that call the specified symbol",
            "Find what calls a function (incoming edges)",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "max_results": {"type": "integer", "default": 10},
                    "format": {"type": "string", "enum": ["text", "json", "toon"]}
                },
                "required": ["symbol"]
            }),
            vec!["callers", "incoming", "who", "calls", "uses", "references"],
        ));

        self.register(ToolMetadata::new(
            "get_callees",
            ToolCategory::Graph,
            "Find all functions/methods called by the specified symbol",
            "Find what a function calls (outgoing edges)",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "max_results": {"type": "integer", "default": 10},
                    "format": {"type": "string", "enum": ["text", "json", "toon"]}
                },
                "required": ["symbol"]
            }),
            vec!["callees", "outgoing", "dependencies", "calls", "uses"],
        ));

        self.register(ToolMetadata::new(
            "get_related",
            ToolCategory::Graph,
            "Get the dependency graph around a symbol (callers, callees, parent class/module)",
            "Get dependency subgraph around a symbol",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "depth": {"type": "integer", "default": 1, "maximum": 3},
                    "include_source": {"type": "boolean", "default": false},
                    "format": {"type": "string", "enum": ["text", "json", "toon"]}
                },
                "required": ["symbol"]
            }),
            vec!["related", "graph", "dependencies", "subgraph", "context"],
        ));

        self.register(ToolMetadata::new(
            "get_call_graph",
            ToolCategory::Graph,
            r#"Visualize the call graph for a function or method.

Shows callers (who calls this) and callees (what this calls) in various formats:
- tree: ASCII tree visualization (default)
- mermaid: Mermaid diagram (for markdown)
- dot: Graphviz DOT format

Use direction to focus on:
- outgoing: What this function calls
- incoming: What calls this function
- both: Show both directions"#,
            "Visualize call graph as tree/mermaid/dot",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "direction": {"type": "string", "enum": ["incoming", "outgoing", "both"], "default": "outgoing"},
                    "depth": {"type": "integer", "default": 2, "maximum": 5},
                    "style": {"type": "string", "enum": ["tree", "indented", "mermaid", "dot"], "default": "tree"},
                    "show_location": {"type": "boolean", "default": true}
                },
                "required": ["symbol"]
            }),
            vec!["call", "graph", "visualize", "tree", "mermaid", "diagram"],
        ));

        // Analysis tools
        self.register(ToolMetadata::new(
            "analyze_types",
            ToolCategory::Analysis,
            r#"Analyze type flow for a function or method.

Shows:
- Input parameter types
- Return type
- Type transformations within the function
- Type compatibility information"#,
            "Analyze parameter and return types",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"}
                },
                "required": ["symbol"]
            }),
            vec!["types", "typing", "parameters", "return", "signature"],
        ));

        self.register(ToolMetadata::new(
            "analyze_impact",
            ToolCategory::Analysis,
            r#"Analyze the potential impact of changing a function, method, or class.

Shows:
- Risk level assessment (Low/Medium/High/Critical)
- Direct callers that would be affected
- Transitive impacts (callers of callers)
- Number of files affected
- Recommendations for safe refactoring"#,
            "Assess refactoring risk with dependency analysis",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "depth": {"type": "integer", "default": 2, "maximum": 5}
                },
                "required": ["symbol"]
            }),
            vec![
                "impact",
                "risk",
                "refactor",
                "change",
                "breaking",
                "dependencies",
            ],
        ));

        self.register(ToolMetadata::new(
            "get_file_structure",
            ToolCategory::Analysis,
            "Get an outline of classes, functions, and methods in a file",
            "Get file outline (classes, functions)",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file"},
                    "include_source": {"type": "boolean", "default": false}
                },
                "required": ["path"]
            }),
            vec![
                "file",
                "structure",
                "outline",
                "symbols",
                "classes",
                "functions",
            ],
        ));

        self.register(ToolMetadata::new(
            "list_symbols",
            ToolCategory::Analysis,
            "List all symbols (classes, functions) in the project",
            "List all symbols with optional filtering",
            json!({
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["module", "class", "function", "method"]},
                    "pattern": {"type": "string", "description": "Filter by name pattern (glob-style)"},
                    "limit": {"type": "integer", "default": 50}
                }
            }),
            vec!["symbols", "list", "classes", "functions", "methods", "modules"],
        ));

        self.register(ToolMetadata::new(
            "get_dependencies",
            ToolCategory::Analysis,
            "Analyze the dependencies of a specific symbol",
            "Analyze symbol dependencies (imports, libraries)",
            json!({
                "type": "object",
                "properties": {
                    "symbol": {"type": "string"},
                    "include_transitive": {"type": "boolean", "default": false}
                },
                "required": ["symbol"]
            }),
            vec!["dependencies", "imports", "libraries", "packages"],
        ));

        self.register(ToolMetadata::new(
            "find_dead_code",
            ToolCategory::Analysis,
            r#"Find potentially unused functions and methods (dead code) in the project.

Uses call graph analysis to identify code with no incoming calls.

Filters:
- kind: "function", "method", or "all"
- confidence: "high", "medium", or "low"
- include_tests: include test files

Automatically excludes entry points, framework hooks, and decorated methods."#,
            "Find unused functions and methods",
            json!({
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["function", "method", "all"], "default": "all"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"], "default": "high"},
                    "include_tests": {"type": "boolean", "default": false},
                    "limit": {"type": "integer", "default": 50, "maximum": 200}
                }
            }),
            vec!["dead", "unused", "unreachable", "cleanup", "refactor"],
        ));

        self.register(ToolMetadata::new(
            "get_context7_card",
            ToolCategory::Analysis,
            "Get the Context7 information card for a library or ID",
            "Get Context7 library info card",
            json!({
                "type": "object",
                "properties": {
                    "context7_id": {"type": "string", "description": "Context7 ID or library name"},
                    "language": {"type": "string"}
                },
                "required": ["context7_id"]
            }),
            vec!["context7", "library", "docs", "documentation"],
        ));

        // HTTP integration tools (if enabled)
        self.register(ToolMetadata::new(
            "list_integrations",
            ToolCategory::Http,
            "List all HTTP integration points (API endpoints and consumers)",
            "List HTTP integration points",
            json!({
                "type": "object",
                "properties": {
                    "project": {"type": "string", "description": "Filter by project name"}
                }
            }),
            vec!["http", "api", "endpoints", "integrations", "rest"],
        ));

        self.register(ToolMetadata::new(
            "get_api_consumers",
            ToolCategory::Http,
            "Find all consumers of an API endpoint across projects",
            "Find API endpoint consumers",
            json!({
                "type": "object",
                "properties": {
                    "path_pattern": {"type": "string", "description": "API path pattern (e.g., /users/*)"},
                    "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"]}
                },
                "required": ["path_pattern"]
            }),
            vec!["consumers", "clients", "api", "http", "who", "uses"],
        ));

        self.register(ToolMetadata::new(
            "get_api_provider",
            ToolCategory::Http,
            "Find the provider (server) of an API endpoint",
            "Find API endpoint provider",
            json!({
                "type": "object",
                "properties": {
                    "path_pattern": {"type": "string"},
                    "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"]}
                },
                "required": ["path_pattern"]
            }),
            vec!["provider", "server", "api", "http", "endpoint"],
        ));

        self.register(ToolMetadata::new(
            "analyze_api_impact",
            ToolCategory::Http,
            "Assess impact of API changes across microservices",
            "Assess API change impact across services",
            json!({
                "type": "object",
                "properties": {
                    "path_pattern": {"type": "string"},
                    "method": {"type": "string"},
                    "change_type": {"type": "string", "enum": ["breaking", "additive", "deprecation"]}
                },
                "required": ["path_pattern"]
            }),
            vec!["impact", "api", "breaking", "change", "microservices"],
        ));

        self.register(ToolMetadata::new(
            "get_service_graph",
            ToolCategory::Http,
            "Visualize the service dependency graph based on HTTP integrations",
            "Visualize service dependencies",
            json!({
                "type": "object",
                "properties": {
                    "style": {"type": "string", "enum": ["mermaid", "dot", "text"], "default": "mermaid"}
                }
            }),
            vec!["service", "graph", "microservices", "architecture", "diagram"],
        ));
    }

    pub fn register(&mut self, metadata: ToolMetadata) {
        self.tools.insert(metadata.name.clone(), metadata);
    }

    /// Get all tools.
    pub fn get_all(&self) -> Vec<&ToolMetadata> {
        self.tools.values().collect()
    }

    /// Get tool by name.
    pub fn get(&self, name: &str) -> Option<&ToolMetadata> {
        self.tools.get(name)
    }

    /// Get tools by category.
    pub fn get_by_category(&self, category: ToolCategory) -> Vec<&ToolMetadata> {
        self.tools
            .values()
            .filter(|t| t.category == category)
            .collect()
    }

    /// Search tools by query.
    pub fn search(&self, query: &str) -> Vec<&ToolMetadata> {
        let query_lower = query.to_lowercase();
        let query_terms: Vec<&str> = query_lower.split_whitespace().collect();

        let mut scored: Vec<_> = self
            .tools
            .values()
            .map(|t| {
                let score = self.calculate_search_score(t, &query_terms);
                (t, score)
            })
            .filter(|(_, score)| *score > 0.0)
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().map(|(t, _)| t).collect()
    }

    fn calculate_search_score(&self, tool: &ToolMetadata, query_terms: &[&str]) -> f32 {
        let mut score = 0.0;

        for term in query_terms {
            // Exact name match (highest weight)
            if tool.name.to_lowercase() == *term {
                score += 5.0;
            } else if tool.name.to_lowercase().contains(term) {
                score += 3.0;
            }

            // Keyword match
            if tool.keywords.iter().any(|k| k == *term) {
                score += 2.5;
            } else if tool.keywords.iter().any(|k| k.contains(term)) {
                score += 1.5;
            }

            // Description match
            if tool.short_description.to_lowercase().contains(term) {
                score += 1.0;
            }
            if tool.description.to_lowercase().contains(term) {
                score += 0.5;
            }
        }

        score
    }

    /// Execute list_tools.
    pub fn execute_list_tools(&self, params: ListToolsParams) -> ListToolsResponse {
        let detail = params
            .detail
            .as_deref()
            .map(DetailLevel::from_str)
            .unwrap_or_default();

        // Get tools by filter
        let tools: Vec<&ToolMetadata> = match (&params.category, &params.query) {
            // By category
            (Some(cat), None) => {
                if let Some(category) = ToolCategory::from_str(cat) {
                    self.get_by_category(category)
                } else {
                    self.get_all()
                }
            }
            // By search query
            (None, Some(q)) => self.search(q),
            // Category + query
            (Some(cat), Some(q)) => {
                let category_filter = ToolCategory::from_str(cat);
                let search_results = self.search(q);

                if let Some(category) = category_filter {
                    search_results
                        .into_iter()
                        .filter(|t| t.category == category)
                        .collect()
                } else {
                    search_results
                }
            }
            // All tools
            (None, None) => self.get_all(),
        };

        // Format by detail level
        let tool_infos: Vec<ToolInfo> = tools.iter().map(|t| format_tool(t, detail)).collect();

        let total = tool_infos.len();

        // Generate hint
        let hint = generate_hint(&params, total);

        ListToolsResponse {
            tools: tool_infos,
            total,
            hint,
        }
    }

    /// Get minimal initial tools for MCP initialization.
    pub fn get_initial_tools(&self) -> Vec<ToolDefinition> {
        vec![
            self.get("list_tools")
                .map(|t| t.to_definition())
                .unwrap_or_else(|| ToolDefinition {
                    name: "list_tools".to_string(),
                    description: "List available tools".to_string(),
                    input_schema: json!({"type": "object"}),
                }),
            self.get("get_status")
                .map(|t| t.to_definition())
                .unwrap_or_else(|| ToolDefinition {
                    name: "get_status".to_string(),
                    description: "Get status".to_string(),
                    input_schema: json!({"type": "object"}),
                }),
        ]
    }

    /// Get all tools as ToolDefinitions (for backward compatibility).
    pub fn get_all_definitions(&self) -> Vec<ToolDefinition> {
        self.tools.values().map(|t| t.to_definition()).collect()
    }
}

fn format_tool(tool: &ToolMetadata, detail: DetailLevel) -> ToolInfo {
    match detail {
        DetailLevel::Name => ToolInfo {
            name: tool.name.clone(),
            category: None,
            description: None,
            input_schema: None,
        },
        DetailLevel::Summary => ToolInfo {
            name: tool.name.clone(),
            category: Some(tool.category.as_str().to_string()),
            description: Some(tool.short_description.clone()),
            input_schema: None,
        },
        DetailLevel::Full => ToolInfo {
            name: tool.name.clone(),
            category: Some(tool.category.as_str().to_string()),
            description: Some(tool.description.clone()),
            input_schema: Some(tool.input_schema.clone()),
        },
    }
}

fn generate_hint(params: &ListToolsParams, count: usize) -> Option<String> {
    if count == 0 {
        return Some("No tools found. Try a different category or query.".to_string());
    }

    if params.category.is_none() && params.query.is_none() {
        return Some(format!(
            "Showing all {} tools. Filter by category (project/search/graph/analysis/http) or use query to find specific tools.",
            count
        ));
    }

    let detail = params
        .detail
        .as_deref()
        .map(DetailLevel::from_str)
        .unwrap_or_default();

    if count > 5 && matches!(detail, DetailLevel::Summary | DetailLevel::Name) {
        return Some("Use detail='full' to see input schemas for specific tools.".to_string());
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_list_tools_by_category() {
        let registry = ToolMetadataRegistry::new();

        let result = registry.execute_list_tools(ListToolsParams {
            category: Some("search".to_string()),
            query: None,
            detail: Some("summary".to_string()),
        });

        assert!(result.total >= 2); // search_code, get_definition, find_similar_code
        assert!(result.tools.iter().any(|t| t.name == "search_code"));
        assert!(result.tools.iter().any(|t| t.name == "get_definition"));
    }

    #[test]
    fn test_list_tools_by_query() {
        let registry = ToolMetadataRegistry::new();

        let result = registry.execute_list_tools(ListToolsParams {
            category: None,
            query: Some("graph".to_string()),
            detail: Some("name".to_string()),
        });

        // Should find get_call_graph and graph-related tools
        assert!(result.tools.iter().any(|t| t.name == "get_call_graph"));
    }

    #[test]
    fn test_detail_levels() {
        let registry = ToolMetadataRegistry::new();

        // Name only
        let name_result = registry.execute_list_tools(ListToolsParams {
            category: Some("project".to_string()),
            query: None,
            detail: Some("name".to_string()),
        });
        assert!(name_result.tools[0].description.is_none());
        assert!(name_result.tools[0].input_schema.is_none());

        // Full
        let full_result = registry.execute_list_tools(ListToolsParams {
            category: Some("project".to_string()),
            query: None,
            detail: Some("full".to_string()),
        });
        assert!(full_result.tools[0].description.is_some());
        assert!(full_result.tools[0].input_schema.is_some());
    }

    #[test]
    fn test_search_scoring() {
        let registry = ToolMetadataRegistry::new();

        let result = registry.execute_list_tools(ListToolsParams {
            category: None,
            query: Some("search code".to_string()),
            detail: Some("summary".to_string()),
        });

        // search_code should be first (exact match)
        assert!(!result.tools.is_empty());
        assert_eq!(result.tools[0].name, "search_code");
    }

    #[test]
    fn test_category_parsing() {
        assert_eq!(
            ToolCategory::from_str("project"),
            Some(ToolCategory::Project)
        );
        assert_eq!(ToolCategory::from_str("SEARCH"), Some(ToolCategory::Search));
        assert_eq!(ToolCategory::from_str("all"), None);
        assert_eq!(ToolCategory::from_str("unknown"), None);
    }

    #[test]
    fn test_initial_tools() {
        let registry = ToolMetadataRegistry::new();
        let initial = registry.get_initial_tools();

        assert_eq!(initial.len(), 2);
        assert!(initial.iter().any(|t| t.name == "list_tools"));
        assert!(initial.iter().any(|t| t.name == "get_status"));
    }

    #[test]
    fn test_all_tools_registered() {
        let registry = ToolMetadataRegistry::new();
        let all = registry.get_all();

        // Should have at least 17 tools
        assert!(
            all.len() >= 17,
            "Expected at least 17 tools, got {}",
            all.len()
        );

        // Check critical tools exist
        assert!(registry.get("search_code").is_some());
        assert!(registry.get("get_callers").is_some());
        assert!(registry.get("analyze_impact").is_some());
        assert!(registry.get("list_tools").is_some());
    }
}
