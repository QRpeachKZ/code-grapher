//! MCP Tools for HTTP Integration Detection.
//!
//! Provides 5 tools for discovering and analyzing HTTP integrations
//! across multiple indexed projects:
//!
//! - `list_integrations` - List all HTTP integration points
//! - `get_api_consumers` - Find who calls a specific endpoint
//! - `get_api_provider` - Find who provides a specific endpoint
//! - `analyze_api_impact` - Analyze impact of API changes
//! - `get_service_graph` - Visualize service dependencies

use code_grapher_core::{
    HttpMethod, IntegrationLink, IntegrationPoint, ProjectRegistry, RiskLevel,
};
use code_grapher_storage::IntegrationStore;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::protocol::{ToolDefinition, ToolResult};

// =============================================================================
// Response Types
// =============================================================================

/// Summary of an integration point for list_integrations.
#[derive(Debug, Clone, Serialize)]
pub struct IntegrationSummary {
    /// HTTP method
    pub method: String,
    /// Path pattern (e.g., "/users/{id}")
    pub path: String,
    /// Number of providers
    pub provider_count: usize,
    /// Number of consumers
    pub consumer_count: usize,
    /// List of provider project names
    pub providers: Vec<String>,
    /// List of consumer project names
    pub consumers: Vec<String>,
}

/// Information about an API consumer.
#[derive(Debug, Clone, Serialize)]
pub struct ConsumerInfo {
    /// Project identifier
    pub project: String,
    /// Function/handler name
    pub function: String,
    /// File path
    pub file: String,
    /// Line number
    pub line: usize,
    /// Match confidence (0.0 - 1.0)
    pub confidence: f32,
    /// Request schema (JSON string) if available
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_schema: Option<String>,
}

impl From<&IntegrationLink> for ConsumerInfo {
    fn from(link: &IntegrationLink) -> Self {
        Self {
            project: link.project_id.clone(),
            function: link.function_name.clone(),
            file: link.file_path.clone(),
            line: 0, // Not stored in IntegrationLink currently
            confidence: link.confidence,
            request_schema: link
                .schema
                .as_ref()
                .map(|s| serde_json::to_string(s).unwrap_or_default()),
        }
    }
}

/// Information about an API provider.
#[derive(Debug, Clone, Serialize)]
pub struct ProviderInfo {
    /// Project identifier
    pub project: String,
    /// Function/handler name
    pub function: String,
    /// File path
    pub file: String,
    /// Line number
    pub line: usize,
    /// Request schema (JSON string) if available
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_schema: Option<String>,
    /// Response schema (JSON string) if available
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<String>,
    /// Docstring/description if available
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docstring: Option<String>,
}

impl From<&IntegrationLink> for ProviderInfo {
    fn from(link: &IntegrationLink) -> Self {
        Self {
            project: link.project_id.clone(),
            function: link.function_name.clone(),
            file: link.file_path.clone(),
            line: 0,
            request_schema: link
                .schema
                .as_ref()
                .map(|s| serde_json::to_string(s).unwrap_or_default()),
            response_schema: None, // Provider might have response schema
            docstring: None,
        }
    }
}

/// API impact analysis report.
#[derive(Debug, Clone, Serialize)]
pub struct ApiImpactReport {
    /// Endpoint being analyzed
    pub endpoint: String,
    /// Type of change being analyzed
    pub change_type: String,
    /// Risk level assessment
    pub risk_level: String,
    /// List of affected consumers
    pub affected_consumers: Vec<ConsumerInfo>,
    /// Recommendations for the change
    pub recommendations: Vec<String>,
}

// =============================================================================
// Integration Tools Registry
// =============================================================================

/// Registry for HTTP integration tools.
pub struct IntegrationToolRegistry {
    /// Integration store for HTTP endpoints
    integration_store: Arc<RwLock<IntegrationStore>>,
    /// Project registry for project information (reserved for future use)
    #[allow(dead_code)]
    project_registry: Arc<RwLock<ProjectRegistry>>,
}

impl IntegrationToolRegistry {
    /// Create a new IntegrationToolRegistry.
    ///
    /// # Arguments
    ///
    /// * `integration_store` - Shared integration store
    /// * `project_registry` - Project registry for metadata
    pub fn new(
        integration_store: Arc<RwLock<IntegrationStore>>,
        project_registry: Arc<RwLock<ProjectRegistry>>,
    ) -> Self {
        Self {
            integration_store,
            project_registry,
        }
    }

    /// Create IntegrationToolRegistry by loading store from data directory.
    ///
    /// # Arguments
    ///
    /// * `data_dir` - Path to global data directory
    /// * `project_registry` - Project registry for metadata
    pub async fn from_data_dir(
        data_dir: PathBuf,
        project_registry: Arc<RwLock<ProjectRegistry>>,
    ) -> code_grapher_core::Result<Self> {
        let store = IntegrationStore::load_or_create(data_dir).await?;
        Ok(Self {
            integration_store: Arc::new(RwLock::new(store)),
            project_registry,
        })
    }

    /// Get tool definitions for all integration tools.
    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![
            self.list_integrations_tool(),
            self.get_api_consumers_tool(),
            self.get_api_provider_tool(),
            self.analyze_api_impact_tool(),
            self.get_service_graph_tool(),
        ]
    }

    // =========================================================================
    // Tool Definitions
    // =========================================================================

    fn list_integrations_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_integrations".to_string(),
            description: r#"List all HTTP integration points across indexed projects.

Shows providers (who serves the endpoint) and consumers (who calls it).

Filters:
- project: Show only integrations involving a specific project
- has_consumers: Only show endpoints that have consumers
- has_providers: Only show endpoints that have providers

Example:
- list_integrations() - show all integrations
- list_integrations(project="user-service") - show integrations for user-service
- list_integrations(has_consumers=true) - show only consumed endpoints"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Filter by project name"
                    },
                    "has_consumers": {
                        "type": "boolean",
                        "description": "Only show endpoints with consumers"
                    },
                    "has_providers": {
                        "type": "boolean",
                        "description": "Only show endpoints with providers"
                    }
                }
            }),
        }
    }

    fn get_api_consumers_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_api_consumers".to_string(),
            description: r#"Find all code that calls a specific HTTP endpoint.

Returns functions/handlers that make HTTP calls to the given path and method.

Arguments:
- path: The endpoint path (e.g., "/users", "/orders/{id}")
- method: HTTP method (GET, POST, PUT, PATCH, DELETE)

Example:
- get_api_consumers(path="/users", method="POST") - find who creates users
- get_api_consumers(path="/orders/{id}", method="GET") - find who fetches orders"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "API endpoint path (e.g., '/users/{id}')"
                    },
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                        "description": "HTTP method"
                    }
                },
                "required": ["path", "method"]
            }),
        }
    }

    fn get_api_provider_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_api_provider".to_string(),
            description: r#"Find who provides (implements) a specific HTTP endpoint.

Returns the handler function that serves the given path and method.

Arguments:
- path: The endpoint path (e.g., "/users", "/orders/{id}")
- method: HTTP method (GET, POST, PUT, PATCH, DELETE)

Example:
- get_api_provider(path="/users", method="POST") - find user creation handler
- get_api_provider(path="/health", method="GET") - find health check handler"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "API endpoint path (e.g., '/users/{id}')"
                    },
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                        "description": "HTTP method"
                    }
                },
                "required": ["path", "method"]
            }),
        }
    }

    fn analyze_api_impact_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "analyze_api_impact".to_string(),
            description: r#"Analyze the potential impact of changing an API endpoint.

Evaluates:
- Risk level (Low/Medium/High/Critical) based on consumer count
- Affected consumers across all projects
- Recommendations for safe migration

Change types:
- "breaking": Removing endpoint or changing contract incompatibly
- "additive": Adding new optional fields or endpoints
- "deprecation": Marking endpoint as deprecated

Example:
- analyze_api_impact(path="/users", method="POST", change_type="breaking")
- analyze_api_impact(path="/orders/{id}", method="GET", change_type="deprecation")"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "API endpoint path"
                    },
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                        "description": "HTTP method"
                    },
                    "change_type": {
                        "type": "string",
                        "enum": ["breaking", "additive", "deprecation"],
                        "description": "Type of change being made"
                    }
                },
                "required": ["path", "method", "change_type"]
            }),
        }
    }

    fn get_service_graph_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "get_service_graph".to_string(),
            description: r#"Visualize HTTP integration dependencies between services.

Generates a graph showing which services call which endpoints.

Formats:
- "mermaid": Mermaid diagram (renders in markdown)
- "dot": Graphviz DOT format
- "json": JSON adjacency list

Options:
- include_internal: Include internal endpoints (default: true)

Example:
- get_service_graph() - default mermaid format
- get_service_graph(format="dot") - for Graphviz
- get_service_graph(format="json") - for programmatic use"#
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": ["mermaid", "dot", "json"],
                        "default": "mermaid",
                        "description": "Output format"
                    },
                    "include_internal": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include internal-only endpoints"
                    }
                }
            }),
        }
    }

    // =========================================================================
    // Tool Execution
    // =========================================================================

    /// Execute an integration tool by name.
    pub async fn execute_tool(
        &self,
        name: &str,
        params: Value,
    ) -> code_grapher_core::Result<ToolResult> {
        match name {
            "list_integrations" => self.list_integrations(params).await,
            "get_api_consumers" => self.get_api_consumers(params).await,
            "get_api_provider" => self.get_api_provider(params).await,
            "analyze_api_impact" => self.analyze_api_impact(params).await,
            "get_service_graph" => self.get_service_graph(params).await,
            _ => Ok(ToolResult::error(format!(
                "Unknown integration tool: {}",
                name
            ))),
        }
    }

    // =========================================================================
    // Tool Implementations
    // =========================================================================

    async fn list_integrations(&self, params: Value) -> code_grapher_core::Result<ToolResult> {
        let project_filter = params["project"].as_str();
        let has_consumers = params["has_consumers"].as_bool();
        let has_providers = params["has_providers"].as_bool();

        let store = self.integration_store.read().await;

        // Get integrations based on filter
        let integrations: Vec<IntegrationPoint> = if let Some(project) = project_filter {
            store.list_by_project(project).await?
        } else {
            store.list_integrations().await?
        };

        // Apply additional filters
        let filtered: Vec<&IntegrationPoint> = integrations
            .iter()
            .filter(|i| {
                if let Some(true) = has_consumers {
                    if i.consumers.is_empty() {
                        return false;
                    }
                }
                if let Some(true) = has_providers {
                    if i.providers.is_empty() {
                        return false;
                    }
                }
                true
            })
            .collect();

        if filtered.is_empty() {
            let mut msg = String::from("No HTTP integrations found");
            if project_filter.is_some() || has_consumers.is_some() || has_providers.is_some() {
                msg.push_str(" matching filters");
            }
            msg.push_str(".\n\n");
            msg.push_str(
                "To detect integrations, index projects with FastAPI endpoints or HTTP calls.\n",
            );
            return Ok(ToolResult::success(msg));
        }

        // Build summaries
        let summaries: Vec<IntegrationSummary> = filtered
            .iter()
            .map(|i| IntegrationSummary {
                method: i.method.as_str().to_string(),
                path: i.path_pattern.clone(),
                provider_count: i.providers.len(),
                consumer_count: i.consumers.len(),
                providers: i.providers.iter().map(|l| l.project_id.clone()).collect(),
                consumers: i.consumers.iter().map(|l| l.project_id.clone()).collect(),
            })
            .collect();

        // Format output
        let output = self.format_integration_list(&summaries);
        Ok(ToolResult::success(output))
    }

    async fn get_api_consumers(&self, params: Value) -> code_grapher_core::Result<ToolResult> {
        let path = params["path"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing 'path' parameter".to_string())
        })?;

        let method_str = params["method"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing 'method' parameter".to_string())
        })?;

        let method = HttpMethod::parse(method_str).ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError(format!(
                "Invalid HTTP method: {}",
                method_str
            ))
        })?;

        let store = self.integration_store.read().await;
        let consumers = store.get_consumers(method, path).await?;

        if consumers.is_empty() {
            return Ok(ToolResult::success(format!(
                "No consumers found for {} {}\n\n\
                This endpoint is either:\n\
                - Not called by any indexed project\n\
                - Called dynamically (URL constructed at runtime)\n",
                method_str, path
            )));
        }

        let consumer_infos: Vec<ConsumerInfo> = consumers.iter().map(ConsumerInfo::from).collect();
        let output = self.format_consumers(method_str, path, &consumer_infos);
        Ok(ToolResult::success(output))
    }

    async fn get_api_provider(&self, params: Value) -> code_grapher_core::Result<ToolResult> {
        let path = params["path"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing 'path' parameter".to_string())
        })?;

        let method_str = params["method"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing 'method' parameter".to_string())
        })?;

        let method = HttpMethod::parse(method_str).ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError(format!(
                "Invalid HTTP method: {}",
                method_str
            ))
        })?;

        let store = self.integration_store.read().await;
        let providers = store.get_providers(method, path).await?;

        if providers.is_empty() {
            return Ok(ToolResult::success(format!(
                "No provider found for {} {}\n\n\
                This endpoint is either:\n\
                - Not defined in any indexed project\n\
                - Defined with dynamic route registration\n\
                - Using unsupported framework\n",
                method_str, path
            )));
        }

        // Usually there's one provider, but could be multiple (different implementations)
        let provider_infos: Vec<ProviderInfo> = providers.iter().map(ProviderInfo::from).collect();
        let output = self.format_providers(method_str, path, &provider_infos);
        Ok(ToolResult::success(output))
    }

    async fn analyze_api_impact(&self, params: Value) -> code_grapher_core::Result<ToolResult> {
        let path = params["path"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing 'path' parameter".to_string())
        })?;

        let method_str = params["method"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing 'method' parameter".to_string())
        })?;

        let change_type = params["change_type"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError(
                "Missing 'change_type' parameter".to_string(),
            )
        })?;

        let method = HttpMethod::parse(method_str).ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError(format!(
                "Invalid HTTP method: {}",
                method_str
            ))
        })?;

        let store = self.integration_store.read().await;
        let consumers = store.get_consumers(method, path).await?;

        let consumer_count = consumers.len();
        let unique_projects: HashSet<_> = consumers.iter().map(|c| &c.project_id).collect();
        let project_count = unique_projects.len();

        // Determine risk level
        let risk_level = self.calculate_risk_level(consumer_count, project_count, change_type);

        // Build recommendations
        let recommendations =
            self.generate_recommendations(change_type, consumer_count, &consumers);

        let consumer_infos: Vec<ConsumerInfo> = consumers.iter().map(ConsumerInfo::from).collect();

        let report = ApiImpactReport {
            endpoint: format!("{} {}", method_str, path),
            change_type: change_type.to_string(),
            risk_level: risk_level.as_plain_str().to_string(),
            affected_consumers: consumer_infos,
            recommendations,
        };

        let output = self.format_impact_report(&report);
        Ok(ToolResult::success(output))
    }

    async fn get_service_graph(&self, params: Value) -> code_grapher_core::Result<ToolResult> {
        let format = params["format"].as_str().unwrap_or("mermaid");
        let include_internal = params["include_internal"].as_bool().unwrap_or(true);

        let store = self.integration_store.read().await;
        let integrations = store.list_integrations().await?;

        if integrations.is_empty() {
            return Ok(ToolResult::success(
                "No HTTP integrations found.\n\n\
                Index projects with FastAPI endpoints or HTTP calls to see the service graph.\n"
                    .to_string(),
            ));
        }

        // Build adjacency structure: service -> (endpoints provided, endpoints consumed)
        let graph = self.build_service_graph(&integrations, include_internal);

        let output = match format {
            "mermaid" => self.format_mermaid_graph(&graph, &integrations),
            "dot" => self.format_dot_graph(&graph, &integrations),
            "json" => self.format_json_graph(&graph, &integrations),
            _ => return Ok(ToolResult::error(format!("Unknown format: {}", format))),
        };

        Ok(ToolResult::success(output))
    }

    // =========================================================================
    // Helper Methods
    // =========================================================================

    fn calculate_risk_level(
        &self,
        consumer_count: usize,
        project_count: usize,
        change_type: &str,
    ) -> RiskLevel {
        match change_type {
            "breaking" => {
                if consumer_count == 0 {
                    RiskLevel::Low
                } else if consumer_count <= 2 && project_count <= 1 {
                    RiskLevel::Medium
                } else if consumer_count <= 5 || project_count <= 2 {
                    RiskLevel::High
                } else {
                    RiskLevel::Critical
                }
            }
            "deprecation" => {
                if consumer_count == 0 {
                    RiskLevel::Low
                } else if consumer_count <= 5 {
                    RiskLevel::Medium
                } else {
                    RiskLevel::High
                }
            }
            "additive" => RiskLevel::Low,
            _ => RiskLevel::Medium,
        }
    }

    fn generate_recommendations(
        &self,
        change_type: &str,
        consumer_count: usize,
        consumers: &[IntegrationLink],
    ) -> Vec<String> {
        let mut recommendations = Vec::new();

        match change_type {
            "breaking" => {
                if consumer_count > 0 {
                    recommendations
                        .push("Consider versioning the API (e.g., /v2/users)".to_string());
                    recommendations
                        .push("Coordinate with consumer teams before deployment".to_string());

                    let projects: HashSet<_> = consumers.iter().map(|c| &c.project_id).collect();
                    for project in projects {
                        recommendations.push(format!("Update {} to use new API", project));
                    }
                }
                recommendations.push("Add deprecation headers to old endpoint".to_string());
            }
            "deprecation" => {
                recommendations.push("Add 'Deprecation' header with sunset date".to_string());
                recommendations.push("Document migration path in API docs".to_string());
                if consumer_count > 0 {
                    recommendations
                        .push("Notify consumer teams of deprecation timeline".to_string());
                }
            }
            "additive" => {
                recommendations
                    .push("Ensure new fields are optional for backwards compatibility".to_string());
                recommendations.push("Update API documentation".to_string());
            }
            _ => {}
        }

        recommendations
    }

    fn build_service_graph(
        &self,
        integrations: &[IntegrationPoint],
        include_internal: bool,
    ) -> HashMap<String, ServiceNode> {
        let mut graph: HashMap<String, ServiceNode> = HashMap::new();

        for integration in integrations {
            let endpoint_key = format!(
                "{} {}",
                integration.method.as_str(),
                integration.path_pattern
            );

            // Skip internal if requested
            if !include_internal && integration.consumers.is_empty() {
                continue;
            }

            // Add providers
            for provider in &integration.providers {
                let node =
                    graph
                        .entry(provider.project_id.clone())
                        .or_insert_with(|| ServiceNode {
                            name: provider.project_id.clone(),
                            provides: Vec::new(),
                            consumes: Vec::new(),
                        });
                if !node.provides.contains(&endpoint_key) {
                    node.provides.push(endpoint_key.clone());
                }
            }

            // Add consumers
            for consumer in &integration.consumers {
                let node =
                    graph
                        .entry(consumer.project_id.clone())
                        .or_insert_with(|| ServiceNode {
                            name: consumer.project_id.clone(),
                            provides: Vec::new(),
                            consumes: Vec::new(),
                        });
                if !node.consumes.contains(&endpoint_key) {
                    node.consumes.push(endpoint_key.clone());
                }
            }
        }

        graph
    }

    // =========================================================================
    // Formatting Methods
    // =========================================================================

    fn format_integration_list(&self, summaries: &[IntegrationSummary]) -> String {
        let mut output = String::from("HTTP Integrations\n");
        output.push_str(&"=".repeat(50));
        output.push_str("\n\n");

        for summary in summaries {
            output.push_str(&format!(
                "{} {} ({} providers, {} consumers)\n",
                summary.method, summary.path, summary.provider_count, summary.consumer_count
            ));

            if !summary.providers.is_empty() {
                output.push_str("  Providers:\n");
                for p in &summary.providers {
                    output.push_str(&format!("    - {}\n", p));
                }
            }

            if !summary.consumers.is_empty() {
                output.push_str("  Consumers:\n");
                for c in &summary.consumers {
                    output.push_str(&format!("    - {}\n", c));
                }
            }

            output.push('\n');
        }

        output
    }

    fn format_consumers(&self, method: &str, path: &str, consumers: &[ConsumerInfo]) -> String {
        let mut output = format!("Consumers of {} {}\n", method, path);
        output.push_str(&"=".repeat(50));
        output.push_str(&format!("\n\nFound {} consumers:\n\n", consumers.len()));

        for (i, consumer) in consumers.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} (project: {})\n",
                i + 1,
                consumer.function,
                consumer.project
            ));
            output.push_str(&format!("   File: {}:{}\n", consumer.file, consumer.line));
            output.push_str(&format!(
                "   Confidence: {:.0}%\n",
                consumer.confidence * 100.0
            ));

            if let Some(ref schema) = consumer.request_schema {
                output.push_str(&format!("   Request: {}\n", schema));
            }

            output.push('\n');
        }

        output
    }

    fn format_providers(&self, method: &str, path: &str, providers: &[ProviderInfo]) -> String {
        let mut output = format!("Provider of {} {}\n", method, path);
        output.push_str(&"=".repeat(50));
        output.push_str("\n\n");

        for (i, provider) in providers.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} (project: {})\n",
                i + 1,
                provider.function,
                provider.project
            ));
            output.push_str(&format!("   File: {}:{}\n", provider.file, provider.line));

            if let Some(ref schema) = provider.request_schema {
                output.push_str(&format!("   Request schema: {}\n", schema));
            }

            if let Some(ref schema) = provider.response_schema {
                output.push_str(&format!("   Response schema: {}\n", schema));
            }

            if let Some(ref doc) = provider.docstring {
                output.push_str(&format!("   Description: {}\n", doc));
            }

            output.push('\n');
        }

        output
    }

    fn format_impact_report(&self, report: &ApiImpactReport) -> String {
        let risk_emoji = match report.risk_level.as_str() {
            "low" => "[Low]",
            "medium" => "[Medium]",
            "high" => "[High]",
            "critical" => "[CRITICAL]",
            _ => "[Unknown]",
        };

        let mut output = format!("API Impact Analysis: {}\n", report.endpoint);
        output.push_str(&"=".repeat(50));
        output.push_str("\n\n");

        output.push_str(&format!("Change type: {}\n", report.change_type));
        output.push_str(&format!(
            "Risk level: {} {}\n\n",
            risk_emoji, report.risk_level
        ));

        if report.affected_consumers.is_empty() {
            output.push_str("No consumers affected by this change.\n\n");
        } else {
            output.push_str(&format!(
                "Affected consumers ({}):\n",
                report.affected_consumers.len()
            ));

            for consumer in &report.affected_consumers {
                output.push_str(&format!(
                    "  - {} in {} ({}:{})\n",
                    consumer.function, consumer.project, consumer.file, consumer.line
                ));
            }
            output.push('\n');
        }

        if !report.recommendations.is_empty() {
            output.push_str("Recommendations:\n");
            for (i, rec) in report.recommendations.iter().enumerate() {
                output.push_str(&format!("  {}. {}\n", i + 1, rec));
            }
        }

        output
    }

    fn format_mermaid_graph(
        &self,
        graph: &HashMap<String, ServiceNode>,
        integrations: &[IntegrationPoint],
    ) -> String {
        let mut output = String::from("Service Graph (Mermaid)\n");
        output.push_str(&"=".repeat(50));
        output.push_str("\n\n```mermaid\ngraph LR\n");

        // Create subgraphs for each service
        for (service_name, node) in graph {
            let safe_name = sanitize_mermaid_id(service_name);
            output.push_str(&format!("    subgraph {}\n", safe_name));

            for endpoint in &node.provides {
                let endpoint_id = sanitize_mermaid_id(&format!("{}_{}", service_name, endpoint));
                output.push_str(&format!("        {}[{}]\n", endpoint_id, endpoint));
            }

            output.push_str("    end\n");
        }

        output.push('\n');

        // Add edges for consumer relationships
        for integration in integrations {
            let endpoint_key = format!(
                "{} {}",
                integration.method.as_str(),
                integration.path_pattern
            );

            for consumer in &integration.consumers {
                for provider in &integration.providers {
                    let consumer_id = sanitize_mermaid_id(&consumer.project_id);
                    let provider_endpoint_id =
                        sanitize_mermaid_id(&format!("{}_{}", provider.project_id, endpoint_key));

                    output.push_str(&format!(
                        "    {} -->|calls| {}\n",
                        consumer_id, provider_endpoint_id
                    ));
                }
            }
        }

        output.push_str("```\n");
        output
    }

    fn format_dot_graph(
        &self,
        graph: &HashMap<String, ServiceNode>,
        integrations: &[IntegrationPoint],
    ) -> String {
        let mut output = String::from("Service Graph (DOT)\n");
        output.push_str(&"=".repeat(50));
        output.push_str("\n\n```dot\ndigraph ServiceGraph {\n");
        output.push_str("    rankdir=LR;\n");
        output.push_str("    node [shape=box];\n\n");

        // Create clusters for each service
        for (service_name, node) in graph {
            let safe_name = sanitize_dot_id(service_name);
            output.push_str(&format!("    subgraph cluster_{} {{\n", safe_name));
            output.push_str(&format!("        label=\"{}\";\n", service_name));

            for endpoint in &node.provides {
                let endpoint_id = sanitize_dot_id(&format!("{}_{}", service_name, endpoint));
                output.push_str(&format!(
                    "        {} [label=\"{}\"];\n",
                    endpoint_id, endpoint
                ));
            }

            output.push_str("    }\n\n");
        }

        // Add edges
        for integration in integrations {
            let endpoint_key = format!(
                "{} {}",
                integration.method.as_str(),
                integration.path_pattern
            );

            for consumer in &integration.consumers {
                for provider in &integration.providers {
                    let consumer_id = sanitize_dot_id(&consumer.project_id);
                    let provider_endpoint_id =
                        sanitize_dot_id(&format!("{}_{}", provider.project_id, endpoint_key));

                    output.push_str(&format!(
                        "    {} -> {} [label=\"calls\"];\n",
                        consumer_id, provider_endpoint_id
                    ));
                }
            }
        }

        output.push_str("}\n```\n");
        output
    }

    fn format_json_graph(
        &self,
        graph: &HashMap<String, ServiceNode>,
        integrations: &[IntegrationPoint],
    ) -> String {
        // Build JSON structure
        let services: Vec<_> = graph
            .iter()
            .map(|(name, node)| {
                json!({
                    "name": name,
                    "provides": node.provides,
                    "consumes": node.consumes
                })
            })
            .collect();

        let edges: Vec<_> = integrations
            .iter()
            .flat_map(|i| {
                let endpoint = format!("{} {}", i.method.as_str(), i.path_pattern);
                i.consumers
                    .iter()
                    .flat_map(|c| {
                        let endpoint_clone = endpoint.clone();
                        let consumer_id = c.project_id.clone();
                        i.providers.iter().map(move |p| {
                            json!({
                                "from": consumer_id.clone(),
                                "to": p.project_id,
                                "endpoint": endpoint_clone.clone()
                            })
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        let graph_json = json!({
            "services": services,
            "edges": edges
        });

        let mut output = String::from("Service Graph (JSON)\n");
        output.push_str(&"=".repeat(50));
        output.push_str("\n\n```json\n");
        output.push_str(&serde_json::to_string_pretty(&graph_json).unwrap_or_default());
        output.push_str("\n```\n");
        output
    }
}

// =============================================================================
// Helper Types
// =============================================================================

/// Service node in the graph.
struct ServiceNode {
    #[allow(dead_code)]
    name: String,
    provides: Vec<String>,
    consumes: Vec<String>,
}

/// Sanitize string for Mermaid node ID.
fn sanitize_mermaid_id(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Sanitize string for DOT node ID.
fn sanitize_dot_id(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_mermaid_id() {
        assert_eq!(sanitize_mermaid_id("user-service"), "user_service");
        assert_eq!(sanitize_mermaid_id("GET /users"), "GET__users");
        assert_eq!(sanitize_mermaid_id("simple"), "simple");
    }

    #[tokio::test]
    async fn test_calculate_risk_level() {
        let temp_dir = std::env::temp_dir().join("code-grapher-test-integration");
        let _ = std::fs::create_dir_all(&temp_dir);

        let store = IntegrationStore::new(temp_dir.clone())
            .await
            .expect("Failed to create integration store");

        let registry = IntegrationToolRegistry {
            integration_store: Arc::new(RwLock::new(store)),
            project_registry: Arc::new(RwLock::new(ProjectRegistry::default())),
        };

        // Breaking changes
        assert_eq!(
            registry.calculate_risk_level(0, 0, "breaking"),
            RiskLevel::Low
        );
        assert_eq!(
            registry.calculate_risk_level(2, 1, "breaking"),
            RiskLevel::Medium
        );
        assert_eq!(
            registry.calculate_risk_level(5, 2, "breaking"),
            RiskLevel::High
        );
        assert_eq!(
            registry.calculate_risk_level(10, 5, "breaking"),
            RiskLevel::Critical
        );

        // Additive changes are always low risk
        assert_eq!(
            registry.calculate_risk_level(100, 50, "additive"),
            RiskLevel::Low
        );

        // Cleanup
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
