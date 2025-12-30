//! Remote repository MCP tools.
//!
//! This module provides MCP tools for remote Git repository operations:
//! - `remote_index`: Index a remote Git repository
//! - `list_remote_sources`: List configured Git providers and repositories

use crate::protocol::{ToolDefinition, ToolResult};
use code_grapher_core::Result;
use code_grapher_git_provider::{
    BitbucketProvider, BranchTag, CloneOptions, GitCloner, GitHubProvider, GitLabProvider,
    GitProvider, GitProviderKind,
};
use serde_json::{json, Value};
use std::path::PathBuf;
use tracing::{info, warn};

/// Registry for remote repository tools.
pub struct RemoteToolRegistry {
    /// Path to store provider configurations
    config_dir: PathBuf,
}

impl RemoteToolRegistry {
    /// Creates a new RemoteToolRegistry.
    ///
    /// # Arguments
    /// * `config_dir` - Directory where provider configs are stored
    pub fn new(config_dir: PathBuf) -> Self {
        Self { config_dir }
    }

    /// Creates a registry with default config directory.
    pub fn with_default_config() -> Result<Self> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher").ok_or_else(|| {
            code_grapher_core::CodeGrapherError::ConfigError(
                "Failed to get project directories".to_string(),
            )
        })?;

        Ok(Self {
            config_dir: dirs.config_dir().to_path_buf(),
        })
    }

    /// Returns tool definitions for remote operations.
    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        vec![self.remote_index_tool(), self.list_remote_sources_tool()]
    }

    /// Tool definition for `remote_index`.
    fn remote_index_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "remote_index".to_string(),
            description: r#"Index a remote Git repository.

Clones the repository, indexes it, and stores with branch tagging.

# Arguments
- `repo` (required): Repository URL or owner/repo format
- `branch` (optional): Specific branch to index
- `tag` (optional): Branch tag for filtering (main, develop)

# Examples
- remote_index(repo="rust-lang/rust")
- remote_index(repo="https://github.com/user/repo", branch="develop", tag="develop")
"#
            .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Repository URL or owner/repo format"
                    },
                    "branch": {
                        "type": "string",
                        "description": "Specific branch to index (optional)"
                    },
                    "tag": {
                        "type": "string",
                        "enum": ["main", "develop"],
                        "default": "main",
                        "description": "Branch tag for filtering"
                    }
                },
                "required": ["repo"]
            }),
        }
    }

    /// Tool definition for `list_remote_sources`.
    fn list_remote_sources_tool(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_remote_sources".to_string(),
            description: r#"List configured Git providers and their repositories.

Shows available providers (GitHub, GitLab, Bitbucket) and optionally lists
repositories from a specific provider.

# Arguments
- `provider` (optional): Filter by provider type

# Examples
- list_remote_sources()
- list_remote_sources(provider="github")
"#
            .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "provider": {
                        "type": "string",
                        "enum": ["github", "gitlab", "bitbucket"],
                        "description": "Filter by provider"
                    }
                }
            }),
        }
    }

    /// Executes a remote tool by name.
    pub async fn execute_tool(&self, name: &str, params: Value) -> Result<ToolResult> {
        match name {
            "remote_index" => self.execute_remote_index(params).await,
            "list_remote_sources" => self.execute_list_remote_sources(params).await,
            _ => Ok(ToolResult::error(format!("Unknown remote tool: {}", name))),
        }
    }

    /// Executes the `remote_index` tool.
    async fn execute_remote_index(&self, params: Value) -> Result<ToolResult> {
        let repo = params["repo"].as_str().ok_or_else(|| {
            code_grapher_core::CodeGrapherError::McpError("Missing repo parameter".to_string())
        })?;

        let branch = params["branch"].as_str().map(String::from);
        let tag_str = params["tag"].as_str().unwrap_or("main");

        let branch_tag: BranchTag = tag_str.parse().map_err(|e: String| {
            code_grapher_core::CodeGrapherError::McpError(format!("Invalid tag: {}", e))
        })?;

        info!(
            "Remote index requested: repo={}, branch={:?}, tag={}",
            repo, branch, branch_tag
        );

        // Parse repository reference
        let parse_result = self.parse_repo_ref(repo).await;

        let (provider_kind, owner, repo_name, clone_url) = match parse_result {
            Ok(result) => result,
            Err(e) => {
                return Ok(ToolResult::error(format!(
                    "Failed to parse repository: {}",
                    e
                )));
            }
        };

        // Determine target branch
        let target_branch = match branch {
            Some(b) => b,
            None => {
                // Try to find branch by tag
                match self.get_provider(provider_kind) {
                    Ok(provider) => {
                        match provider
                            .find_branch_by_tag(&owner, &repo_name, branch_tag)
                            .await
                        {
                            Ok(Some(branch_info)) => branch_info.name,
                            _ => {
                                // Fallback to default branch
                                match provider.get_repository(&owner, &repo_name).await {
                                    Ok(repo_info) => repo_info.default_branch,
                                    Err(e) => {
                                        return Ok(ToolResult::error(format!(
                                            "Failed to get repository info: {}",
                                            e
                                        )));
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        return Ok(ToolResult::error(format!("Failed to get provider: {}", e)));
                    }
                }
            }
        };

        // Clone repository
        let clone_result = GitCloner::clone(
            &clone_url,
            &CloneOptions {
                branch: Some(target_branch.clone()),
                shallow: true,
                timeout_secs: 300,
            },
        )
        .await;

        let clone_result = match clone_result {
            Ok(r) => r,
            Err(e) => {
                return Ok(ToolResult::error(format!("Clone failed: {}", e)));
            }
        };

        let mut output = format!("Cloned {}/{} successfully\n\n", owner, repo_name);
        output.push_str(&format!("Path: {:?}\n", clone_result.path));
        output.push_str(&format!("Branch: {} ({})\n", target_branch, branch_tag));
        output.push_str(&format!("Commit: {}\n\n", clone_result.short_sha()));
        output.push_str("To complete indexing, run:\n");
        output.push_str(&format!(
            "  code-grapher index --project {:?}\n",
            clone_result.path
        ));

        // Note: Full indexing integration would call IndexCommand here.
        // For now, we return the clone result and instructions.
        // The CLI remote command handles full indexing.

        Ok(ToolResult::success(output))
    }

    /// Executes the `list_remote_sources` tool.
    async fn execute_list_remote_sources(&self, params: Value) -> Result<ToolResult> {
        let provider_filter = params["provider"].as_str().map(|s| s.to_lowercase());

        let providers_file = self.config_dir.join("providers.json");

        if !providers_file.exists() {
            let mut output = String::from("No providers configured.\n\n");
            output.push_str("Add a provider with:\n");
            output.push_str("  code-grapher remote add github --token <PAT>\n");
            output.push_str("  code-grapher remote add gitlab --token <PAT>\n");
            output.push_str(
                "  code-grapher remote add bitbucket --username <USER> --token <APP_PASSWORD>\n",
            );
            return Ok(ToolResult::success(output));
        }

        let content = std::fs::read_to_string(&providers_file).map_err(|e| {
            code_grapher_core::CodeGrapherError::ConfigError(format!(
                "Failed to read providers.json: {}",
                e
            ))
        })?;

        let providers: serde_json::Value = serde_json::from_str(&content).map_err(|e| {
            code_grapher_core::CodeGrapherError::ConfigError(format!(
                "Failed to parse providers.json: {}",
                e
            ))
        })?;

        let mut output = String::from("Configured Git Providers\n");
        output.push_str("========================\n\n");

        let map = match providers.as_object() {
            Some(m) => m,
            None => {
                return Ok(ToolResult::success(
                    "No providers configured (invalid format).\n".to_string(),
                ));
            }
        };

        if map.is_empty() {
            return Ok(ToolResult::success(
                "No providers configured.\n".to_string(),
            ));
        }

        let mut found = false;
        for (name, config) in map {
            // Apply filter if specified
            if let Some(ref filter) = provider_filter {
                if name.to_lowercase() != *filter {
                    continue;
                }
            }

            found = true;
            let base_url = config
                .get("base_url")
                .and_then(|v| v.as_str())
                .unwrap_or("(default)");
            let has_token = config.get("token").and_then(|v| v.as_str()).is_some();

            output.push_str(&format!(
                "{} [token: {}]\n",
                name,
                if has_token { "configured" } else { "missing" }
            ));
            output.push_str(&format!("  URL: {}\n\n", base_url));

            // If provider filter is active, try to list repositories
            if provider_filter.is_some() {
                let kind: std::result::Result<GitProviderKind, _> = name.parse();
                if let Ok(kind) = kind {
                    if let Ok(provider) = self.get_provider(kind) {
                        match provider.list_all_repositories().await {
                            Ok(repos) => {
                                output.push_str(&format!("  Repositories ({}):\n", repos.len()));
                                for repo in repos.iter().take(10) {
                                    let visibility =
                                        if repo.is_private { "private" } else { "public" };
                                    output.push_str(&format!(
                                        "    - {} [{}]\n",
                                        repo.full_name, visibility
                                    ));
                                }
                                if repos.len() > 10 {
                                    output.push_str(&format!(
                                        "    ... and {} more\n",
                                        repos.len() - 10
                                    ));
                                }
                            }
                            Err(e) => {
                                warn!("Failed to list repositories: {}", e);
                                output
                                    .push_str(&format!("  (Failed to list repositories: {})\n", e));
                            }
                        }
                    }
                }
            }
        }

        if !found {
            if let Some(filter) = provider_filter {
                output = format!(
                    "Provider '{}' not configured.\n\nAvailable providers:\n",
                    filter
                );
                for name in map.keys() {
                    output.push_str(&format!("  - {}\n", name));
                }
            }
        }

        Ok(ToolResult::success(output))
    }

    /// Parse repository reference (URL or owner/repo format).
    async fn parse_repo_ref(
        &self,
        repo_ref: &str,
    ) -> std::result::Result<(GitProviderKind, String, String, String), String> {
        // Try parsing as URL first
        if repo_ref.starts_with("https://") || repo_ref.starts_with("git@") {
            let (provider_kind, owner, repo) = parse_git_url(repo_ref)?;
            let provider = self
                .get_provider(provider_kind)
                .map_err(|e| e.to_string())?;
            let repo_info = provider
                .get_repository(&owner, &repo)
                .await
                .map_err(|e| e.to_string())?;
            let clone_url = provider.authenticated_clone_url(&repo_info);
            return Ok((provider_kind, owner, repo, clone_url));
        }

        // Try parsing as owner/repo format
        if repo_ref.contains('/') {
            let parts: Vec<&str> = repo_ref.split('/').collect();
            if parts.len() == 2 {
                let owner = parts[0].to_string();
                let repo = parts[1].to_string();

                // Try each configured provider
                for kind in [
                    GitProviderKind::GitHub,
                    GitProviderKind::GitLab,
                    GitProviderKind::Bitbucket,
                ] {
                    if let Ok(provider) = self.get_provider(kind) {
                        if let Ok(repo_info) = provider.get_repository(&owner, &repo).await {
                            let clone_url = provider.authenticated_clone_url(&repo_info);
                            return Ok((kind, owner, repo, clone_url));
                        }
                    }
                }

                return Err(format!(
                    "Repository {}/{} not found in any configured provider",
                    owner, repo
                ));
            }
        }

        Err(format!(
            "Cannot parse repository reference: {}. Expected URL or owner/repo format.",
            repo_ref
        ))
    }

    /// Load provider configuration from disk.
    #[allow(clippy::type_complexity)]
    fn load_provider_config(
        &self,
        kind: GitProviderKind,
    ) -> std::result::Result<Option<(Option<String>, Option<String>, Option<String>)>, String> {
        let providers_file = self.config_dir.join("providers.json");

        if !providers_file.exists() {
            return Ok(None);
        }

        let content = std::fs::read_to_string(&providers_file).map_err(|e| e.to_string())?;
        let providers: serde_json::Value =
            serde_json::from_str(&content).map_err(|e| e.to_string())?;

        if let Some(config) = providers.get(kind.to_string()) {
            let token = config
                .get("token")
                .and_then(|v| v.as_str().map(String::from));
            let username = config
                .get("username")
                .and_then(|v| v.as_str().map(String::from));
            let base_url = config
                .get("base_url")
                .and_then(|v| v.as_str().map(String::from));
            Ok(Some((token, username, base_url)))
        } else {
            Ok(None)
        }
    }

    /// Create a provider instance from stored configuration or environment.
    fn get_provider(
        &self,
        kind: GitProviderKind,
    ) -> std::result::Result<Box<dyn GitProvider>, String> {
        // First try to load from config file
        if let Ok(Some((token, username, base_url))) = self.load_provider_config(kind) {
            return self.create_provider(kind, token, username, base_url);
        }

        // Fallback to environment variables
        match kind {
            GitProviderKind::GitHub => {
                let token = std::env::var("GITHUB_TOKEN").map_err(|_| "GITHUB_TOKEN not set")?;
                let base_url = std::env::var("GITHUB_URL").ok();
                GitHubProvider::new(token, base_url)
                    .map(|p| Box::new(p) as Box<dyn GitProvider>)
                    .map_err(|e| e.to_string())
            }
            GitProviderKind::GitLab => {
                let token = std::env::var("GITLAB_TOKEN").map_err(|_| "GITLAB_TOKEN not set")?;
                let base_url = std::env::var("GITLAB_URL").ok();
                GitLabProvider::new(token, base_url)
                    .map(|p| Box::new(p) as Box<dyn GitProvider>)
                    .map_err(|e| e.to_string())
            }
            GitProviderKind::Bitbucket => {
                let username = std::env::var("BITBUCKET_USERNAME")
                    .map_err(|_| "BITBUCKET_USERNAME not set")?;
                let password = std::env::var("BITBUCKET_APP_PASSWORD")
                    .map_err(|_| "BITBUCKET_APP_PASSWORD not set")?;
                let base_url = std::env::var("BITBUCKET_URL").ok();
                BitbucketProvider::new(username, password, base_url)
                    .map(|p| Box::new(p) as Box<dyn GitProvider>)
                    .map_err(|e| e.to_string())
            }
            GitProviderKind::Generic => Err("Generic provider cannot be instantiated".to_string()),
        }
    }

    /// Create a provider instance from credentials.
    fn create_provider(
        &self,
        kind: GitProviderKind,
        token: Option<String>,
        username: Option<String>,
        base_url: Option<String>,
    ) -> std::result::Result<Box<dyn GitProvider>, String> {
        match kind {
            GitProviderKind::GitHub => {
                let token = token.ok_or("Token required for GitHub")?;
                GitHubProvider::new(token, base_url)
                    .map(|p| Box::new(p) as Box<dyn GitProvider>)
                    .map_err(|e| e.to_string())
            }
            GitProviderKind::GitLab => {
                let token = token.ok_or("Token required for GitLab")?;
                GitLabProvider::new(token, base_url)
                    .map(|p| Box::new(p) as Box<dyn GitProvider>)
                    .map_err(|e| e.to_string())
            }
            GitProviderKind::Bitbucket => {
                let username = username.ok_or("Username required for Bitbucket")?;
                let password = token.ok_or("App password required for Bitbucket")?;
                BitbucketProvider::new(username, password, base_url)
                    .map(|p| Box::new(p) as Box<dyn GitProvider>)
                    .map_err(|e| e.to_string())
            }
            GitProviderKind::Generic => Err("Generic provider cannot be instantiated".to_string()),
        }
    }
}

/// Parse a Git URL and extract provider, owner, and repository name.
fn parse_git_url(url: &str) -> std::result::Result<(GitProviderKind, String, String), String> {
    // Handle SSH URLs (git@github.com:owner/repo.git)
    if url.starts_with("git@") {
        let parts: Vec<&str> = url.splitn(2, ':').collect();
        if parts.len() != 2 {
            return Err(format!("Invalid SSH URL format: {}", url));
        }

        let host = parts[0].strip_prefix("git@").unwrap_or(parts[0]);
        let path = parts[1].trim_end_matches(".git");
        let path_parts: Vec<&str> = path.split('/').collect();

        if path_parts.len() < 2 {
            return Err(format!("Cannot extract owner/repo from SSH URL: {}", url));
        }

        let provider = match host {
            h if h.contains("github") => GitProviderKind::GitHub,
            h if h.contains("gitlab") => GitProviderKind::GitLab,
            h if h.contains("bitbucket") => GitProviderKind::Bitbucket,
            _ => GitProviderKind::Generic,
        };

        return Ok((
            provider,
            path_parts[0].to_string(),
            path_parts[1].to_string(),
        ));
    }

    // Handle HTTPS URLs
    let parsed = url::Url::parse(url).map_err(|e| format!("Invalid URL: {}", e))?;

    let host = parsed
        .host_str()
        .ok_or_else(|| "No host in URL".to_string())?;

    let provider = match host {
        h if h.contains("github") => GitProviderKind::GitHub,
        h if h.contains("gitlab") => GitProviderKind::GitLab,
        h if h.contains("bitbucket") => GitProviderKind::Bitbucket,
        _ => GitProviderKind::Generic,
    };

    let path = parsed.path().trim_matches('/').trim_end_matches(".git");
    let parts: Vec<&str> = path.split('/').collect();

    if parts.len() < 2 {
        return Err(format!("Cannot extract owner/repo from URL: {}", url));
    }

    Ok((provider, parts[0].to_string(), parts[1].to_string()))
}

/// Check if a tool name is a remote tool.
pub fn is_remote_tool(name: &str) -> bool {
    matches!(name, "remote_index" | "list_remote_sources")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_git_url_https_github() {
        let (provider, owner, repo) =
            parse_git_url("https://github.com/rust-lang/rust.git").unwrap();
        assert_eq!(provider, GitProviderKind::GitHub);
        assert_eq!(owner, "rust-lang");
        assert_eq!(repo, "rust");
    }

    #[test]
    fn test_parse_git_url_https_gitlab() {
        let (provider, owner, repo) =
            parse_git_url("https://gitlab.com/gitlab-org/gitlab.git").unwrap();
        assert_eq!(provider, GitProviderKind::GitLab);
        assert_eq!(owner, "gitlab-org");
        assert_eq!(repo, "gitlab");
    }

    #[test]
    fn test_parse_git_url_ssh_github() {
        let (provider, owner, repo) = parse_git_url("git@github.com:rust-lang/rust.git").unwrap();
        assert_eq!(provider, GitProviderKind::GitHub);
        assert_eq!(owner, "rust-lang");
        assert_eq!(repo, "rust");
    }

    #[test]
    fn test_parse_git_url_without_git_suffix() {
        let (provider, owner, repo) = parse_git_url("https://github.com/rust-lang/rust").unwrap();
        assert_eq!(provider, GitProviderKind::GitHub);
        assert_eq!(owner, "rust-lang");
        assert_eq!(repo, "rust");
    }

    #[test]
    fn test_is_remote_tool() {
        assert!(is_remote_tool("remote_index"));
        assert!(is_remote_tool("list_remote_sources"));
        assert!(!is_remote_tool("search_code"));
        assert!(!is_remote_tool("get_definition"));
    }

    #[test]
    fn test_remote_tool_registry_list_tools() {
        let registry = RemoteToolRegistry::new(std::path::PathBuf::from("/tmp/test"));
        let tools = registry.list_tools();
        assert_eq!(tools.len(), 2);

        let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"remote_index"));
        assert!(names.contains(&"list_remote_sources"));
    }
}
