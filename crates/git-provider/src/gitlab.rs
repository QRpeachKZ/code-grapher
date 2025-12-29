//! GitLab provider implementation.
//!
//! This module provides the `GitLabProvider` implementation for interacting
//! with GitLab (gitlab.com) and self-hosted GitLab instances.
//!
//! # Features
//!
//! - Personal access token authentication
//! - Self-hosted GitLab support via custom base URL
//! - List groups and their repositories
//! - Repository and branch management
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_git_provider::{GitLabProvider, GitProvider};
//!
//! // Create provider for gitlab.com
//! let provider = GitLabProvider::new("glpat_xxx".to_string(), None)?;
//!
//! // Or for self-hosted GitLab
//! let provider = GitLabProvider::new(
//!     "glpat_xxx".to_string(),
//!     Some("https://gitlab.mycompany.com".to_string()),
//! )?;
//!
//! // Validate credentials
//! if provider.validate_credentials().await? {
//!     let repos = provider.list_all_repositories().await?;
//! }
//! ```

use async_trait::async_trait;
use reqwest::Client;
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use tracing::{debug, instrument, warn};

use crate::traits::GitProvider;
use crate::types::{BranchInfo, GitProviderKind, RemoteProject, RemoteRepo};
use crate::{Error, Result};

// ============================================================================
// GitLab API Response Types
// ============================================================================

// Note: Some fields in these structs are not directly used but are needed
// for complete JSON deserialization from GitLab API responses.

/// GitLab project (repository) response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct GitLabProject {
    /// Project ID
    id: u64,
    /// Project name
    name: String,
    /// Full path with namespace (e.g., "group/subgroup/project")
    path_with_namespace: String,
    /// Namespace information
    namespace: GitLabNamespace,
    /// HTTP clone URL
    http_url_to_repo: String,
    /// SSH clone URL
    ssh_url_to_repo: Option<String>,
    /// Default branch name
    default_branch: Option<String>,
    /// Project description
    description: Option<String>,
    /// Visibility level ("public", "internal", "private")
    visibility: String,
    /// Web URL for the project
    web_url: String,
}

/// GitLab namespace (group or user).
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct GitLabNamespace {
    /// Namespace ID
    id: u64,
    /// Namespace name
    name: String,
    /// Namespace path
    path: String,
    /// Kind: "group" or "user"
    kind: String,
    /// Full path
    full_path: String,
}

/// GitLab group response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct GitLabGroup {
    /// Group ID
    id: u64,
    /// Group name
    name: String,
    /// Group path
    path: String,
    /// Full path
    full_path: String,
    /// Group description
    description: Option<String>,
    /// Web URL
    web_url: String,
}

/// GitLab branch response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct GitLabBranch {
    /// Branch name
    name: String,
    /// Latest commit info
    commit: GitLabCommit,
    /// Whether this is the default branch
    default: bool,
    /// Whether branch is protected
    protected: bool,
}

/// GitLab commit response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct GitLabCommit {
    /// Commit SHA
    id: String,
    /// Short commit ID
    short_id: String,
}

/// GitLab user response (for credential validation).
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct GitLabUser {
    /// User ID
    id: u64,
    /// Username
    username: String,
    /// User's name
    name: String,
}

// ============================================================================
// GitLabProvider Implementation
// ============================================================================

/// GitLab API provider.
///
/// Provides access to GitLab repositories via the GitLab REST API v4.
/// Supports both gitlab.com and self-hosted GitLab instances.
///
/// # Authentication
///
/// Uses a personal access token (PAT) for authentication. The token should
/// have appropriate scopes:
/// - `read_api` - for API read access
/// - `read_repository` - for repository read access
/// - `read_user` - for user profile access
///
/// # Self-hosted GitLab
///
/// For self-hosted GitLab, provide the base URL in the constructor.
/// Example: `https://gitlab.mycompany.com`
pub struct GitLabProvider {
    /// HTTP client for API requests
    client: Client,
    /// Personal access token (stored securely)
    token: SecretString,
    /// Base URL for GitLab instance
    base_url: String,
}

impl GitLabProvider {
    /// Creates a new GitLab provider.
    ///
    /// # Arguments
    ///
    /// * `token` - Personal access token for authentication
    /// * `base_url` - Optional base URL for self-hosted GitLab
    ///
    /// # Returns
    ///
    /// A new `GitLabProvider` instance.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP client cannot be built.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // For gitlab.com
    /// let provider = GitLabProvider::new("glpat_xxx".to_string(), None)?;
    ///
    /// // For self-hosted GitLab
    /// let provider = GitLabProvider::new(
    ///     "glpat_xxx".to_string(),
    ///     Some("https://gitlab.mycompany.com".to_string()),
    /// )?;
    /// ```
    #[instrument(skip(token), fields(base_url))]
    pub fn new(token: String, base_url: Option<String>) -> Result<Self> {
        let base_url = base_url.unwrap_or_else(|| "https://gitlab.com".to_string());
        debug!(base_url = %base_url, "Creating GitLabProvider");

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| Error::Config(format!("Failed to create HTTP client: {}", e)))?;

        Ok(Self {
            client,
            token: token.into(),
            base_url,
        })
    }

    /// Constructs the full API URL for a given path.
    fn api_url(&self, path: &str) -> String {
        format!("{}/api/v4{}", self.base_url.trim_end_matches('/'), path)
    }

    /// Performs a GET request to the GitLab API.
    ///
    /// # Arguments
    ///
    /// * `path` - API path (e.g., "/user", "/projects")
    ///
    /// # Returns
    ///
    /// The deserialized response.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails or response cannot be parsed.
    async fn get<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let url = self.api_url(path);
        debug!(url = %url, "GitLab API GET request");

        let response = self
            .client
            .get(&url)
            .header("PRIVATE-TOKEN", self.token.expose_secret())
            .send()
            .await
            .map_err(|e| Error::Api(format!("GitLab API request failed: {}", e)))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Api(format!("GitLab API error {}: {}", status, body)));
        }

        response
            .json()
            .await
            .map_err(|e| Error::Api(format!("Failed to parse GitLab response: {}", e)))
    }

    /// Performs a paginated GET request, fetching all pages.
    ///
    /// # Arguments
    ///
    /// * `path` - API path with query parameters
    ///
    /// # Returns
    ///
    /// All items from all pages.
    async fn get_all_pages<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<Vec<T>> {
        let mut all_items = Vec::new();
        let mut page = 1u32;
        let per_page = 100;

        loop {
            let separator = if path.contains('?') { '&' } else { '?' };
            let paginated_path =
                format!("{}{}page={}&per_page={}", path, separator, page, per_page);

            let items: Vec<T> = self.get(&paginated_path).await?;

            if items.is_empty() {
                break;
            }

            let items_count = items.len();
            all_items.extend(items);

            // If we got fewer items than per_page, we've reached the last page
            if items_count < per_page as usize {
                break;
            }

            page = page.saturating_add(1);

            // Safety limit to prevent infinite loops
            if page > 100 {
                warn!("Reached pagination limit (100 pages)");
                break;
            }
        }

        Ok(all_items)
    }

    /// Converts GitLab project to RemoteRepo.
    fn convert_project(&self, project: GitLabProject) -> RemoteRepo {
        // Owner is the namespace path (could be user or group)
        let owner = project.namespace.full_path.clone();

        RemoteRepo {
            full_name: project.path_with_namespace.clone(),
            name: project.name,
            owner,
            provider: GitProviderKind::GitLab,
            clone_url: project.http_url_to_repo,
            ssh_url: project.ssh_url_to_repo,
            default_branch: project.default_branch.unwrap_or_else(|| "main".to_string()),
            description: project.description,
            is_private: project.visibility != "public",
            last_commit_sha: None,
        }
    }

    /// Converts GitLab group to RemoteProject.
    fn convert_group(&self, group: GitLabGroup) -> RemoteProject {
        RemoteProject {
            name: group.name,
            key: Some(group.full_path),
            provider: GitProviderKind::GitLab,
            description: group.description,
            url: group.web_url,
        }
    }
}

#[async_trait]
impl GitProvider for GitLabProvider {
    /// Returns `GitProviderKind::GitLab`.
    fn kind(&self) -> GitProviderKind {
        GitProviderKind::GitLab
    }

    /// Validates credentials by fetching the current user.
    ///
    /// # Returns
    ///
    /// - `Ok(true)` if credentials are valid
    /// - `Ok(false)` if credentials are invalid
    /// - `Err` for network or other errors
    #[instrument(skip(self))]
    async fn validate_credentials(&self) -> Result<bool> {
        debug!("Validating GitLab credentials");

        match self.get::<GitLabUser>("/user").await {
            Ok(user) => {
                debug!(user = %user.username, "Credentials valid");
                Ok(true)
            }
            Err(Error::Api(msg)) if msg.contains("401") => {
                debug!("Invalid credentials");
                Ok(false)
            }
            Err(e) => {
                warn!(error = %e, "Failed to validate credentials");
                // For other errors (network, etc.), we return false rather than propagating
                // This matches the behavior expected by the trait
                Ok(false)
            }
        }
    }

    /// Lists all groups accessible to the user.
    ///
    /// Returns groups where the user has at least Guest access level (10).
    ///
    /// # Returns
    ///
    /// A vector of `RemoteProject` representing accessible groups.
    #[instrument(skip(self))]
    async fn list_projects(&self) -> Result<Vec<RemoteProject>> {
        debug!("Listing GitLab groups");

        // List groups where user has at least Guest access (min_access_level=10)
        let groups: Vec<GitLabGroup> = self.get_all_pages("/groups?min_access_level=10").await?;

        let projects: Vec<RemoteProject> =
            groups.into_iter().map(|g| self.convert_group(g)).collect();

        debug!(count = projects.len(), "Found groups");
        Ok(projects)
    }

    /// Lists repositories in a specific group.
    ///
    /// Includes subgroups' projects if the group has subgroups.
    ///
    /// # Arguments
    ///
    /// * `project` - Group path (e.g., "my-group" or "my-group/subgroup")
    ///
    /// # Returns
    ///
    /// A vector of `RemoteRepo` in the specified group.
    #[instrument(skip(self))]
    async fn list_repositories(&self, project: &str) -> Result<Vec<RemoteRepo>> {
        debug!(project = %project, "Listing repositories in group");

        let encoded_path = urlencoding::encode(project);
        let path = format!("/groups/{}/projects?include_subgroups=true", encoded_path);

        let projects: Vec<GitLabProject> = self.get_all_pages(&path).await?;

        let repos: Vec<RemoteRepo> = projects
            .into_iter()
            .map(|p| self.convert_project(p))
            .collect();

        debug!(project = %project, count = repos.len(), "Found repositories");
        Ok(repos)
    }

    /// Lists all repositories accessible to the user.
    ///
    /// Returns projects where the user is a member.
    ///
    /// # Returns
    ///
    /// A vector of all accessible `RemoteRepo`.
    #[instrument(skip(self))]
    async fn list_all_repositories(&self) -> Result<Vec<RemoteRepo>> {
        debug!("Listing all accessible repositories");

        // membership=true returns only projects where user is a member
        let projects: Vec<GitLabProject> = self.get_all_pages("/projects?membership=true").await?;

        let repos: Vec<RemoteRepo> = projects
            .into_iter()
            .map(|p| self.convert_project(p))
            .collect();

        debug!(count = repos.len(), "Found all repositories");
        Ok(repos)
    }

    /// Gets information about a specific repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - Group or user path
    /// * `repo` - Repository name
    ///
    /// # Returns
    ///
    /// The `RemoteRepo` information.
    ///
    /// # Errors
    ///
    /// Returns an error if the repository doesn't exist or access is denied.
    #[instrument(skip(self))]
    async fn get_repository(&self, owner: &str, repo: &str) -> Result<RemoteRepo> {
        debug!(owner = %owner, repo = %repo, "Getting repository info");

        // GitLab uses path_with_namespace for project lookup
        let project_path = format!("{}/{}", owner, repo);
        let encoded_path = urlencoding::encode(&project_path);
        let path = format!("/projects/{}", encoded_path);

        let project: GitLabProject = self.get(&path).await.map_err(|e| {
            if e.to_string().contains("404") {
                Error::Api(format!("Repository not found: {}/{}", owner, repo))
            } else {
                e
            }
        })?;

        Ok(self.convert_project(project))
    }

    /// Lists branches in a repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - Group or user path
    /// * `repo` - Repository name
    ///
    /// # Returns
    ///
    /// A vector of `BranchInfo` for all branches.
    #[instrument(skip(self))]
    async fn list_branches(&self, owner: &str, repo: &str) -> Result<Vec<BranchInfo>> {
        debug!(owner = %owner, repo = %repo, "Listing branches");

        let project_path = format!("{}/{}", owner, repo);
        let encoded_path = urlencoding::encode(&project_path);
        let path = format!("/projects/{}/repository/branches", encoded_path);

        let gitlab_branches: Vec<GitLabBranch> = self.get_all_pages(&path).await?;

        let branches: Vec<BranchInfo> = gitlab_branches
            .into_iter()
            .map(|b| BranchInfo::new(b.name, b.commit.id, b.default))
            .collect();

        debug!(
            owner = %owner,
            repo = %repo,
            count = branches.len(),
            "Found branches"
        );
        Ok(branches)
    }

    /// Returns a clone URL with embedded authentication token.
    ///
    /// Format: `https://oauth2:<token>@gitlab.com/owner/repo.git`
    ///
    /// # Arguments
    ///
    /// * `repo` - The repository to get the clone URL for
    ///
    /// # Returns
    ///
    /// The authenticated clone URL.
    ///
    /// # Security
    ///
    /// The returned URL contains the authentication token.
    /// Do not log or display this URL.
    fn authenticated_clone_url(&self, repo: &RemoteRepo) -> String {
        // Extract host from base URL
        let host = self
            .base_url
            .strip_prefix("https://")
            .or_else(|| self.base_url.strip_prefix("http://"))
            .unwrap_or("gitlab.com");

        // GitLab uses oauth2:<token> format for HTTPS clone with token
        format!(
            "https://oauth2:{}@{}/{}.git",
            self.token.expose_secret(),
            host,
            repo.full_name
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_repo() -> RemoteRepo {
        RemoteRepo {
            full_name: "mygroup/myproject".to_string(),
            name: "myproject".to_string(),
            owner: "mygroup".to_string(),
            provider: GitProviderKind::GitLab,
            clone_url: "https://gitlab.com/mygroup/myproject.git".to_string(),
            ssh_url: Some("git@gitlab.com:mygroup/myproject.git".to_string()),
            default_branch: "main".to_string(),
            description: Some("A test project".to_string()),
            is_private: true,
            last_commit_sha: None,
        }
    }

    #[test]
    fn test_authenticated_clone_url_gitlab_com() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "glpat_test_token_123".to_string().into(),
            base_url: "https://gitlab.com".to_string(),
        };

        let repo = create_test_repo();
        let url = provider.authenticated_clone_url(&repo);

        assert_eq!(
            url,
            "https://oauth2:glpat_test_token_123@gitlab.com/mygroup/myproject.git"
        );
    }

    #[test]
    fn test_authenticated_clone_url_self_hosted() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "glpat_token".to_string().into(),
            base_url: "https://gitlab.mycompany.com".to_string(),
        };

        let repo = RemoteRepo {
            full_name: "internal/my-project".to_string(),
            name: "my-project".to_string(),
            owner: "internal".to_string(),
            provider: GitProviderKind::GitLab,
            clone_url: "https://gitlab.mycompany.com/internal/my-project.git".to_string(),
            ssh_url: None,
            default_branch: "main".to_string(),
            description: None,
            is_private: true,
            last_commit_sha: None,
        };

        let url = provider.authenticated_clone_url(&repo);

        assert_eq!(
            url,
            "https://oauth2:glpat_token@gitlab.mycompany.com/internal/my-project.git"
        );
    }

    #[test]
    fn test_kind() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "token".to_string().into(),
            base_url: "https://gitlab.com".to_string(),
        };

        assert_eq!(provider.kind(), GitProviderKind::GitLab);
    }

    #[test]
    fn test_api_url() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "token".to_string().into(),
            base_url: "https://gitlab.com".to_string(),
        };

        assert_eq!(provider.api_url("/user"), "https://gitlab.com/api/v4/user");
        assert_eq!(
            provider.api_url("/projects"),
            "https://gitlab.com/api/v4/projects"
        );
    }

    #[test]
    fn test_api_url_trailing_slash() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "token".to_string().into(),
            base_url: "https://gitlab.com/".to_string(),
        };

        // Should handle trailing slash correctly
        assert_eq!(provider.api_url("/user"), "https://gitlab.com/api/v4/user");
    }

    #[test]
    fn test_convert_project() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "token".to_string().into(),
            base_url: "https://gitlab.com".to_string(),
        };

        let gitlab_project = GitLabProject {
            id: 123,
            name: "my-project".to_string(),
            path_with_namespace: "my-group/my-project".to_string(),
            namespace: GitLabNamespace {
                id: 456,
                name: "My Group".to_string(),
                path: "my-group".to_string(),
                kind: "group".to_string(),
                full_path: "my-group".to_string(),
            },
            http_url_to_repo: "https://gitlab.com/my-group/my-project.git".to_string(),
            ssh_url_to_repo: Some("git@gitlab.com:my-group/my-project.git".to_string()),
            default_branch: Some("main".to_string()),
            description: Some("A cool project".to_string()),
            visibility: "private".to_string(),
            web_url: "https://gitlab.com/my-group/my-project".to_string(),
        };

        let repo = provider.convert_project(gitlab_project);

        assert_eq!(repo.full_name, "my-group/my-project");
        assert_eq!(repo.name, "my-project");
        assert_eq!(repo.owner, "my-group");
        assert_eq!(repo.provider, GitProviderKind::GitLab);
        assert_eq!(repo.clone_url, "https://gitlab.com/my-group/my-project.git");
        assert_eq!(
            repo.ssh_url,
            Some("git@gitlab.com:my-group/my-project.git".to_string())
        );
        assert_eq!(repo.default_branch, "main");
        assert_eq!(repo.description, Some("A cool project".to_string()));
        assert!(repo.is_private);
    }

    #[test]
    fn test_convert_project_public() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "token".to_string().into(),
            base_url: "https://gitlab.com".to_string(),
        };

        let gitlab_project = GitLabProject {
            id: 123,
            name: "public-project".to_string(),
            path_with_namespace: "my-group/public-project".to_string(),
            namespace: GitLabNamespace {
                id: 456,
                name: "My Group".to_string(),
                path: "my-group".to_string(),
                kind: "group".to_string(),
                full_path: "my-group".to_string(),
            },
            http_url_to_repo: "https://gitlab.com/my-group/public-project.git".to_string(),
            ssh_url_to_repo: None,
            default_branch: None,
            description: None,
            visibility: "public".to_string(),
            web_url: "https://gitlab.com/my-group/public-project".to_string(),
        };

        let repo = provider.convert_project(gitlab_project);

        assert!(!repo.is_private);
        assert_eq!(repo.default_branch, "main"); // Default when None
    }

    #[test]
    fn test_convert_group() {
        let provider = GitLabProvider {
            client: Client::new(),
            token: "token".to_string().into(),
            base_url: "https://gitlab.com".to_string(),
        };

        let gitlab_group = GitLabGroup {
            id: 789,
            name: "My Group".to_string(),
            path: "my-group".to_string(),
            full_path: "my-group".to_string(),
            description: Some("A test group".to_string()),
            web_url: "https://gitlab.com/my-group".to_string(),
        };

        let project = provider.convert_group(gitlab_group);

        assert_eq!(project.name, "My Group");
        assert_eq!(project.key, Some("my-group".to_string()));
        assert_eq!(project.provider, GitProviderKind::GitLab);
        assert_eq!(project.description, Some("A test group".to_string()));
        assert_eq!(project.url, "https://gitlab.com/my-group");
    }

    // Integration tests - require GITLAB_TOKEN environment variable
    // Run with: GITLAB_TOKEN=glpat_xxx cargo test -p code-grapher-git-provider test_gitlab_integration -- --ignored --nocapture

    #[tokio::test]
    #[ignore]
    async fn test_gitlab_integration_validate_credentials() {
        let token = std::env::var("GITLAB_TOKEN").expect("GITLAB_TOKEN not set");
        let provider = GitLabProvider::new(token, None).expect("Failed to create provider");

        let is_valid = provider
            .validate_credentials()
            .await
            .expect("Validation failed");
        assert!(is_valid, "Credentials should be valid");
    }

    #[tokio::test]
    #[ignore]
    async fn test_gitlab_integration_list_projects() {
        let token = std::env::var("GITLAB_TOKEN").expect("GITLAB_TOKEN not set");
        let provider = GitLabProvider::new(token, None).expect("Failed to create provider");

        let projects = provider
            .list_projects()
            .await
            .expect("Failed to list projects");

        println!("Found {} groups", projects.len());
        for project in projects.iter().take(5) {
            println!("  - {} ({:?})", project.name, project.key);
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_gitlab_integration_list_all_repositories() {
        let token = std::env::var("GITLAB_TOKEN").expect("GITLAB_TOKEN not set");
        let provider = GitLabProvider::new(token, None).expect("Failed to create provider");

        let repos = provider
            .list_all_repositories()
            .await
            .expect("Failed to list repositories");

        println!("Total repositories: {}", repos.len());
        for repo in repos.iter().take(5) {
            println!("  - {} (private: {})", repo.full_name, repo.is_private);
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_gitlab_integration_get_public_repository() {
        let token = std::env::var("GITLAB_TOKEN").expect("GITLAB_TOKEN not set");
        let provider = GitLabProvider::new(token, None).expect("Failed to create provider");

        // gitlab-org/gitlab is a well-known public repository
        let repo = provider
            .get_repository("gitlab-org", "gitlab")
            .await
            .expect("Failed to get repository");

        assert_eq!(repo.owner, "gitlab-org");
        assert_eq!(repo.name, "gitlab");
        assert!(!repo.is_private);
        println!(
            "Repository: {} (default branch: {})",
            repo.full_name, repo.default_branch
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_gitlab_integration_list_branches() {
        let token = std::env::var("GITLAB_TOKEN").expect("GITLAB_TOKEN not set");
        let provider = GitLabProvider::new(token, None).expect("Failed to create provider");

        // gitlab-org/gitlab is a well-known public repository
        let branches = provider
            .list_branches("gitlab-org", "gitlab")
            .await
            .expect("Failed to list branches");

        assert!(!branches.is_empty(), "Should have at least one branch");

        // Find the default branch
        let default_branch = branches.iter().find(|b| b.is_default);
        assert!(default_branch.is_some(), "Should have a default branch");

        println!("Found {} branches", branches.len());
        for branch in branches.iter().take(5) {
            println!(
                "  - {} (default: {}, sha: {})",
                branch.name,
                branch.is_default,
                &branch.commit_sha[..8]
            );
        }
    }
}
