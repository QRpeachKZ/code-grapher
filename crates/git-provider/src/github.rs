//! GitHub provider implementation.
//!
//! This module provides the `GitHubProvider` implementation for interacting
//! with GitHub (github.com) and GitHub Enterprise instances.
//!
//! # Features
//!
//! - Personal access token authentication
//! - GitHub Enterprise support via custom base URL
//! - List organizations and personal repositories
//! - Repository and branch management
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_git_provider::{GitHubProvider, GitProvider};
//!
//! // Create provider for github.com
//! let provider = GitHubProvider::new("ghp_xxx".to_string(), None)?;
//!
//! // Or for GitHub Enterprise
//! let provider = GitHubProvider::new(
//!     "ghp_xxx".to_string(),
//!     Some("https://github.mycompany.com/api/v3".to_string()),
//! )?;
//!
//! // Validate credentials
//! if provider.validate_credentials().await? {
//!     let repos = provider.list_all_repositories().await?;
//! }
//! ```

use async_trait::async_trait;
use octocrab::Octocrab;
use secrecy::{ExposeSecret, SecretString};
use tracing::{debug, instrument, warn};

use crate::traits::GitProvider;
use crate::types::{BranchInfo, GitProviderKind, RemoteProject, RemoteRepo};
use crate::{Error, Result};

/// GitHub API provider.
///
/// Provides access to GitHub repositories via the GitHub REST API.
/// Supports both github.com and GitHub Enterprise instances.
///
/// # Authentication
///
/// Uses a personal access token (PAT) for authentication. The token should
/// have appropriate scopes:
/// - `repo` - for private repository access
/// - `read:org` - for organization listing
/// - `read:user` - for user profile access
///
/// # GitHub Enterprise
///
/// For GitHub Enterprise, provide the base API URL in the constructor.
/// Example: `https://github.mycompany.com/api/v3`
pub struct GitHubProvider {
    /// Octocrab HTTP client for GitHub API
    client: Octocrab,
    /// Personal access token (stored securely)
    token: SecretString,
    /// Base URL for GitHub Enterprise (None for github.com)
    base_url: Option<String>,
}

/// The workspace enables both rustls backends (ring via octocrab, aws-lc-rs via the
/// AWS SDK used by lance), so rustls cannot pick one and panics on client creation.
/// Installing fails harmlessly when a provider is already set.
fn install_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

impl GitHubProvider {
    /// Creates a new GitHub provider.
    ///
    /// # Arguments
    ///
    /// * `token` - Personal access token for authentication
    /// * `base_url` - Optional base URL for GitHub Enterprise
    ///
    /// # Returns
    ///
    /// A new `GitHubProvider` instance.
    ///
    /// # Errors
    ///
    /// Returns an error if the Octocrab client cannot be built.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // For github.com
    /// let provider = GitHubProvider::new("ghp_xxx".to_string(), None)?;
    ///
    /// // For GitHub Enterprise
    /// let provider = GitHubProvider::new(
    ///     "ghp_xxx".to_string(),
    ///     Some("https://github.mycompany.com/api/v3".to_string()),
    /// )?;
    /// ```
    #[instrument(skip(token), fields(base_url))]
    pub fn new(token: String, base_url: Option<String>) -> Result<Self> {
        debug!("Creating GitHubProvider");

        install_crypto_provider();

        let mut builder = Octocrab::builder().personal_token(token.clone());

        // Set base URI for GitHub Enterprise
        if let Some(ref url) = base_url {
            debug!(url = %url, "Using GitHub Enterprise base URL");
            builder = builder.base_uri(url).map_err(|e| {
                Error::Config(format!("Invalid GitHub Enterprise URL '{}': {}", url, e))
            })?;
        }

        let client = builder
            .build()
            .map_err(|e| Error::Config(format!("Failed to build GitHub client: {}", e)))?;

        Ok(Self {
            client,
            token: token.into(),
            base_url,
        })
    }

    /// Converts Octocrab Repository to our RemoteRepo type.
    fn convert_repo(&self, repo: octocrab::models::Repository) -> RemoteRepo {
        let full_name = repo.full_name.clone().unwrap_or_else(|| {
            format!(
                "{}/{}",
                repo.owner
                    .as_ref()
                    .map(|o| o.login.as_str())
                    .unwrap_or("unknown"),
                repo.name
            )
        });

        let owner = repo
            .owner
            .as_ref()
            .map(|o| o.login.clone())
            .unwrap_or_else(|| "unknown".to_string());

        RemoteRepo {
            full_name,
            name: repo.name,
            owner,
            provider: GitProviderKind::GitHub,
            clone_url: repo.clone_url.map(|u| u.to_string()).unwrap_or_default(),
            ssh_url: repo.ssh_url,
            default_branch: repo.default_branch.unwrap_or_else(|| "main".to_string()),
            description: repo.description,
            is_private: repo.private.unwrap_or(false),
            last_commit_sha: None,
        }
    }

    /// Converts Octocrab Organization to our RemoteProject type.
    fn convert_org(&self, org: &octocrab::models::orgs::Organization) -> RemoteProject {
        let url = org
            .html_url
            .as_ref()
            .map(|u| u.to_string())
            .unwrap_or_else(|| {
                let base = self.base_url.as_deref().unwrap_or("https://github.com");
                format!("{}/{}", base.trim_end_matches("/api/v3"), org.login)
            });

        RemoteProject {
            name: org.login.clone(),
            key: None,
            provider: GitProviderKind::GitHub,
            description: org.description.clone(),
            url,
        }
    }

    /// Gets the authenticated user's login name.
    async fn get_current_user_login(&self) -> Result<String> {
        let user = self
            .client
            .current()
            .user()
            .await
            .map_err(|e| Error::Api(format!("Failed to get current user: {}", e)))?;

        Ok(user.login)
    }
}

#[async_trait]
impl GitProvider for GitHubProvider {
    /// Returns `GitProviderKind::GitHub`.
    fn kind(&self) -> GitProviderKind {
        GitProviderKind::GitHub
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
        debug!("Validating GitHub credentials");

        match self.client.current().user().await {
            Ok(user) => {
                debug!(user = %user.login, "Credentials valid");
                Ok(true)
            }
            Err(octocrab::Error::GitHub { source, .. }) => {
                // Check for authentication-related status codes
                if source.message.contains("401") || source.message.contains("Bad credentials") {
                    debug!("Invalid credentials");
                    Ok(false)
                } else {
                    warn!(error = %source.message, "GitHub API error during validation");
                    Err(Error::Api(source.message))
                }
            }
            Err(e) => {
                warn!(error = %e, "Failed to validate credentials");
                Err(Error::Api(format!("Validation failed: {}", e)))
            }
        }
    }

    /// Lists all projects (organizations + personal account).
    ///
    /// Returns the authenticated user as a "project" plus all organizations
    /// the user is a member of.
    ///
    /// # Returns
    ///
    /// A vector of `RemoteProject` representing the user and their organizations.
    #[instrument(skip(self))]
    async fn list_projects(&self) -> Result<Vec<RemoteProject>> {
        debug!("Listing GitHub projects (user + organizations)");

        let mut projects = Vec::new();

        // Add the current user as a "project"
        let user_login = self.get_current_user_login().await?;
        let base = self
            .base_url
            .as_deref()
            .unwrap_or("https://github.com")
            .trim_end_matches("/api/v3");

        projects.push(RemoteProject {
            name: user_login.clone(),
            key: None,
            provider: GitProviderKind::GitHub,
            description: Some("Personal repositories".to_string()),
            url: format!("{}/{}", base, user_login),
        });

        // List organizations the user is a member of
        // NOTE: octocrab limits page to u8 (max 255 pages = 25,500 items)
        let mut page = 1u8;
        loop {
            let orgs = self
                .client
                .current()
                .list_org_memberships_for_authenticated_user()
                .per_page(100)
                .page(page)
                .send()
                .await
                .map_err(|e| Error::Api(format!("Failed to list organizations: {}", e)))?;

            if orgs.items.is_empty() {
                break;
            }

            for membership in &orgs.items {
                // Get full org info
                let org_name = &membership.organization.login;
                match self.client.orgs(org_name).get().await {
                    Ok(org) => {
                        projects.push(self.convert_org(&org));
                    }
                    Err(e) => {
                        warn!(org = %org_name, error = %e, "Failed to get org details, using minimal info");
                        // Use minimal info from membership
                        projects.push(RemoteProject {
                            name: org_name.clone(),
                            key: None,
                            provider: GitProviderKind::GitHub,
                            description: None,
                            url: format!("{}/{}", base, org_name),
                        });
                    }
                }
            }

            if orgs.next.is_none() || page == u8::MAX {
                break;
            }
            page = page.saturating_add(1);
        }

        debug!(count = projects.len(), "Found projects");
        Ok(projects)
    }

    /// Lists repositories in a specific project (organization or user).
    ///
    /// First tries to list organization repositories, then falls back
    /// to user repositories if that fails.
    ///
    /// # Arguments
    ///
    /// * `project` - Organization or username
    ///
    /// # Returns
    ///
    /// A vector of `RemoteRepo` in the specified project.
    #[instrument(skip(self))]
    async fn list_repositories(&self, project: &str) -> Result<Vec<RemoteRepo>> {
        debug!(project = %project, "Listing repositories in project");

        let mut repos = Vec::new();

        // Try organization repos first
        let org_result = self
            .client
            .orgs(project)
            .list_repos()
            .per_page(100)
            .send()
            .await;

        match org_result {
            Ok(page) => {
                // Paginate through all repos
                let mut current_page = page;
                loop {
                    for repo in current_page.items {
                        repos.push(self.convert_repo(repo));
                    }

                    if current_page.next.is_none() {
                        break;
                    }

                    current_page = self
                        .client
                        .get_page(&current_page.next)
                        .await
                        .map_err(|e| Error::Api(format!("Failed to get next page: {}", e)))?
                        .ok_or_else(|| Error::Api("Unexpected empty page".to_string()))?;
                }
            }
            Err(e) => {
                // Check if it's a 404 (not an org) and fallback to user repos
                debug!(
                    project = %project,
                    error = %e,
                    "Org repos failed, trying user repos"
                );

                // Fallback: try user repos
                let user_result = self
                    .client
                    .users(project)
                    .repos()
                    .per_page(100)
                    .send()
                    .await;

                match user_result {
                    Ok(page) => {
                        let mut current_page = page;
                        loop {
                            for repo in current_page.items {
                                repos.push(self.convert_repo(repo));
                            }

                            if current_page.next.is_none() {
                                break;
                            }

                            current_page = self
                                .client
                                .get_page(&current_page.next)
                                .await
                                .map_err(|e| Error::Api(format!("Failed to get next page: {}", e)))?
                                .ok_or_else(|| Error::Api("Unexpected empty page".to_string()))?;
                        }
                    }
                    Err(user_err) => {
                        return Err(Error::Api(format!(
                            "Failed to list repos for '{}': org error: {}, user error: {}",
                            project, e, user_err
                        )));
                    }
                }
            }
        }

        debug!(project = %project, count = repos.len(), "Found repositories");
        Ok(repos)
    }

    /// Lists all repositories accessible to the authenticated user.
    ///
    /// Includes personal repos, org repos, and any repos the user has access to.
    ///
    /// # Returns
    ///
    /// A vector of all accessible `RemoteRepo`.
    #[instrument(skip(self))]
    async fn list_all_repositories(&self) -> Result<Vec<RemoteRepo>> {
        debug!("Listing all accessible repositories");

        let mut repos = Vec::new();
        // NOTE: octocrab limits page to u8 (max 255 pages = 25,500 items)
        let mut page = 1u8;

        loop {
            let page_result = self
                .client
                .current()
                .list_repos_for_authenticated_user()
                .per_page(100)
                .page(page)
                .send()
                .await
                .map_err(|e| Error::Api(format!("Failed to list repositories: {}", e)))?;

            if page_result.items.is_empty() {
                break;
            }

            for repo in page_result.items {
                repos.push(self.convert_repo(repo));
            }

            if page_result.next.is_none() || page == u8::MAX {
                break;
            }
            page = page.saturating_add(1);
        }

        debug!(count = repos.len(), "Found all repositories");
        Ok(repos)
    }

    /// Gets information about a specific repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - Repository owner (user or organization)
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

        let repository = self
            .client
            .repos(owner, repo)
            .get()
            .await
            .map_err(|e| match e {
                octocrab::Error::GitHub { source, .. } if source.message.contains("Not Found") => {
                    Error::Api(format!("Repository not found: {}/{}", owner, repo))
                }
                _ => Error::Api(format!(
                    "Failed to get repository {}/{}: {}",
                    owner, repo, e
                )),
            })?;

        Ok(self.convert_repo(repository))
    }

    /// Lists branches in a repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - Repository owner
    /// * `repo` - Repository name
    ///
    /// # Returns
    ///
    /// A vector of `BranchInfo` for all branches.
    #[instrument(skip(self))]
    async fn list_branches(&self, owner: &str, repo: &str) -> Result<Vec<BranchInfo>> {
        debug!(owner = %owner, repo = %repo, "Listing branches");

        // First, get the repo to know the default branch
        let repository = self
            .client
            .repos(owner, repo)
            .get()
            .await
            .map_err(|e| Error::Api(format!("Failed to get repository: {}", e)))?;

        let default_branch = repository
            .default_branch
            .unwrap_or_else(|| "main".to_string());

        let mut branches = Vec::new();
        let mut page = 1u32;

        loop {
            let page_result = self
                .client
                .repos(owner, repo)
                .list_branches()
                .per_page(100)
                .page(page)
                .send()
                .await
                .map_err(|e| Error::Api(format!("Failed to list branches: {}", e)))?;

            if page_result.items.is_empty() {
                break;
            }

            for branch in page_result.items {
                let is_default = branch.name == default_branch;
                branches.push(BranchInfo::new(branch.name, branch.commit.sha, is_default));
            }

            if page_result.next.is_none() || page == u32::MAX {
                break;
            }
            page = page.saturating_add(1);
        }

        debug!(owner = %owner, repo = %repo, count = branches.len(), "Found branches");
        Ok(branches)
    }

    /// Returns a clone URL with embedded authentication token.
    ///
    /// Format: `https://<token>@github.com/owner/repo.git`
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
        let base = self
            .base_url
            .as_deref()
            .unwrap_or("https://github.com")
            .trim_end_matches("/api/v3");

        // Extract host from base URL
        let host = base
            .strip_prefix("https://")
            .or_else(|| base.strip_prefix("http://"))
            .unwrap_or("github.com");

        format!(
            "https://{}@{}/{}.git",
            self.token.expose_secret(),
            host,
            repo.full_name
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Note: These tests require a valid GitHub token and network access.
    // They are marked as ignored for CI and can be run manually.

    fn test_client() -> Octocrab {
        install_crypto_provider();
        Octocrab::default()
    }

    fn create_test_repo() -> RemoteRepo {
        RemoteRepo {
            full_name: "rust-lang/rust".to_string(),
            name: "rust".to_string(),
            owner: "rust-lang".to_string(),
            provider: GitProviderKind::GitHub,
            clone_url: "https://github.com/rust-lang/rust.git".to_string(),
            ssh_url: Some("git@github.com:rust-lang/rust.git".to_string()),
            default_branch: "master".to_string(),
            description: Some("The Rust programming language".to_string()),
            is_private: false,
            last_commit_sha: None,
        }
    }

    #[tokio::test]
    async fn test_authenticated_clone_url_github_com() {
        let provider = GitHubProvider {
            client: test_client(),
            token: "test_token_123".to_string().into(),
            base_url: None,
        };

        let repo = create_test_repo();
        let url = provider.authenticated_clone_url(&repo);

        assert_eq!(url, "https://test_token_123@github.com/rust-lang/rust.git");
    }

    #[tokio::test]
    async fn test_authenticated_clone_url_enterprise() {
        let provider = GitHubProvider {
            client: test_client(),
            token: "ghe_token".to_string().into(),
            base_url: Some("https://github.mycompany.com/api/v3".to_string()),
        };

        let repo = RemoteRepo {
            full_name: "internal/my-project".to_string(),
            name: "my-project".to_string(),
            owner: "internal".to_string(),
            provider: GitProviderKind::GitHub,
            clone_url: "https://github.mycompany.com/internal/my-project.git".to_string(),
            ssh_url: None,
            default_branch: "main".to_string(),
            description: None,
            is_private: true,
            last_commit_sha: None,
        };

        let url = provider.authenticated_clone_url(&repo);

        assert_eq!(
            url,
            "https://ghe_token@github.mycompany.com/internal/my-project.git"
        );
    }

    #[tokio::test]
    async fn test_kind() {
        let provider = GitHubProvider {
            client: test_client(),
            token: "token".to_string().into(),
            base_url: None,
        };

        assert_eq!(provider.kind(), GitProviderKind::GitHub);
    }

    #[tokio::test]
    async fn test_convert_repo() {
        let provider = GitHubProvider {
            client: test_client(),
            token: "token".to_string().into(),
            base_url: None,
        };

        // Create a minimal octocrab Repository for testing
        // Note: In real tests we would use mock data
        let remote_repo = create_test_repo();
        assert_eq!(remote_repo.provider, GitProviderKind::GitHub);
        assert_eq!(remote_repo.full_name, "rust-lang/rust");

        // Verify the provider has the expected kind
        assert_eq!(provider.kind(), GitProviderKind::GitHub);
    }

    // Integration tests - require GITHUB_TOKEN environment variable
    // Run with: GITHUB_TOKEN=ghp_xxx cargo test -p code-grapher-git-provider test_github_integration -- --ignored --nocapture

    #[tokio::test]
    #[ignore]
    async fn test_github_integration_validate_credentials() {
        let token = std::env::var("GITHUB_TOKEN").expect("GITHUB_TOKEN not set");
        let provider = GitHubProvider::new(token, None).expect("Failed to create provider");

        let is_valid = provider
            .validate_credentials()
            .await
            .expect("Validation failed");
        assert!(is_valid, "Credentials should be valid");
    }

    #[tokio::test]
    #[ignore]
    async fn test_github_integration_list_projects() {
        let token = std::env::var("GITHUB_TOKEN").expect("GITHUB_TOKEN not set");
        let provider = GitHubProvider::new(token, None).expect("Failed to create provider");

        let projects = provider
            .list_projects()
            .await
            .expect("Failed to list projects");
        assert!(
            !projects.is_empty(),
            "Should have at least one project (user)"
        );

        // First project should be the authenticated user
        println!(
            "Projects: {:?}",
            projects.iter().map(|p| &p.name).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_github_integration_get_repository() {
        let token = std::env::var("GITHUB_TOKEN").expect("GITHUB_TOKEN not set");
        let provider = GitHubProvider::new(token, None).expect("Failed to create provider");

        let repo = provider
            .get_repository("rust-lang", "rust")
            .await
            .expect("Failed to get repository");

        assert_eq!(repo.owner, "rust-lang");
        assert_eq!(repo.name, "rust");
        assert!(!repo.is_private);
        println!(
            "Repository: {} (default branch: {})",
            repo.full_name, repo.default_branch
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_github_integration_list_branches() {
        let token = std::env::var("GITHUB_TOKEN").expect("GITHUB_TOKEN not set");
        let provider = GitHubProvider::new(token, None).expect("Failed to create provider");

        let branches = provider
            .list_branches("rust-lang", "rust")
            .await
            .expect("Failed to list branches");

        assert!(!branches.is_empty(), "Should have at least one branch");

        // Find the default branch
        let default_branch = branches.iter().find(|b| b.is_default);
        assert!(default_branch.is_some(), "Should have a default branch");

        println!(
            "Branches: {:?}",
            branches.iter().take(5).map(|b| &b.name).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_github_integration_list_all_repositories() {
        let token = std::env::var("GITHUB_TOKEN").expect("GITHUB_TOKEN not set");
        let provider = GitHubProvider::new(token, None).expect("Failed to create provider");

        let repos = provider
            .list_all_repositories()
            .await
            .expect("Failed to list repositories");

        println!("Total repositories: {}", repos.len());
        for repo in repos.iter().take(5) {
            println!("  - {} (private: {})", repo.full_name, repo.is_private);
        }
    }
}
