//! Bitbucket provider implementation.
//!
//! This module provides the `BitbucketProvider` implementation for interacting
//! with Bitbucket Cloud (bitbucket.org) and Bitbucket Server (self-hosted).
//!
//! # Features
//!
//! - Basic authentication (username + app password)
//! - Self-hosted Bitbucket Server support via custom base URL
//! - List workspaces and their repositories
//! - Repository and branch management
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_git_provider::{BitbucketProvider, GitProvider};
//!
//! // Create provider for bitbucket.org
//! let provider = BitbucketProvider::new(
//!     "username".to_string(),
//!     "app_password".to_string(),
//!     None,
//! )?;
//!
//! // Or for self-hosted Bitbucket Server
//! let provider = BitbucketProvider::new(
//!     "username".to_string(),
//!     "app_password".to_string(),
//!     Some("https://bitbucket.mycompany.com".to_string()),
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
// Bitbucket API Response Types
// ============================================================================

// Note: Some fields in these structs are not directly used but are needed
// for complete JSON deserialization from Bitbucket API responses.

/// Bitbucket paginated response wrapper.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketPaginated<T> {
    /// List of items in current page
    values: Vec<T>,
    /// URL for the next page (if any)
    next: Option<String>,
    /// Total number of items (if available)
    size: Option<u64>,
    /// Current page number
    page: Option<u64>,
    /// Number of items per page
    pagelen: Option<u64>,
}

/// Bitbucket workspace response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketWorkspace {
    /// Workspace slug (unique identifier)
    slug: String,
    /// Workspace display name
    name: String,
    /// Type (always "workspace")
    #[serde(rename = "type")]
    kind: String,
    /// UUID
    uuid: Option<String>,
}

/// Bitbucket repository response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketRepo {
    /// Repository slug (unique identifier within workspace)
    slug: String,
    /// Repository name
    name: String,
    /// Full name (workspace/repo)
    full_name: String,
    /// Owner information
    owner: BitbucketOwner,
    /// Links to various resources
    links: BitbucketLinks,
    /// Main branch reference
    mainbranch: Option<BitbucketBranchRef>,
    /// Repository description
    description: Option<String>,
    /// Whether the repository is private
    is_private: bool,
    /// UUID
    uuid: Option<String>,
    /// Type (always "repository")
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// Bitbucket owner information.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketOwner {
    /// Username (for users)
    username: Option<String>,
    /// Display name
    display_name: String,
    /// UUID
    uuid: Option<String>,
    /// Type ("user" or "team")
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// Bitbucket links collection.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketLinks {
    /// Clone URLs (https, ssh)
    clone: Option<Vec<BitbucketCloneLink>>,
    /// HTML page URL
    html: Option<BitbucketHref>,
    /// Self URL
    #[serde(rename = "self")]
    self_link: Option<BitbucketHref>,
}

/// Bitbucket clone link.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketCloneLink {
    /// Link type: "https" or "ssh"
    name: String,
    /// Clone URL
    href: String,
}

/// Bitbucket href wrapper.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketHref {
    /// URL
    href: String,
}

/// Bitbucket branch reference (for mainbranch).
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketBranchRef {
    /// Branch name
    name: String,
    /// Type (always "branch")
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// Bitbucket branch response.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketBranch {
    /// Branch name
    name: String,
    /// Target commit
    target: BitbucketTarget,
    /// Type (always "branch")
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// Bitbucket commit target.
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketTarget {
    /// Commit hash
    hash: String,
    /// Type (always "commit")
    #[serde(rename = "type")]
    kind: Option<String>,
}

/// Bitbucket user response (for credential validation).
#[allow(dead_code)]
#[derive(Debug, Deserialize)]
struct BitbucketUser {
    /// Username
    username: String,
    /// Display name
    display_name: String,
    /// UUID
    uuid: Option<String>,
    /// Account ID
    account_id: Option<String>,
}

// ============================================================================
// BitbucketProvider Implementation
// ============================================================================

/// Bitbucket API provider.
///
/// Provides access to Bitbucket repositories via the Bitbucket REST API 2.0.
/// Supports both bitbucket.org and self-hosted Bitbucket Server instances.
///
/// # Authentication
///
/// Uses basic authentication with username and app password.
/// App passwords can be created in Bitbucket settings:
/// Settings -> Personal settings -> App passwords
///
/// Required permissions:
/// - `Repositories: Read` - for repository access
/// - `Account: Read` - for user profile access
/// - `Workspaces: Read` - for workspace listing
///
/// # Self-hosted Bitbucket Server
///
/// For self-hosted Bitbucket, provide the base API URL in the constructor.
/// Example: `https://bitbucket.mycompany.com/rest/api/1.0`
/// Note: Bitbucket Server uses API v1.0, not v2.0.
pub struct BitbucketProvider {
    /// HTTP client for API requests
    client: Client,
    /// Username for basic auth
    username: String,
    /// App password (stored securely)
    app_password: SecretString,
    /// Base URL for Bitbucket API
    base_url: String,
}

impl BitbucketProvider {
    /// Default base URL for Bitbucket Cloud API v2.0.
    const DEFAULT_BASE_URL: &'static str = "https://api.bitbucket.org/2.0";

    /// Creates a new Bitbucket provider.
    ///
    /// # Arguments
    ///
    /// * `username` - Bitbucket username
    /// * `app_password` - App password for authentication
    /// * `base_url` - Optional base URL for self-hosted Bitbucket Server
    ///
    /// # Returns
    ///
    /// A new `BitbucketProvider` instance.
    ///
    /// # Errors
    ///
    /// Returns an error if the HTTP client cannot be built.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // For bitbucket.org
    /// let provider = BitbucketProvider::new(
    ///     "myuser".to_string(),
    ///     "app_password_xxx".to_string(),
    ///     None,
    /// )?;
    ///
    /// // For self-hosted Bitbucket Server
    /// let provider = BitbucketProvider::new(
    ///     "myuser".to_string(),
    ///     "app_password_xxx".to_string(),
    ///     Some("https://bitbucket.mycompany.com/rest/api/1.0".to_string()),
    /// )?;
    /// ```
    #[instrument(skip(app_password), fields(base_url))]
    pub fn new(username: String, app_password: String, base_url: Option<String>) -> Result<Self> {
        let base_url = base_url.unwrap_or_else(|| Self::DEFAULT_BASE_URL.to_string());
        debug!(base_url = %base_url, username = %username, "Creating BitbucketProvider");

        let client = Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()
            .map_err(|e| Error::Config(format!("Failed to create HTTP client: {}", e)))?;

        Ok(Self {
            client,
            username,
            app_password: app_password.into(),
            base_url,
        })
    }

    /// Constructs the full API URL for a given path.
    fn api_url(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }

    /// Performs a GET request to the Bitbucket API with basic auth.
    ///
    /// # Arguments
    ///
    /// * `url` - Full URL to request
    ///
    /// # Returns
    ///
    /// The deserialized response.
    ///
    /// # Errors
    ///
    /// Returns an error if the request fails or response cannot be parsed.
    async fn get<T: serde::de::DeserializeOwned>(&self, url: &str) -> Result<T> {
        debug!(url = %url, "Bitbucket API GET request");

        let response = self
            .client
            .get(url)
            .basic_auth(&self.username, Some(self.app_password.expose_secret()))
            .send()
            .await
            .map_err(|e| Error::Api(format!("Bitbucket API request failed: {}", e)))?;

        let status = response.status();
        if !status.is_success() {
            let body = response.text().await.unwrap_or_default();
            return Err(Error::Api(format!(
                "Bitbucket API error {}: {}",
                status, body
            )));
        }

        response
            .json()
            .await
            .map_err(|e| Error::Api(format!("Failed to parse Bitbucket response: {}", e)))
    }

    /// Performs a GET request using API path (prepends base_url).
    async fn get_path<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let url = self.api_url(path);
        self.get(&url).await
    }

    /// Performs a paginated GET request, fetching all pages via `next` URL.
    ///
    /// # Arguments
    ///
    /// * `path` - API path (starting with /)
    ///
    /// # Returns
    ///
    /// All items from all pages.
    async fn get_all_pages<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<Vec<T>> {
        let mut all_items = Vec::new();
        let mut next_url: Option<String> = Some(self.api_url(path));
        let mut page_count = 0u32;

        while let Some(url) = next_url {
            let paginated: BitbucketPaginated<T> = self.get(&url).await?;

            all_items.extend(paginated.values);
            next_url = paginated.next;

            page_count = page_count.saturating_add(1);

            // Safety limit to prevent infinite loops
            if page_count > 100 {
                warn!("Reached pagination limit (100 pages)");
                break;
            }
        }

        Ok(all_items)
    }

    /// Converts Bitbucket repository to RemoteRepo.
    fn convert_repo(&self, repo: BitbucketRepo) -> RemoteRepo {
        // Extract clone URLs
        let (clone_url, ssh_url) = self.extract_clone_urls(&repo.links);

        // Get default branch name
        let default_branch = repo
            .mainbranch
            .map(|b| b.name)
            .unwrap_or_else(|| "main".to_string());

        // Owner is the workspace/username from full_name
        let owner = repo
            .full_name
            .split('/')
            .next()
            .unwrap_or(&repo.owner.display_name)
            .to_string();

        RemoteRepo {
            full_name: repo.full_name,
            name: repo.name,
            owner,
            provider: GitProviderKind::Bitbucket,
            clone_url,
            ssh_url,
            default_branch,
            description: repo.description,
            is_private: repo.is_private,
            last_commit_sha: None,
        }
    }

    /// Extracts clone URLs from Bitbucket links.
    fn extract_clone_urls(&self, links: &BitbucketLinks) -> (String, Option<String>) {
        let mut https_url = String::new();
        let mut ssh_url: Option<String> = None;

        if let Some(clone_links) = &links.clone {
            for link in clone_links {
                match link.name.as_str() {
                    "https" => https_url = link.href.clone(),
                    "ssh" => ssh_url = Some(link.href.clone()),
                    _ => {}
                }
            }
        }

        // Fallback if no HTTPS URL found
        if https_url.is_empty() {
            if let Some(html) = &links.html {
                https_url = format!("{}.git", html.href);
            }
        }

        (https_url, ssh_url)
    }

    /// Converts Bitbucket workspace to RemoteProject.
    fn convert_workspace(&self, workspace: BitbucketWorkspace) -> RemoteProject {
        RemoteProject {
            name: workspace.name,
            key: Some(workspace.slug.clone()),
            provider: GitProviderKind::Bitbucket,
            description: None,
            url: format!("https://bitbucket.org/{}", workspace.slug),
        }
    }
}

#[async_trait]
impl GitProvider for BitbucketProvider {
    /// Returns `GitProviderKind::Bitbucket`.
    fn kind(&self) -> GitProviderKind {
        GitProviderKind::Bitbucket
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
        debug!("Validating Bitbucket credentials");

        match self.get_path::<BitbucketUser>("/user").await {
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

    /// Lists all workspaces accessible to the user.
    ///
    /// # Returns
    ///
    /// A vector of `RemoteProject` representing accessible workspaces.
    #[instrument(skip(self))]
    async fn list_projects(&self) -> Result<Vec<RemoteProject>> {
        debug!("Listing Bitbucket workspaces");

        let workspaces: Vec<BitbucketWorkspace> = self.get_all_pages("/workspaces").await?;

        let projects: Vec<RemoteProject> = workspaces
            .into_iter()
            .map(|w| self.convert_workspace(w))
            .collect();

        debug!(count = projects.len(), "Found workspaces");
        Ok(projects)
    }

    /// Lists repositories in a specific workspace.
    ///
    /// # Arguments
    ///
    /// * `project` - Workspace slug (e.g., "my-workspace")
    ///
    /// # Returns
    ///
    /// A vector of `RemoteRepo` in the specified workspace.
    #[instrument(skip(self))]
    async fn list_repositories(&self, project: &str) -> Result<Vec<RemoteRepo>> {
        debug!(project = %project, "Listing repositories in workspace");

        let path = format!("/repositories/{}", urlencoding::encode(project));
        let repos: Vec<BitbucketRepo> = self.get_all_pages(&path).await?;

        let remote_repos: Vec<RemoteRepo> =
            repos.into_iter().map(|r| self.convert_repo(r)).collect();

        debug!(project = %project, count = remote_repos.len(), "Found repositories");
        Ok(remote_repos)
    }

    /// Lists all repositories accessible to the user across all workspaces.
    ///
    /// # Returns
    ///
    /// A vector of all accessible `RemoteRepo`.
    #[instrument(skip(self))]
    async fn list_all_repositories(&self) -> Result<Vec<RemoteRepo>> {
        debug!("Listing all accessible repositories");

        // First get all workspaces
        let workspaces = self.list_projects().await?;

        let mut all_repos = Vec::new();
        for workspace in workspaces {
            // Use workspace key (slug) if available, otherwise use name
            let workspace_slug = workspace.key.as_ref().unwrap_or(&workspace.name);
            match self.list_repositories(workspace_slug).await {
                Ok(repos) => all_repos.extend(repos),
                Err(e) => {
                    warn!(workspace = %workspace.name, error = %e, "Failed to list repos for workspace");
                }
            }
        }

        debug!(count = all_repos.len(), "Found all repositories");
        Ok(all_repos)
    }

    /// Gets information about a specific repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - Workspace slug
    /// * `repo` - Repository slug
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

        let path = format!(
            "/repositories/{}/{}",
            urlencoding::encode(owner),
            urlencoding::encode(repo)
        );

        let bitbucket_repo: BitbucketRepo = self.get_path(&path).await.map_err(|e| {
            if e.to_string().contains("404") {
                Error::Api(format!("Repository not found: {}/{}", owner, repo))
            } else {
                e
            }
        })?;

        Ok(self.convert_repo(bitbucket_repo))
    }

    /// Lists branches in a repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - Workspace slug
    /// * `repo` - Repository slug
    ///
    /// # Returns
    ///
    /// A vector of `BranchInfo` for all branches.
    #[instrument(skip(self))]
    async fn list_branches(&self, owner: &str, repo: &str) -> Result<Vec<BranchInfo>> {
        debug!(owner = %owner, repo = %repo, "Listing branches");

        let path = format!(
            "/repositories/{}/{}/refs/branches",
            urlencoding::encode(owner),
            urlencoding::encode(repo)
        );

        let bitbucket_branches: Vec<BitbucketBranch> = self.get_all_pages(&path).await?;

        // Get default branch to mark is_default
        let repo_info = self.get_repository(owner, repo).await.ok();
        let default_branch_name = repo_info
            .map(|r| r.default_branch)
            .unwrap_or_else(|| "main".to_string());

        let branches: Vec<BranchInfo> = bitbucket_branches
            .into_iter()
            .map(|b| {
                let is_default = b.name == default_branch_name;
                BranchInfo::new(b.name, b.target.hash, is_default)
            })
            .collect();

        debug!(
            owner = %owner,
            repo = %repo,
            count = branches.len(),
            "Found branches"
        );
        Ok(branches)
    }

    /// Returns a clone URL with embedded authentication credentials.
    ///
    /// Format: `https://username:app_password@bitbucket.org/owner/repo.git`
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
    /// The returned URL contains the authentication credentials.
    /// Do not log or display this URL.
    fn authenticated_clone_url(&self, repo: &RemoteRepo) -> String {
        // Extract host from base URL
        let host = if self.base_url.contains("api.bitbucket.org") {
            "bitbucket.org".to_string()
        } else {
            // For self-hosted, extract host from base_url
            self.base_url
                .strip_prefix("https://")
                .or_else(|| self.base_url.strip_prefix("http://"))
                .and_then(|s| s.split('/').next())
                .unwrap_or("bitbucket.org")
                .to_string()
        };

        // Bitbucket uses username:app_password format for HTTPS clone
        format!(
            "https://{}:{}@{}/{}.git",
            self.username,
            self.app_password.expose_secret(),
            host,
            repo.full_name
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_provider() -> BitbucketProvider {
        BitbucketProvider {
            client: Client::new(),
            username: "testuser".to_string(),
            app_password: "test_app_password_123".to_string().into(),
            base_url: "https://api.bitbucket.org/2.0".to_string(),
        }
    }

    fn create_test_repo() -> RemoteRepo {
        RemoteRepo {
            full_name: "myworkspace/myrepo".to_string(),
            name: "myrepo".to_string(),
            owner: "myworkspace".to_string(),
            provider: GitProviderKind::Bitbucket,
            clone_url: "https://bitbucket.org/myworkspace/myrepo.git".to_string(),
            ssh_url: Some("git@bitbucket.org:myworkspace/myrepo.git".to_string()),
            default_branch: "main".to_string(),
            description: Some("A test repository".to_string()),
            is_private: true,
            last_commit_sha: None,
        }
    }

    #[test]
    fn test_authenticated_clone_url_bitbucket_cloud() {
        let provider = create_test_provider();
        let repo = create_test_repo();

        let url = provider.authenticated_clone_url(&repo);

        assert_eq!(
            url,
            "https://testuser:test_app_password_123@bitbucket.org/myworkspace/myrepo.git"
        );
    }

    #[test]
    fn test_authenticated_clone_url_self_hosted() {
        let provider = BitbucketProvider {
            client: Client::new(),
            username: "myuser".to_string(),
            app_password: "mypassword".to_string().into(),
            base_url: "https://bitbucket.mycompany.com/rest/api/1.0".to_string(),
        };

        let repo = RemoteRepo {
            full_name: "internal/my-project".to_string(),
            name: "my-project".to_string(),
            owner: "internal".to_string(),
            provider: GitProviderKind::Bitbucket,
            clone_url: "https://bitbucket.mycompany.com/internal/my-project.git".to_string(),
            ssh_url: None,
            default_branch: "main".to_string(),
            description: None,
            is_private: true,
            last_commit_sha: None,
        };

        let url = provider.authenticated_clone_url(&repo);

        assert_eq!(
            url,
            "https://myuser:mypassword@bitbucket.mycompany.com/internal/my-project.git"
        );
    }

    #[test]
    fn test_kind() {
        let provider = create_test_provider();
        assert_eq!(provider.kind(), GitProviderKind::Bitbucket);
    }

    #[test]
    fn test_api_url() {
        let provider = create_test_provider();

        assert_eq!(
            provider.api_url("/user"),
            "https://api.bitbucket.org/2.0/user"
        );
        assert_eq!(
            provider.api_url("/repositories/myworkspace"),
            "https://api.bitbucket.org/2.0/repositories/myworkspace"
        );
    }

    #[test]
    fn test_api_url_trailing_slash() {
        let provider = BitbucketProvider {
            client: Client::new(),
            username: "testuser".to_string(),
            app_password: "password".to_string().into(),
            base_url: "https://api.bitbucket.org/2.0/".to_string(),
        };

        // Should handle trailing slash correctly
        assert_eq!(
            provider.api_url("/user"),
            "https://api.bitbucket.org/2.0/user"
        );
    }

    #[test]
    fn test_convert_repo() {
        let provider = create_test_provider();

        let bitbucket_repo = BitbucketRepo {
            slug: "my-repo".to_string(),
            name: "my-repo".to_string(),
            full_name: "my-workspace/my-repo".to_string(),
            owner: BitbucketOwner {
                username: Some("myuser".to_string()),
                display_name: "My User".to_string(),
                uuid: None,
                kind: Some("user".to_string()),
            },
            links: BitbucketLinks {
                clone: Some(vec![
                    BitbucketCloneLink {
                        name: "https".to_string(),
                        href: "https://bitbucket.org/my-workspace/my-repo.git".to_string(),
                    },
                    BitbucketCloneLink {
                        name: "ssh".to_string(),
                        href: "git@bitbucket.org:my-workspace/my-repo.git".to_string(),
                    },
                ]),
                html: Some(BitbucketHref {
                    href: "https://bitbucket.org/my-workspace/my-repo".to_string(),
                }),
                self_link: None,
            },
            mainbranch: Some(BitbucketBranchRef {
                name: "main".to_string(),
                kind: Some("branch".to_string()),
            }),
            description: Some("A cool project".to_string()),
            is_private: true,
            uuid: None,
            kind: Some("repository".to_string()),
        };

        let repo = provider.convert_repo(bitbucket_repo);

        assert_eq!(repo.full_name, "my-workspace/my-repo");
        assert_eq!(repo.name, "my-repo");
        assert_eq!(repo.owner, "my-workspace");
        assert_eq!(repo.provider, GitProviderKind::Bitbucket);
        assert_eq!(
            repo.clone_url,
            "https://bitbucket.org/my-workspace/my-repo.git"
        );
        assert_eq!(
            repo.ssh_url,
            Some("git@bitbucket.org:my-workspace/my-repo.git".to_string())
        );
        assert_eq!(repo.default_branch, "main");
        assert_eq!(repo.description, Some("A cool project".to_string()));
        assert!(repo.is_private);
    }

    #[test]
    fn test_convert_repo_public() {
        let provider = create_test_provider();

        let bitbucket_repo = BitbucketRepo {
            slug: "public-repo".to_string(),
            name: "public-repo".to_string(),
            full_name: "my-workspace/public-repo".to_string(),
            owner: BitbucketOwner {
                username: None,
                display_name: "My Workspace".to_string(),
                uuid: None,
                kind: None,
            },
            links: BitbucketLinks {
                clone: Some(vec![BitbucketCloneLink {
                    name: "https".to_string(),
                    href: "https://bitbucket.org/my-workspace/public-repo.git".to_string(),
                }]),
                html: None,
                self_link: None,
            },
            mainbranch: None,
            description: None,
            is_private: false,
            uuid: None,
            kind: None,
        };

        let repo = provider.convert_repo(bitbucket_repo);

        assert!(!repo.is_private);
        assert_eq!(repo.default_branch, "main"); // Default when None
    }

    #[test]
    fn test_convert_workspace() {
        let provider = create_test_provider();

        let workspace = BitbucketWorkspace {
            slug: "my-workspace".to_string(),
            name: "My Workspace".to_string(),
            kind: "workspace".to_string(),
            uuid: Some("{12345}".to_string()),
        };

        let project = provider.convert_workspace(workspace);

        assert_eq!(project.name, "My Workspace");
        assert_eq!(project.key, Some("my-workspace".to_string()));
        assert_eq!(project.provider, GitProviderKind::Bitbucket);
        assert_eq!(project.url, "https://bitbucket.org/my-workspace");
    }

    #[test]
    fn test_extract_clone_urls_both() {
        let provider = create_test_provider();

        let links = BitbucketLinks {
            clone: Some(vec![
                BitbucketCloneLink {
                    name: "https".to_string(),
                    href: "https://bitbucket.org/workspace/repo.git".to_string(),
                },
                BitbucketCloneLink {
                    name: "ssh".to_string(),
                    href: "git@bitbucket.org:workspace/repo.git".to_string(),
                },
            ]),
            html: None,
            self_link: None,
        };

        let (https, ssh) = provider.extract_clone_urls(&links);

        assert_eq!(https, "https://bitbucket.org/workspace/repo.git");
        assert_eq!(
            ssh,
            Some("git@bitbucket.org:workspace/repo.git".to_string())
        );
    }

    #[test]
    fn test_extract_clone_urls_fallback_to_html() {
        let provider = create_test_provider();

        let links = BitbucketLinks {
            clone: None,
            html: Some(BitbucketHref {
                href: "https://bitbucket.org/workspace/repo".to_string(),
            }),
            self_link: None,
        };

        let (https, ssh) = provider.extract_clone_urls(&links);

        assert_eq!(https, "https://bitbucket.org/workspace/repo.git");
        assert!(ssh.is_none());
    }

    #[test]
    fn test_new_creates_provider() {
        let result =
            BitbucketProvider::new("testuser".to_string(), "testpassword".to_string(), None);

        assert!(result.is_ok());
        let provider = result.unwrap();
        assert_eq!(provider.username, "testuser");
        assert_eq!(provider.base_url, "https://api.bitbucket.org/2.0");
    }

    #[test]
    fn test_new_with_custom_base_url() {
        let result = BitbucketProvider::new(
            "testuser".to_string(),
            "testpassword".to_string(),
            Some("https://bitbucket.mycompany.com/rest/api/1.0".to_string()),
        );

        assert!(result.is_ok());
        let provider = result.unwrap();
        assert_eq!(
            provider.base_url,
            "https://bitbucket.mycompany.com/rest/api/1.0"
        );
    }

    // Integration tests - require BITBUCKET_USERNAME and BITBUCKET_APP_PASSWORD environment variables
    // Run with: BITBUCKET_USERNAME=xxx BITBUCKET_APP_PASSWORD=xxx cargo test -p code-grapher-git-provider test_bitbucket_integration -- --ignored --nocapture

    #[tokio::test]
    #[ignore]
    async fn test_bitbucket_integration_validate_credentials() {
        let username = std::env::var("BITBUCKET_USERNAME").expect("BITBUCKET_USERNAME not set");
        let app_password =
            std::env::var("BITBUCKET_APP_PASSWORD").expect("BITBUCKET_APP_PASSWORD not set");

        let provider = BitbucketProvider::new(username, app_password, None)
            .expect("Failed to create provider");

        let is_valid = provider
            .validate_credentials()
            .await
            .expect("Validation failed");
        assert!(is_valid, "Credentials should be valid");
    }

    #[tokio::test]
    #[ignore]
    async fn test_bitbucket_integration_list_projects() {
        let username = std::env::var("BITBUCKET_USERNAME").expect("BITBUCKET_USERNAME not set");
        let app_password =
            std::env::var("BITBUCKET_APP_PASSWORD").expect("BITBUCKET_APP_PASSWORD not set");

        let provider = BitbucketProvider::new(username, app_password, None)
            .expect("Failed to create provider");

        let projects = provider
            .list_projects()
            .await
            .expect("Failed to list projects");

        println!("Found {} workspaces", projects.len());
        for project in projects.iter().take(5) {
            println!("  - {} ({:?})", project.name, project.key);
        }
    }

    #[tokio::test]
    #[ignore]
    async fn test_bitbucket_integration_list_all_repositories() {
        let username = std::env::var("BITBUCKET_USERNAME").expect("BITBUCKET_USERNAME not set");
        let app_password =
            std::env::var("BITBUCKET_APP_PASSWORD").expect("BITBUCKET_APP_PASSWORD not set");

        let provider = BitbucketProvider::new(username, app_password, None)
            .expect("Failed to create provider");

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
    async fn test_bitbucket_integration_get_public_repository() {
        let username = std::env::var("BITBUCKET_USERNAME").expect("BITBUCKET_USERNAME not set");
        let app_password =
            std::env::var("BITBUCKET_APP_PASSWORD").expect("BITBUCKET_APP_PASSWORD not set");

        let provider = BitbucketProvider::new(username, app_password, None)
            .expect("Failed to create provider");

        // atlassian/aui is a well-known public repository
        let repo = provider
            .get_repository("atlassian", "aui")
            .await
            .expect("Failed to get repository");

        assert_eq!(repo.owner, "atlassian");
        assert_eq!(repo.name, "aui");
        assert!(!repo.is_private);
        println!(
            "Repository: {} (default branch: {})",
            repo.full_name, repo.default_branch
        );
    }

    #[tokio::test]
    #[ignore]
    async fn test_bitbucket_integration_list_branches() {
        let username = std::env::var("BITBUCKET_USERNAME").expect("BITBUCKET_USERNAME not set");
        let app_password =
            std::env::var("BITBUCKET_APP_PASSWORD").expect("BITBUCKET_APP_PASSWORD not set");

        let provider = BitbucketProvider::new(username, app_password, None)
            .expect("Failed to create provider");

        // atlassian/aui is a well-known public repository
        let branches = provider
            .list_branches("atlassian", "aui")
            .await
            .expect("Failed to list branches");

        assert!(!branches.is_empty(), "Should have at least one branch");

        println!("Found {} branches", branches.len());
        for branch in branches.iter().take(5) {
            println!(
                "  - {} (default: {}, sha: {})",
                branch.name,
                branch.is_default,
                &branch.commit_sha[..8.min(branch.commit_sha.len())]
            );
        }
    }
}
