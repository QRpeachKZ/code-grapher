//! Core traits for Git provider abstraction.
//!
//! This module defines the `GitProvider` trait which all Git hosting providers
//! (GitHub, GitLab, Bitbucket) must implement, and `ProviderRegistry` for
//! managing multiple providers.

use async_trait::async_trait;
use std::collections::HashMap;

use crate::types::{BranchInfo, BranchTag, GitProviderKind, RemoteProject, RemoteRepo};
use crate::Result;

/// Trait for Git hosting provider implementations.
///
/// All Git providers (GitHub, GitLab, Bitbucket) implement this trait
/// to provide a unified interface for repository operations.
///
/// # Example
///
/// ```rust,ignore
/// use code_grapher_git_provider::{GitProvider, GitProviderKind};
///
/// async fn example(provider: &dyn GitProvider) {
///     // Check credentials
///     if provider.validate_credentials().await.unwrap_or(false) {
///         // List all repositories
///         let repos = provider.list_all_repositories().await.unwrap();
///         for repo in repos {
///             println!("{}", repo.full_name);
///         }
///     }
/// }
/// ```
#[async_trait]
pub trait GitProvider: Send + Sync {
    /// Returns the type of this Git provider.
    ///
    /// # Returns
    ///
    /// The `GitProviderKind` enum variant for this provider.
    fn kind(&self) -> GitProviderKind;

    /// Validates the provider's credentials.
    ///
    /// Checks if the configured authentication token/credentials
    /// are valid and have sufficient permissions.
    ///
    /// # Returns
    ///
    /// - `Ok(true)` if credentials are valid
    /// - `Ok(false)` if credentials are invalid or expired
    /// - `Err` if validation could not be performed (network error, etc.)
    ///
    /// # Errors
    ///
    /// Returns an error if the validation request fails.
    async fn validate_credentials(&self) -> Result<bool>;

    /// Lists all projects/organizations/workspaces accessible to the user.
    ///
    /// Different providers have different concepts:
    /// - GitHub: organizations and the authenticated user
    /// - GitLab: groups
    /// - Bitbucket: workspaces
    ///
    /// # Returns
    ///
    /// A vector of `RemoteProject` representing accessible projects.
    ///
    /// # Errors
    ///
    /// Returns an error if the API request fails.
    async fn list_projects(&self) -> Result<Vec<RemoteProject>>;

    /// Lists repositories in a specific project/organization.
    ///
    /// # Arguments
    ///
    /// * `project` - The project/organization/workspace name
    ///
    /// # Returns
    ///
    /// A vector of `RemoteRepo` in the specified project.
    ///
    /// # Errors
    ///
    /// Returns an error if the project doesn't exist or the API request fails.
    async fn list_repositories(&self, project: &str) -> Result<Vec<RemoteRepo>>;

    /// Lists all repositories accessible to the user.
    ///
    /// This includes repositories from all projects/organizations
    /// the user has access to.
    ///
    /// # Returns
    ///
    /// A vector of all accessible `RemoteRepo`.
    ///
    /// # Errors
    ///
    /// Returns an error if the API request fails.
    async fn list_all_repositories(&self) -> Result<Vec<RemoteRepo>>;

    /// Gets information about a specific repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - The repository owner (user or organization)
    /// * `repo` - The repository name
    ///
    /// # Returns
    ///
    /// The `RemoteRepo` information for the specified repository.
    ///
    /// # Errors
    ///
    /// Returns an error if the repository doesn't exist or the API request fails.
    async fn get_repository(&self, owner: &str, repo: &str) -> Result<RemoteRepo>;

    /// Lists branches in a repository.
    ///
    /// # Arguments
    ///
    /// * `owner` - The repository owner (user or organization)
    /// * `repo` - The repository name
    ///
    /// # Returns
    ///
    /// A vector of `BranchInfo` for all branches in the repository.
    ///
    /// # Errors
    ///
    /// Returns an error if the repository doesn't exist or the API request fails.
    async fn list_branches(&self, owner: &str, repo: &str) -> Result<Vec<BranchInfo>>;

    /// Finds a branch by its tag (main, develop, etc.).
    ///
    /// This method has a default implementation that searches through
    /// the branch names returned by `list_branches()`.
    ///
    /// # Arguments
    ///
    /// * `owner` - The repository owner
    /// * `repo` - The repository name
    /// * `tag` - The branch tag to search for
    ///
    /// # Returns
    ///
    /// - `Ok(Some(BranchInfo))` if a matching branch is found
    /// - `Ok(None)` if no matching branch is found
    ///
    /// # Errors
    ///
    /// Returns an error if `list_branches()` fails.
    async fn find_branch_by_tag(
        &self,
        owner: &str,
        repo: &str,
        tag: BranchTag,
    ) -> Result<Option<BranchInfo>> {
        let branches = self.list_branches(owner, repo).await?;

        for branch_name in tag.branch_names() {
            if let Some(branch) = branches.iter().find(|b| b.name == *branch_name) {
                return Ok(Some(branch.clone()));
            }
        }

        Ok(None)
    }

    /// Returns the clone URL with embedded authentication.
    ///
    /// This URL can be used directly with `git clone` and includes
    /// the necessary authentication token for private repositories.
    ///
    /// # Arguments
    ///
    /// * `repo` - The repository to get the clone URL for
    ///
    /// # Returns
    ///
    /// The authenticated clone URL string.
    ///
    /// # Security
    ///
    /// The returned URL may contain sensitive authentication tokens.
    /// Do not log or display this URL.
    fn authenticated_clone_url(&self, repo: &RemoteRepo) -> String;
}

/// Registry for managing multiple Git providers.
///
/// Allows registering and retrieving providers by their kind.
///
/// # Example
///
/// ```rust,ignore
/// use code_grapher_git_provider::{ProviderRegistry, GitHubProvider};
///
/// let mut registry = ProviderRegistry::new();
/// registry.register(Box::new(github_provider));
///
/// // Later, retrieve the GitHub provider
/// if let Some(provider) = registry.get(GitProviderKind::GitHub) {
///     let repos = provider.list_all_repositories().await?;
/// }
/// ```
pub struct ProviderRegistry {
    /// Map of provider kind to provider instance.
    providers: HashMap<GitProviderKind, Box<dyn GitProvider>>,
}

impl ProviderRegistry {
    /// Creates a new empty provider registry.
    ///
    /// # Returns
    ///
    /// An empty `ProviderRegistry`.
    pub fn new() -> Self {
        Self {
            providers: HashMap::new(),
        }
    }

    /// Registers a provider in the registry.
    ///
    /// If a provider of the same kind already exists, it will be replaced.
    ///
    /// # Arguments
    ///
    /// * `provider` - The provider to register
    pub fn register(&mut self, provider: Box<dyn GitProvider>) {
        let kind = provider.kind();
        self.providers.insert(kind, provider);
    }

    /// Gets a provider by its kind.
    ///
    /// # Arguments
    ///
    /// * `kind` - The provider kind to look up
    ///
    /// # Returns
    ///
    /// - `Some(&dyn GitProvider)` if a provider of that kind is registered
    /// - `None` if no provider of that kind is registered
    pub fn get(&self, kind: GitProviderKind) -> Option<&dyn GitProvider> {
        self.providers.get(&kind).map(|p| p.as_ref())
    }

    /// Lists all registered provider kinds.
    ///
    /// # Returns
    ///
    /// A vector of `GitProviderKind` for all registered providers.
    pub fn list(&self) -> Vec<GitProviderKind> {
        self.providers.keys().copied().collect()
    }

    /// Removes a provider from the registry.
    ///
    /// # Arguments
    ///
    /// * `kind` - The provider kind to remove
    ///
    /// # Returns
    ///
    /// The removed provider, if one was registered.
    pub fn unregister(&mut self, kind: GitProviderKind) -> Option<Box<dyn GitProvider>> {
        self.providers.remove(&kind)
    }

    /// Returns the number of registered providers.
    ///
    /// # Returns
    ///
    /// The count of registered providers.
    pub fn len(&self) -> usize {
        self.providers.len()
    }

    /// Checks if the registry is empty.
    ///
    /// # Returns
    ///
    /// `true` if no providers are registered, `false` otherwise.
    pub fn is_empty(&self) -> bool {
        self.providers.is_empty()
    }
}

impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    /// Mock provider for testing.
    struct MockProvider {
        kind: GitProviderKind,
        should_validate: bool,
        projects: Vec<RemoteProject>,
        repositories: Vec<RemoteRepo>,
        branches: Vec<BranchInfo>,
    }

    impl MockProvider {
        fn new(kind: GitProviderKind) -> Self {
            Self {
                kind,
                should_validate: true,
                projects: Vec::new(),
                repositories: Vec::new(),
                branches: Vec::new(),
            }
        }

        fn with_validation(mut self, valid: bool) -> Self {
            self.should_validate = valid;
            self
        }

        fn with_projects(mut self, projects: Vec<RemoteProject>) -> Self {
            self.projects = projects;
            self
        }

        fn with_repositories(mut self, repos: Vec<RemoteRepo>) -> Self {
            self.repositories = repos;
            self
        }

        fn with_branches(mut self, branches: Vec<BranchInfo>) -> Self {
            self.branches = branches;
            self
        }
    }

    #[async_trait]
    impl GitProvider for MockProvider {
        fn kind(&self) -> GitProviderKind {
            self.kind
        }

        async fn validate_credentials(&self) -> Result<bool> {
            Ok(self.should_validate)
        }

        async fn list_projects(&self) -> Result<Vec<RemoteProject>> {
            Ok(self.projects.clone())
        }

        async fn list_repositories(&self, project: &str) -> Result<Vec<RemoteRepo>> {
            Ok(self
                .repositories
                .iter()
                .filter(|r| r.owner == project)
                .cloned()
                .collect())
        }

        async fn list_all_repositories(&self) -> Result<Vec<RemoteRepo>> {
            Ok(self.repositories.clone())
        }

        async fn get_repository(&self, owner: &str, repo: &str) -> Result<RemoteRepo> {
            self.repositories
                .iter()
                .find(|r| r.owner == owner && r.name == repo)
                .cloned()
                .ok_or_else(|| Error::Api(format!("Repository not found: {}/{}", owner, repo)))
        }

        async fn list_branches(&self, _owner: &str, _repo: &str) -> Result<Vec<BranchInfo>> {
            Ok(self.branches.clone())
        }

        fn authenticated_clone_url(&self, repo: &RemoteRepo) -> String {
            format!("https://token@example.com/{}.git", repo.full_name)
        }
    }

    // Helper function to create test RemoteRepo
    fn create_test_repo(owner: &str, name: &str) -> RemoteRepo {
        RemoteRepo {
            full_name: format!("{}/{}", owner, name),
            name: name.to_string(),
            owner: owner.to_string(),
            provider: GitProviderKind::GitHub,
            clone_url: format!("https://github.com/{}/{}.git", owner, name),
            ssh_url: Some(format!("git@github.com:{}/{}.git", owner, name)),
            default_branch: "main".to_string(),
            description: None,
            is_private: false,
            last_commit_sha: None,
        }
    }

    // Helper function to create test BranchInfo
    fn create_test_branch(name: &str, is_default: bool) -> BranchInfo {
        BranchInfo::new(name.to_string(), "abc123".to_string(), is_default)
    }

    // ==================== ProviderRegistry Tests ====================

    #[test]
    fn test_registry_new() {
        let registry = ProviderRegistry::new();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
    }

    #[test]
    fn test_registry_default() {
        let registry = ProviderRegistry::default();
        assert!(registry.is_empty());
    }

    #[test]
    fn test_registry_register_and_get() {
        let mut registry = ProviderRegistry::new();
        let provider = MockProvider::new(GitProviderKind::GitHub);

        registry.register(Box::new(provider));

        assert_eq!(registry.len(), 1);
        assert!(!registry.is_empty());

        let retrieved = registry.get(GitProviderKind::GitHub);
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().kind(), GitProviderKind::GitHub);
    }

    #[test]
    fn test_registry_get_nonexistent() {
        let registry = ProviderRegistry::new();
        assert!(registry.get(GitProviderKind::GitHub).is_none());
    }

    #[test]
    fn test_registry_register_multiple() {
        let mut registry = ProviderRegistry::new();

        registry.register(Box::new(MockProvider::new(GitProviderKind::GitHub)));
        registry.register(Box::new(MockProvider::new(GitProviderKind::GitLab)));
        registry.register(Box::new(MockProvider::new(GitProviderKind::Bitbucket)));

        assert_eq!(registry.len(), 3);
        assert!(registry.get(GitProviderKind::GitHub).is_some());
        assert!(registry.get(GitProviderKind::GitLab).is_some());
        assert!(registry.get(GitProviderKind::Bitbucket).is_some());
    }

    #[test]
    fn test_registry_register_replaces_existing() {
        let mut registry = ProviderRegistry::new();

        let provider1 = MockProvider::new(GitProviderKind::GitHub).with_validation(true);
        let provider2 = MockProvider::new(GitProviderKind::GitHub).with_validation(false);

        registry.register(Box::new(provider1));
        registry.register(Box::new(provider2));

        // Should still have only one provider
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn test_registry_list() {
        let mut registry = ProviderRegistry::new();

        registry.register(Box::new(MockProvider::new(GitProviderKind::GitHub)));
        registry.register(Box::new(MockProvider::new(GitProviderKind::GitLab)));

        let kinds = registry.list();
        assert_eq!(kinds.len(), 2);
        assert!(kinds.contains(&GitProviderKind::GitHub));
        assert!(kinds.contains(&GitProviderKind::GitLab));
    }

    #[test]
    fn test_registry_unregister() {
        let mut registry = ProviderRegistry::new();
        registry.register(Box::new(MockProvider::new(GitProviderKind::GitHub)));

        let removed = registry.unregister(GitProviderKind::GitHub);
        assert!(removed.is_some());
        assert_eq!(removed.unwrap().kind(), GitProviderKind::GitHub);
        assert!(registry.is_empty());
    }

    #[test]
    fn test_registry_unregister_nonexistent() {
        let mut registry = ProviderRegistry::new();
        let removed = registry.unregister(GitProviderKind::GitHub);
        assert!(removed.is_none());
    }

    // ==================== GitProvider Async Tests ====================

    #[tokio::test]
    async fn test_provider_validate_credentials() {
        let provider = MockProvider::new(GitProviderKind::GitHub).with_validation(true);
        assert!(provider.validate_credentials().await.unwrap());

        let provider_invalid = MockProvider::new(GitProviderKind::GitHub).with_validation(false);
        assert!(!provider_invalid.validate_credentials().await.unwrap());
    }

    #[tokio::test]
    async fn test_provider_list_projects() {
        let projects = vec![RemoteProject {
            name: "test-org".to_string(),
            key: None,
            provider: GitProviderKind::GitHub,
            description: Some("Test organization".to_string()),
            url: "https://github.com/test-org".to_string(),
        }];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_projects(projects.clone());

        let result = provider.list_projects().await.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].name, "test-org");
    }

    #[tokio::test]
    async fn test_provider_list_repositories() {
        let repos = vec![
            create_test_repo("test-org", "repo1"),
            create_test_repo("test-org", "repo2"),
            create_test_repo("other-org", "repo3"),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_repositories(repos);

        let result = provider.list_repositories("test-org").await.unwrap();
        assert_eq!(result.len(), 2);
        assert!(result.iter().all(|r| r.owner == "test-org"));
    }

    #[tokio::test]
    async fn test_provider_list_all_repositories() {
        let repos = vec![
            create_test_repo("org1", "repo1"),
            create_test_repo("org2", "repo2"),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_repositories(repos);

        let result = provider.list_all_repositories().await.unwrap();
        assert_eq!(result.len(), 2);
    }

    #[tokio::test]
    async fn test_provider_get_repository() {
        let repos = vec![create_test_repo("test-org", "my-repo")];
        let provider = MockProvider::new(GitProviderKind::GitHub).with_repositories(repos);

        let result = provider.get_repository("test-org", "my-repo").await;
        assert!(result.is_ok());
        let repo = result.unwrap();
        assert_eq!(repo.name, "my-repo");
        assert_eq!(repo.owner, "test-org");
    }

    #[tokio::test]
    async fn test_provider_get_repository_not_found() {
        let provider = MockProvider::new(GitProviderKind::GitHub);

        let result = provider.get_repository("nonexistent", "repo").await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn test_provider_list_branches() {
        let branches = vec![
            create_test_branch("main", true),
            create_test_branch("develop", false),
            create_test_branch("feature/test", false),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        let result = provider.list_branches("owner", "repo").await.unwrap();
        assert_eq!(result.len(), 3);
    }

    #[tokio::test]
    async fn test_provider_find_branch_by_tag_main() {
        let branches = vec![
            create_test_branch("main", true),
            create_test_branch("develop", false),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        let result = provider
            .find_branch_by_tag("owner", "repo", BranchTag::Main)
            .await
            .unwrap();

        assert!(result.is_some());
        assert_eq!(result.unwrap().name, "main");
    }

    #[tokio::test]
    async fn test_provider_find_branch_by_tag_master() {
        let branches = vec![
            create_test_branch("master", true),
            create_test_branch("develop", false),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        let result = provider
            .find_branch_by_tag("owner", "repo", BranchTag::Main)
            .await
            .unwrap();

        assert!(result.is_some());
        assert_eq!(result.unwrap().name, "master");
    }

    #[tokio::test]
    async fn test_provider_find_branch_by_tag_develop() {
        let branches = vec![
            create_test_branch("main", true),
            create_test_branch("develop", false),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        let result = provider
            .find_branch_by_tag("owner", "repo", BranchTag::Develop)
            .await
            .unwrap();

        assert!(result.is_some());
        assert_eq!(result.unwrap().name, "develop");
    }

    #[tokio::test]
    async fn test_provider_find_branch_by_tag_not_found() {
        let branches = vec![create_test_branch("feature/test", false)];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        let result = provider
            .find_branch_by_tag("owner", "repo", BranchTag::Main)
            .await
            .unwrap();

        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_provider_find_branch_by_tag_local() {
        let branches = vec![create_test_branch("main", true)];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        // Local tag has empty branch_names(), so it should return None
        let result = provider
            .find_branch_by_tag("owner", "repo", BranchTag::Local)
            .await
            .unwrap();

        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_provider_find_branch_by_tag_prefers_first_match() {
        // If both "main" and "master" exist, "main" should be returned
        // because it's first in BranchTag::Main.branch_names()
        let branches = vec![
            create_test_branch("master", false),
            create_test_branch("main", true),
        ];

        let provider = MockProvider::new(GitProviderKind::GitHub).with_branches(branches);

        let result = provider
            .find_branch_by_tag("owner", "repo", BranchTag::Main)
            .await
            .unwrap();

        assert!(result.is_some());
        assert_eq!(result.unwrap().name, "main");
    }

    #[test]
    fn test_provider_authenticated_clone_url() {
        let provider = MockProvider::new(GitProviderKind::GitHub);
        let repo = create_test_repo("test-org", "my-repo");

        let url = provider.authenticated_clone_url(&repo);
        assert_eq!(url, "https://token@example.com/test-org/my-repo.git");
    }

    #[test]
    fn test_provider_kind() {
        let github = MockProvider::new(GitProviderKind::GitHub);
        let gitlab = MockProvider::new(GitProviderKind::GitLab);
        let bitbucket = MockProvider::new(GitProviderKind::Bitbucket);

        assert_eq!(github.kind(), GitProviderKind::GitHub);
        assert_eq!(gitlab.kind(), GitProviderKind::GitLab);
        assert_eq!(bitbucket.kind(), GitProviderKind::Bitbucket);
    }
}
