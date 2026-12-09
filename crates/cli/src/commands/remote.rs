//! Remote repository indexing command.
//!
//! This module provides CLI commands for managing remote Git repositories:
//! - Add/configure Git providers (GitHub, GitLab, Bitbucket)
//! - List configured providers
//! - List repositories from providers
//! - Index remote repositories
//! - Sync (re-index) all remote repositories

use anyhow::Result;
use clap::{Args, Subcommand};
use code_grapher_git_provider::{
    BitbucketProvider, BranchTag, CloneOptions, GitCloner, GitHubProvider, GitLabProvider,
    GitProvider, GitProviderKind, RemoteRepo,
};
use std::future::Future;
use tracing::{debug, error, info};

mod manifest;
use manifest::{credential_free_url, load_manifest, manifest_path, update_manifest, IndexedRemote};

/// Remote repository management command.
#[derive(Args)]
pub struct RemoteCommand {
    #[command(subcommand)]
    command: RemoteSubcommand,
}

#[derive(Subcommand)]
enum RemoteSubcommand {
    /// Add a git provider
    Add {
        /// Provider type: github, gitlab, bitbucket
        provider: String,
        /// Personal access token
        #[arg(long, env)]
        token: Option<String>,
        /// Username (required for Bitbucket)
        #[arg(long)]
        username: Option<String>,
        /// Base URL (for self-hosted instances)
        #[arg(long)]
        base_url: Option<String>,
    },

    /// List configured providers
    List,

    /// List repositories from a provider
    Repos {
        /// Provider: github, gitlab, bitbucket
        provider: String,
        /// Filter by project/org
        #[arg(long)]
        project: Option<String>,
        /// Maximum number of repositories to show
        #[arg(long, default_value = "50")]
        limit: usize,
    },

    /// Index a remote repository
    Index {
        /// Repository URL or owner/repo format
        repo: String,
        /// Specific branch to index
        #[arg(long)]
        branch: Option<String>,
        /// Branch tag: main, develop
        #[arg(long, default_value = "main")]
        tag: String,
        /// Force re-index even if already indexed
        #[arg(long)]
        force: bool,
    },

    /// Re-index tracked remote branches whose commits have changed
    Sync {
        /// Only sync repositories from github, gitlab, or bitbucket
        #[arg(long, value_parser = ["github", "gitlab", "bitbucket"])]
        provider: Option<String>,
        /// Re-index even when the tracked branch commit is unchanged
        #[arg(long)]
        force: bool,
    },
}

impl RemoteCommand {
    pub async fn execute(&self) -> Result<()> {
        match &self.command {
            RemoteSubcommand::Add {
                provider,
                token,
                username,
                base_url,
            } => {
                Self::add_provider(provider, token.clone(), username.clone(), base_url.clone())
                    .await
            }
            RemoteSubcommand::List => Self::list_providers().await,
            RemoteSubcommand::Repos {
                provider,
                project,
                limit,
            } => Self::list_repos(provider, project.clone(), *limit).await,
            RemoteSubcommand::Index {
                repo,
                branch,
                tag,
                force,
            } => Self::index_repo(repo, branch.clone(), tag, *force).await,
            RemoteSubcommand::Sync { provider, force } => {
                Self::sync_all(provider.clone(), *force).await
            }
        }
    }

    /// Add a git provider configuration.
    async fn add_provider(
        provider_name: &str,
        token: Option<String>,
        username: Option<String>,
        base_url: Option<String>,
    ) -> Result<()> {
        let kind: GitProviderKind = provider_name
            .parse()
            .map_err(|e: String| anyhow::anyhow!(e))?;

        // Validate we have required credentials
        match kind {
            GitProviderKind::GitHub | GitProviderKind::GitLab => {
                let token = token.or_else(|| {
                    let env_var = match kind {
                        GitProviderKind::GitHub => "GITHUB_TOKEN",
                        GitProviderKind::GitLab => "GITLAB_TOKEN",
                        _ => return None,
                    };
                    std::env::var(env_var).ok()
                });

                if token.is_none() {
                    let env_hint = match kind {
                        GitProviderKind::GitHub => "GITHUB_TOKEN",
                        GitProviderKind::GitLab => "GITLAB_TOKEN",
                        _ => "",
                    };
                    anyhow::bail!(
                        "Token is required for {}. Provide --token or set {}",
                        kind,
                        env_hint
                    );
                }

                // Validate credentials
                let provider: Box<dyn GitProvider> = match kind {
                    GitProviderKind::GitHub => Box::new(GitHubProvider::new(
                        token.clone().unwrap(),
                        base_url.clone(),
                    )?),
                    GitProviderKind::GitLab => Box::new(GitLabProvider::new(
                        token.clone().unwrap(),
                        base_url.clone(),
                    )?),
                    _ => unreachable!(),
                };

                print!("Validating credentials...");
                match provider.validate_credentials().await {
                    Ok(true) => println!(" ✓ Valid"),
                    Ok(false) => {
                        println!(" ✗ Invalid");
                        anyhow::bail!("Credentials are invalid");
                    }
                    Err(e) => {
                        println!(" ✗ Error");
                        anyhow::bail!("Failed to validate credentials: {}", e);
                    }
                }

                // Save configuration
                Self::save_provider_config(kind, token, None, base_url)?;
                println!("✓ Provider {} added successfully", kind);
            }
            GitProviderKind::Bitbucket => {
                let username = username.or_else(|| std::env::var("BITBUCKET_USERNAME").ok());
                let password = token.or_else(|| std::env::var("BITBUCKET_APP_PASSWORD").ok());

                if username.is_none() || password.is_none() {
                    anyhow::bail!(
                        "Username and app password are required for Bitbucket. \
                         Provide --username and --token, or set BITBUCKET_USERNAME and BITBUCKET_APP_PASSWORD"
                    );
                }

                // Validate credentials
                let provider = BitbucketProvider::new(
                    username.clone().unwrap(),
                    password.clone().unwrap(),
                    base_url.clone(),
                )?;

                print!("Validating credentials...");
                match provider.validate_credentials().await {
                    Ok(true) => println!(" ✓ Valid"),
                    Ok(false) => {
                        println!(" ✗ Invalid");
                        anyhow::bail!("Credentials are invalid");
                    }
                    Err(e) => {
                        println!(" ✗ Error");
                        anyhow::bail!("Failed to validate credentials: {}", e);
                    }
                }

                Self::save_provider_config(kind, password, username, base_url)?;
                println!("✓ Provider {} added successfully", kind);
            }
            GitProviderKind::Generic => {
                anyhow::bail!("Generic provider cannot be added. Use direct URLs instead.");
            }
        }

        Ok(())
    }

    /// Save provider configuration to disk.
    fn save_provider_config(
        kind: GitProviderKind,
        token: Option<String>,
        username: Option<String>,
        base_url: Option<String>,
    ) -> Result<()> {
        // Get config directory
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let config_dir = dirs.config_dir();
        std::fs::create_dir_all(config_dir)?;

        let providers_file = config_dir.join("providers.json");

        // Load existing providers or create new
        let mut providers: serde_json::Value = if providers_file.exists() {
            let content = std::fs::read_to_string(&providers_file)?;
            serde_json::from_str(&content)?
        } else {
            serde_json::json!({})
        };

        // Add/update provider
        let provider_config = serde_json::json!({
            "token": token,
            "username": username,
            "base_url": base_url,
        });

        providers[kind.to_string()] = provider_config;

        // Save
        std::fs::write(&providers_file, serde_json::to_string_pretty(&providers)?)?;

        debug!("Saved provider config to {:?}", providers_file);
        Ok(())
    }

    /// Load provider configuration from disk.
    #[allow(clippy::type_complexity)]
    fn load_provider_config(
        kind: GitProviderKind,
    ) -> Result<Option<(Option<String>, Option<String>, Option<String>)>> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let providers_file = dirs.config_dir().join("providers.json");

        if !providers_file.exists() {
            return Ok(None);
        }

        let content = std::fs::read_to_string(&providers_file)?;
        let providers: serde_json::Value = serde_json::from_str(&content)?;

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

    /// List configured providers.
    async fn list_providers() -> Result<()> {
        let dirs = directories::ProjectDirs::from("", "", "code-grapher")
            .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;

        let providers_file = dirs.config_dir().join("providers.json");

        if !providers_file.exists() {
            println!("No providers configured.");
            println!("\nAdd a provider with:");
            println!("  code-grapher remote add github --token <PAT>");
            return Ok(());
        }

        let content = std::fs::read_to_string(&providers_file)?;
        let providers: serde_json::Value = serde_json::from_str(&content)?;

        if let serde_json::Value::Object(map) = providers {
            if map.is_empty() {
                println!("No providers configured.");
                return Ok(());
            }

            println!("Configured providers:\n");
            for (name, config) in map {
                let base_url = config
                    .get("base_url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("(default)");
                let has_token = config
                    .get("token")
                    .and_then(|v| v.as_str())
                    .map(|_| "✓")
                    .unwrap_or("✗");

                println!("  {} [token: {}]", name, has_token);
                println!("    URL: {}", base_url);
            }
        }

        Ok(())
    }

    /// Create a provider instance from stored configuration.
    fn get_provider(kind: GitProviderKind) -> Result<Box<dyn GitProvider>> {
        // First try to load from config file
        if let Some((token, username, base_url)) = Self::load_provider_config(kind)? {
            return Self::create_provider(kind, token, username, base_url);
        }

        // Fallback to environment variables
        match kind {
            GitProviderKind::GitHub => {
                let token = std::env::var("GITHUB_TOKEN")
                    .map_err(|_| anyhow::anyhow!("GITHUB_TOKEN not set and no config found"))?;
                let base_url = std::env::var("GITHUB_URL").ok();
                Ok(Box::new(GitHubProvider::new(token, base_url)?))
            }
            GitProviderKind::GitLab => {
                let token = std::env::var("GITLAB_TOKEN")
                    .map_err(|_| anyhow::anyhow!("GITLAB_TOKEN not set and no config found"))?;
                let base_url = std::env::var("GITLAB_URL").ok();
                Ok(Box::new(GitLabProvider::new(token, base_url)?))
            }
            GitProviderKind::Bitbucket => {
                let username = std::env::var("BITBUCKET_USERNAME").map_err(|_| {
                    anyhow::anyhow!("BITBUCKET_USERNAME not set and no config found")
                })?;
                let password = std::env::var("BITBUCKET_APP_PASSWORD").map_err(|_| {
                    anyhow::anyhow!("BITBUCKET_APP_PASSWORD not set and no config found")
                })?;
                let base_url = std::env::var("BITBUCKET_URL").ok();
                Ok(Box::new(BitbucketProvider::new(
                    username, password, base_url,
                )?))
            }
            GitProviderKind::Generic => {
                anyhow::bail!("Generic provider cannot be instantiated")
            }
        }
    }

    /// Create a provider instance from credentials.
    fn create_provider(
        kind: GitProviderKind,
        token: Option<String>,
        username: Option<String>,
        base_url: Option<String>,
    ) -> Result<Box<dyn GitProvider>> {
        match kind {
            GitProviderKind::GitHub => {
                let token = token.ok_or_else(|| anyhow::anyhow!("Token required for GitHub"))?;
                Ok(Box::new(GitHubProvider::new(token, base_url)?))
            }
            GitProviderKind::GitLab => {
                let token = token.ok_or_else(|| anyhow::anyhow!("Token required for GitLab"))?;
                Ok(Box::new(GitLabProvider::new(token, base_url)?))
            }
            GitProviderKind::Bitbucket => {
                let username =
                    username.ok_or_else(|| anyhow::anyhow!("Username required for Bitbucket"))?;
                let password =
                    token.ok_or_else(|| anyhow::anyhow!("App password required for Bitbucket"))?;
                Ok(Box::new(BitbucketProvider::new(
                    username, password, base_url,
                )?))
            }
            GitProviderKind::Generic => {
                anyhow::bail!("Generic provider cannot be instantiated")
            }
        }
    }

    /// List repositories from a provider.
    async fn list_repos(provider_name: &str, project: Option<String>, limit: usize) -> Result<()> {
        let kind: GitProviderKind = provider_name
            .parse()
            .map_err(|e: String| anyhow::anyhow!(e))?;

        let provider = Self::get_provider(kind)?;

        let repos = if let Some(ref project) = project {
            println!("Fetching repositories from {}/{}...", kind, project);
            provider.list_repositories(project).await?
        } else {
            println!("Fetching all repositories from {}...", kind);
            provider.list_all_repositories().await?
        };

        if repos.is_empty() {
            println!("No repositories found.");
            return Ok(());
        }

        let display_count = repos.len().min(limit);
        println!(
            "\nFound {} repositories (showing {}):\n",
            repos.len(),
            display_count
        );

        for repo in repos.iter().take(limit) {
            let visibility = if repo.is_private { "private" } else { "public" };
            println!("  {} [{}]", repo.full_name, visibility);
            if let Some(ref desc) = repo.description {
                if !desc.is_empty() {
                    let truncated = if desc.len() > 60 {
                        format!("{}...", &desc[..57])
                    } else {
                        desc.clone()
                    };
                    println!("    {}", truncated);
                }
            }
        }

        if repos.len() > limit {
            println!(
                "\n  ... and {} more (use --limit to show more)",
                repos.len() - limit
            );
        }

        Ok(())
    }

    /// Index a remote repository.
    async fn index_repo(
        repo_ref: &str,
        branch: Option<String>,
        tag_str: &str,
        force: bool,
    ) -> Result<()> {
        let branch_tag: BranchTag = tag_str
            .parse()
            .map_err(|e: String| anyhow::anyhow!("Invalid tag: {}", e))?;

        // Parse repository reference
        let (provider_kind, owner, repo_name, repo_info) = Self::parse_repo_ref(repo_ref).await?;
        let provider = Self::get_provider(provider_kind)?;

        info!(
            "Indexing {}/{} from {} (branch: {:?}, tag: {})",
            owner, repo_name, provider_kind, branch, branch_tag
        );

        // Determine target branch
        let target_branch = if let Some(b) = branch {
            b
        } else {
            // Try to find branch by tag
            if let Ok(Some(branch_info)) = provider
                .find_branch_by_tag(&owner, &repo_name, branch_tag)
                .await
            {
                branch_info.name
            } else {
                // Fallback to default branch
                let repo_info = provider.get_repository(&owner, &repo_name).await?;
                repo_info.default_branch
            }
        };

        let entry = IndexedRemote {
            provider: provider_kind,
            owner,
            repo: repo_name,
            branch: target_branch,
            tag: branch_tag,
            clone_url: credential_free_url(&repo_info.clone_url)?,
            commit_sha: String::new(),
            indexed_at: String::new(),
        };
        let clone_url = provider.authenticated_clone_url(&repo_info);
        Self::index_one(entry, &clone_url, repo_ref, force).await
    }

    /// Shared clone/index/persist flow. Record the actual cloned commit only after success.
    async fn index_one(
        mut entry: IndexedRemote,
        clone_url: &str,
        repo_ref: &str,
        force: bool,
    ) -> Result<()> {
        println!("Cloning {} (branch: {})...", repo_ref, entry.branch);
        let clone_result = GitCloner::clone(
            clone_url,
            &CloneOptions {
                branch: Some(entry.branch.clone()),
                shallow: true,
                timeout_secs: 300,
            },
        )
        .await
        .map_err(|e| anyhow::anyhow!("Clone failed: {}", e))?;

        println!(
            "✓ Cloned to {:?} (commit: {})",
            clone_result.path,
            clone_result.short_sha()
        );

        // Run indexing
        println!("Indexing repository...");

        // Create and run IndexCommand
        use crate::commands::IndexCommand;

        let index_cmd = IndexCommand {
            project: clone_result.path.clone(),
            force,
            include_deps: false,
            model: "bge-m3".to_string(),
            db: "qdrant".to_string(),
            qdrant_url: "http://localhost:6334".to_string(),
            debug: false,
            verbose: false,
            llm: false,
        };

        // Note: The IndexCommand doesn't currently support branch_tag, commit_sha, remote_url
        // This will be added in a follow-up step to properly integrate with the indexing pipeline
        index_cmd.execute().await?;

        entry.commit_sha = clone_result.commit_sha.clone();
        entry.indexed_at = chrono::Utc::now().to_rfc3339();
        update_manifest(&manifest_path()?, entry.clone())?;

        println!("\n✓ Successfully indexed {}/{}", entry.owner, entry.repo);
        println!("  Branch: {} ({})", entry.branch, entry.tag);
        println!("  Commit: {}", clone_result.short_sha());

        // Note: TempDir in clone_result will be automatically cleaned up when dropped

        Ok(())
    }

    /// Parse repository reference (URL or owner/repo format).
    async fn parse_repo_ref(
        repo_ref: &str,
    ) -> Result<(GitProviderKind, String, String, RemoteRepo)> {
        // Try parsing as URL first
        if repo_ref.starts_with("https://") || repo_ref.starts_with("git@") {
            let (provider_kind, owner, repo) = parse_git_url(repo_ref)?;
            let provider = Self::get_provider(provider_kind)?;
            let repo_info = provider.get_repository(&owner, &repo).await?;
            return Ok((provider_kind, owner, repo, repo_info));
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
                    if let Ok(provider) = Self::get_provider(kind) {
                        if let Ok(repo_info) = provider.get_repository(&owner, &repo).await {
                            return Ok((kind, owner, repo, repo_info));
                        }
                    }
                }

                anyhow::bail!(
                    "Repository {}/{} not found in any configured provider",
                    owner,
                    repo
                );
            }
        }

        anyhow::bail!(
            "Cannot parse repository reference: {}. Expected URL or owner/repo format.",
            repo_ref
        )
    }

    /// Sync (re-index) all remote repositories.
    async fn sync_all(provider_filter: Option<String>, force: bool) -> Result<()> {
        let filter = provider_filter
            .map(|name| name.parse::<GitProviderKind>().map_err(anyhow::Error::msg))
            .transpose()?;
        let entries = load_manifest(&manifest_path()?);
        println!("Syncing tracked remote repositories...");
        let summary = sync_entries(&entries, filter, |entry| async move {
            let provider = Self::get_provider(entry.provider)?;
            sync_one(&entry, provider.as_ref(), force, || async {
                let repo_info = provider.get_repository(&entry.owner, &entry.repo).await?;
                let clone_url = provider.authenticated_clone_url(&repo_info);
                let repo_ref = format!("{}/{}", entry.owner, entry.repo);
                let mut updated = entry.clone();
                updated.clone_url = credential_free_url(&repo_info.clone_url)?;
                Self::index_one(updated, &clone_url, &repo_ref, force).await
            })
            .await
        })
        .await;
        println!(
            "Sync complete: {} synced / {} skipped / {} failed",
            summary.synced, summary.skipped, summary.failed
        );
        summary.result()
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct SyncSummary {
    synced: usize,
    skipped: usize,
    failed: usize,
}

impl SyncSummary {
    fn result(&self) -> Result<()> {
        if self.failed > 0 {
            anyhow::bail!("Failed to sync {} remote repositories", self.failed);
        }
        Ok(())
    }
}

/// Keep provider creation, API, clone, index and persistence failures local to each entry.
async fn sync_entries<F, Fut>(
    entries: &[IndexedRemote],
    filter: Option<GitProviderKind>,
    mut sync: F,
) -> SyncSummary
where
    F: FnMut(IndexedRemote) -> Fut,
    Fut: Future<Output = Result<bool>>,
{
    let mut summary = SyncSummary::default();
    for entry in entries
        .iter()
        .filter(|entry| filter.is_none() || filter == Some(entry.provider))
    {
        match sync(entry.clone()).await {
            Ok(true) => summary.synced += 1,
            Ok(false) => {
                println!(
                    "Skipping {}/{} (branch: {}, unchanged)",
                    entry.owner, entry.repo, entry.branch
                );
                summary.skipped += 1;
            }
            Err(err) => {
                error!(
                    "Failed to sync {}/{} (branch: {}): {:#}",
                    entry.owner, entry.repo, entry.branch, err
                );
                summary.failed += 1;
            }
        }
    }
    summary
}

async fn sync_one<F, Fut>(
    entry: &IndexedRemote,
    provider: &dyn GitProvider,
    force: bool,
    index: F,
) -> Result<bool>
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<()>>,
{
    let branches = provider.list_branches(&entry.owner, &entry.repo).await?;
    let head = branches
        .iter()
        .find(|branch| branch.name == entry.branch)
        .ok_or_else(|| anyhow::anyhow!("Tracked branch '{}' not found", entry.branch))?;
    if !force && head.commit_sha == entry.commit_sha {
        return Ok(false);
    }
    index().await?;
    Ok(true)
}

/// Parse a Git URL and extract provider, owner, and repository name.
fn parse_git_url(url: &str) -> Result<(GitProviderKind, String, String)> {
    // Handle SSH URLs (git@github.com:owner/repo.git)
    if url.starts_with("git@") {
        let parts: Vec<&str> = url.splitn(2, ':').collect();
        if parts.len() != 2 {
            anyhow::bail!("Invalid SSH URL format: {}", url);
        }

        let host = parts[0].strip_prefix("git@").unwrap_or(parts[0]);
        let path = parts[1].trim_end_matches(".git");
        let path_parts: Vec<&str> = path.split('/').collect();

        if path_parts.len() < 2 {
            anyhow::bail!("Cannot extract owner/repo from SSH URL: {}", url);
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
    let parsed = url::Url::parse(url).map_err(|e| anyhow::anyhow!("Invalid URL: {}", e))?;

    let host = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("No host in URL"))?;

    let provider = match host {
        h if h.contains("github") => GitProviderKind::GitHub,
        h if h.contains("gitlab") => GitProviderKind::GitLab,
        h if h.contains("bitbucket") => GitProviderKind::Bitbucket,
        _ => GitProviderKind::Generic,
    };

    let path = parsed.path().trim_matches('/').trim_end_matches(".git");
    let parts: Vec<&str> = path.split('/').collect();

    if parts.len() < 2 {
        anyhow::bail!("Cannot extract owner/repo from URL: {}", url);
    }

    Ok((provider, parts[0].to_string(), parts[1].to_string()))
}

#[cfg(test)]
mod sync_tests;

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
    fn test_parse_git_url_https_bitbucket() {
        let (provider, owner, repo) =
            parse_git_url("https://bitbucket.org/atlassian/python-bitbucket.git").unwrap();
        assert_eq!(provider, GitProviderKind::Bitbucket);
        assert_eq!(owner, "atlassian");
        assert_eq!(repo, "python-bitbucket");
    }

    #[test]
    fn test_parse_git_url_ssh_github() {
        let (provider, owner, repo) = parse_git_url("git@github.com:rust-lang/rust.git").unwrap();
        assert_eq!(provider, GitProviderKind::GitHub);
        assert_eq!(owner, "rust-lang");
        assert_eq!(repo, "rust");
    }

    #[test]
    fn test_parse_git_url_ssh_gitlab() {
        let (provider, owner, repo) =
            parse_git_url("git@gitlab.com:gitlab-org/gitlab.git").unwrap();
        assert_eq!(provider, GitProviderKind::GitLab);
        assert_eq!(owner, "gitlab-org");
        assert_eq!(repo, "gitlab");
    }

    #[test]
    fn test_parse_git_url_without_git_suffix() {
        let (provider, owner, repo) = parse_git_url("https://github.com/rust-lang/rust").unwrap();
        assert_eq!(provider, GitProviderKind::GitHub);
        assert_eq!(owner, "rust-lang");
        assert_eq!(repo, "rust");
    }

    #[test]
    fn test_parse_git_url_github_enterprise() {
        let (provider, owner, repo) =
            parse_git_url("https://github.mycompany.com/internal/project.git").unwrap();
        assert_eq!(provider, GitProviderKind::GitHub);
        assert_eq!(owner, "internal");
        assert_eq!(repo, "project");
    }

    #[test]
    fn test_parse_git_url_invalid() {
        assert!(parse_git_url("not-a-url").is_err());
        assert!(parse_git_url("https://github.com").is_err());
    }
}
