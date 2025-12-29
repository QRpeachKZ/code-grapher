//! Core types for Git provider abstraction.
//!
//! This module defines the fundamental data structures used across
//! all Git providers (GitHub, GitLab, Bitbucket).

use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::PathBuf;
use tempfile::TempDir;

// Re-export BranchTag from core to avoid duplication
pub use code_grapher_core::BranchTag;

/// Git hosting provider type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum GitProviderKind {
    /// GitHub (github.com or GitHub Enterprise)
    #[default]
    GitHub,
    /// GitLab (gitlab.com or self-hosted)
    GitLab,
    /// Bitbucket (bitbucket.org or Bitbucket Server)
    Bitbucket,
    /// Generic git URL (no API access)
    Generic,
}

impl fmt::Display for GitProviderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GitHub => write!(f, "github"),
            Self::GitLab => write!(f, "gitlab"),
            Self::Bitbucket => write!(f, "bitbucket"),
            Self::Generic => write!(f, "generic"),
        }
    }
}

impl std::str::FromStr for GitProviderKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "github" => Ok(Self::GitHub),
            "gitlab" => Ok(Self::GitLab),
            "bitbucket" => Ok(Self::Bitbucket),
            "generic" => Ok(Self::Generic),
            _ => Err(format!("Unknown provider: {}", s)),
        }
    }
}

/// Information about a remote repository.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteRepo {
    /// Full name (e.g., "owner/repo" for GitHub)
    pub full_name: String,
    /// Short repository name
    pub name: String,
    /// Owner (user or organization)
    pub owner: String,
    /// Git provider type
    pub provider: GitProviderKind,
    /// HTTPS clone URL
    pub clone_url: String,
    /// SSH clone URL (optional)
    pub ssh_url: Option<String>,
    /// Default branch name
    pub default_branch: String,
    /// Repository description
    pub description: Option<String>,
    /// Whether the repository is private
    pub is_private: bool,
    /// Last commit SHA (if known)
    pub last_commit_sha: Option<String>,
}

impl RemoteRepo {
    /// Returns a unique identifier for storage.
    ///
    /// Format: `provider:full_name` (e.g., "github:rust-lang/rust")
    pub fn storage_id(&self) -> String {
        format!("{}:{}", self.provider, self.full_name)
    }

    /// Returns the web URL for the repository.
    pub fn web_url(&self) -> String {
        match self.provider {
            GitProviderKind::GitHub => format!("https://github.com/{}", self.full_name),
            GitProviderKind::GitLab => format!("https://gitlab.com/{}", self.full_name),
            GitProviderKind::Bitbucket => format!("https://bitbucket.org/{}", self.full_name),
            GitProviderKind::Generic => self.clone_url.clone(),
        }
    }
}

/// Information about a project/organization/workspace.
///
/// Different providers have different concepts:
/// - GitHub: organizations and users
/// - GitLab: groups
/// - Bitbucket: workspaces
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteProject {
    /// Project/organization name
    pub name: String,
    /// Project key (for Bitbucket)
    pub key: Option<String>,
    /// Git provider type
    pub provider: GitProviderKind,
    /// Description
    pub description: Option<String>,
    /// Web URL
    pub url: String,
}

/// Information about a branch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchInfo {
    /// Branch name
    pub name: String,
    /// HEAD commit SHA
    pub commit_sha: String,
    /// Whether this is the default branch
    pub is_default: bool,
    /// Mapped branch tag
    pub tag: BranchTag,
}

impl BranchInfo {
    /// Creates a new BranchInfo with automatic tag detection.
    pub fn new(name: String, commit_sha: String, is_default: bool) -> Self {
        let tag = BranchTag::from_branch_name(&name);
        Self {
            name,
            commit_sha,
            is_default,
            tag,
        }
    }
}

/// Result of cloning a repository.
#[derive(Debug)]
pub struct CloneResult {
    /// Path to the cloned repository
    pub path: PathBuf,
    /// HEAD commit SHA
    pub commit_sha: String,
    /// Branch name
    pub branch: String,
    /// Branch tag
    pub branch_tag: BranchTag,
    /// Temp directory handle (RAII cleanup)
    /// When dropped, the temp directory is automatically deleted.
    pub _temp_dir: TempDir,
}

impl CloneResult {
    /// Returns a short commit SHA (first 8 characters).
    pub fn short_sha(&self) -> &str {
        if self.commit_sha.len() >= 8 {
            &self.commit_sha[..8]
        } else {
            &self.commit_sha
        }
    }
}

/// Options for cloning a repository.
#[derive(Debug, Clone)]
pub struct CloneOptions {
    /// Specific branch to clone (if None, uses default branch)
    pub branch: Option<String>,
    /// Shallow clone (depth=1)
    pub shallow: bool,
    /// Timeout in seconds
    pub timeout_secs: u64,
}

impl Default for CloneOptions {
    fn default() -> Self {
        Self {
            branch: None,
            shallow: true,
            timeout_secs: 300, // 5 minutes
        }
    }
}

impl CloneOptions {
    /// Creates options for cloning a specific branch.
    pub fn with_branch(branch: impl Into<String>) -> Self {
        Self {
            branch: Some(branch.into()),
            ..Default::default()
        }
    }

    /// Creates options for a full clone (not shallow).
    pub fn full_clone() -> Self {
        Self {
            shallow: false,
            ..Default::default()
        }
    }

    /// Sets the timeout.
    pub fn timeout(mut self, secs: u64) -> Self {
        self.timeout_secs = secs;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_git_provider_kind_display() {
        assert_eq!(GitProviderKind::GitHub.to_string(), "github");
        assert_eq!(GitProviderKind::GitLab.to_string(), "gitlab");
        assert_eq!(GitProviderKind::Bitbucket.to_string(), "bitbucket");
        assert_eq!(GitProviderKind::Generic.to_string(), "generic");
    }

    #[test]
    fn test_git_provider_kind_from_str() {
        assert_eq!(
            "github".parse::<GitProviderKind>().unwrap(),
            GitProviderKind::GitHub
        );
        assert_eq!(
            "GITLAB".parse::<GitProviderKind>().unwrap(),
            GitProviderKind::GitLab
        );
        assert_eq!(
            "Bitbucket".parse::<GitProviderKind>().unwrap(),
            GitProviderKind::Bitbucket
        );
        assert!("unknown".parse::<GitProviderKind>().is_err());
    }

    #[test]
    fn test_branch_tag_from_branch_name() {
        assert_eq!(BranchTag::from_branch_name("main"), BranchTag::Main);
        assert_eq!(BranchTag::from_branch_name("master"), BranchTag::Main);
        assert_eq!(BranchTag::from_branch_name("develop"), BranchTag::Develop);
        assert_eq!(BranchTag::from_branch_name("dev"), BranchTag::Develop);
        assert_eq!(BranchTag::from_branch_name("feature/foo"), BranchTag::Local);
    }

    #[test]
    fn test_branch_tag_branch_names() {
        assert!(BranchTag::Main.branch_names().contains(&"main"));
        assert!(BranchTag::Main.branch_names().contains(&"master"));
        assert!(BranchTag::Develop.branch_names().contains(&"develop"));
        assert!(BranchTag::Local.branch_names().is_empty());
    }

    #[test]
    fn test_branch_tag_from_str() {
        assert_eq!("main".parse::<BranchTag>().unwrap(), BranchTag::Main);
        assert_eq!("master".parse::<BranchTag>().unwrap(), BranchTag::Main);
        assert_eq!("develop".parse::<BranchTag>().unwrap(), BranchTag::Develop);
        assert_eq!("local".parse::<BranchTag>().unwrap(), BranchTag::Local);
    }

    #[test]
    fn test_remote_repo_storage_id() {
        let repo = RemoteRepo {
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
        };

        assert_eq!(repo.storage_id(), "github:rust-lang/rust");
        assert_eq!(repo.web_url(), "https://github.com/rust-lang/rust");
    }

    #[test]
    fn test_branch_info_new() {
        let branch = BranchInfo::new("main".to_string(), "abc123def456".to_string(), true);
        assert_eq!(branch.tag, BranchTag::Main);
        assert!(branch.is_default);
    }

    #[test]
    fn test_clone_options_default() {
        let opts = CloneOptions::default();
        assert!(opts.branch.is_none());
        assert!(opts.shallow);
        assert_eq!(opts.timeout_secs, 300);
    }

    #[test]
    fn test_clone_options_with_branch() {
        let opts = CloneOptions::with_branch("develop");
        assert_eq!(opts.branch, Some("develop".to_string()));
        assert!(opts.shallow);
    }

    #[test]
    fn test_clone_options_full_clone() {
        let opts = CloneOptions::full_clone();
        assert!(!opts.shallow);
    }
}
