//! Git provider abstraction for code-grapher.
//!
//! This crate provides a unified interface for interacting with
//! different Git hosting providers (GitHub, GitLab, Bitbucket).
//!
//! # Features
//!
//! - **Provider abstraction**: Common trait for all Git providers
//! - **Repository management**: List, search, and get repository info
//! - **Clone operations**: Clone repositories to temporary directories
//! - **Branch tagging**: Tag indexed code by branch type (main/develop/local)
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_git_provider::{
//!     GitHubProvider, GitProvider, CloneOptions, BranchTag,
//! };
//!
//! // Create a GitHub provider
//! let provider = GitHubProvider::new(token, None)?;
//!
//! // List repositories
//! let repos = provider.list_all_repositories().await?;
//!
//! // Clone a specific repo
//! let result = GitCloner::clone(
//!     &provider.authenticated_clone_url(&repo),
//!     &CloneOptions::with_branch("main"),
//! ).await?;
//! ```

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod bitbucket;
pub mod clone;
pub mod github;
pub mod gitlab;
pub mod traits;
pub mod types;

// Re-export main types
pub use bitbucket::BitbucketProvider;
pub use clone::GitCloner;
pub use github::GitHubProvider;
pub use gitlab::GitLabProvider;
pub use traits::{GitProvider, ProviderRegistry};
pub use types::{
    BranchInfo, BranchTag, CloneOptions, CloneResult, GitProviderKind, RemoteProject, RemoteRepo,
};

/// Crate-level error type.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Git operation error
    #[error("Git error: {0}")]
    Git(String),

    /// API error from provider
    #[error("API error: {0}")]
    Api(String),

    /// Authentication error
    #[error("Authentication failed: {0}")]
    Auth(String),

    /// Configuration error
    #[error("Configuration error: {0}")]
    Config(String),

    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// URL parsing error
    #[error("Invalid URL: {0}")]
    Url(#[from] url::ParseError),

    /// HTTP client error
    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    /// Timeout error
    #[error("Operation timed out")]
    Timeout,
}

/// Result type alias for this crate.
pub type Result<T> = std::result::Result<T, Error>;
