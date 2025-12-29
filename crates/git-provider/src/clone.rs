//! Git clone operations for code-grapher.
//!
//! This module provides the `GitCloner` struct for cloning Git repositories
//! to temporary directories with support for shallow clones, branch selection,
//! and timeout handling.
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_git_provider::{GitCloner, CloneOptions};
//!
//! let result = GitCloner::clone(
//!     "https://github.com/rust-lang/rust.git",
//!     &CloneOptions::with_branch("main"),
//! ).await?;
//!
//! println!("Cloned to {:?}, SHA: {}", result.path, result.short_sha());
//! // TempDir automatically deleted when result is dropped
//! ```

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use tokio::process::Command;
use tokio::time::timeout;

use crate::types::{BranchTag, CloneOptions, CloneResult};
use crate::{Error, Result};

/// Git cloner for cloning repositories to temporary directories.
///
/// `GitCloner` provides methods for cloning Git repositories with support for:
/// - Shallow clones (depth=1) for faster downloads
/// - Branch selection
/// - Timeout handling
/// - Automatic cleanup via RAII (TempDir)
///
/// # Security
///
/// Authentication tokens in clone URLs are automatically masked in log output.
pub struct GitCloner;

impl GitCloner {
    /// Clones a Git repository to a temporary directory.
    ///
    /// # Arguments
    ///
    /// * `clone_url` - The Git clone URL (HTTPS or SSH)
    /// * `options` - Clone options (branch, shallow, timeout)
    ///
    /// # Returns
    ///
    /// A `CloneResult` containing:
    /// - Path to the cloned repository
    /// - HEAD commit SHA
    /// - Branch name
    /// - Branch tag (Main/Develop/Local)
    /// - TempDir handle for RAII cleanup
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Failed to create temporary directory
    /// - Git clone command fails
    /// - Clone operation times out
    /// - Failed to get HEAD info after clone
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// let result = GitCloner::clone(
    ///     "https://github.com/owner/repo.git",
    ///     &CloneOptions::with_branch("main"),
    /// ).await?;
    ///
    /// // Work with cloned repo at result.path
    /// // TempDir deleted when result goes out of scope
    /// ```
    pub async fn clone(clone_url: &str, options: &CloneOptions) -> Result<CloneResult> {
        let masked_url = mask_url(clone_url);

        tracing::info!(
            url = %masked_url,
            "Starting repository clone"
        );

        tracing::debug!(
            shallow = options.shallow,
            branch = ?options.branch,
            timeout_secs = options.timeout_secs,
            "Clone parameters"
        );

        // Create temporary directory for the clone
        let temp_dir = tempfile::TempDir::new()?;
        let clone_path = temp_dir.path().to_path_buf();

        // Build git clone command
        let mut cmd = Command::new("git");
        cmd.arg("clone")
            .arg("--single-branch")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if options.shallow {
            cmd.arg("--depth").arg("1");
        }

        if let Some(ref branch) = options.branch {
            cmd.arg("--branch").arg(branch);
        }

        cmd.arg(clone_url).arg(&clone_path);

        // Execute with timeout
        let timeout_duration = Duration::from_secs(options.timeout_secs);
        let output = timeout(timeout_duration, cmd.output())
            .await
            .map_err(|_| {
                tracing::error!(
                    url = %masked_url,
                    timeout_secs = options.timeout_secs,
                    "Clone operation timed out"
                );
                Error::Timeout
            })?
            .map_err(|e| {
                tracing::error!(
                    url = %masked_url,
                    error = %e,
                    "Failed to execute git clone command"
                );
                Error::Io(e)
            })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            tracing::error!(
                url = %masked_url,
                exit_code = ?output.status.code(),
                stderr = %stderr,
                "Git clone failed"
            );
            return Err(Error::Git(format!("git clone failed: {}", stderr.trim())));
        }

        // Get HEAD information
        let (commit_sha, branch) = get_head_info(&clone_path).await?;
        let branch_tag = BranchTag::from_branch_name(&branch);

        tracing::info!(
            url = %masked_url,
            commit_sha = %commit_sha,
            branch = %branch,
            branch_tag = %branch_tag,
            path = %clone_path.display(),
            "Repository cloned successfully"
        );

        Ok(CloneResult {
            path: clone_path,
            commit_sha,
            branch,
            branch_tag,
            _temp_dir: temp_dir,
        })
    }

    /// Checks out a specific branch in an existing repository.
    ///
    /// This method fetches the branch from origin and checks it out.
    /// Useful for switching branches after an initial shallow clone.
    ///
    /// # Arguments
    ///
    /// * `repo_path` - Path to the local repository
    /// * `branch` - Branch name to checkout
    ///
    /// # Returns
    ///
    /// The commit SHA of the checked out branch.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Git fetch fails
    /// - Git checkout fails
    /// - Failed to get new HEAD SHA
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // After cloning, switch to a different branch
    /// let new_sha = GitCloner::checkout_branch(&result.path, "develop").await?;
    /// ```
    pub async fn checkout_branch(repo_path: &Path, branch: &str) -> Result<String> {
        tracing::info!(
            repo_path = %repo_path.display(),
            branch = %branch,
            "Checking out branch"
        );

        // Fetch the branch from origin
        let fetch_output = Command::new("git")
            .args(["fetch", "origin", branch])
            .current_dir(repo_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .map_err(|e| {
                tracing::error!(
                    repo_path = %repo_path.display(),
                    branch = %branch,
                    error = %e,
                    "Failed to execute git fetch"
                );
                Error::Io(e)
            })?;

        if !fetch_output.status.success() {
            let stderr = String::from_utf8_lossy(&fetch_output.stderr);
            tracing::error!(
                repo_path = %repo_path.display(),
                branch = %branch,
                stderr = %stderr,
                "Git fetch failed"
            );
            return Err(Error::Git(format!(
                "git fetch origin {} failed: {}",
                branch,
                stderr.trim()
            )));
        }

        // Checkout the fetched branch
        let remote_ref = format!("origin/{}", branch);
        let checkout_output = Command::new("git")
            .args(["checkout", &remote_ref])
            .current_dir(repo_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .map_err(|e| {
                tracing::error!(
                    repo_path = %repo_path.display(),
                    branch = %branch,
                    error = %e,
                    "Failed to execute git checkout"
                );
                Error::Io(e)
            })?;

        if !checkout_output.status.success() {
            let stderr = String::from_utf8_lossy(&checkout_output.stderr);
            tracing::error!(
                repo_path = %repo_path.display(),
                branch = %branch,
                stderr = %stderr,
                "Git checkout failed"
            );
            return Err(Error::Git(format!(
                "git checkout {} failed: {}",
                remote_ref,
                stderr.trim()
            )));
        }

        // Get the new HEAD SHA
        let (commit_sha, _) = get_head_info(repo_path).await?;

        tracing::info!(
            repo_path = %repo_path.display(),
            branch = %branch,
            commit_sha = %commit_sha,
            "Branch checked out successfully"
        );

        Ok(commit_sha)
    }
}

/// Gets HEAD commit SHA and branch name from a repository.
///
/// # Arguments
///
/// * `repo_path` - Path to the Git repository
///
/// # Returns
///
/// A tuple of (commit_sha, branch_name).
///
/// # Errors
///
/// Returns an error if git commands fail.
async fn get_head_info(repo_path: &Path) -> Result<(String, String)> {
    // Get commit SHA
    let sha_output = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(repo_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| {
            tracing::error!(
                repo_path = %repo_path.display(),
                error = %e,
                "Failed to execute git rev-parse HEAD"
            );
            Error::Io(e)
        })?;

    if !sha_output.status.success() {
        let stderr = String::from_utf8_lossy(&sha_output.stderr);
        return Err(Error::Git(format!(
            "git rev-parse HEAD failed: {}",
            stderr.trim()
        )));
    }

    let commit_sha = String::from_utf8_lossy(&sha_output.stdout)
        .trim()
        .to_string();

    // Get branch name
    let branch_output = Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(repo_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .map_err(|e| {
            tracing::error!(
                repo_path = %repo_path.display(),
                error = %e,
                "Failed to execute git rev-parse --abbrev-ref HEAD"
            );
            Error::Io(e)
        })?;

    if !branch_output.status.success() {
        let stderr = String::from_utf8_lossy(&branch_output.stderr);
        return Err(Error::Git(format!(
            "git rev-parse --abbrev-ref HEAD failed: {}",
            stderr.trim()
        )));
    }

    let branch = String::from_utf8_lossy(&branch_output.stdout)
        .trim()
        .to_string();

    Ok((commit_sha, branch))
}

/// Masks authentication tokens in URLs for safe logging.
///
/// Replaces any credentials between `://` and `@` with `***`.
///
/// # Examples
///
/// - `https://token@github.com` -> `https://***@github.com`
/// - `https://user:pass@github.com` -> `https://***@github.com`
/// - `https://github.com` -> `https://github.com` (unchanged)
/// - `git@github.com:owner/repo.git` -> `git@github.com:owner/repo.git` (unchanged)
fn mask_url(url: &str) -> String {
    // Find the protocol separator
    let Some(protocol_end) = url.find("://") else {
        // No protocol (e.g., SSH URL), return as-is
        return url.to_string();
    };

    // Find the @ sign after the protocol
    let after_protocol = &url[protocol_end + 3..];
    let Some(at_pos) = after_protocol.find('@') else {
        // No credentials in URL, return as-is
        return url.to_string();
    };

    // Construct masked URL
    let protocol = &url[..protocol_end + 3];
    let after_at = &after_protocol[at_pos..];

    format!("{}***{}", protocol, after_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_url_with_token() {
        let url = "https://ghp_1234567890abcdef@github.com/owner/repo.git";
        let masked = mask_url(url);
        assert_eq!(masked, "https://***@github.com/owner/repo.git");
    }

    #[test]
    fn test_mask_url_with_user_password() {
        let url = "https://user:password@github.com/owner/repo.git";
        let masked = mask_url(url);
        assert_eq!(masked, "https://***@github.com/owner/repo.git");
    }

    #[test]
    fn test_mask_url_without_token() {
        let url = "https://github.com/owner/repo.git";
        let masked = mask_url(url);
        assert_eq!(masked, "https://github.com/owner/repo.git");
    }

    #[test]
    fn test_mask_url_ssh() {
        let url = "git@github.com:owner/repo.git";
        let masked = mask_url(url);
        assert_eq!(masked, "git@github.com:owner/repo.git");
    }

    #[test]
    fn test_mask_url_with_port() {
        let url = "https://token@gitlab.example.com:8443/group/project.git";
        let masked = mask_url(url);
        assert_eq!(
            masked,
            "https://***@gitlab.example.com:8443/group/project.git"
        );
    }

    #[test]
    fn test_mask_url_gitlab_token() {
        let url = "https://oauth2:glpat-xxxx@gitlab.com/group/project.git";
        let masked = mask_url(url);
        assert_eq!(masked, "https://***@gitlab.com/group/project.git");
    }

    #[test]
    fn test_clone_options_defaults() {
        let options = CloneOptions::default();
        assert!(options.shallow);
        assert!(options.branch.is_none());
        assert_eq!(options.timeout_secs, 300);
    }

    #[test]
    fn test_clone_options_with_branch() {
        let options = CloneOptions::with_branch("develop");
        assert_eq!(options.branch, Some("develop".to_string()));
        assert!(options.shallow);
    }

    #[test]
    fn test_clone_options_full_clone() {
        let options = CloneOptions::full_clone();
        assert!(!options.shallow);
    }

    #[test]
    fn test_clone_options_timeout() {
        let options = CloneOptions::default().timeout(600);
        assert_eq!(options.timeout_secs, 600);
    }
}
