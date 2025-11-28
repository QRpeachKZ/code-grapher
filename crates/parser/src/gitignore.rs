use ignore::gitignore::{Gitignore, GitignoreBuilder};
use std::path::Path;
use code_grapher_core::CodeGrapherError;

/// Wrapper around gitignore parsing
pub struct GitignoreFilter {
    gitignore: Option<Gitignore>,
}

impl GitignoreFilter {
    /// Load .gitignore from project root
    ///
    /// # Errors
    /// Returns error if .gitignore exists but cannot be parsed
    pub fn from_project_root(root: &Path) -> Result<Self, CodeGrapherError> {
        let gitignore_path = root.join(".gitignore");

        if !gitignore_path.exists() {
            return Ok(Self { gitignore: None });
        }

        let mut builder = GitignoreBuilder::new(root);
        builder.add(&gitignore_path);

        // Always exclude common non-documentation paths
        let _ = builder.add_line(None, "node_modules/");
        let _ = builder.add_line(None, "target/");
        let _ = builder.add_line(None, ".git/");
        let _ = builder.add_line(None, "__pycache__/");
        let _ = builder.add_line(None, "*.pyc");
        let _ = builder.add_line(None, ".venv/");
        let _ = builder.add_line(None, "venv/");
        let _ = builder.add_line(None, "dist/");
        let _ = builder.add_line(None, "build/");

        let gitignore = builder.build()
            .map_err(|e| CodeGrapherError::ParseError {
                path: gitignore_path.display().to_string(),
                reason: format!("Failed to parse .gitignore: {e}"),
            })?;

        Ok(Self { gitignore: Some(gitignore) })
    }

    /// Check if a path should be ignored
    #[must_use]
    pub fn is_ignored(&self, path: &Path) -> bool {
        match &self.gitignore {
            Some(gi) => gi.matched(path, path.is_dir()).is_ignore(),
            None => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_gitignore_filter_creation() {
        // Test that filter can be created for current directory
        let filter = GitignoreFilter::from_project_root(Path::new("."));
        assert!(filter.is_ok());
    }

    #[test]
    fn test_gitignore_filter_no_file() {
        // Test that filter works when no .gitignore exists
        let temp_dir = std::env::temp_dir().join("test_no_gitignore");
        let _ = std::fs::create_dir_all(&temp_dir);

        let filter = GitignoreFilter::from_project_root(&temp_dir).unwrap();

        // Without .gitignore, nothing should be ignored
        assert!(!filter.is_ignored(Path::new("README.md")));
        assert!(!filter.is_ignored(Path::new("docs/guide.md")));

        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
