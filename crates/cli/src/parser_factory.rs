use anyhow::Result;
use code_grapher_core::{Parser, ProjectGraph, ProjectGraphSource};
use code_grapher_parser::{
    grace::project::GraceProjectSource, GraceParser, PythonParser, RustParser,
};
use std::path::{Path, PathBuf};

/// Multi-language parser factory that selects the appropriate parser based on file extension
pub struct ParserFactory;

/// Per-project parser bundle that carries the optional GRACE pieces.
///
/// `grace` and `project_graph` are populated only when the project carries a
/// readable `docs/knowledge-graph.xml`. A malformed or unreadable manifest
/// degrades to `None` with a warning so non-GRACE behaviour is preserved.
pub struct ProjectContext {
    pub project_root: PathBuf,
    pub grace: Option<GraceParser>,
    pub project_graph: Option<ProjectGraph>,
}

impl ParserFactory {
    /// Create a parser for the given file extension
    pub fn create_parser(extension: &str) -> Result<Box<dyn Parser>> {
        match extension {
            "py" => Ok(Box::new(PythonParser::new()?)),
            "rs" => Ok(Box::new(RustParser::new()?)),
            _ => Err(anyhow::anyhow!(
                "Unsupported file type: .{}. Supported: py, rs",
                extension
            )),
        }
    }

    /// Get file extension from path
    pub fn get_extension(path: &Path) -> Option<String> {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|s| s.to_string())
    }

    /// Check if file is supported
    pub fn is_supported(path: &Path) -> bool {
        if let Some(ext) = Self::get_extension(path) {
            matches!(ext.as_str(), "py" | "rs")
        } else {
            false
        }
    }

    /// Build a `ProjectContext` for a project root. Detects GRACE mode by
    /// presence of `docs/knowledge-graph.xml`. A malformed manifest degrades
    /// to non-GRACE mode with a warning rather than aborting indexing.
    pub fn create_for_project(project_root: &Path) -> Result<ProjectContext> {
        let project_root = project_root.to_path_buf();
        if !GraceProjectSource::is_present(&project_root) {
            return Ok(ProjectContext {
                project_root,
                grace: None,
                project_graph: None,
            });
        }

        let source = GraceProjectSource::new();
        let project_graph = match source.ingest(&project_root) {
            Ok(g) => Some(g),
            Err(e) => {
                tracing::warn!(
                    "GRACE manifest at {}/docs/knowledge-graph.xml could not be parsed; \
                     falling back to non-GRACE mode: {}",
                    project_root.display(),
                    e
                );
                None
            }
        };

        let grace = if project_graph.is_some() {
            match GraceParser::new(project_root.clone()) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!("Failed to construct GraceParser: {}", e);
                    None
                }
            }
        } else {
            None
        };

        Ok(ProjectContext {
            project_root,
            grace,
            project_graph,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_supported_extensions() {
        assert!(ParserFactory::is_supported(Path::new("test.py")));
        assert!(ParserFactory::is_supported(Path::new("main.rs")));
        assert!(!ParserFactory::is_supported(Path::new("file.js")));
        assert!(!ParserFactory::is_supported(Path::new("README")));
    }

    #[test]
    fn test_get_extension() {
        assert_eq!(
            ParserFactory::get_extension(Path::new("test.py")),
            Some("py".to_string())
        );
        assert_eq!(
            ParserFactory::get_extension(Path::new("main.rs")),
            Some("rs".to_string())
        );
        assert_eq!(ParserFactory::get_extension(Path::new("README")), None);
    }
}
