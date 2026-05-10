//! `GraceProjectSource` — implements `ProjectGraphSource` by reading
//! `docs/knowledge-graph.xml` at the project root.

use std::fs;
use std::path::{Path, PathBuf};

use code_grapher_core::{CodeGrapherError, ProjectGraph, ProjectGraphSource, Result};

use crate::grace::xml::parse_knowledge_graph;

pub const MANIFEST_RELATIVE_PATH: &str = "docs/knowledge-graph.xml";

pub struct GraceProjectSource;

impl GraceProjectSource {
    pub fn new() -> Self {
        Self
    }

    /// Cheap presence check used by the factory to decide whether GRACE mode
    /// is active for `project_root`.
    pub fn is_present(project_root: &Path) -> bool {
        manifest_path(project_root).is_file()
    }
}

impl Default for GraceProjectSource {
    fn default() -> Self {
        Self::new()
    }
}

impl ProjectGraphSource for GraceProjectSource {
    fn ingest(&self, project_root: &Path) -> Result<ProjectGraph> {
        let path = manifest_path(project_root);
        let xml = fs::read_to_string(&path).map_err(|e| CodeGrapherError::ParseError {
            path: path.display().to_string(),
            reason: format!("read failed: {}", e),
        })?;

        let mut graph = parse_knowledge_graph(&xml)?;

        // Re-key contracts_by_file_path against absolute paths so the indexer
        // and verify command can match without further normalisation.
        let mut absolute_contracts = std::collections::HashMap::new();
        for module in &graph.declared_modules {
            if let Some(ref c) = module.contract {
                if !c.is_empty() {
                    absolute_contracts.insert(project_root.join(&module.path), c.clone());
                }
            }
        }
        graph.contracts_by_file_path = absolute_contracts;

        Ok(graph)
    }
}

pub fn manifest_path(project_root: &Path) -> PathBuf {
    project_root.join(MANIFEST_RELATIVE_PATH)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    #[test]
    fn is_present_detects_manifest() {
        let dir = tempdir().unwrap();
        assert!(!GraceProjectSource::is_present(dir.path()));

        fs::create_dir_all(dir.path().join("docs")).unwrap();
        fs::write(
            manifest_path(dir.path()),
            r#"<knowledge-graph version="1"><module qname="a" path="a.py"/></knowledge-graph>"#,
        )
        .unwrap();
        assert!(GraceProjectSource::is_present(dir.path()));
    }

    #[test]
    fn ingest_returns_absolute_keyed_contracts() {
        let dir = tempdir().unwrap();
        fs::create_dir_all(dir.path().join("docs")).unwrap();
        fs::write(
            manifest_path(dir.path()),
            r#"<knowledge-graph version="1">
                <module qname="a" path="src/a.py" language="python">
                    <contract>declared</contract>
                </module>
            </knowledge-graph>"#,
        )
        .unwrap();

        let g = GraceProjectSource::new().ingest(dir.path()).unwrap();
        let key = dir.path().join("src/a.py");
        assert_eq!(
            g.contracts_by_file_path.get(&key).map(|s| s.as_str()),
            Some("declared")
        );
    }
}
