//! `GraceParser` — implements the `Parser` trait for per-file enrichment.
//!
//! The parser is **not** the source of truth for a file's structural nodes;
//! tree-sitter parsers continue to do that. GRACE adds a single synthetic
//! `NodeKind::Module` per source file carrying:
//!   - the `MODULE_CONTRACT` text (if present in source comments), and
//!   - any `START_BLOCK`/`END_BLOCK` ranges as chunks.
//!
//! It returns no edges via the trait — module-to-module relations live in the
//! `ProjectGraph` produced by `GraceProjectSource` and only flow through the
//! `verify` command, never the persisted graph.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use code_grapher_core::{CodeEdge, CodeGrapherError, CodeNode, Parser, Result};
use tree_sitter::Parser as TSParser;

use crate::grace::blocks::extract_named_blocks;
use crate::grace::contract::extract_module_contract;
use crate::grace::merge::synthesize_file_module;

pub struct GraceParser {
    project_root: PathBuf,
    python: Mutex<TSParser>,
    rust: Mutex<TSParser>,
}

impl GraceParser {
    pub fn new(project_root: PathBuf) -> Result<Self> {
        let mut python = TSParser::new();
        python
            .set_language(&tree_sitter_python::LANGUAGE.into())
            .map_err(|e| {
                CodeGrapherError::ParseError {
                    path: "tree-sitter-python".into(),
                    reason: e.to_string(),
                }
            })?;

        let mut rust = TSParser::new();
        rust.set_language(&tree_sitter_rust::LANGUAGE.into())
            .map_err(|e| CodeGrapherError::ParseError {
                path: "tree-sitter-rust".into(),
                reason: e.to_string(),
            })?;

        Ok(Self {
            project_root,
            python: Mutex::new(python),
            rust: Mutex::new(rust),
        })
    }

    fn parse_tree(&self, ext: &str, content: &str) -> Option<tree_sitter::Tree> {
        match ext {
            "py" => self
                .python
                .lock()
                .ok()
                .and_then(|mut p| p.parse(content, None)),
            "rs" => self
                .rust
                .lock()
                .ok()
                .and_then(|mut p| p.parse(content, None)),
            _ => None,
        }
    }
}

impl Parser for GraceParser {
    fn parse_file(&self, path: &Path, content: &str) -> Result<Vec<CodeNode>> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();

        let tree = match self.parse_tree(ext, content) {
            Some(t) => t,
            None => return Ok(Vec::new()),
        };

        let contract = extract_module_contract(content, &tree);
        let blocks = extract_named_blocks(content, &tree);

        if contract.is_none() && blocks.is_empty() {
            return Ok(Vec::new());
        }

        let module = synthesize_file_module(&self.project_root, path, content, contract, &blocks);
        Ok(vec![module])
    }

    fn extract_edges(
        &self,
        _nodes: &[CodeNode],
        _file_contents: &[(PathBuf, String)],
    ) -> Result<Vec<CodeEdge>> {
        Ok(Vec::new())
    }

    fn supports(&self, extension: &str) -> bool {
        matches!(extension, "py" | "rs")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::NodeKind;

    #[test]
    fn returns_empty_when_no_markers() {
        let p = GraceParser::new(PathBuf::from("/tmp")).unwrap();
        let out = p
            .parse_file(Path::new("/tmp/foo.py"), "def x(): pass\n")
            .unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn synthesizes_module_when_contract_present() {
        let p = GraceParser::new(PathBuf::from("/tmp")).unwrap();
        let src = "# MODULE_CONTRACT: hi\ndef x(): pass\n";
        let out = p.parse_file(Path::new("/tmp/foo.py"), src).unwrap();
        assert_eq!(out.len(), 1);
        assert!(matches!(out[0].kind, NodeKind::Module));
        assert_eq!(out[0].contract.as_deref(), Some("hi"));
    }

    #[test]
    fn extract_edges_is_empty() {
        let p = GraceParser::new(PathBuf::from("/tmp")).unwrap();
        assert!(p.extract_edges(&[], &[]).unwrap().is_empty());
    }

    #[test]
    fn supports_py_and_rs() {
        let p = GraceParser::new(PathBuf::from("/tmp")).unwrap();
        assert!(p.supports("py"));
        assert!(p.supports("rs"));
        assert!(!p.supports("xml"));
    }
}
