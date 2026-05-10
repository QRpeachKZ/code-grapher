//! Helpers shared by the GRACE per-file enrichment path.
//!
//! Tree-sitter parsers do not emit a `NodeKind::Module` per file, so when
//! GRACE is active the indexer needs (a) a synthetic file-Module to attach
//! the contract and the named-block chunks to, and (b) `Contains` edges
//! wiring the per-file tree-sitter nodes under that synthetic Module.

use crate::grace::blocks::NamedBlock;
use code_grapher_core::{
    BranchTag, ChunkType, CodeChunk, CodeEdge, CodeNode, EdgeKind, NodeKind, Span,
};
use sha2::{Digest, Sha256};
use std::path::Path;
use uuid::Uuid;

/// Compute SHA-256 hex of `content`.
pub fn file_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Derive a canonical qualified name for a file inside a project.
///
/// - Python: dotted path; ancestors are walked while a sibling `__init__.py`
///   exists in the directory; `__init__.py` files use the directory name.
/// - Rust:   `lib.rs` and `mod.rs` map to the parent directory name; other
///   files use their stem; ancestors joined with `::`.
/// - Other:  the file stem (best-effort).
pub fn canonical_qname(project_root: &Path, file_path: &Path) -> String {
    let rel = file_path
        .strip_prefix(project_root)
        .unwrap_or(file_path);

    let ext = file_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");

    match ext {
        "py" => python_qname(project_root, rel),
        "rs" => rust_qname(rel),
        _ => rel
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string(),
    }
}

fn python_qname(project_root: &Path, rel: &Path) -> String {
    let stem = rel
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let mut parts: Vec<String> = Vec::new();
    if let Some(parent) = rel.parent() {
        let mut current = project_root.join(parent);
        let mut ancestors: Vec<String> = Vec::new();
        while let Some(name) = current.file_name().and_then(|n| n.to_str()) {
            if !current.join("__init__.py").is_file() {
                break;
            }
            ancestors.push(name.to_string());
            match current.parent() {
                Some(p) => current = p.to_path_buf(),
                None => break,
            }
        }
        ancestors.reverse();
        parts.extend(ancestors);
    }

    if stem != "__init__" && !stem.is_empty() {
        parts.push(stem.to_string());
    }

    parts.join(".")
}

fn rust_qname(rel: &Path) -> String {
    let stem = rel
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let mut parts: Vec<String> = Vec::new();
    if let Some(parent) = rel.parent() {
        for component in parent.components() {
            if let std::path::Component::Normal(c) = component {
                if let Some(s) = c.to_str() {
                    parts.push(s.to_string());
                }
            }
        }
    }

    if stem != "lib" && stem != "mod" && !stem.is_empty() {
        parts.push(stem.to_string());
    }

    parts.join("::")
}

/// Synthesize one `NodeKind::Module` for `file_path` carrying `contract` and
/// `chunks` derived from named blocks.
pub fn synthesize_file_module(
    project_root: &Path,
    file_path: &Path,
    content: &str,
    contract: Option<String>,
    blocks: &[NamedBlock],
) -> CodeNode {
    let qname = canonical_qname(project_root, file_path);
    let name = file_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();

    let total_lines = content.lines().count();
    let id = Uuid::new_v4();
    let chunks = blocks
        .iter()
        .map(|b| CodeChunk {
            content: b.body.clone(),
            span: Span {
                start_byte: b.start_byte,
                end_byte: b.end_byte,
                start_line: b.start_line,
                end_line: b.end_line,
            },
            kind: ChunkType::Block,
            parent_id: id,
            llm_description: None,
            context: None,
        })
        .collect();

    CodeNode {
        id,
        kind: NodeKind::Module,
        name,
        qualified_name: qname,
        file_path: file_path.to_path_buf(),
        span: Span {
            start_byte: 0,
            end_byte: content.len(),
            start_line: 0,
            end_line: total_lines.saturating_sub(1),
        },
        source_code: String::new(),
        docstring: None,
        parsed_docstring: None,
        file_hash: file_hash(content),
        comments: None,
        chunks,
        branch_tag: BranchTag::default(),
        commit_sha: None,
        remote_url: None,
        contract,
    }
}

/// Wire `Contains` edges from `module_id` to every node in `nodes` whose
/// `file_path` matches `file_path`.
pub fn wire_contains_edges(
    module_id: uuid::Uuid,
    file_path: &Path,
    nodes: &[CodeNode],
) -> Vec<CodeEdge> {
    nodes
        .iter()
        .filter(|n| n.file_path == file_path && n.id != module_id)
        .map(|n| CodeEdge {
            from_id: module_id,
            to_id: n.id,
            kind: EdgeKind::Contains,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn rust_qname_handles_lib_rs() {
        let rel = PathBuf::from("src/engine/lib.rs");
        assert_eq!(rust_qname(&rel), "src::engine");
    }

    #[test]
    fn rust_qname_handles_module_file() {
        let rel = PathBuf::from("src/foo.rs");
        assert_eq!(rust_qname(&rel), "src::foo");
    }

    #[test]
    fn rust_qname_handles_mod_rs() {
        let rel = PathBuf::from("src/foo/mod.rs");
        assert_eq!(rust_qname(&rel), "src::foo");
    }

    #[test]
    fn synthesize_module_carries_contract_and_chunks() {
        let blocks = vec![NamedBlock {
            name: "a".into(),
            start_byte: 10,
            end_byte: 30,
            start_line: 1,
            end_line: 3,
            body: "x = 1".into(),
        }];
        let module = synthesize_file_module(
            Path::new("/proj"),
            Path::new("/proj/src/foo.rs"),
            "// stuff\nx = 1\n",
            Some("contract text".into()),
            &blocks,
        );
        assert!(matches!(module.kind, NodeKind::Module));
        assert_eq!(module.contract.as_deref(), Some("contract text"));
        assert_eq!(module.chunks.len(), 1);
    }
}
