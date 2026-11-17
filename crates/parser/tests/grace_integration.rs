//! End-to-end test: load `examples/grace-sample/`, run a fresh parse with
//! GRACE active, and assert the load-bearing properties:
//!   - synthetic file-Module nodes appear for Python files (which tree-sitter
//!     does NOT emit on its own);
//!   - declared `MODULE_CONTRACT` text reaches the file-Module's `contract`;
//!   - `verify` flags the deliberately undeclared import in the sample.

use code_grapher_core::{CodeEdge, CodeNode, ProjectGraphSource};
use code_grapher_core::{NodeKind, Parser as ParserTrait};
use code_grapher_parser::grace::merge::{synthesize_file_module, wire_contains_edges};
use code_grapher_parser::grace::project::GraceProjectSource;
use code_grapher_parser::grace::verify::diff_graphs;
use code_grapher_parser::{GraceParser, PythonParser, RustParser};
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

fn sample_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("examples/grace-sample")
}

fn parse_with_grace(root: &Path) -> (Vec<CodeNode>, Vec<CodeEdge>) {
    let grace = GraceParser::new(root.to_path_buf()).unwrap();
    let mut all_nodes: Vec<CodeNode> = Vec::new();
    let mut all_edges: Vec<CodeEdge> = Vec::new();
    let mut file_contents: Vec<(PathBuf, String)> = Vec::new();
    let mut files_by_ext: std::collections::HashMap<String, Vec<PathBuf>> =
        std::collections::HashMap::new();

    for entry in WalkDir::new(root) {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path().to_path_buf();
        let ext = match path.extension().and_then(|e| e.to_str()) {
            Some(e) if e == "py" || e == "rs" => e.to_string(),
            _ => continue,
        };
        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => continue,
        };

        let parser_box: Box<dyn ParserTrait> = match ext.as_str() {
            "py" => Box::new(PythonParser::new().unwrap()),
            "rs" => Box::new(RustParser::new().unwrap()),
            _ => unreachable!(),
        };
        let mut nodes = parser_box.parse_file(&path, &content).unwrap_or_default();

        let grace_nodes = grace.parse_file(&path, &content).unwrap_or_default();
        let module = grace_nodes
            .into_iter()
            .find(|n| matches!(n.kind, NodeKind::Module))
            .unwrap_or_else(|| synthesize_file_module(root, &path, &content, None, &[]));
        let edges = wire_contains_edges(module.id, &path, &nodes);
        all_edges.extend(edges);
        nodes.push(module);

        files_by_ext
            .entry(ext.clone())
            .or_default()
            .push(path.clone());
        file_contents.push((path, content));
        all_nodes.extend(nodes);
    }

    for ext in files_by_ext.keys() {
        let parser_box: Box<dyn ParserTrait> = match ext.as_str() {
            "py" => Box::new(PythonParser::new().unwrap()),
            "rs" => Box::new(RustParser::new().unwrap()),
            _ => continue,
        };
        if let Ok(edges) = parser_box.extract_edges(&all_nodes, &file_contents) {
            all_edges.extend(edges);
        }
    }

    (all_nodes, all_edges)
}

#[test]
fn sample_project_has_python_module_nodes_via_grace() {
    let root = sample_root();
    assert!(
        root.join("docs/knowledge-graph.xml").is_file(),
        "examples/grace-sample/docs/knowledge-graph.xml must exist"
    );

    let (nodes, _) = parse_with_grace(&root);

    let py_modules: Vec<&CodeNode> = nodes
        .iter()
        .filter(|n| {
            matches!(n.kind, NodeKind::Module)
                && n.file_path.extension().and_then(|e| e.to_str()) == Some("py")
        })
        .collect();
    assert!(
        !py_modules.is_empty(),
        "no Python file-Module nodes were synthesized"
    );
    let users = py_modules
        .iter()
        .find(|n| n.file_path.ends_with("api/users.py"))
        .expect("api/users.py module synthesized");
    assert!(
        users
            .contract
            .as_deref()
            .unwrap_or("")
            .contains("REST endpoints"),
        "MODULE_CONTRACT did not reach the synthetic file-Module: {:?}",
        users.contract
    );
}

#[test]
fn verify_flags_the_deliberately_undeclared_import() {
    let root = sample_root();
    let project_graph = GraceProjectSource::new().ingest(&root).unwrap();
    let (nodes, edges) = parse_with_grace(&root);
    let diff = diff_graphs(&root, &project_graph, &nodes, &edges);

    // `_internal.py` is intentionally not declared in knowledge-graph.xml,
    // so the importing edge from `users.py` should appear as undeclared.
    let has_internal = diff
        .undeclared_modules
        .iter()
        .any(|p| p.contains("_internal"));
    assert!(
        has_internal,
        "expected _internal.py among undeclared modules; got {:?}",
        diff.undeclared_modules
    );
}
