//! `verify` subcommand: compares the GRACE-declared graph at
//! `docs/knowledge-graph.xml` with what the tree-sitter parsers actually find
//! in the project, and reports drift.

use anyhow::Result;
use clap::Args;
use code_grapher_core::{CodeEdge, CodeNode, NodeKind, Parser as ParserTrait};
use code_grapher_parser::grace::merge::{synthesize_file_module, wire_contains_edges};
use code_grapher_parser::grace::verify::{diff_graphs, GraphDiff};
use std::fs;
use std::path::PathBuf;
use walkdir::WalkDir;

use crate::parser_factory::ParserFactory;

#[derive(Args)]
pub struct VerifyCommand {
    /// Project path (default: current directory)
    #[arg(long, default_value = ".")]
    pub project: PathBuf,

    /// Emit machine-readable JSON instead of a human summary
    #[arg(long)]
    pub json: bool,

    /// Exit with code 1 when any drift is detected
    #[arg(long)]
    pub strict: bool,
}

impl VerifyCommand {
    pub async fn execute(self) -> Result<()> {
        let ctx = ParserFactory::create_for_project(&self.project)?;
        let project_graph = match ctx.project_graph {
            Some(g) => g,
            None => {
                eprintln!(
                    "verify: no GRACE configuration found at {}/docs/knowledge-graph.xml",
                    ctx.project_root.display()
                );
                std::process::exit(2);
            }
        };

        let (nodes, edges) = parse_project_fresh(&ctx.project_root, &ctx.grace)?;
        let diff = diff_graphs(&ctx.project_root, &project_graph, &nodes, &edges);

        if self.json {
            println!("{}", serde_json::to_string_pretty(&diff)?);
        } else {
            print_human(&diff);
        }

        if self.strict && !diff.is_empty() {
            std::process::exit(1);
        }
        Ok(())
    }
}

fn parse_project_fresh(
    project_root: &std::path::Path,
    grace: &Option<code_grapher_parser::GraceParser>,
) -> Result<(Vec<CodeNode>, Vec<CodeEdge>)> {
    let mut all_nodes: Vec<CodeNode> = Vec::new();
    let mut all_edges: Vec<CodeEdge> = Vec::new();
    let mut file_contents: Vec<(PathBuf, String)> = Vec::new();
    let mut files_by_ext: std::collections::HashMap<String, Vec<PathBuf>> =
        std::collections::HashMap::new();

    for entry in WalkDir::new(project_root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| !is_hidden(e))
    {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path().to_path_buf();
        if !ParserFactory::is_supported(&path) {
            continue;
        }
        let ext = match ParserFactory::get_extension(&path) {
            Some(e) => e,
            None => continue,
        };
        let content = match fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => continue,
        };

        let parser = match ParserFactory::create_parser(&ext) {
            Ok(p) => p,
            Err(_) => continue,
        };
        let mut nodes = parser.parse_file(&path, &content).unwrap_or_default();

        if let Some(ref g) = grace {
            let grace_nodes = g.parse_file(&path, &content).unwrap_or_default();
            let module = grace_nodes
                .into_iter()
                .find(|n| matches!(n.kind, NodeKind::Module));
            let module = module.or_else(|| {
                Some(synthesize_file_module(
                    project_root,
                    &path,
                    &content,
                    None,
                    &[],
                ))
            });
            if let Some(m) = module {
                let edges = wire_contains_edges(m.id, &path, &nodes);
                all_edges.extend(edges);
                nodes.push(m);
            }
        }

        files_by_ext
            .entry(ext.clone())
            .or_default()
            .push(path.clone());
        file_contents.push((path, content));
        all_nodes.extend(nodes);
    }

    for ext in files_by_ext.keys() {
        if let Ok(parser) = ParserFactory::create_parser(ext) {
            if let Ok(edges) = parser.extract_edges(&all_nodes, &file_contents) {
                all_edges.extend(edges);
            }
        }
    }

    Ok((all_nodes, all_edges))
}

fn is_hidden(entry: &walkdir::DirEntry) -> bool {
    entry
        .file_name()
        .to_str()
        .map(|s| s.starts_with('.') && s != "." && s != "..")
        .unwrap_or(false)
}

fn print_human(diff: &GraphDiff) {
    if diff.is_empty() {
        println!("verify: declared graph matches actual code structure.");
        return;
    }

    if !diff.missing_modules.is_empty() {
        println!(
            "Declared but missing modules ({}):",
            diff.missing_modules.len()
        );
        for q in &diff.missing_modules {
            println!("  - {}", q);
        }
    }
    if !diff.undeclared_modules.is_empty() {
        println!(
            "Source files not declared in knowledge-graph.xml ({}):",
            diff.undeclared_modules.len()
        );
        for q in &diff.undeclared_modules {
            println!("  - {}", q);
        }
    }
    if !diff.renamed_modules.is_empty() {
        println!("Likely renames/moves ({}):", diff.renamed_modules.len());
        for r in &diff.renamed_modules {
            println!("  - {}  =>  {}", r.declared, r.actual);
        }
    }
    if !diff.missing_edges.is_empty() {
        println!(
            "Declared imports not observed in code ({}):",
            diff.missing_edges.len()
        );
        for e in &diff.missing_edges {
            println!("  - {} -> {} ({})", e.from, e.to, e.kind);
        }
    }
    if !diff.undeclared_edges.is_empty() {
        println!(
            "Imports in code not declared in knowledge-graph.xml ({}):",
            diff.undeclared_edges.len()
        );
        for e in &diff.undeclared_edges {
            println!("  - {} -> {} ({})", e.from, e.to, e.kind);
        }
    }
    if !diff.export_mismatches.is_empty() {
        println!("Export drift ({} module(s)):", diff.export_mismatches.len());
        for em in &diff.export_mismatches {
            println!("  module {}:", em.module);
            if !em.missing_exports.is_empty() {
                println!("    missing: {}", em.missing_exports.join(", "));
            }
            if !em.undeclared_exports.is_empty() {
                println!("    undeclared: {}", em.undeclared_exports.join(", "));
            }
        }
    }
}
