//! Schema for GRACE knowledge-graph manifests and (de)serialisation via `quick-xml`.
//!
//! The schema is intentionally small (Phase 1):
//!
//! ```xml
//! <knowledge-graph version="1">
//!   <module qname="..." path="..." language="python|rust">
//!     <contract><![CDATA[...]]></contract>
//!     <exports>
//!       <symbol name="..." kind="function|class|method"/>
//!     </exports>
//!     <imports>
//!       <module ref="..."/>
//!     </imports>
//!   </module>
//! </knowledge-graph>
//! ```

use code_grapher_core::{
    CodeGrapherError, DeclaredEdge, DeclaredModule, DeclaredSymbol, EdgeKind, ProjectGraph, Result,
};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
#[serde(rename = "knowledge-graph")]
struct KnowledgeGraphDoc {
    #[serde(default, rename = "module")]
    modules: Vec<ModuleDecl>,
}

#[derive(Debug, Deserialize)]
struct ModuleDecl {
    #[serde(rename = "@qname")]
    qname: String,
    #[serde(rename = "@path")]
    path: String,
    #[serde(rename = "@language", default)]
    language: String,
    #[serde(default)]
    contract: Option<String>,
    #[serde(default)]
    exports: Option<Exports>,
    #[serde(default)]
    imports: Option<Imports>,
}

#[derive(Debug, Deserialize, Default)]
struct Exports {
    #[serde(default, rename = "symbol")]
    symbols: Vec<SymbolDecl>,
}

#[derive(Debug, Deserialize)]
struct SymbolDecl {
    #[serde(rename = "@name")]
    name: String,
    #[serde(rename = "@kind", default)]
    kind: String,
}

#[derive(Debug, Deserialize, Default)]
struct Imports {
    #[serde(default, rename = "module")]
    modules: Vec<ImportRef>,
}

#[derive(Debug, Deserialize)]
struct ImportRef {
    #[serde(rename = "@ref")]
    target: String,
}

/// Parse a knowledge-graph XML document into a `ProjectGraph`.
///
/// Returns an error for empty, malformed, or unparseable input.
pub fn parse_knowledge_graph(xml: &str) -> Result<ProjectGraph> {
    let trimmed = xml.trim();
    if trimmed.is_empty() {
        return Err(CodeGrapherError::ParseError {
            path: "<knowledge-graph>".into(),
            reason: "document is empty".into(),
        });
    }

    let doc: KnowledgeGraphDoc =
        quick_xml::de::from_str(trimmed).map_err(|e| CodeGrapherError::ParseError {
            path: "<knowledge-graph>".into(),
            reason: format!("xml parse failed: {}", e),
        })?;

    if doc.modules.is_empty() {
        return Err(CodeGrapherError::ParseError {
            path: "<knowledge-graph>".into(),
            reason: "no <module> elements found".into(),
        });
    }

    let mut declared_modules = Vec::with_capacity(doc.modules.len());
    let mut declared_edges = Vec::new();
    let mut contracts_by_file_path = std::collections::HashMap::new();

    for module in doc.modules {
        let path = PathBuf::from(&module.path);
        let contract = module.contract.as_ref().map(|c| c.trim().to_string());

        if let Some(ref c) = contract {
            if !c.is_empty() {
                contracts_by_file_path.insert(path.clone(), c.clone());
            }
        }

        let exports = module
            .exports
            .map(|e| {
                e.symbols
                    .into_iter()
                    .map(|s| DeclaredSymbol {
                        name: s.name,
                        kind: s.kind,
                    })
                    .collect()
            })
            .unwrap_or_default();

        if let Some(imports) = module.imports {
            for import in imports.modules {
                declared_edges.push(DeclaredEdge {
                    from: module.qname.clone(),
                    to: import.target,
                    kind: EdgeKind::Imports,
                });
            }
        }

        declared_modules.push(DeclaredModule {
            qname: module.qname,
            path,
            language: module.language,
            exports,
            contract,
        });
    }

    Ok(ProjectGraph {
        declared_modules,
        declared_edges,
        contracts_by_file_path,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<knowledge-graph version="1">
  <module qname="grace_sample.api.users" path="src/grace_sample/api/users.py" language="python">
    <contract><![CDATA[Provides REST endpoints for user CRUD.]]></contract>
    <exports>
      <symbol name="get_user" kind="function"/>
      <symbol name="create_user" kind="function"/>
    </exports>
    <imports>
      <module ref="grace_sample.models"/>
      <module ref="grace_sample.db.session"/>
    </imports>
  </module>
  <module qname="grace_sample.models" path="src/grace_sample/models.py" language="python">
    <contract>Pydantic models. No I/O.</contract>
    <exports>
      <symbol name="User" kind="class"/>
    </exports>
  </module>
</knowledge-graph>"#;

    #[test]
    fn parses_well_formed_document() {
        let g = parse_knowledge_graph(SAMPLE).unwrap();
        assert_eq!(g.declared_modules.len(), 2);
        assert_eq!(g.declared_modules[0].qname, "grace_sample.api.users");
        assert_eq!(g.declared_modules[0].language, "python");
        assert_eq!(g.declared_modules[0].exports.len(), 2);
        assert_eq!(
            g.declared_modules[0].contract.as_deref(),
            Some("Provides REST endpoints for user CRUD.")
        );
        assert_eq!(g.declared_edges.len(), 2);
        assert_eq!(g.declared_edges[0].from, "grace_sample.api.users");
        assert_eq!(g.declared_edges[0].to, "grace_sample.models");
        assert_eq!(g.declared_edges[0].kind, EdgeKind::Imports);
        assert_eq!(g.contracts_by_file_path.len(), 2);
    }

    #[test]
    fn empty_document_is_an_error() {
        assert!(parse_knowledge_graph("").is_err());
        assert!(parse_knowledge_graph("   \n  ").is_err());
    }

    #[test]
    fn no_modules_is_an_error() {
        assert!(
            parse_knowledge_graph(r#"<knowledge-graph version="1"></knowledge-graph>"#).is_err()
        );
    }

    #[test]
    fn malformed_xml_is_an_error() {
        assert!(parse_knowledge_graph("<knowledge-graph><module").is_err());
    }

    #[test]
    fn module_without_optional_blocks_parses() {
        let xml = r#"<knowledge-graph version="1">
            <module qname="a" path="a.py" language="python"/>
        </knowledge-graph>"#;
        let g = parse_knowledge_graph(xml).unwrap();
        assert_eq!(g.declared_modules.len(), 1);
        assert!(g.declared_modules[0].contract.is_none());
        assert!(g.declared_modules[0].exports.is_empty());
        assert!(g.declared_edges.is_empty());
    }
}
