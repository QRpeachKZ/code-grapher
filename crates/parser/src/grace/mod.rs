//! GRACE-methodology backend: enriches the graph with declared module
//! contracts, named-block chunks, and a project-level XML manifest.
//!
//! Activation is auto-detected by the presence of `docs/knowledge-graph.xml`
//! at the project root. When absent, the rest of the indexer behaves
//! identically to a non-GRACE project.

pub mod blocks;
pub mod contract;
pub mod merge;
pub mod parser;
pub mod project;
pub mod verify;
pub mod xml;

pub use parser::GraceParser;
pub use project::GraceProjectSource;
pub use verify::{diff_graphs, EdgeDescriptor, ExportMismatch, GraphDiff, RenameSuggestion};
