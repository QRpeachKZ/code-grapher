use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Type of comment annotation
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum CommentType {
    /// TODO: something to do
    Todo,
    /// FIXME: something broken
    Fixme,
    /// HACK: workaround
    Hack,
    /// NOTE: important information
    Note,
    /// WARNING: dangerous code
    Warning,
    /// SAFETY: unsafe code justification (Rust)
    Safety,
    /// PERF: performance note
    Performance,
    /// XXX: attention needed
    Attention,
    /// Type hint comment (Python legacy)
    TypeHint,
    /// Lint disable directive
    LintDisable,
    /// License/copyright header
    License,
    /// Section marker (# --- Section ---)
    SectionMarker,
    /// Regular comment
    Regular,
}

/// A parsed comment from source code
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedComment {
    /// Type of comment
    pub comment_type: CommentType,

    /// Raw comment text (without # or //)
    pub text: String,

    /// For TODO/FIXME: the actual task description
    pub content: Option<String>,

    /// For TODO/FIXME: assignee if present (TODO(username): ...)
    pub assignee: Option<String>,

    /// For TODO/FIXME: issue reference if present (#123, JIRA-456)
    pub issue_ref: Option<String>,

    /// For type hints: the type annotation
    pub type_hint: Option<String>,

    /// For lint disables: which lints are disabled
    pub disabled_lints: Vec<String>,

    /// Line number (1-indexed)
    pub line: usize,

    /// Column where comment starts
    pub column: usize,

    /// Is this an inline comment (after code) or standalone?
    pub is_inline: bool,
}

/// Collection of comments for a code node
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CommentCollection {
    /// All comments associated with this node
    pub comments: Vec<ParsedComment>,

    /// Extracted TODOs
    pub todos: Vec<ParsedComment>,

    /// Extracted FIXMEs
    pub fixmes: Vec<ParsedComment>,

    /// Safety justifications (Rust)
    pub safety_notes: Vec<ParsedComment>,

    /// Type hints from comments (Python)
    pub type_hints: Vec<ParsedComment>,
}

impl CommentCollection {
    /// Check if there are any actionable items
    #[must_use]
    pub fn has_action_items(&self) -> bool {
        !self.todos.is_empty() || !self.fixmes.is_empty()
    }

    /// Get summary for search indexing
    #[must_use]
    pub fn to_search_text(&self) -> String {
        self.comments
            .iter()
            .filter(|c| {
                matches!(
                    c.comment_type,
                    CommentType::Todo
                        | CommentType::Fixme
                        | CommentType::Note
                        | CommentType::Warning
                        | CommentType::Safety
                )
            })
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Type of documentation file
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum DocType {
    /// Project README (README.md, README.rst)
    Readme,
    /// Contribution guidelines (CONTRIBUTING.md)
    Contributing,
    /// Version history (CHANGELOG.md, HISTORY.md)
    Changelog,
    /// Architecture/design documents (docs/architecture.md)
    Architecture,
    /// API documentation (docs/api/*.md)
    ApiDocs,
    /// Tutorials and guides (docs/tutorials/*.md)
    Tutorial,
    /// Configuration documentation
    Config,
    /// Other documentation
    Other,
}

impl DocType {
    /// Infer document type from file path
    #[must_use]
    pub fn from_path(path: &std::path::Path) -> Self {
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();

        let parent = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .map(|s| s.to_lowercase());

        match file_name.as_str() {
            s if s.starts_with("readme") => Self::Readme,
            s if s.starts_with("contributing") => Self::Contributing,
            s if s.starts_with("changelog") || s.starts_with("history") => Self::Changelog,
            s if s.contains("architecture") || s.contains("design") => Self::Architecture,
            s if s.contains("config") || s.contains("setup") => Self::Config,
            _ => match parent.as_deref() {
                Some("api") | Some("reference") => Self::ApiDocs,
                Some("tutorials") | Some("guides") | Some("examples") => Self::Tutorial,
                Some("architecture") | Some("design") | Some("adr") => Self::Architecture,
                _ => Self::Other,
            },
        }
    }
}

/// A parsed section from a Markdown document
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MarkdownSection {
    /// Section heading (H1, H2, etc.)
    pub heading: String,
    /// Heading level (1-6)
    pub level: u8,
    /// Section content (text after heading, before next heading)
    pub content: String,
    /// Byte offset in original file
    pub start_byte: usize,
    /// Line number (1-indexed)
    pub start_line: usize,
}

/// Front matter extracted from Markdown files
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct FrontMatter {
    pub title: Option<String>,
    pub description: Option<String>,
    pub tags: Vec<String>,
    pub date: Option<String>,
    pub author: Option<String>,
    /// Raw key-value pairs for other fields
    pub extra: HashMap<String, String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_doc_type_detection() {
        assert_eq!(DocType::from_path(Path::new("README.md")), DocType::Readme);
        assert_eq!(DocType::from_path(Path::new("readme.MD")), DocType::Readme);
        assert_eq!(
            DocType::from_path(Path::new("CONTRIBUTING.md")),
            DocType::Contributing
        );
        assert_eq!(
            DocType::from_path(Path::new("CHANGELOG.md")),
            DocType::Changelog
        );
        assert_eq!(
            DocType::from_path(Path::new("docs/architecture.md")),
            DocType::Architecture
        );
        assert_eq!(
            DocType::from_path(Path::new("docs/api/users.md")),
            DocType::ApiDocs
        );
        assert_eq!(
            DocType::from_path(Path::new("docs/tutorials/quickstart.md")),
            DocType::Tutorial
        );
    }

    #[test]
    fn test_comment_collection_action_items() {
        let mut collection = CommentCollection::default();
        assert!(!collection.has_action_items());

        collection.todos.push(ParsedComment {
            comment_type: CommentType::Todo,
            text: "TODO: implement this".into(),
            content: Some("implement this".into()),
            assignee: None,
            issue_ref: None,
            type_hint: None,
            disabled_lints: vec![],
            line: 1,
            column: 0,
            is_inline: false,
        });

        assert!(collection.has_action_items());
    }

    #[test]
    fn test_comment_collection_search_text() {
        let mut collection = CommentCollection::default();

        collection.comments.push(ParsedComment {
            comment_type: CommentType::Todo,
            text: "implement feature X".into(),
            content: Some("implement feature X".into()),
            assignee: None,
            issue_ref: None,
            type_hint: None,
            disabled_lints: vec![],
            line: 1,
            column: 0,
            is_inline: false,
        });

        collection.comments.push(ParsedComment {
            comment_type: CommentType::Regular,
            text: "just a regular comment".into(),
            content: None,
            assignee: None,
            issue_ref: None,
            type_hint: None,
            disabled_lints: vec![],
            line: 2,
            column: 0,
            is_inline: false,
        });

        let search_text = collection.to_search_text();
        assert!(search_text.contains("implement feature X"));
        assert!(!search_text.contains("just a regular comment"));
    }
}
