use code_grapher_core::{
    CodeGrapherError, CodeNode, DocType, FrontMatter, MarkdownSection, NodeKind, Result, Span,
};
use pulldown_cmark::{Event, HeadingLevel, Parser, Tag, TagEnd};
use sha2::{Digest, Sha256};
use std::path::Path;

/// Parser for Markdown documentation files
pub struct MarkdownParser;

impl MarkdownParser {
    /// Check if a file should be indexed
    #[must_use]
    pub fn should_index(path: &Path) -> bool {
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("md") || e.eq_ignore_ascii_case("markdown"))
            .unwrap_or(false)
    }

    /// Parse a Markdown file into a CodeNode
    ///
    /// # Errors
    /// Returns error if content cannot be parsed
    pub fn parse_file(path: &Path, content: &str) -> Result<CodeNode> {
        let (front_matter, content_start) = Self::extract_front_matter(content)?;
        let body = &content[content_start..];
        let sections = Self::extract_sections(body, content_start);
        let doc_type = DocType::from_path(path);
        let word_count = body.split_whitespace().count();

        let qualified_name = path
            .strip_prefix(".")
            .unwrap_or(path)
            .to_string_lossy()
            .replace(['/', '\\'], ".")
            .trim_end_matches(".md")
            .trim_matches('.')
            .to_string();

        // Fallback: use file_stem if qualified_name is empty
        let qualified_name = if qualified_name.is_empty() {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        } else {
            qualified_name
        };

        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        Ok(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Documentation {
                doc_type,
                sections,
                front_matter,
                word_count,
            },
            name,
            qualified_name,
            file_path: path.to_path_buf(),
            span: Span {
                start_byte: 0,
                end_byte: content.len(),
                start_line: 1,
                end_line: content.lines().count(),
            },
            source_code: content.to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: Self::compute_hash(content),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        })
    }

    fn extract_front_matter(content: &str) -> Result<(Option<FrontMatter>, usize)> {
        let trimmed = content.trim_start();

        // YAML front matter: ---\n...\n---
        if let Some(rest) = trimmed.strip_prefix("---") {
            if let Some(end_idx) = rest.find("\n---") {
                let yaml_content = &rest[..end_idx];
                let front_matter = Self::parse_yaml_front_matter(yaml_content)?;
                let content_start = content.len() - trimmed.len() + 3 + end_idx + 4;
                return Ok((Some(front_matter), content_start));
            }
        }

        Ok((None, 0))
    }

    fn parse_yaml_front_matter(yaml: &str) -> Result<FrontMatter> {
        let value: serde_yaml::Value =
            serde_yaml::from_str(yaml).map_err(|e| CodeGrapherError::ParseError {
                path: "front_matter".to_string(),
                reason: format!("Invalid YAML: {e}"),
            })?;

        let default_mapping = serde_yaml::Mapping::new();
        let mapping = value.as_mapping().unwrap_or(&default_mapping);

        Ok(FrontMatter {
            title: mapping
                .get("title")
                .and_then(|v| v.as_str())
                .map(String::from),
            description: mapping
                .get("description")
                .and_then(|v| v.as_str())
                .map(String::from),
            tags: mapping
                .get("tags")
                .and_then(|v| v.as_sequence())
                .map(|seq| {
                    seq.iter()
                        .filter_map(|v| v.as_str())
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default(),
            date: mapping
                .get("date")
                .and_then(|v| v.as_str())
                .map(String::from),
            author: mapping
                .get("author")
                .and_then(|v| v.as_str())
                .map(String::from),
            extra: std::collections::HashMap::new(),
        })
    }

    fn extract_sections(content: &str, byte_offset: usize) -> Vec<MarkdownSection> {
        let parser = Parser::new(content);
        let mut sections = Vec::new();
        let mut current_heading: Option<(String, u8, usize)> = None;
        let mut current_content = String::new();
        let mut in_heading = false;
        let mut heading_text = String::new();

        for event in parser {
            match event {
                Event::Start(Tag::Heading { level: _, .. }) => {
                    if let Some((heading, level, start)) = current_heading.take() {
                        sections.push(MarkdownSection {
                            heading,
                            level,
                            content: current_content.trim().to_string(),
                            start_byte: start,
                            start_line: 1,
                        });
                        current_content.clear();
                    }
                    in_heading = true;
                    heading_text.clear();
                }
                Event::End(TagEnd::Heading(level)) => {
                    let level_u8 = Self::heading_level_to_u8(level);
                    current_heading = Some((heading_text.clone(), level_u8, byte_offset));
                    in_heading = false;
                }
                Event::Text(text) => {
                    if in_heading {
                        heading_text.push_str(&text);
                    } else {
                        current_content.push_str(&text);
                        current_content.push(' ');
                    }
                }
                _ => {}
            }
        }

        if let Some((heading, level, start)) = current_heading {
            sections.push(MarkdownSection {
                heading,
                level,
                content: current_content.trim().to_string(),
                start_byte: start,
                start_line: 1,
            });
        }

        sections
    }

    fn heading_level_to_u8(level: HeadingLevel) -> u8 {
        match level {
            HeadingLevel::H1 => 1,
            HeadingLevel::H2 => 2,
            HeadingLevel::H3 => 3,
            HeadingLevel::H4 => 4,
            HeadingLevel::H5 => 5,
            HeadingLevel::H6 => 6,
        }
    }

    fn compute_hash(content: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        format!("{:x}", hasher.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_index() {
        assert!(MarkdownParser::should_index(Path::new("README.md")));
        assert!(MarkdownParser::should_index(Path::new(
            "docs/guide.markdown"
        )));
        assert!(!MarkdownParser::should_index(Path::new("src/main.rs")));
        assert!(!MarkdownParser::should_index(Path::new("data.json")));
    }

    #[test]
    fn test_parse_markdown_basic() {
        let content = r#"# Main Title

Some intro text.

## Section 1

Content here.
"#;

        let node = MarkdownParser::parse_file(Path::new("test.md"), content).unwrap();

        assert_eq!(node.name, "test");
        if let NodeKind::Documentation { sections, .. } = &node.kind {
            assert_eq!(sections.len(), 2);
            assert_eq!(sections[0].heading, "Main Title");
            assert_eq!(sections[0].level, 1);
            assert_eq!(sections[1].heading, "Section 1");
            assert_eq!(sections[1].level, 2);
        } else {
            panic!("Expected Documentation node");
        }
    }

    #[test]
    fn test_yaml_front_matter() {
        let content = r#"---
title: Test Doc
description: A test
tags:
  - rust
  - test
---

# Content
"#;

        let node = MarkdownParser::parse_file(Path::new("test.md"), content).unwrap();

        if let NodeKind::Documentation { front_matter, .. } = &node.kind {
            let fm = front_matter.as_ref().unwrap();
            assert_eq!(fm.title.as_deref(), Some("Test Doc"));
            assert_eq!(fm.description.as_deref(), Some("A test"));
            assert_eq!(fm.tags, vec!["rust", "test"]);
        } else {
            panic!("Expected Documentation node");
        }
    }

    #[test]
    fn test_qualified_name_with_dot_md_filename() {
        // Test that .md extension is properly trimmed
        let content = "# Test";
        let node = MarkdownParser::parse_file(Path::new(".README.md"), content).unwrap();

        // After stripping ".md" and trimming dots, should get "README"
        assert_eq!(node.qualified_name, "README");
    }

    #[test]
    fn test_qualified_name_with_nested_path() {
        // Test nested path handling
        let content = "# Test";
        let node = MarkdownParser::parse_file(Path::new("docs/guide/intro.md"), content).unwrap();

        // Should convert slashes to dots and strip .md
        assert_eq!(node.qualified_name, "docs.guide.intro");
    }

    #[test]
    fn test_qualified_name_fallback_for_dots_only() {
        // Test edge case: path with only dots after stripping
        let content = "# Test";
        let node = MarkdownParser::parse_file(Path::new("....md"), content).unwrap();

        // After stripping ".md" from "....md", we get "..."
        // After trim_matches('.'), we get ""
        // file_stem of "....md" is also "..."
        // So qualified_name will be "..."
        assert_eq!(node.name, "...");
        assert_eq!(node.qualified_name, "...");
    }

    #[test]
    fn test_qualified_name_empty_after_trim() {
        // Test that empty qualified_name gets fallback
        let content = "# Test";
        let node = MarkdownParser::parse_file(Path::new("./.md"), content).unwrap();

        // Should have non-empty qualified_name via fallback
        assert!(!node.qualified_name.is_empty() || node.name == "unknown");
    }
}
