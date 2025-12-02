use code_grapher_core::{CommentCollection, CommentType, ParsedComment};
use lazy_static::lazy_static;
use regex::Regex;

lazy_static! {
    static ref TODO_PATTERN: Regex = Regex::new(
        r"(?i)^(TODO|FIXME|HACK|XXX|NOTE|WARNING|PERF)\s*(?:\(([^)]+)\))?\s*:?\s*(.+?)(?:\s*#(\d+|\w+-\d+))?$"
    ).unwrap();

    static ref TYPE_COMMENT_PATTERN: Regex = Regex::new(r"^type:\s*(.+)$").unwrap();
    static ref NOQA_PATTERN: Regex = Regex::new(r"noqa(?::\s*([A-Z0-9,\s]+))?$").unwrap();
    static ref SAFETY_PATTERN: Regex = Regex::new(r"(?i)^SAFETY:\s*(.+)$").unwrap();
}

/// Parse comments from Python source
pub struct PythonCommentParser;

impl PythonCommentParser {
    /// Extract and parse all comments from source code
    pub fn parse(source: &str) -> CommentCollection {
        let mut collection = CommentCollection::default();

        for (line_idx, line) in source.lines().enumerate() {
            let line_num = line_idx + 1;

            if let Some(comment_start) = Self::find_comment_start(line) {
                let comment_text = line[comment_start + 1..].trim();
                let is_inline = comment_start > 0 && !line[..comment_start].trim().is_empty();
                let column = comment_start + 1;

                let parsed = Self::parse_comment(comment_text, line_num, column, is_inline);

                match parsed.comment_type {
                    CommentType::Todo => collection.todos.push(parsed.clone()),
                    CommentType::Fixme => collection.fixmes.push(parsed.clone()),
                    CommentType::TypeHint => collection.type_hints.push(parsed.clone()),
                    _ => {}
                }

                collection.comments.push(parsed);
            }
        }

        collection
    }

    fn find_comment_start(line: &str) -> Option<usize> {
        let mut in_string = false;
        let mut string_char = ' ';
        let mut prev_char = ' ';

        for (idx, ch) in line.char_indices() {
            if !in_string {
                if ch == '"' || ch == '\'' {
                    in_string = true;
                    string_char = ch;
                } else if ch == '#' {
                    return Some(idx);
                }
            } else if ch == string_char && prev_char != '\\' {
                in_string = false;
            }
            prev_char = ch;
        }

        None
    }

    fn parse_comment(text: &str, line: usize, column: usize, is_inline: bool) -> ParsedComment {
        if let Some(caps) = TODO_PATTERN.captures(text) {
            let marker = caps
                .get(1)
                .map(|m| m.as_str().to_uppercase())
                .unwrap_or_default();
            let comment_type = match marker.as_str() {
                "TODO" => CommentType::Todo,
                "FIXME" => CommentType::Fixme,
                "HACK" => CommentType::Hack,
                "XXX" => CommentType::Attention,
                "NOTE" => CommentType::Note,
                "WARNING" => CommentType::Warning,
                "PERF" => CommentType::Performance,
                _ => CommentType::Regular,
            };

            return ParsedComment {
                comment_type,
                text: text.to_string(),
                content: caps.get(3).map(|m| m.as_str().trim().to_string()),
                assignee: caps.get(2).map(|m| m.as_str().to_string()),
                issue_ref: caps.get(4).map(|m| m.as_str().to_string()),
                type_hint: None,
                disabled_lints: vec![],
                line,
                column,
                is_inline,
            };
        }

        if let Some(caps) = TYPE_COMMENT_PATTERN.captures(text) {
            return ParsedComment {
                comment_type: CommentType::TypeHint,
                text: text.to_string(),
                content: None,
                assignee: None,
                issue_ref: None,
                type_hint: caps.get(1).map(|m| m.as_str().to_string()),
                disabled_lints: vec![],
                line,
                column,
                is_inline,
            };
        }

        if let Some(caps) = NOQA_PATTERN.captures(text) {
            let lints = caps
                .get(1)
                .map(|m| {
                    m.as_str()
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .collect()
                })
                .unwrap_or_default();

            return ParsedComment {
                comment_type: CommentType::LintDisable,
                text: text.to_string(),
                content: None,
                assignee: None,
                issue_ref: None,
                type_hint: None,
                disabled_lints: lints,
                line,
                column,
                is_inline,
            };
        }

        ParsedComment {
            comment_type: CommentType::Regular,
            text: text.to_string(),
            content: None,
            assignee: None,
            issue_ref: None,
            type_hint: None,
            disabled_lints: vec![],
            line,
            column,
            is_inline,
        }
    }
}

/// Parse comments from Rust source
pub struct RustCommentParser;

impl RustCommentParser {
    /// Extract and parse all comments from Rust source code
    pub fn parse(source: &str) -> CommentCollection {
        let mut collection = CommentCollection::default();

        for (line_idx, line) in source.lines().enumerate() {
            let line_num = line_idx + 1;

            if let Some(comment_start) = Self::find_line_comment(line) {
                let is_doc = line[comment_start..].starts_with("///")
                    || line[comment_start..].starts_with("//!");

                if !is_doc {
                    let prefix_len = if line[comment_start..].starts_with("//") {
                        2
                    } else {
                        0
                    };
                    let comment_text = line[comment_start + prefix_len..].trim();
                    let is_inline = comment_start > 0 && !line[..comment_start].trim().is_empty();

                    let parsed =
                        Self::parse_comment(comment_text, line_num, comment_start, is_inline);
                    Self::categorize_comment(&mut collection, parsed);
                }
            }
        }

        collection
    }

    fn find_line_comment(line: &str) -> Option<usize> {
        let mut in_string = false;
        let mut prev_char = ' ';
        let chars: Vec<char> = line.chars().collect();

        for (idx, &ch) in chars.iter().enumerate() {
            if !in_string {
                if ch == '"' && prev_char != '\\' {
                    in_string = true;
                } else if ch == '/' && idx + 1 < chars.len() && chars[idx + 1] == '/' {
                    return Some(idx);
                }
            } else if ch == '"' && prev_char != '\\' {
                in_string = false;
            }
            prev_char = ch;
        }

        None
    }

    fn parse_comment(text: &str, line: usize, column: usize, is_inline: bool) -> ParsedComment {
        if let Some(caps) = SAFETY_PATTERN.captures(text) {
            return ParsedComment {
                comment_type: CommentType::Safety,
                text: text.to_string(),
                content: caps.get(1).map(|m| m.as_str().to_string()),
                assignee: None,
                issue_ref: None,
                type_hint: None,
                disabled_lints: vec![],
                line,
                column,
                is_inline,
            };
        }

        if let Some(caps) = TODO_PATTERN.captures(text) {
            let marker = caps
                .get(1)
                .map(|m| m.as_str().to_uppercase())
                .unwrap_or_default();
            let comment_type = match marker.as_str() {
                "TODO" => CommentType::Todo,
                "FIXME" => CommentType::Fixme,
                "HACK" => CommentType::Hack,
                "XXX" => CommentType::Attention,
                "NOTE" => CommentType::Note,
                "WARNING" => CommentType::Warning,
                "PERF" => CommentType::Performance,
                _ => CommentType::Regular,
            };

            return ParsedComment {
                comment_type,
                text: text.to_string(),
                content: caps.get(3).map(|m| m.as_str().trim().to_string()),
                assignee: caps.get(2).map(|m| m.as_str().to_string()),
                issue_ref: caps.get(4).map(|m| m.as_str().to_string()),
                type_hint: None,
                disabled_lints: vec![],
                line,
                column,
                is_inline,
            };
        }

        ParsedComment {
            comment_type: CommentType::Regular,
            text: text.to_string(),
            content: None,
            assignee: None,
            issue_ref: None,
            type_hint: None,
            disabled_lints: vec![],
            line,
            column,
            is_inline,
        }
    }

    fn categorize_comment(collection: &mut CommentCollection, comment: ParsedComment) {
        match comment.comment_type {
            CommentType::Todo => collection.todos.push(comment.clone()),
            CommentType::Fixme => collection.fixmes.push(comment.clone()),
            CommentType::Safety => collection.safety_notes.push(comment.clone()),
            _ => {}
        }
        collection.comments.push(comment);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_python_todo_parsing() {
        let source = r#"
# TODO: implement this
def foo():
    pass  # FIXME(john): broken logic #123
"#;

        let collection = PythonCommentParser::parse(source);

        assert_eq!(collection.todos.len(), 1);
        assert_eq!(collection.fixmes.len(), 1);

        let fixme = &collection.fixmes[0];
        assert_eq!(fixme.assignee.as_deref(), Some("john"));
        assert_eq!(fixme.issue_ref.as_deref(), Some("123"));
        assert!(fixme.is_inline);
    }

    #[test]
    fn test_rust_safety_comments() {
        let source = r#"
// SAFETY: pointer is guaranteed non-null by caller
unsafe fn dangerous() {}
"#;

        let collection = RustCommentParser::parse(source);

        assert_eq!(collection.safety_notes.len(), 1);
        assert_eq!(
            collection.safety_notes[0].content.as_deref(),
            Some("pointer is guaranteed non-null by caller")
        );
    }

    #[test]
    fn test_comment_in_string_ignored() {
        let python = "x = \"# not a comment\"";
        let rust = "let x = \"// not a comment\";";

        assert!(PythonCommentParser::parse(python).comments.is_empty());
        assert!(RustCommentParser::parse(rust).comments.is_empty());
    }
}
