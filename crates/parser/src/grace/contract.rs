//! `MODULE_CONTRACT:` extraction from source files.
//!
//! Operates on tree-sitter `comment` nodes to avoid matching the marker inside
//! string literals or docstrings.

use tree_sitter::Tree;

const MARKER: &str = "MODULE_CONTRACT:";

/// Extract a module contract from `content` using `tree` to locate comment nodes.
///
/// The contract is opened by the first comment containing `MODULE_CONTRACT:`
/// (after the `#` or `//` prefix) and consumes consecutive subsequent comments
/// on adjacent lines. Returns `None` when no marker is found.
pub fn extract_module_contract(content: &str, tree: &Tree) -> Option<String> {
    let mut comments = collect_comments(tree.root_node(), content);
    if comments.is_empty() {
        return None;
    }
    comments.sort_by_key(|c| c.start_line);

    let start_idx = comments
        .iter()
        .position(|c| comment_body(&c.text).starts_with(MARKER))?;

    let mut lines: Vec<String> = Vec::new();
    let first_body = comment_body(&comments[start_idx].text);
    let head = first_body[MARKER.len()..].trim();
    if !head.is_empty() {
        lines.push(head.to_string());
    }

    let mut prev_line = comments[start_idx].end_line;
    for c in comments.iter().skip(start_idx + 1) {
        if c.start_line > prev_line + 1 {
            break;
        }
        let body = comment_body(&c.text);
        if body.starts_with(MARKER) {
            break;
        }
        lines.push(body.trim().to_string());
        prev_line = c.end_line;
    }

    let joined = lines.join("\n").trim().to_string();
    if joined.is_empty() {
        None
    } else {
        Some(joined)
    }
}

#[derive(Debug)]
struct Comment {
    text: String,
    start_line: usize,
    end_line: usize,
}

fn collect_comments(root: tree_sitter::Node<'_>, source: &str) -> Vec<Comment> {
    let mut out = Vec::new();
    let mut cursor = root.walk();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node.kind() == "comment"
            || node.kind() == "line_comment"
            || node.kind() == "block_comment"
        {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                out.push(Comment {
                    text: text.to_string(),
                    start_line: node.start_position().row,
                    end_line: node.end_position().row,
                });
            }
        }
        for child in node.children(&mut cursor) {
            stack.push(child);
        }
    }
    out
}

/// Strip the leading comment prefix (`#`, `//`, `///`, `//!`) and a single optional space.
fn comment_body(text: &str) -> &str {
    let t = text.trim_start();
    let after = if let Some(rest) = t.strip_prefix("///") {
        rest
    } else if let Some(rest) = t.strip_prefix("//!") {
        rest
    } else if let Some(rest) = t.strip_prefix("//") {
        rest
    } else if let Some(rest) = t.strip_prefix('#') {
        rest
    } else {
        t
    };
    after.strip_prefix(' ').unwrap_or(after)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_python(source: &str) -> Tree {
        let mut p = tree_sitter::Parser::new();
        p.set_language(&tree_sitter_python::LANGUAGE.into())
            .unwrap();
        p.parse(source, None).unwrap()
    }

    fn parse_rust(source: &str) -> Tree {
        let mut p = tree_sitter::Parser::new();
        p.set_language(&tree_sitter_rust::LANGUAGE.into()).unwrap();
        p.parse(source, None).unwrap()
    }

    #[test]
    fn extracts_python_single_line() {
        let src = "# MODULE_CONTRACT: hello\ndef foo(): pass\n";
        let tree = parse_python(src);
        assert_eq!(
            extract_module_contract(src, &tree).as_deref(),
            Some("hello")
        );
    }

    #[test]
    fn extracts_python_multi_line_until_blank() {
        let src = "# MODULE_CONTRACT: line one\n# line two\n# line three\n\ndef foo(): pass\n";
        let tree = parse_python(src);
        let got = extract_module_contract(src, &tree).unwrap();
        assert_eq!(got, "line one\nline two\nline three");
    }

    #[test]
    fn extracts_rust_marker() {
        let src = "// MODULE_CONTRACT: rust contract\nfn main() {}\n";
        let tree = parse_rust(src);
        assert_eq!(
            extract_module_contract(src, &tree).as_deref(),
            Some("rust contract")
        );
    }

    #[test]
    fn ignores_marker_inside_string_literal() {
        // The marker appears inside a Python triple-quoted string, not a comment.
        let src = "x = \"\"\"# MODULE_CONTRACT: not a contract\"\"\"\n";
        let tree = parse_python(src);
        assert!(extract_module_contract(src, &tree).is_none());
    }

    #[test]
    fn returns_none_when_absent() {
        let src = "# just a comment\ndef foo(): pass\n";
        let tree = parse_python(src);
        assert!(extract_module_contract(src, &tree).is_none());
    }
}
