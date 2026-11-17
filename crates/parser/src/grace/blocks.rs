//! `START_BLOCK`/`END_BLOCK` marker extraction from source files.
//!
//! Operates on tree-sitter `comment` nodes only — never on raw text — so
//! markers that appear inside string literals or docstrings are ignored.

use tree_sitter::Tree;

/// A single named block range extracted from a source file.
#[derive(Debug, Clone, PartialEq)]
pub struct NamedBlock {
    pub name: String,
    pub start_byte: usize,
    pub end_byte: usize,
    pub start_line: usize,
    pub end_line: usize,
    pub body: String,
}

/// Extract every `START_BLOCK name=<id> ... END_BLOCK` pair found in `tree`.
///
/// Unclosed and overlapping blocks are tolerated best-effort: an `END_BLOCK`
/// without a matching open is dropped; a `START_BLOCK` without a matching
/// close is dropped. Duplicate names within a single file warn-via-tracing
/// at higher layers; here we simply emit each pair we encounter.
pub fn extract_named_blocks(content: &str, tree: &Tree) -> Vec<NamedBlock> {
    let mut comments = collect_comment_markers(tree.root_node(), content);
    comments.sort_by_key(|c| c.start_byte);

    let mut blocks = Vec::new();
    let mut open: Option<OpenBlock> = None;

    for marker in comments {
        match marker.kind {
            MarkerKind::Start { name } => {
                if open.is_some() {
                    // Drop the prior unclosed open and replace it.
                }
                open = Some(OpenBlock {
                    name,
                    start_byte: marker.end_byte,
                    start_line: marker.end_line + 1,
                });
            }
            MarkerKind::End => {
                if let Some(o) = open.take() {
                    if marker.start_byte <= o.start_byte {
                        continue;
                    }
                    let body = content[o.start_byte..marker.start_byte].trim().to_string();
                    let end_line = marker.start_line.saturating_sub(1);
                    blocks.push(NamedBlock {
                        name: o.name,
                        start_byte: o.start_byte,
                        end_byte: marker.start_byte,
                        start_line: o.start_line,
                        end_line,
                        body,
                    });
                }
            }
        }
    }

    blocks
}

#[derive(Debug)]
struct OpenBlock {
    name: String,
    start_byte: usize,
    start_line: usize,
}

#[derive(Debug)]
struct Marker {
    kind: MarkerKind,
    start_byte: usize,
    end_byte: usize,
    start_line: usize,
    end_line: usize,
}

#[derive(Debug)]
enum MarkerKind {
    Start { name: String },
    End,
}

fn collect_comment_markers(root: tree_sitter::Node<'_>, source: &str) -> Vec<Marker> {
    let mut out = Vec::new();
    let mut cursor = root.walk();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if node.kind() == "comment"
            || node.kind() == "line_comment"
            || node.kind() == "block_comment"
        {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                if let Some(kind) = parse_marker(text) {
                    out.push(Marker {
                        kind,
                        start_byte: node.start_byte(),
                        end_byte: node.end_byte(),
                        start_line: node.start_position().row,
                        end_line: node.end_position().row,
                    });
                }
            }
        }
        for child in node.children(&mut cursor) {
            stack.push(child);
        }
    }
    out
}

fn parse_marker(text: &str) -> Option<MarkerKind> {
    let body = strip_comment_prefix(text).trim();
    if let Some(rest) = body.strip_prefix("START_BLOCK") {
        let rest = rest.trim();
        let name = rest
            .strip_prefix("name=")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        Some(MarkerKind::Start { name })
    } else if body.starts_with("END_BLOCK") {
        Some(MarkerKind::End)
    } else {
        None
    }
}

fn strip_comment_prefix(text: &str) -> &str {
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
    fn extracts_simple_python_block() {
        let src = "# START_BLOCK name=a\ndef foo():\n    pass\n# END_BLOCK\n";
        let tree = parse_python(src);
        let blocks = extract_named_blocks(src, &tree);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].name, "a");
        assert!(blocks[0].body.contains("def foo"));
    }

    #[test]
    fn extracts_simple_rust_block() {
        let src = "// START_BLOCK name=core\nfn x() {}\n// END_BLOCK\n";
        let tree = parse_rust(src);
        let blocks = extract_named_blocks(src, &tree);
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].name, "core");
    }

    #[test]
    fn ignores_marker_inside_string() {
        let src = "x = \"# START_BLOCK name=fake\"\ny = \"# END_BLOCK\"\n";
        let tree = parse_python(src);
        assert!(extract_named_blocks(src, &tree).is_empty());
    }

    #[test]
    fn unclosed_block_is_dropped() {
        let src = "# START_BLOCK name=a\ndef foo():\n    pass\n";
        let tree = parse_python(src);
        assert!(extract_named_blocks(src, &tree).is_empty());
    }

    #[test]
    fn unmatched_end_is_dropped() {
        let src = "# END_BLOCK\ndef foo(): pass\n";
        let tree = parse_python(src);
        assert!(extract_named_blocks(src, &tree).is_empty());
    }

    #[test]
    fn handles_consecutive_blocks() {
        let src =
            "# START_BLOCK name=a\nx = 1\n# END_BLOCK\n# START_BLOCK name=b\ny = 2\n# END_BLOCK\n";
        let tree = parse_python(src);
        let blocks = extract_named_blocks(src, &tree);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].name, "a");
        assert_eq!(blocks[1].name, "b");
    }
}
