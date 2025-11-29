//! Serialization utilities for MCP responses.
//!
//! Provides token estimation and compact serialization for optimized responses.

use serde::Serialize;

/// Compact JSON serialization with minimal whitespace.
pub fn to_compact_json<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    serde_json::to_string(value)
}

/// Pretty JSON for debugging (not for production responses).
#[allow(dead_code)]
pub fn to_pretty_json<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    serde_json::to_string_pretty(value)
}

/// Estimate token count for a string.
/// Uses simple heuristic: ~4 characters per token for English/code.
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    // More accurate for code: account for symbols and short tokens
    let char_count = text.len();
    let whitespace = text.chars().filter(|c| c.is_whitespace()).count();
    let symbols = text
        .chars()
        .filter(|c| !c.is_alphanumeric() && !c.is_whitespace())
        .count();

    // Symbols often are their own tokens, whitespace is often merged
    (char_count - whitespace) / 4 + symbols / 2
}

/// Compress repeated patterns in source code.
/// Collapses multiple blank lines into single lines.
#[must_use]
pub fn compress_source_patterns(source: &str) -> String {
    source
        .lines()
        .fold((Vec::new(), 0), |(mut acc, blank_count), line| {
            if line.trim().is_empty() {
                if blank_count < 1 {
                    acc.push("");
                }
                (acc, blank_count + 1)
            } else {
                acc.push(line);
                (acc, 0)
            }
        })
        .0
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_estimation() {
        // Simple text
        assert!(estimate_tokens("hello world") < 5);

        // Code with symbols
        let code = "fn main() { println!(\"Hello\"); }";
        let tokens = estimate_tokens(code);
        assert!(
            tokens >= 8 && tokens <= 15,
            "Code tokens: {}, expected 8-15",
            tokens
        );

        // Longer code
        let long_code = r#"
            async fn process_request(req: Request) -> Result<Response, Error> {
                let data = req.json::<InputData>().await?;
                let result = self.service.process(data).await?;
                Ok(Response::json(result))
            }
        "#;
        let tokens = estimate_tokens(long_code);
        assert!(
            tokens >= 30 && tokens <= 80,
            "Long code tokens: {}, expected 30-80",
            tokens
        );
    }

    #[test]
    fn test_compress_source_patterns() {
        let source = "line1\n\n\n\nline2\n\nline3";
        let compressed = compress_source_patterns(source);
        assert_eq!(compressed, "line1\n\nline2\n\nline3");

        // Single blank lines should be preserved
        let source2 = "line1\n\nline2";
        let compressed2 = compress_source_patterns(source2);
        assert_eq!(compressed2, "line1\n\nline2");

        // No blank lines
        let source3 = "line1\nline2\nline3";
        let compressed3 = compress_source_patterns(source3);
        assert_eq!(compressed3, "line1\nline2\nline3");
    }

    #[test]
    fn test_to_compact_json() {
        #[derive(Serialize)]
        struct Test {
            name: String,
            value: i32,
        }

        let test = Test {
            name: "test".to_string(),
            value: 42,
        };

        let json = to_compact_json(&test).unwrap();
        assert!(!json.contains('\n'));
        assert!(!json.contains("  "));
    }
}
