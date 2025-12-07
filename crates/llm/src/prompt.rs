//! Prompt templates for code description generation.

use code_grapher_core::CodeChunk;

/// System prompt for description generation
pub const SYSTEM_PROMPT: &str = r#"You are a code documentation expert. Your task is to generate concise, semantic descriptions of code snippets.

Guidelines:
1. Write 1-2 sentences maximum
2. Focus on WHAT the code does, not HOW
3. Use natural language that would match user search queries
4. Mention the main purpose, inputs, and outputs
5. Include domain-specific terms when relevant (e.g., "validates email", "caches results", "handles errors")
6. Do NOT include code syntax or implementation details
7. Do NOT start with "This function" or "This code"
8. Write in present tense

Examples:
- "Validates email address format using regex, returns true if valid"
- "Caches function results with TTL expiration for repeated calls"
- "Global exception handler that logs errors and returns JSON error response"
"#;

/// Prompt builder for description generation
pub struct DescriptionPrompt;

impl DescriptionPrompt {
    /// Create a prompt for a single chunk
    pub fn single(chunk: &CodeChunk, context: Option<&str>) -> String {
        let mut prompt = String::new();

        if let Some(ctx) = context {
            prompt.push_str(&format!("Context: {}\n\n", ctx));
        }

        prompt.push_str(&format!(
            "Generate a semantic description for this code:\n\n```\n{}\n```\n\nDescription:",
            chunk.content.trim()
        ));

        prompt
    }

    /// Create a batch prompt for multiple chunks
    pub fn batch(chunks: &[&CodeChunk], contexts: &[Option<&str>]) -> String {
        let mut prompt = String::new();
        prompt.push_str("Generate semantic descriptions for the following code snippets. ");
        prompt.push_str("Return each description on a new line, numbered to match the input.\n\n");

        for (i, (chunk, ctx)) in chunks.iter().zip(contexts.iter()).enumerate() {
            prompt.push_str(&format!("### Snippet {}:\n", i + 1));
            if let Some(c) = ctx {
                prompt.push_str(&format!("Context: {}\n", c));
            }
            prompt.push_str(&format!("```\n{}\n```\n\n", chunk.content.trim()));
        }

        prompt.push_str("Descriptions (one per line, numbered):");
        prompt
    }

    /// Parse batch response into individual descriptions
    pub fn parse_batch_response(response: &str, count: usize) -> Vec<String> {
        let mut descriptions = Vec::with_capacity(count);

        // Try to parse numbered responses
        for line in response.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }

            // Strip leading number and punctuation
            let cleaned = line
                .trim_start_matches(|c: char| {
                    c.is_ascii_digit() || c == '.' || c == ')' || c == ':'
                })
                .trim();

            if !cleaned.is_empty() {
                descriptions.push(cleaned.to_string());
            }
        }

        // If we didn't get enough, pad with empty strings
        while descriptions.len() < count {
            descriptions.push(String::new());
        }

        // If we got too many, truncate
        descriptions.truncate(count);

        descriptions
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::{ChunkType, Span};

    fn make_chunk(content: &str) -> CodeChunk {
        CodeChunk {
            content: content.to_string(),
            span: Span {
                start_byte: 0,
                end_byte: 100,
                start_line: 1,
                end_line: 5,
            },
            kind: ChunkType::Definition,
            parent_id: uuid::Uuid::new_v4(),
            llm_description: None,
            context: None,
        }
    }

    #[test]
    fn test_single_prompt() {
        let chunk = make_chunk("def foo(): pass");
        let prompt = DescriptionPrompt::single(&chunk, None);
        assert!(prompt.contains("def foo()"));
        assert!(prompt.contains("Description:"));
    }

    #[test]
    fn test_single_prompt_with_context() {
        let chunk = make_chunk("def foo(): pass");
        let prompt = DescriptionPrompt::single(&chunk, Some("Class MyClass"));
        assert!(prompt.contains("Context: Class MyClass"));
    }

    #[test]
    fn test_batch_prompt() {
        let chunk1 = make_chunk("def foo(): pass");
        let chunk2 = make_chunk("def bar(): pass");
        let chunks: Vec<&CodeChunk> = vec![&chunk1, &chunk2];
        let contexts: Vec<Option<&str>> = vec![None, None];

        let prompt = DescriptionPrompt::batch(&chunks, &contexts);
        assert!(prompt.contains("Snippet 1"));
        assert!(prompt.contains("Snippet 2"));
    }

    #[test]
    fn test_parse_batch_response() {
        let response = "1. Validates email format\n2. Caches function results\n3. Handles errors";
        let descriptions = DescriptionPrompt::parse_batch_response(response, 3);

        assert_eq!(descriptions.len(), 3);
        assert_eq!(descriptions[0], "Validates email format");
        assert_eq!(descriptions[1], "Caches function results");
        assert_eq!(descriptions[2], "Handles errors");
    }

    #[test]
    fn test_parse_batch_response_padding() {
        let response = "1. Only one";
        let descriptions = DescriptionPrompt::parse_batch_response(response, 3);

        assert_eq!(descriptions.len(), 3);
        assert_eq!(descriptions[0], "Only one");
        assert_eq!(descriptions[1], "");
        assert_eq!(descriptions[2], "");
    }
}
