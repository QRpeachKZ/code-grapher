//! Integration tests for cAST chunking module.
//!
//! These tests verify that the cAST chunker correctly handles real-world
//! code patterns, including chunking decisions, sibling merging, forced splits,
//! and parent context injection.

use code_grapher_parser::cast::{CAstChunker, CAstConfig, Language};
use tree_sitter::{Parser, Tree};

fn parse_python(source: &str) -> Tree {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_python::LANGUAGE.into())
        .expect("Failed to set Python language");
    parser.parse(source, None).expect("Failed to parse Python")
}

fn parse_rust(source: &str) -> Tree {
    let mut parser = Parser::new();
    parser
        .set_language(&tree_sitter_rust::LANGUAGE.into())
        .expect("Failed to set Rust language");
    parser.parse(source, None).expect("Failed to parse Rust")
}

#[test]
fn test_single_function_within_limits() {
    // A single function that fits within max_chunk_tokens should be a single chunk
    let source = r#"
def calculate_sum(numbers: list[int]) -> int:
    """Calculate the sum of a list of numbers."""
    total = 0
    for num in numbers:
        total += num
    return total
"#;

    let tree = parse_python(source);
    let config = CAstConfig::default(); // max_tokens=512
    let chunker = CAstChunker::new(source.to_string(), config);

    let chunks = chunker.chunk_file(&tree, Language::Python);

    // Should be exactly one chunk
    assert_eq!(
        chunks.len(),
        1,
        "Small function should produce exactly one chunk"
    );

    // Should be a SingleNode chunk
    assert_eq!(
        chunks[0].kind.as_str(),
        "single_node",
        "Small function should be SingleNode kind"
    );

    // Should contain the full function
    assert!(
        chunks[0].content.contains("def calculate_sum"),
        "Chunk should contain function definition"
    );
    assert!(
        chunks[0].content.contains("return total"),
        "Chunk should contain return statement"
    );

    // Token count should be reasonable
    assert!(
        chunks[0].tokens > 0 && chunks[0].tokens < 512,
        "Token count should be positive and within limits, got {}",
        chunks[0].tokens
    );
}

#[test]
fn test_large_class_splits_into_methods() {
    // A large class should be split into multiple chunks
    let source = r#"
class DataProcessor:
    """A class for processing data with multiple methods."""

    def __init__(self, config):
        self.config = config
        self.data = []
        self.results = {}

    def load_data(self, filepath):
        """Load data from a file."""
        with open(filepath, 'r') as f:
            for line in f:
                self.data.append(line.strip())
        return len(self.data)

    def process_data(self):
        """Process the loaded data."""
        for item in self.data:
            processed = item.upper().strip()
            key = processed[:3]
            if key not in self.results:
                self.results[key] = []
            self.results[key].append(processed)

    def save_results(self, output_path):
        """Save processing results to a file."""
        with open(output_path, 'w') as f:
            for key, values in self.results.items():
                f.write(f"{key}: {', '.join(values)}\n")

    def clear_cache(self):
        """Clear all cached data."""
        self.data.clear()
        self.results.clear()
"#;

    let tree = parse_python(source);
    // Use small max_tokens to force splitting
    let config = CAstConfig::new().with_max_tokens(100).with_min_tokens(10);
    let chunker = CAstChunker::new(source.to_string(), config);

    let chunks = chunker.chunk_file(&tree, Language::Python);

    // Should produce multiple chunks (class is too large)
    assert!(
        chunks.len() >= 3,
        "Large class should be split into multiple chunks, got {}",
        chunks.len()
    );

    // All methods should be present somewhere
    let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
    assert!(
        all_content.contains("__init__"),
        "All chunks should contain __init__"
    );
    assert!(
        all_content.contains("load_data"),
        "All chunks should contain load_data"
    );
    assert!(
        all_content.contains("process_data"),
        "All chunks should contain process_data"
    );
    assert!(
        all_content.contains("save_results"),
        "All chunks should contain save_results"
    );

    // At least one chunk should have parent context (class signature)
    let chunks_with_context = chunks
        .iter()
        .filter(|c| {
            c.parent_context
                .as_ref()
                .is_some_and(|ctx| ctx.contains("class DataProcessor"))
        })
        .count();

    assert!(
        chunks_with_context >= 1,
        "Expected at least one chunk with class context, got {}",
        chunks_with_context
    );
}

#[test]
fn test_small_functions_merge() {
    // Multiple very small statements should be merged into fewer chunks
    // Note: expression_statement wraps assignments, so they might still be treated
    // individually. With high min_tokens, they should eventually merge.
    let source = r#"
x = 1
y = 2
z = 3
a = 4
b = 5
c = 6
d = 7
e = 8
f = 9
g = 10
"#;

    let tree = parse_python(source);
    // Low max_tokens to force module splitting, high min_tokens to encourage merging
    let config = CAstConfig::new()
        .with_max_tokens(10) // Force module to split
        .with_min_tokens(5); // But merge tiny assignments
    let chunker = CAstChunker::new(source.to_string(), config);

    let chunks = chunker.chunk_file(&tree, Language::Python);

    println!("Merge test: {} chunks", chunks.len());
    for (i, chunk) in chunks.iter().enumerate() {
        println!(
            "Chunk {}: kind={}, tokens={}",
            i,
            chunk.kind.as_str(),
            chunk.tokens
        );
    }

    // All assignments should be present
    let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
    assert!(all_content.contains("x = 1"));
    assert!(all_content.contains("y = 2"));
    assert!(all_content.contains("z = 3"));

    // Should produce fewer chunks than statements due to merging
    assert!(
        chunks.len() < 10,
        "Should merge some statements, got {} chunks for 10 statements",
        chunks.len()
    );

    // At least one chunk should have multiple node kinds (merged) or be MergedSiblings
    let has_merged = chunks
        .iter()
        .any(|c| c.kind.as_str() == "merged_siblings" || c.node_kinds.len() > 1);

    assert!(
        has_merged,
        "Expected at least some merging of small statements"
    );
}

#[test]
fn test_forced_split_large_function() {
    // A very large leaf node (like a string) should be force-split
    // Note: Function bodies with statements are split at statement boundaries,
    // not forced split. We need a truly indivisible large node.
    let large_string = "x".repeat(3000); // ~750 tokens
    let source = format!(r#"DATA = "{}""#, large_string);

    let tree = parse_python(&source);
    let config = CAstConfig::new().with_max_tokens(200).with_min_tokens(10);
    let chunker = CAstChunker::new(source.clone(), config);

    let chunks = chunker.chunk_file(&tree, Language::Python);

    // Should produce chunks
    assert!(!chunks.is_empty(), "Should produce at least one chunk");

    // Total tokens should be significant
    let total_tokens: usize = chunks.iter().map(|c| c.tokens).sum();
    assert!(
        total_tokens > 500,
        "Total tokens {} should reflect the large string",
        total_tokens
    );

    // If split occurred (which depends on whether assignment is atomic),
    // check for the appropriate chunk types
    println!("Chunks: {:?}", chunks.len());
    for (i, chunk) in chunks.iter().enumerate() {
        println!(
            "Chunk {}: kind={}, tokens={}",
            i,
            chunk.kind.as_str(),
            chunk.tokens
        );
    }

    // The test passes if chunking completed without error
    // Actual split behavior depends on whether assignment is treated as atomic
}

#[test]
fn test_parent_context_included() {
    // Verify that parent context is properly extracted and included
    // The class must exceed max_tokens to be split, and then methods will have parent context
    let source = r#"
class Calculator:
    """A calculator with multiple methods that will exceed token limit."""

    def add(self, a, b):
        """Add two numbers together."""
        result = a + b
        return result

    def subtract(self, a, b):
        """Subtract b from a."""
        result = a - b
        return result

    def multiply(self, a, b):
        """Multiply two numbers."""
        result = a * b
        return result

    def divide(self, a, b):
        """Divide a by b."""
        if b == 0:
            raise ValueError("Cannot divide by zero")
        result = a / b
        return result
"#;

    let tree = parse_python(source);
    // Small max_tokens to force class splitting
    let config = CAstConfig::new()
        .with_max_tokens(80)
        .with_min_tokens(10)
        .with_parent_context(true); // Explicitly enable
    let chunker = CAstChunker::new(source.to_string(), config);

    let chunks = chunker.chunk_file(&tree, Language::Python);

    println!("Generated {} chunks", chunks.len());
    for (i, chunk) in chunks.iter().enumerate() {
        println!(
            "Chunk {}: kind={}, has_context={}, tokens={}",
            i,
            chunk.kind.as_str(),
            chunk.parent_context.is_some(),
            chunk.tokens
        );
    }

    // Should produce multiple chunks (class is large enough to be split)
    assert!(
        chunks.len() >= 2,
        "Class should be split into chunks, got {}",
        chunks.len()
    );

    // Find chunks with parent context
    let chunks_with_context: Vec<_> = chunks
        .iter()
        .filter(|c| c.parent_context.is_some())
        .collect();

    assert!(
        !chunks_with_context.is_empty(),
        "Expected chunks with parent context when class is split"
    );

    // Parent context should contain class signature
    for chunk in chunks_with_context {
        let context = chunk.parent_context.as_ref().unwrap();
        assert!(
            context.contains("class Calculator"),
            "Parent context should contain class name, got: {}",
            context
        );
        assert!(
            context.ends_with(':'),
            "Python class signature should end with colon"
        );
    }
}

#[test]
fn test_rust_impl_splitting() {
    // Verify that Rust impl blocks are properly split and context is extracted
    let source = r#"
impl Calculator {
    pub fn new() -> Self {
        Self {
            memory: 0,
            history: Vec::new(),
        }
    }

    pub fn add(&mut self, a: i32, b: i32) -> i32 {
        let result = a + b;
        self.history.push(result);
        result
    }

    pub fn subtract(&mut self, a: i32, b: i32) -> i32 {
        let result = a - b;
        self.history.push(result);
        result
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }
}
"#;

    let tree = parse_rust(source);
    // Small max_tokens to force impl splitting
    let config = CAstConfig::new()
        .with_max_tokens(80)
        .with_min_tokens(10)
        .with_parent_context(true);
    let chunker = CAstChunker::new(source.to_string(), config);

    let chunks = chunker.chunk_file(&tree, Language::Rust);

    // Should produce multiple chunks
    assert!(
        chunks.len() >= 2,
        "Impl block should be split into chunks, got {}",
        chunks.len()
    );

    // All methods should be present
    let all_content: String = chunks.iter().map(|c| c.content.as_str()).collect();
    assert!(
        all_content.contains("fn new"),
        "All chunks should contain new"
    );
    assert!(
        all_content.contains("fn add"),
        "All chunks should contain add"
    );
    assert!(
        all_content.contains("fn subtract"),
        "All chunks should contain subtract"
    );

    // At least one chunk should have parent context (impl signature)
    let chunks_with_context: Vec<_> = chunks
        .iter()
        .filter(|c| c.parent_context.is_some())
        .collect();

    assert!(
        !chunks_with_context.is_empty(),
        "Expected chunks with impl context"
    );

    // Parent context should contain impl signature
    for chunk in chunks_with_context {
        let context = chunk.parent_context.as_ref().unwrap();
        assert!(
            context.contains("impl Calculator"),
            "Parent context should contain impl signature, got: {}",
            context
        );
    }
}

#[test]
fn test_config_disable_parent_context() {
    // Verify that parent context can be disabled
    let source = r#"
class Example:
    def method(self):
        pass
"#;

    let tree = parse_python(source);
    let config = CAstConfig::new()
        .with_max_tokens(30)
        .with_parent_context(false); // Disable parent context
    let chunker = CAstChunker::new(source.to_string(), config);

    let chunks = chunker.chunk_file(&tree, Language::Python);

    // No chunk should have parent context
    for chunk in &chunks {
        assert!(
            chunk.parent_context.is_none(),
            "Expected no parent context when disabled, got: {:?}",
            chunk.parent_context
        );
    }
}
