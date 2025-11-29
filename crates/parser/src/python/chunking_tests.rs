#[cfg(test)]
mod tests {
    use crate::chunker::Chunker;
    use crate::python::chunking::PythonChunker;
    use code_grapher_core::{CodeChunk, ChunkType};
    use tree_sitter::{Parser as TSParser};
    use uuid::Uuid;

    fn parse_python(code: &str) -> tree_sitter::Tree {
        let mut parser = TSParser::new();
        parser.set_language(&tree_sitter_python::LANGUAGE.into()).unwrap();
        parser.parse(code, None).unwrap()
    }

    #[test]
    fn test_small_function_one_chunk() {
        let code = r#"
def add(a, b):
    return a + b
"#;
        let tree = parse_python(code);
        let root = tree.root_node();
        // root -> module -> function_definition
        let func_node = root.named_child(0).unwrap();
        assert_eq!(func_node.kind(), "function_definition");

        let chunker = PythonChunker::new(2000);
        let parent_id = Uuid::new_v4();
        let chunks = chunker.chunk_node(func_node, code, parent_id, 2000).unwrap();

        // Expect: Definition + Block (return statement)
        // Or 1 definition chunk if body is small enough? 
        // Implementation separates definition and body.
        
        assert!(chunks.len() >= 1);
        assert_eq!(chunks[0].kind, ChunkType::Definition);
        assert_eq!(chunks[0].content.trim(), "def add(a, b):");
        
        if chunks.len() > 1 {
            assert_eq!(chunks[1].kind, ChunkType::Block);
            assert_eq!(chunks[1].content.trim(), "return a + b");
        }
    }

    #[test]
    fn test_large_function_splitting() {
        // Create a function with many statements
        let mut code = String::from("def process_data(data):\n");
        for i in 0..50 {
            code.push_str(&format!("    x{} = data[{}]\n", i, i));
        }
        
        let tree = parse_python(&code);
        let root = tree.root_node();
        let func_node = root.named_child(0).unwrap();
        
        // Set small chunk size to force splitting
        let chunker = PythonChunker::new(200); // Small limit
        let parent_id = Uuid::new_v4();
        let chunks = chunker.chunk_node(func_node, &code, parent_id, 200).unwrap();
        
        // Should have definition + multiple blocks
        assert!(chunks.len() > 2);
        assert_eq!(chunks[0].kind, ChunkType::Definition);
        
        for chunk in chunks.iter().skip(1) {
            assert_eq!(chunk.kind, ChunkType::Block);
        }
    }
    
    #[test]
    fn test_compound_statement_splitting() {
        let code = r#"
def complex_logic(x):
    if x > 0:
        print("positive")
        print("keep going")
    else:
        print("negative")
        print("stop")
"#;
        let tree = parse_python(code);
        let root = tree.root_node();
        // root -> module -> function_definition
        let func_node = root.named_child(0).unwrap();
        
        // Small limit to force splitting of if/else blocks if logic supports it
        // or at least separating if from other things.
        let chunker = PythonChunker::new(50); 
        let parent_id = Uuid::new_v4();
        let chunks = chunker.chunk_node(func_node, code, parent_id, 50).unwrap();
        
        // Implementation details: 
        // If statement is compound. If it fits, one chunk.
        // "if x > 0: ... else: ..." is one statement.
        // Its length is ~100 chars. limit is 50.
        // So it should trigger recursion or splitting.
        // My implementation checks `is_compound`.
        
        assert!(chunks.len() >= 2);
    }
}
