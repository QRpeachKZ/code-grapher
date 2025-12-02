#[cfg(test)]
mod tests {
    use super::super::chunking::RustChunker;
    use crate::chunker::Chunker;
    use code_grapher_core::ChunkType;
    use tree_sitter::Parser as TSParser;
    use uuid::Uuid;

    fn parse_rust(code: &str) -> tree_sitter::Tree {
        let mut parser = TSParser::new();
        parser
            .set_language(&tree_sitter_rust::LANGUAGE.into())
            .unwrap();
        parser.parse(code, None).unwrap()
    }

    #[test]
    fn test_small_function_chunking() {
        let code = "fn add(a: i32, b: i32) -> i32 {\n    let c = a + b;\n    c\n}\n";
        let tree = parse_rust(code);
        let root = tree.root_node();
        let func_node = root.named_child(0).unwrap();

        let chunker = RustChunker::new(2000);
        let chunks = chunker
            .chunk_node(func_node, code, Uuid::new_v4(), 2000)
            .unwrap();

        assert!(
            chunks.len() >= 2,
            "Expected at least 2 chunks, got {}",
            chunks.len()
        );
        assert_eq!(chunks[0].kind, ChunkType::Definition);
        assert!(chunks[1].kind == ChunkType::Block);
    }

    #[test]
    fn test_large_function_splitting() {
        let mut code = String::from("fn heavy_computation() {\n");
        for i in 0..50 {
            code.push_str(&format!("    let x{} = {};\n", i, i));
        }
        code.push_str("}\n");

        let tree = parse_rust(&code);
        let root = tree.root_node();
        let func_node = root.named_child(0).unwrap();

        let chunker = RustChunker::new(200);
        let chunks = chunker
            .chunk_node(func_node, &code, Uuid::new_v4(), 200)
            .unwrap();

        assert!(chunks.len() > 2, "Expected > 2 chunks");
    }

    #[test]
    fn test_match_expression_splitting() {
        let code = "fn check_match(x: i32) {\n    match x {\n        1 => {\n            println!(\"One\");\n            println!(\"One again\");\n        }\n        2 => println!(\"Two\"),\n        _ => {\n             println!(\"Many\");\n        }\n    }\n}\n";
        let tree = parse_rust(code);
        let root = tree.root_node();
        let func_node = root.named_child(0).unwrap();

        let chunker = RustChunker::new(50);
        let chunks = chunker
            .chunk_node(func_node, code, Uuid::new_v4(), 50)
            .unwrap();

        assert!(chunks.len() > 2, "Expected > 2 chunks for match splitting");
    }
}
