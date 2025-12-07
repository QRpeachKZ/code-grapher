use crate::chunker::Chunker;
use code_grapher_core::{ChunkType, CodeChunk, Result, Span};
use tree_sitter::Node;
use uuid::Uuid;

pub struct PythonChunker {
    target_chunk_size: usize,
}

impl PythonChunker {
    pub fn new(target_chunk_size: usize) -> Self {
        Self { target_chunk_size }
    }

    fn node_span(&self, start_node: Node, end_node: Node) -> Span {
        Span {
            start_byte: start_node.start_byte(),
            end_byte: end_node.end_byte(),
            start_line: start_node.start_position().row,
            end_line: end_node.end_position().row,
        }
    }

    fn create_chunk(
        &self,
        content: String,
        span: Span,
        kind: ChunkType,
        parent_id: Uuid,
    ) -> CodeChunk {
        CodeChunk {
            content,
            span,
            kind,
            parent_id,
            llm_description: None,
            context: None,
        }
    }

    fn process_block(
        &self,
        block: Node,
        source: &str,
        parent_id: Uuid,
        chunks: &mut Vec<CodeChunk>,
    ) {
        let mut buffer_start_node: Option<Node> = None;
        let mut buffer_end_node: Option<Node> = None;
        let mut current_size = 0;

        let mut cursor = block.walk();
        for child in block.children(&mut cursor) {
            let child_source = &source[child.start_byte()..child.end_byte()];
            let child_len = child_source.len();
            let is_compound = matches!(
                child.kind(),
                "if_statement"
                    | "for_statement"
                    | "while_statement"
                    | "try_statement"
                    | "with_statement"
                    | "class_definition"
                    | "function_definition"
            );

            // If adding this child exceeds the limit, or if it's a large compound statement, flush existing buffer
            if current_size + child_len > self.target_chunk_size
                || (is_compound && child_len > self.target_chunk_size)
            {
                if let (Some(start), Some(end)) = (buffer_start_node, buffer_end_node) {
                    let span = self.node_span(start, end);
                    let content = source[span.start_byte..span.end_byte].to_string();
                    chunks.push(self.create_chunk(content, span, ChunkType::Block, parent_id));
                }
                buffer_start_node = None;
                buffer_end_node = None;
                current_size = 0;
            }

            if is_compound && child_len > self.target_chunk_size {
                // Recurse into compound statement
                // First, add the header (e.g. "if condition:") as a Mixed/Block chunk?
                // Or just recurse.
                // Strategy: If it's too big, we split it.
                // We can create a chunk for the header, then process the body.

                // Find the body of the compound statement
                let body_node = child.child_by_field_name("body");

                if let Some(body) = body_node {
                    // Add header chunk
                    let header_span = Span {
                        start_byte: child.start_byte(),
                        end_byte: body.start_byte(),
                        start_line: child.start_position().row,
                        end_line: body.start_position().row,
                    };
                    let header_content =
                        source[header_span.start_byte..header_span.end_byte].to_string();
                    chunks.push(self.create_chunk(
                        header_content,
                        header_span,
                        ChunkType::Mixed,
                        parent_id,
                    ));

                    // Recurse into body
                    self.process_block(body, source, parent_id, chunks);
                } else {
                    // No block? just add the whole thing as a block
                    chunks.push(self.create_chunk(
                        child_source.to_string(),
                        self.node_span(child, child),
                        ChunkType::Block,
                        parent_id,
                    ));
                }
            } else {
                // Add to buffer
                if buffer_start_node.is_none() {
                    buffer_start_node = Some(child);
                }
                buffer_end_node = Some(child);
                current_size += child_len;
            }
        }

        // Flush remaining buffer
        if let (Some(start), Some(end)) = (buffer_start_node, buffer_end_node) {
            let span = self.node_span(start, end);
            let content = source[span.start_byte..span.end_byte].to_string();
            chunks.push(self.create_chunk(content, span, ChunkType::Block, parent_id));
        }
    }
}

impl Chunker for PythonChunker {
    fn chunk_node(
        &self,
        node: Node,
        source: &str,
        parent_id: Uuid,
        _max_tokens: usize,
    ) -> Result<Vec<CodeChunk>> {
        // ignoring passed max_tokens in favor of struct config for now, or could override
        let mut chunks = Vec::new();

        // 1. Definition chunk
        // Find the body (block)
        let body_node = node.child_by_field_name("body");

        if let Some(body) = body_node {
            // Definition is everything before the body
            let def_end = body.start_byte();
            let def_start = node.start_byte();
            // Adjust end to include whitespace before block if needed, but usually body starts at indentation

            let def_content = source[def_start..def_end].trim_end().to_string();

            chunks.push(CodeChunk {
                content: def_content,
                span: Span {
                    start_byte: def_start,
                    end_byte: def_end,
                    start_line: node.start_position().row,
                    end_line: body.start_position().row,
                },
                kind: ChunkType::Definition,
                parent_id,
                llm_description: None,
                context: None,
            });

            // 2. Process body
            self.process_block(body, source, parent_id, &mut chunks);
        } else {
            // No block (abstract method or empty?)
            chunks.push(CodeChunk {
                content: source[node.start_byte()..node.end_byte()].to_string(),
                span: self.node_span(node, node),
                kind: ChunkType::Definition,
                parent_id,
                llm_description: None,
                context: None,
            });
        }

        Ok(chunks)
    }
}
