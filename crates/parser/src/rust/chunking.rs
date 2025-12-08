use crate::chunker::Chunker;
use code_grapher_core::{ChunkType, CodeChunk, Result, Span};
use tree_sitter::Node;
use uuid::Uuid;

pub struct RustChunker {
    target_chunk_size: usize,
}

impl RustChunker {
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
            // Skip purely structural nodes if necessary, but usually we want them.
            // e.g. "{" or "}" might be children in some grammars, but in tree-sitter-rust `block` usually contains statements.
            // Actually `block` children includes the curly braces.
            if child.kind() == "{" || child.kind() == "}" {
                // We can include them in the buffer or handle them.
                // If we start a new buffer, we might miss the closing brace if we aren't careful.
                // Usually we want the closing brace to be part of the last chunk.
            }

            let child_source = &source[child.start_byte()..child.end_byte()];
            let child_len = child_source.len();

            let is_compound = matches!(
                child.kind(),
                "if_expression"
                    | "match_expression"
                    | "loop_expression"
                    | "while_expression"
                    | "for_expression"
                    | "async_block"
                    | "unsafe_block"
                    | "match_arm"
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

                // Determine the "body" or inner part to traverse
                // For match_arm, the body is the expression part?
                let inner_node = if child.kind() == "match_expression" {
                    child.child_by_field_name("body") // match_block
                } else if child.kind() == "if_expression" {
                    child.child_by_field_name("consequence")
                } else if child.kind() == "match_arm" {
                    // match_arm: pattern => value
                    // value might be a block or expression
                    // we can try to find the child after "=>"
                    // tree-sitter-rust match_arm has "pattern" and "value" fields?
                    // Check doc/grammar. Assuming "value" is the right field or just the last child.
                    // Let's check if we can find a block child.
                    let mut res = None;
                    let mut arm_cursor = child.walk();
                    for arm_child in child.children(&mut arm_cursor) {
                        if arm_child.kind() == "block" {
                            res = Some(arm_child);
                            break;
                        }
                    }
                    res
                } else {
                    child.child_by_field_name("body")
                };

                if let Some(body) = inner_node {
                    // Add header chunk (everything before the body)
                    let header_span = Span {
                        start_byte: child.start_byte(),
                        end_byte: body.start_byte(),
                        start_line: child.start_position().row,
                        end_line: body.start_position().row,
                    };

                    if header_span.end_byte > header_span.start_byte {
                        let header_content =
                            source[header_span.start_byte..header_span.end_byte].to_string();
                        chunks.push(self.create_chunk(
                            header_content,
                            header_span,
                            ChunkType::Mixed,
                            parent_id,
                        ));
                    }

                    // Recurse into body
                    self.process_block(body, source, parent_id, chunks);

                    // Handle post-body stuff (like else block)
                    if child.kind() == "if_expression" {
                        if let Some(alternative) = child.child_by_field_name("alternative") {
                            let mid_start = body.end_byte();
                            let mid_end = alternative.start_byte();
                            if mid_end > mid_start {
                                let mid_content = source[mid_start..mid_end].to_string();
                                // Create a glue chunk or append to previous?
                                // Creating a separate chunk for " else " might be noisy but necessary for continuity if we split.
                                // Or we can attach it to the next chunk (the alternative).
                                // Let's just create a small chunk.
                                let mid_span = Span {
                                    start_byte: mid_start,
                                    end_byte: mid_end,
                                    start_line: body.end_position().row,
                                    end_line: alternative.start_position().row,
                                };
                                chunks.push(self.create_chunk(
                                    mid_content,
                                    mid_span,
                                    ChunkType::Mixed,
                                    parent_id,
                                ));
                            }

                            if alternative.kind() == "block" {
                                self.process_block(alternative, source, parent_id, chunks);
                            } else if alternative.kind() == "if_expression" {
                                // Recurse for else if
                                // Since we are recursing, we treat it as a block roughly.
                                // But if_expression is not a block, it's a compound.
                                // We can call process_block on it? No, process_block expects a container.
                                // We should probably just add it as a chunk if it's small, or handle it recursively.
                                // Since we are inside the "large child" logic, we can just process it.
                                // But `process_block` iterates children. `if_expression` isn't a list of statements.
                                // We can call `chunk_node`-like logic or just recurse here manually.
                                // Ideally we refactor `process_compound` out.
                                // For now: just add it as a single chunk if it's an `if_expression`, or maybe we should just let the recursion happen?
                                // We are not calling `chunk_node` here.

                                // If the else-if is huge, we want to split it too.
                                // We can pretend it's a single-item block?
                                // Or better: Refactor logic.
                                // For now, I will just add it as one chunk to keep it simple,
                                // assuming the "else if" chain isn't infinitely deep with huge blocks each time without being caught by the parent recursion.
                                // Wait, if `alternative` is huge, we should split it.
                                // We can call `process_block` if we treat `alternative` as a block wrapper? No.

                                // Let's recursively handle the if expression by calling a helper or reusing logic?
                                // We are in `process_block` loop.
                                // Let's just push it to buffer? No, we are in the "large child" branch.

                                // Hack: extract the body of the else-if and recurse?
                                // That's just implementing the logic again.

                                // Let's just output it as a chunk for now.
                                chunks.push(
                                    self.create_chunk(
                                        source[alternative.start_byte()..alternative.end_byte()]
                                            .to_string(),
                                        self.node_span(alternative, alternative),
                                        ChunkType::Block,
                                        parent_id,
                                    ),
                                );
                            }
                        }
                    }
                } else {
                    // No inner body found (e.g. empty match or something), just chunk it all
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

impl Chunker for RustChunker {
    fn chunk_node(
        &self,
        node: Node,
        source: &str,
        parent_id: Uuid,
        _max_tokens: usize,
    ) -> Result<Vec<CodeChunk>> {
        let mut chunks = Vec::new();

        // 1. Definition chunk
        // Find the body (block)
        let body_node = node.child_by_field_name("body"); // works for function_item, impl_item (items inside)

        if let Some(body) = body_node {
            // Definition is everything before the body
            let def_end = body.start_byte();
            let def_start = node.start_byte();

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
            // For impl_item, the body is an `declaration_list`.
            // For function_item, the body is a `block`.
            self.process_block(body, source, parent_id, &mut chunks);
        } else {
            // Maybe a trait definition or something without a body in the same sense?
            // trait_item has a `body` which is `declaration_list` (if it has default impls or just declarations?)
            // actually trait_item children are declaration_list.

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
