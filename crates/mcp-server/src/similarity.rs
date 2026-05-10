//! Code Similarity Detection Module
//!
//! Detects similar code patterns within a codebase using vector embeddings
//! to find potential duplicates, refactoring candidates, and code clones.

use code_grapher_core::{CodeNode, NodeId, NodeKind, VectorStore};
use std::collections::HashMap;

/// Similarity threshold levels
#[derive(Debug, Clone, Copy, Default)]
pub enum SimilarityThreshold {
    /// Very high similarity (> 0.95) - likely near-duplicates
    NearDuplicate,
    /// High similarity (> 0.85) - very similar code
    #[default]
    High,
    /// Medium similarity (> 0.70) - similar patterns
    Medium,
    /// Low similarity (> 0.50) - loosely related
    Low,
}

impl SimilarityThreshold {
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "near_duplicate" | "nearduplicate" | "duplicate" | "exact" => Self::NearDuplicate,
            "high" => Self::High,
            "medium" | "moderate" => Self::Medium,
            "low" => Self::Low,
            _ => Self::default(),
        }
    }

    pub fn value(&self) -> f32 {
        match self {
            Self::NearDuplicate => 0.95,
            Self::High => 0.85,
            Self::Medium => 0.70,
            Self::Low => 0.50,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::NearDuplicate => "Near-Duplicate (>95%)",
            Self::High => "High (>85%)",
            Self::Medium => "Medium (>70%)",
            Self::Low => "Low (>50%)",
        }
    }
}

/// A pair of similar code nodes
#[derive(Debug, Clone)]
pub struct SimilarityPair {
    pub node_a: CodeNode,
    pub node_b: CodeNode,
    pub similarity: f32,
    pub category: SimilarityCategory,
}

/// Category of similarity
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimilarityCategory {
    /// Nearly identical code (potential duplicate)
    NearDuplicate,
    /// Very similar implementation
    SimilarImplementation,
    /// Similar function signature/structure
    SimilarStructure,
    /// Related by domain/concept
    ConceptuallyRelated,
}

impl SimilarityCategory {
    fn from_score(score: f32) -> Self {
        if score >= 0.95 {
            Self::NearDuplicate
        } else if score >= 0.85 {
            Self::SimilarImplementation
        } else if score >= 0.70 {
            Self::SimilarStructure
        } else {
            Self::ConceptuallyRelated
        }
    }

    pub fn emoji(&self) -> &'static str {
        match self {
            Self::NearDuplicate => "🔴",
            Self::SimilarImplementation => "🟠",
            Self::SimilarStructure => "🟡",
            Self::ConceptuallyRelated => "🟢",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::NearDuplicate => "Near-Duplicate",
            Self::SimilarImplementation => "Similar Implementation",
            Self::SimilarStructure => "Similar Structure",
            Self::ConceptuallyRelated => "Conceptually Related",
        }
    }
}

/// Result of similarity analysis
#[derive(Debug)]
pub struct SimilarityReport {
    /// All detected similar pairs
    pub pairs: Vec<SimilarityPair>,
    /// Summary statistics
    pub stats: SimilarityStats,
}

/// Statistics about similarity analysis
#[derive(Debug, Default)]
pub struct SimilarityStats {
    pub total_nodes_analyzed: usize,
    pub near_duplicate_count: usize,
    pub similar_implementation_count: usize,
    pub similar_structure_count: usize,
    pub conceptually_related_count: usize,
}

/// Code similarity detector
pub struct SimilarityDetector<'a, V: VectorStore + ?Sized> {
    vector_store: &'a V,
    threshold: SimilarityThreshold,
}

impl<'a, V: VectorStore + ?Sized> SimilarityDetector<'a, V> {
    pub fn new(vector_store: &'a V, threshold: SimilarityThreshold) -> Self {
        Self {
            vector_store,
            threshold,
        }
    }

    /// Find code similar to a specific node
    pub async fn find_similar_to(
        &self,
        query_embedding: &[f32],
        exclude_id: NodeId,
        limit: usize,
    ) -> Vec<SimilarityPair> {
        // Search for similar code
        let results = self
            .vector_store
            .search(query_embedding, limit + 1) // +1 to account for self-match
            .await
            .unwrap_or_default();

        let threshold_value = self.threshold.value();

        results
            .into_iter()
            .filter(|r| r.node.id != exclude_id && r.score >= threshold_value)
            .take(limit)
            .map(|result| {
                let category = SimilarityCategory::from_score(result.score);
                SimilarityPair {
                    node_a: CodeNode {
                        id: exclude_id,
                        kind: NodeKind::Module, // placeholder, will be filled by caller
                        name: String::new(),
                        qualified_name: String::new(),
                        file_path: std::path::PathBuf::new(),
                        span: code_grapher_core::Span {
                            start_byte: 0,
                            end_byte: 0,
                            start_line: 0,
                            end_line: 0,
                        },
                        source_code: String::new(),
                        docstring: None,
                        parsed_docstring: None,
                        file_hash: String::new(),
                        comments: None,
                        chunks: Vec::new(),
                        branch_tag: code_grapher_core::BranchTag::default(),
                        commit_sha: None,
                        remote_url: None,
                        contract: None,
                    },
                    node_b: result.node,
                    similarity: result.score,
                    category,
                }
            })
            .collect()
    }

    /// Generate a formatted similarity report
    pub fn format_report(pairs: &[SimilarityPair], include_source: bool) -> String {
        if pairs.is_empty() {
            return "No similar code found at the specified threshold.\n".to_string();
        }

        let mut output = String::new();

        // Group by category
        let mut by_category: HashMap<SimilarityCategory, Vec<&SimilarityPair>> = HashMap::new();
        for pair in pairs {
            by_category.entry(pair.category).or_default().push(pair);
        }

        // Report each category
        for category in &[
            SimilarityCategory::NearDuplicate,
            SimilarityCategory::SimilarImplementation,
            SimilarityCategory::SimilarStructure,
            SimilarityCategory::ConceptuallyRelated,
        ] {
            if let Some(pairs) = by_category.get(category) {
                output.push_str(&format!(
                    "\n{} {} ({} found)\n",
                    category.emoji(),
                    category.label(),
                    pairs.len()
                ));
                output.push_str(&"─".repeat(40));
                output.push('\n');

                for pair in pairs.iter().take(10) {
                    output.push_str(&format!(
                        "  • {} ({:.1}% similar)\n",
                        pair.node_b.qualified_name,
                        pair.similarity * 100.0
                    ));
                    output.push_str(&format!(
                        "    Location: {}:{}\n",
                        pair.node_b.file_path.display(),
                        pair.node_b.span.start_line
                    ));

                    if include_source {
                        let preview: String = pair
                            .node_b
                            .source_code
                            .lines()
                            .take(5)
                            .collect::<Vec<_>>()
                            .join("\n    ");
                        output.push_str(&format!("    Preview:\n    {}\n", preview));
                    }
                }

                if pairs.len() > 10 {
                    output.push_str(&format!("  ... and {} more\n", pairs.len() - 10));
                }
            }
        }

        output
    }

    /// Format similar code for MCP output
    pub fn format_similar_to(
        source_node: &CodeNode,
        similar: &[SimilarityPair],
        include_source: bool,
    ) -> String {
        let mut output = format!(
            "🔍 Similar code to: {} ({})\n",
            source_node.qualified_name,
            source_node.kind.as_str()
        );
        output.push_str(&format!(
            "Location: {}:{}\n\n",
            source_node.file_path.display(),
            source_node.span.start_line
        ));

        if similar.is_empty() {
            output.push_str("No similar code found at the specified threshold.\n");
            output.push_str("Try using a lower threshold (e.g., 'medium' or 'low').\n");
            return output;
        }

        output.push_str(&format!("Found {} similar symbols:\n\n", similar.len()));

        for (i, pair) in similar.iter().enumerate() {
            output.push_str(&format!(
                "{}. {} {} ({:.1}% similarity)\n",
                i + 1,
                pair.category.emoji(),
                pair.node_b.qualified_name,
                pair.similarity * 100.0
            ));
            output.push_str(&format!("   Kind: {}\n", pair.node_b.kind.as_str()));
            output.push_str(&format!(
                "   Location: {}:{}\n",
                pair.node_b.file_path.display(),
                pair.node_b.span.start_line
            ));
            output.push_str(&format!("   Category: {}\n", pair.category.label()));

            if include_source {
                let lang = detect_language(&pair.node_b.file_path);
                let lines: Vec<_> = pair.node_b.source_code.lines().take(10).collect();
                output.push_str(&format!("   ```{}\n", lang));
                for line in &lines {
                    output.push_str(&format!("   {}\n", line));
                }
                if pair.node_b.source_code.lines().count() > 10 {
                    output.push_str("   // ... (truncated)\n");
                }
                output.push_str("   ```\n");
            }

            output.push('\n');
        }

        // Add summary
        let near_dup = similar
            .iter()
            .filter(|p| p.category == SimilarityCategory::NearDuplicate)
            .count();
        let sim_impl = similar
            .iter()
            .filter(|p| p.category == SimilarityCategory::SimilarImplementation)
            .count();
        let sim_struct = similar
            .iter()
            .filter(|p| p.category == SimilarityCategory::SimilarStructure)
            .count();

        if near_dup > 0 || sim_impl > 0 {
            output.push_str("💡 Recommendations:\n");
            if near_dup > 0 {
                output.push_str(&format!(
                    "  - Found {} near-duplicate(s). Consider extracting shared code.\n",
                    near_dup
                ));
            }
            if sim_impl > 0 {
                output.push_str(&format!(
                    "  - Found {} similar implementation(s). Review for potential consolidation.\n",
                    sim_impl
                ));
            }
            if sim_struct > 0 {
                output.push_str(&format!(
                    "  - Found {} similar structure(s). Could share common interface.\n",
                    sim_struct
                ));
            }
        }

        output
    }
}

fn detect_language(path: &std::path::Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("py") => "python",
        Some("rs") => "rust",
        Some("js") | Some("jsx") => "javascript",
        Some("ts") | Some("tsx") => "typescript",
        Some("go") => "go",
        Some("java") => "java",
        Some("cpp") | Some("cc") | Some("cxx") => "cpp",
        Some("c") => "c",
        Some("rb") => "ruby",
        Some("php") => "php",
        _ => "text",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_similarity_threshold_from_str() {
        assert!(matches!(
            SimilarityThreshold::from_str("high"),
            SimilarityThreshold::High
        ));
        assert!(matches!(
            SimilarityThreshold::from_str("medium"),
            SimilarityThreshold::Medium
        ));
        assert!(matches!(
            SimilarityThreshold::from_str("duplicate"),
            SimilarityThreshold::NearDuplicate
        ));
        assert!(matches!(
            SimilarityThreshold::from_str("low"),
            SimilarityThreshold::Low
        ));
    }

    #[test]
    fn test_similarity_threshold_values() {
        assert!(SimilarityThreshold::NearDuplicate.value() > SimilarityThreshold::High.value());
        assert!(SimilarityThreshold::High.value() > SimilarityThreshold::Medium.value());
        assert!(SimilarityThreshold::Medium.value() > SimilarityThreshold::Low.value());
    }

    #[test]
    fn test_similarity_category_from_score() {
        assert_eq!(
            SimilarityCategory::from_score(0.98),
            SimilarityCategory::NearDuplicate
        );
        assert_eq!(
            SimilarityCategory::from_score(0.90),
            SimilarityCategory::SimilarImplementation
        );
        assert_eq!(
            SimilarityCategory::from_score(0.75),
            SimilarityCategory::SimilarStructure
        );
        assert_eq!(
            SimilarityCategory::from_score(0.60),
            SimilarityCategory::ConceptuallyRelated
        );
    }

    #[test]
    fn test_category_labels() {
        assert_eq!(SimilarityCategory::NearDuplicate.emoji(), "🔴");
        assert_eq!(SimilarityCategory::SimilarImplementation.emoji(), "🟠");
        assert_eq!(SimilarityCategory::SimilarStructure.emoji(), "🟡");
        assert_eq!(SimilarityCategory::ConceptuallyRelated.emoji(), "🟢");
    }

    #[test]
    fn test_format_empty_report() {
        let pairs: Vec<SimilarityPair> = vec![];
        let report = SimilarityDetector::<code_grapher_storage::LanceDbVectorStore>::format_report(
            &pairs, false,
        );
        assert!(report.contains("No similar code found"));
    }
}
