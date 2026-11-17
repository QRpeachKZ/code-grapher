//! Change Impact Analysis Module
//!
//! Analyzes the potential impact of changes to a symbol based on its
//! dependencies, call graph, and usage patterns.

use crate::entities::RiskLevel;
use crate::{CodeNode, Direction, EdgeKind, GraphStore, NodeId};
use std::collections::{HashMap, HashSet};

/// Impact analysis result for a symbol
#[derive(Debug, Clone)]
pub struct ImpactAnalysis {
    /// The symbol being analyzed
    pub target_symbol: String,
    /// Target node ID
    pub target_id: NodeId,
    /// Overall risk level
    pub risk_level: RiskLevel,
    /// Symbols that would be directly affected
    pub direct_impacts: Vec<ImpactedSymbol>,
    /// Symbols that could be transitively affected
    pub transitive_impacts: Vec<ImpactedSymbol>,
    /// Summary statistics
    pub stats: ImpactStats,
    /// Recommendations based on analysis
    pub recommendations: Vec<String>,
}

/// A symbol that would be impacted by a change
#[derive(Debug, Clone)]
pub struct ImpactedSymbol {
    /// Node ID
    pub node_id: NodeId,
    /// Symbol name
    pub name: String,
    /// Qualified name
    pub qualified_name: String,
    /// Kind of symbol
    pub kind: String,
    /// File location
    pub file_path: String,
    /// Line number
    pub line: usize,
    /// How this symbol would be impacted
    pub impact_type: ImpactType,
    /// Risk level for this specific impact
    pub risk: RiskLevel,
    /// Distance from the changed symbol (1 = direct, 2+ = transitive)
    pub distance: usize,
}

/// Type of impact a change would have
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImpactType {
    /// Callers would need to handle changed behavior
    Caller,
    /// Callees might receive different inputs
    Callee,
    /// Inheritors would be affected by interface changes
    Inheritor,
    /// Users of exported symbol
    User,
    /// Tests that cover this symbol
    Test,
    /// Documentation that references this symbol
    Documentation,
}

impl ImpactType {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Caller => "Calls this",
            Self::Callee => "Called by this",
            Self::Inheritor => "Inherits from this",
            Self::User => "Uses this",
            Self::Test => "Tests this",
            Self::Documentation => "Documents this",
        }
    }

    pub fn emoji(&self) -> &'static str {
        match self {
            Self::Caller => "📞",
            Self::Callee => "📤",
            Self::Inheritor => "🔗",
            Self::User => "👤",
            Self::Test => "🧪",
            Self::Documentation => "📝",
        }
    }
}

/// Statistics about impact analysis
#[derive(Debug, Clone, Default)]
pub struct ImpactStats {
    /// Number of direct callers
    pub direct_callers: usize,
    /// Number of direct callees
    pub direct_callees: usize,
    /// Number of inheritors
    pub inheritors: usize,
    /// Number of files affected
    pub files_affected: usize,
    /// Total symbols affected (direct + transitive)
    pub total_affected: usize,
    /// Deepest impact chain
    pub max_depth: usize,
}

/// Impact analyzer
pub struct ImpactAnalyzer;

impl ImpactAnalyzer {
    /// Analyze the impact of changing a symbol
    pub fn analyze<G: GraphStore + ?Sized>(
        graph_store: &G,
        node_id: NodeId,
        max_depth: usize,
    ) -> Option<ImpactAnalysis> {
        let node = graph_store.get_node(node_id).ok()??;

        let mut direct_impacts = Vec::new();
        let mut transitive_impacts = Vec::new();
        let mut visited = HashSet::new();
        let mut files_affected = HashSet::new();

        visited.insert(node_id);

        // Analyze direct callers (who calls this?)
        let callers = graph_store.neighbors(node_id, Direction::Incoming, Some(EdgeKind::Calls));
        for caller_id in callers {
            if visited.contains(&caller_id) {
                continue;
            }
            visited.insert(caller_id);

            if let Ok(Some(caller)) = graph_store.get_node(caller_id) {
                files_affected.insert(caller.file_path.to_string_lossy().to_string());

                let risk = Self::assess_caller_risk(&caller);
                direct_impacts.push(ImpactedSymbol {
                    node_id: caller_id,
                    name: caller.name.clone(),
                    qualified_name: caller.qualified_name.clone(),
                    kind: caller.kind.as_str().to_string(),
                    file_path: caller.file_path.to_string_lossy().to_string(),
                    line: caller.span.start_line,
                    impact_type: ImpactType::Caller,
                    risk,
                    distance: 1,
                });

                // Find transitive callers
                if max_depth > 1 {
                    Self::find_transitive_impacts(
                        graph_store,
                        caller_id,
                        ImpactType::Caller,
                        2,
                        max_depth,
                        &mut visited,
                        &mut transitive_impacts,
                        &mut files_affected,
                    );
                }
            }
        }

        // Analyze inheritors (who inherits from this class?)
        let inheritors =
            graph_store.neighbors(node_id, Direction::Incoming, Some(EdgeKind::Inherits));
        for inheritor_id in inheritors {
            if visited.contains(&inheritor_id) {
                continue;
            }
            visited.insert(inheritor_id);

            if let Ok(Some(inheritor)) = graph_store.get_node(inheritor_id) {
                files_affected.insert(inheritor.file_path.to_string_lossy().to_string());

                direct_impacts.push(ImpactedSymbol {
                    node_id: inheritor_id,
                    name: inheritor.name.clone(),
                    qualified_name: inheritor.qualified_name.clone(),
                    kind: inheritor.kind.as_str().to_string(),
                    file_path: inheritor.file_path.to_string_lossy().to_string(),
                    line: inheritor.span.start_line,
                    impact_type: ImpactType::Inheritor,
                    risk: RiskLevel::High, // Inheritance changes are high risk
                    distance: 1,
                });
            }
        }

        // Analyze what this symbol calls (callees)
        let callees = graph_store.neighbors(node_id, Direction::Outgoing, Some(EdgeKind::Calls));
        for callee_id in callees {
            if visited.contains(&callee_id) {
                continue;
            }
            visited.insert(callee_id);

            if let Ok(Some(callee)) = graph_store.get_node(callee_id) {
                direct_impacts.push(ImpactedSymbol {
                    node_id: callee_id,
                    name: callee.name.clone(),
                    qualified_name: callee.qualified_name.clone(),
                    kind: callee.kind.as_str().to_string(),
                    file_path: callee.file_path.to_string_lossy().to_string(),
                    line: callee.span.start_line,
                    impact_type: ImpactType::Callee,
                    risk: RiskLevel::Low, // Callees have low risk (we're changing our use of them)
                    distance: 1,
                });
            }
        }

        // Calculate stats
        let stats = ImpactStats {
            direct_callers: direct_impacts
                .iter()
                .filter(|i| i.impact_type == ImpactType::Caller)
                .count(),
            direct_callees: direct_impacts
                .iter()
                .filter(|i| i.impact_type == ImpactType::Callee)
                .count(),
            inheritors: direct_impacts
                .iter()
                .filter(|i| i.impact_type == ImpactType::Inheritor)
                .count(),
            files_affected: files_affected.len(),
            total_affected: direct_impacts.len() + transitive_impacts.len(),
            max_depth: transitive_impacts
                .iter()
                .map(|i| i.distance)
                .max()
                .unwrap_or(1),
        };

        // Assess overall risk
        let risk_level = Self::assess_overall_risk(&node, &direct_impacts, &transitive_impacts);

        // Generate recommendations
        let recommendations = Self::generate_recommendations(&node, &direct_impacts, &stats);

        Some(ImpactAnalysis {
            target_symbol: node.qualified_name,
            target_id: node_id,
            risk_level,
            direct_impacts,
            transitive_impacts,
            stats,
            recommendations,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn find_transitive_impacts<G: GraphStore + ?Sized>(
        graph_store: &G,
        node_id: NodeId,
        impact_type: ImpactType,
        current_depth: usize,
        max_depth: usize,
        visited: &mut HashSet<NodeId>,
        impacts: &mut Vec<ImpactedSymbol>,
        files: &mut HashSet<String>,
    ) {
        if current_depth > max_depth {
            return;
        }

        let neighbors = graph_store.neighbors(node_id, Direction::Incoming, Some(EdgeKind::Calls));

        for neighbor_id in neighbors {
            if visited.contains(&neighbor_id) {
                continue;
            }
            visited.insert(neighbor_id);

            if let Ok(Some(neighbor)) = graph_store.get_node(neighbor_id) {
                files.insert(neighbor.file_path.to_string_lossy().to_string());

                impacts.push(ImpactedSymbol {
                    node_id: neighbor_id,
                    name: neighbor.name.clone(),
                    qualified_name: neighbor.qualified_name.clone(),
                    kind: neighbor.kind.as_str().to_string(),
                    file_path: neighbor.file_path.to_string_lossy().to_string(),
                    line: neighbor.span.start_line,
                    impact_type,
                    risk: RiskLevel::Low, // Transitive impacts are lower risk
                    distance: current_depth,
                });

                Self::find_transitive_impacts(
                    graph_store,
                    neighbor_id,
                    impact_type,
                    current_depth + 1,
                    max_depth,
                    visited,
                    impacts,
                    files,
                );
            }
        }
    }

    fn assess_caller_risk(caller: &CodeNode) -> RiskLevel {
        // Tests are lower risk
        if caller.name.starts_with("test_") || caller.name.contains("_test") {
            return RiskLevel::Low;
        }

        // Main entry points are higher risk
        if caller.name == "main" || caller.name == "__main__" {
            return RiskLevel::High;
        }

        // Public API methods are higher risk
        if !caller.name.starts_with('_') {
            return RiskLevel::Medium;
        }

        RiskLevel::Low
    }

    fn assess_overall_risk(
        node: &CodeNode,
        direct: &[ImpactedSymbol],
        transitive: &[ImpactedSymbol],
    ) -> RiskLevel {
        // Count high-risk impacts
        let high_risk_count = direct
            .iter()
            .chain(transitive.iter())
            .filter(|i| i.risk >= RiskLevel::High)
            .count();

        // Classes with inheritors are higher risk
        let has_inheritors = direct
            .iter()
            .any(|i| i.impact_type == ImpactType::Inheritor);

        // Many callers = higher risk
        let caller_count = direct
            .iter()
            .filter(|i| i.impact_type == ImpactType::Caller)
            .count();

        // Public API changes are critical
        let is_public = !node.name.starts_with('_');

        if has_inheritors && is_public {
            return RiskLevel::Critical;
        }

        if high_risk_count > 3 || caller_count > 10 {
            return RiskLevel::High;
        }

        if caller_count > 3 || high_risk_count > 0 {
            return RiskLevel::Medium;
        }

        RiskLevel::Low
    }

    fn generate_recommendations(
        _node: &CodeNode,
        impacts: &[ImpactedSymbol],
        stats: &ImpactStats,
    ) -> Vec<String> {
        let mut recommendations = Vec::new();

        if stats.direct_callers > 5 {
            recommendations.push(format!(
                "High fan-in ({} callers): Consider deprecation notice before changing",
                stats.direct_callers
            ));
        }

        if stats.inheritors > 0 {
            recommendations.push(format!(
                "{} classes inherit from this: Changes may break subclasses",
                stats.inheritors
            ));
        }

        if stats.files_affected > 3 {
            recommendations.push(format!(
                "Changes affect {} files: Consider incremental rollout",
                stats.files_affected
            ));
        }

        let test_count = impacts
            .iter()
            .filter(|i| i.name.starts_with("test_") || i.name.contains("_test"))
            .count();

        if test_count > 0 {
            recommendations.push(format!(
                "{} tests cover this symbol: Run tests after changes",
                test_count
            ));
        }

        if test_count == 0 && stats.direct_callers > 0 {
            recommendations
                .push("No tests detected: Consider adding tests before refactoring".to_string());
        }

        if recommendations.is_empty() {
            recommendations.push("Low impact change - safe to proceed".to_string());
        }

        recommendations
    }

    /// Format impact analysis for display
    pub fn format_analysis(analysis: &ImpactAnalysis) -> String {
        let mut output = format!("🔍 Change Impact Analysis: {}\n", analysis.target_symbol);
        output.push_str(&format!(
            "Overall Risk: {}\n\n",
            analysis.risk_level.as_str()
        ));

        // Stats summary
        output.push_str("📊 Impact Summary:\n");
        output.push_str(&format!(
            "  • {} direct callers\n",
            analysis.stats.direct_callers
        ));
        output.push_str(&format!(
            "  • {} direct callees\n",
            analysis.stats.direct_callees
        ));
        output.push_str(&format!("  • {} inheritors\n", analysis.stats.inheritors));
        output.push_str(&format!(
            "  • {} files affected\n",
            analysis.stats.files_affected
        ));
        output.push_str(&format!(
            "  • {} total symbols affected\n\n",
            analysis.stats.total_affected
        ));

        // Direct impacts
        if !analysis.direct_impacts.is_empty() {
            output.push_str("📍 Direct Impacts:\n");
            for impact in &analysis.direct_impacts {
                output.push_str(&format!(
                    "  {} {} {} - {} ({}:{})\n",
                    impact.impact_type.emoji(),
                    impact.risk.as_str(),
                    impact.qualified_name,
                    impact.impact_type.label(),
                    impact
                        .file_path
                        .rsplit('/')
                        .next()
                        .unwrap_or(&impact.file_path),
                    impact.line
                ));
            }
            output.push('\n');
        }

        // Transitive impacts (summarized)
        if !analysis.transitive_impacts.is_empty() {
            output.push_str(&format!(
                "🔗 Transitive Impacts: {} symbols (up to depth {})\n",
                analysis.transitive_impacts.len(),
                analysis.stats.max_depth
            ));

            // Group by depth
            let mut by_depth: HashMap<usize, usize> = HashMap::new();
            for impact in &analysis.transitive_impacts {
                *by_depth.entry(impact.distance).or_insert(0) += 1;
            }

            for depth in 2..=analysis.stats.max_depth {
                if let Some(count) = by_depth.get(&depth) {
                    output.push_str(&format!("  • Depth {}: {} symbols\n", depth, count));
                }
            }
            output.push('\n');
        }

        // Recommendations
        if !analysis.recommendations.is_empty() {
            output.push_str("💡 Recommendations:\n");
            for rec in &analysis.recommendations {
                output.push_str(&format!("  • {}\n", rec));
            }
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_impact_type_labels() {
        assert_eq!(ImpactType::Caller.label(), "Calls this");
        assert_eq!(ImpactType::Inheritor.label(), "Inherits from this");
        assert_eq!(ImpactType::Test.label(), "Tests this");
    }

    #[test]
    fn test_risk_level_ordering() {
        assert!(RiskLevel::Low < RiskLevel::Medium);
        assert!(RiskLevel::Medium < RiskLevel::High);
        assert!(RiskLevel::High < RiskLevel::Critical);
    }

    #[test]
    fn test_generate_recommendations_empty() {
        let impacts: Vec<ImpactedSymbol> = vec![];
        let stats = ImpactStats::default();

        let recs = ImpactAnalyzer::generate_recommendations(&create_test_node(), &impacts, &stats);

        assert!(!recs.is_empty());
        assert!(recs[0].contains("Low impact") || recs[0].contains("safe"));
    }

    #[test]
    fn test_generate_recommendations_high_fan_in() {
        let impacts: Vec<ImpactedSymbol> = vec![];
        let stats = ImpactStats {
            direct_callers: 10,
            ..Default::default()
        };

        let recs = ImpactAnalyzer::generate_recommendations(&create_test_node(), &impacts, &stats);

        assert!(recs.iter().any(|r| r.contains("fan-in")));
    }

    fn create_test_node() -> CodeNode {
        use crate::{NodeKind, Span};
        use std::path::PathBuf;
        use uuid::Uuid;

        CodeNode {
            id: Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def test()".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "test".to_string(),
            qualified_name: "module.test".to_string(),
            file_path: PathBuf::from("test.py"),
            span: Span {
                start_byte: 0,
                end_byte: 0,
                start_line: 1,
                end_line: 1,
            },
            source_code: String::new(),
            docstring: None,
            parsed_docstring: None,
            file_hash: String::new(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: crate::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        }
    }
}
