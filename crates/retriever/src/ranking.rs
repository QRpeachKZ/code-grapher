use code_grapher_core::{NodeKind, RetrievalResult};

pub struct ResultRanker;

impl ResultRanker {
    pub fn rerank(results: &mut [RetrievalResult], query: &str) {
        let query_lower = query.to_lowercase();

        // Boost results based on various factors
        for result in results.iter_mut() {
            let mut boost = 1.0f32;

            // Boost exact name matches
            if result
                .node
                .name
                .to_lowercase()
                .contains(&query_lower)
            {
                boost *= 1.5;
            }

            // Boost if query appears in docstring
            if let Some(ref docstring) = result.node.docstring {
                if docstring.to_lowercase().contains(&query_lower) {
                    boost *= 1.3;
                }
            }

            // Boost functions/classes over modules
            match result.node.kind {
                NodeKind::Function { .. } | NodeKind::Method { .. } => {
                    boost *= 1.2;
                }
                NodeKind::Class { .. } => {
                    boost *= 1.1;
                }
                NodeKind::Module => {
                    boost *= 0.9;
                }
                NodeKind::Documentation { .. } => {
                    boost *= 1.0;  // Documentation at baseline
                }
                NodeKind::Project(_) => {
                    boost *= 0.8;  // Project nodes slightly lower than modules
                }
            }

            // Boost direct matches
            if result.is_direct_match {
                boost *= 1.4;
            }

            // Apply boost
            result.score *= boost;
        }

        // Re-sort after boosting
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    }

    pub fn filter_by_kind(results: &[RetrievalResult], kind_str: &str) -> Vec<RetrievalResult> {
        results
            .iter()
            .filter(|r| r.node.kind.as_str() == kind_str)
            .cloned()
            .collect()
    }

    pub fn deduplicate(results: &mut Vec<RetrievalResult>) {
        let mut seen_ids = std::collections::HashSet::new();
        results.retain(|r| seen_ids.insert(r.node.id));
    }
}
