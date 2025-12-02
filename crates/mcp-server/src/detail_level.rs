//! Detail level configuration for MCP search responses.
//!
//! This module provides configurable detail levels to optimize response sizes
//! and reduce token consumption in LLM context windows.

use serde::{Deserialize, Serialize};

/// Level of detail in search results.
///
/// Controls how much information is included in each search result,
/// allowing optimization of response sizes for different use cases.
#[derive(Debug, Clone, Copy, Deserialize, Serialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DetailLevel {
    /// Names + signatures + locations only (~50 tokens/result).
    /// Use for: initial discovery, broad searches.
    Minimal,

    /// Names + signatures + docstrings + code preview (~150 tokens/result).
    /// Use for: understanding what code does without full source.
    #[default]
    Summary,

    /// Full source code, respects max_source_lines (~300-500 tokens/result).
    /// Use for: detailed analysis of specific symbols.
    Full,
}

impl DetailLevel {
    /// Estimated tokens per result for this detail level.
    #[must_use]
    pub const fn estimated_tokens_per_result(&self) -> usize {
        match self {
            Self::Minimal => 50,
            Self::Summary => 150,
            Self::Full => 400,
        }
    }

    /// Parse from string, defaulting to Summary for unknown values.
    #[must_use]
    pub fn from_str_lossy(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "minimal" | "min" => Self::Minimal,
            "summary" | "sum" => Self::Summary,
            "full" | "complete" => Self::Full,
            _ => Self::default(),
        }
    }

    /// Convert to display string.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Summary => "summary",
            Self::Full => "full",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detail_level_default() {
        assert_eq!(DetailLevel::default(), DetailLevel::Summary);
    }

    #[test]
    fn test_detail_level_from_str_lossy() {
        assert_eq!(DetailLevel::from_str_lossy("minimal"), DetailLevel::Minimal);
        assert_eq!(DetailLevel::from_str_lossy("min"), DetailLevel::Minimal);
        assert_eq!(DetailLevel::from_str_lossy("MINIMAL"), DetailLevel::Minimal);
        assert_eq!(DetailLevel::from_str_lossy("summary"), DetailLevel::Summary);
        assert_eq!(DetailLevel::from_str_lossy("sum"), DetailLevel::Summary);
        assert_eq!(DetailLevel::from_str_lossy("full"), DetailLevel::Full);
        assert_eq!(DetailLevel::from_str_lossy("complete"), DetailLevel::Full);
        assert_eq!(DetailLevel::from_str_lossy("unknown"), DetailLevel::Summary);
        assert_eq!(DetailLevel::from_str_lossy(""), DetailLevel::Summary);
    }

    #[test]
    fn test_estimated_tokens() {
        assert_eq!(DetailLevel::Minimal.estimated_tokens_per_result(), 50);
        assert_eq!(DetailLevel::Summary.estimated_tokens_per_result(), 150);
        assert_eq!(DetailLevel::Full.estimated_tokens_per_result(), 400);
    }

    #[test]
    fn test_as_str() {
        assert_eq!(DetailLevel::Minimal.as_str(), "minimal");
        assert_eq!(DetailLevel::Summary.as_str(), "summary");
        assert_eq!(DetailLevel::Full.as_str(), "full");
    }

    #[test]
    fn test_serde_roundtrip() {
        let levels = [
            DetailLevel::Minimal,
            DetailLevel::Summary,
            DetailLevel::Full,
        ];
        for level in levels {
            let json = serde_json::to_string(&level).unwrap();
            let parsed: DetailLevel = serde_json::from_str(&json).unwrap();
            assert_eq!(level, parsed);
        }
    }
}
