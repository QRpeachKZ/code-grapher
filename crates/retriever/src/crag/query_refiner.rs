//! Query refinement for CRAG module.
//!
//! This module provides query expansion and refinement using code-specific
//! synonyms to improve search recall. It helps bridge the vocabulary gap
//! between user queries and code terminology.
//!
//! # Overview
//!
//! The query refiner supports three main operations:
//!
//! 1. **Query expansion**: Generate alternative queries using synonym mappings
//! 2. **Key term extraction**: Filter stop words and extract meaningful terms
//! 3. **Specificity suggestions**: Add domain-specific suffixes for more targeted searches
//!
//! # Example
//!
//! ```rust
//! use code_grapher_retriever::crag::QueryRefiner;
//!
//! let refiner = QueryRefiner::new();
//!
//! // Expand query with synonyms
//! let variations = refiner.expand_query("handle error");
//! // ["handle error", "process error", "catch exception", ...]
//!
//! // Extract key terms
//! let terms = refiner.extract_key_terms("find the function for error handling");
//! // ["error", "handling"]
//!
//! // Get more specific query suggestions
//! let specifics = refiner.suggest_specifics("parse");
//! // ["parse function", "parse implementation", "parse handler", ...]
//! ```

use std::collections::HashMap;

/// Stop words to filter from queries.
///
/// These common words are removed during query term extraction as they
/// don't contribute to semantic search relevance.
const STOP_WORDS: &[&str] = &[
    // Articles and pronouns
    "the", "a", "an", "this", "that", "these", "those", "it", "its",
    // Common verbs (search intent)
    "find", "search", "look", "show", "get", "give", "tell", "list",
    // Prepositions and conjunctions
    "in", "of", "to", "for", "with", "from", "by", "at", "on", "as", "and", "or", "but", "if",
    "then", "else", "when", "where", "how", // Auxiliary verbs
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "can", "could",
    "would", "should", "will", "have", "has", "had", // Pronouns
    "i", "me", "my", "we", "us", "our", "you", "your", "he", "she", "they", "them",
    // Quantifiers
    "all", "any", "some", "every", "each", "many", "much", "few",
    // Code-generic terms (often too broad)
    "code", "file", "files", "line", "lines",
    // Question words (filtered as they indicate intent, not content)
    "what", "which", "who", "whose", "why",
];

/// Domain-specific suffixes for query specificity suggestions.
///
/// These suffixes help users narrow down searches to specific code constructs.
const SPECIFICITY_SUFFIXES: &[&str] = &[
    "function",
    "method",
    "class",
    "struct",
    "implementation",
    "handler",
    "service",
    "module",
    "trait",
    "interface",
    "endpoint",
    "api",
    "util",
    "helper",
];

/// Query refiner with code-specific synonyms.
///
/// The refiner maintains a mapping of code-related terms to their synonyms,
/// enabling query expansion for improved search recall. It is designed for
/// code search scenarios where terminology varies across codebases.
///
/// # Thread Safety
///
/// `QueryRefiner` is designed for single-threaded use. For concurrent access,
/// wrap in appropriate synchronization primitives or use one instance per thread.
///
/// # Example
///
/// ```rust
/// use code_grapher_retriever::crag::QueryRefiner;
///
/// let refiner = QueryRefiner::new();
///
/// // Generate query variations
/// let variations = refiner.expand_query("create user");
/// assert!(variations.len() > 1);
///
/// // First variation is always the original query
/// assert_eq!(variations[0], "create user");
/// ```
pub struct QueryRefiner {
    /// Synonym mappings for code terms.
    ///
    /// Keys are canonical terms, values are lists of synonyms.
    synonyms: HashMap<String, Vec<String>>,
}

impl QueryRefiner {
    /// Creates a new query refiner with default synonym mappings.
    ///
    /// The refiner is initialized with code-specific synonyms covering:
    /// - CRUD operations (create, read, update, delete)
    /// - Error handling (error, exception, handle)
    /// - Data operations (parse, transform, validate)
    /// - Authentication (auth, login, credentials)
    /// - API patterns (endpoint, route, handler)
    /// - Testing (test, mock, assert)
    /// - And more...
    ///
    /// # Example
    ///
    /// ```rust
    /// use code_grapher_retriever::crag::QueryRefiner;
    ///
    /// let refiner = QueryRefiner::new();
    /// let expanded = refiner.expand_query("handle error");
    /// assert!(expanded.len() >= 2);
    /// ```
    #[must_use]
    pub fn new() -> Self {
        let mut synonyms = HashMap::new();

        // Error handling synonyms
        synonyms.insert(
            "error".into(),
            vec![
                "exception".into(),
                "failure".into(),
                "err".into(),
                "fault".into(),
                "problem".into(),
            ],
        );
        synonyms.insert(
            "handle".into(),
            vec![
                "process".into(),
                "manage".into(),
                "deal".into(),
                "catch".into(),
                "respond".into(),
            ],
        );

        // CRUD operations
        synonyms.insert(
            "create".into(),
            vec![
                "new".into(),
                "init".into(),
                "build".into(),
                "make".into(),
                "construct".into(),
                "generate".into(),
            ],
        );
        synonyms.insert(
            "delete".into(),
            vec![
                "remove".into(),
                "destroy".into(),
                "drop".into(),
                "clear".into(),
                "erase".into(),
            ],
        );
        synonyms.insert(
            "get".into(),
            vec![
                "fetch".into(),
                "retrieve".into(),
                "load".into(),
                "read".into(),
                "obtain".into(),
                "query".into(),
            ],
        );
        synonyms.insert(
            "update".into(),
            vec![
                "modify".into(),
                "change".into(),
                "edit".into(),
                "set".into(),
                "patch".into(),
                "alter".into(),
            ],
        );

        // Validation and checking
        synonyms.insert(
            "validate".into(),
            vec![
                "check".into(),
                "verify".into(),
                "assert".into(),
                "ensure".into(),
                "confirm".into(),
            ],
        );
        synonyms.insert(
            "check".into(),
            vec![
                "validate".into(),
                "verify".into(),
                "test".into(),
                "inspect".into(),
            ],
        );

        // Configuration
        synonyms.insert(
            "config".into(),
            vec![
                "configuration".into(),
                "settings".into(),
                "options".into(),
                "preferences".into(),
                "params".into(),
            ],
        );
        synonyms.insert(
            "settings".into(),
            vec![
                "config".into(),
                "configuration".into(),
                "options".into(),
                "preferences".into(),
            ],
        );

        // Authentication and authorization
        synonyms.insert(
            "auth".into(),
            vec![
                "authentication".into(),
                "authorization".into(),
                "login".into(),
                "credentials".into(),
                "identity".into(),
            ],
        );
        synonyms.insert(
            "login".into(),
            vec![
                "signin".into(),
                "authenticate".into(),
                "auth".into(),
                "logon".into(),
            ],
        );

        // API and endpoints
        synonyms.insert(
            "api".into(),
            vec![
                "endpoint".into(),
                "route".into(),
                "handler".into(),
                "service".into(),
                "interface".into(),
            ],
        );
        synonyms.insert(
            "endpoint".into(),
            vec![
                "api".into(),
                "route".into(),
                "handler".into(),
                "path".into(),
            ],
        );

        // Data transformation
        synonyms.insert(
            "parse".into(),
            vec![
                "decode".into(),
                "extract".into(),
                "transform".into(),
                "convert".into(),
                "deserialize".into(),
            ],
        );
        synonyms.insert(
            "serialize".into(),
            vec![
                "encode".into(),
                "marshal".into(),
                "stringify".into(),
                "dump".into(),
            ],
        );
        synonyms.insert(
            "convert".into(),
            vec![
                "transform".into(),
                "parse".into(),
                "cast".into(),
                "coerce".into(),
            ],
        );

        // Persistence
        synonyms.insert(
            "save".into(),
            vec![
                "store".into(),
                "persist".into(),
                "write".into(),
                "commit".into(),
                "insert".into(),
            ],
        );
        synonyms.insert(
            "load".into(),
            vec![
                "read".into(),
                "fetch".into(),
                "retrieve".into(),
                "import".into(),
            ],
        );

        // Caching
        synonyms.insert(
            "cache".into(),
            vec![
                "memoize".into(),
                "buffer".into(),
                "store".into(),
                "preload".into(),
            ],
        );

        // Logging and debugging
        synonyms.insert(
            "log".into(),
            vec![
                "trace".into(),
                "debug".into(),
                "print".into(),
                "record".into(),
                "output".into(),
            ],
        );
        synonyms.insert(
            "debug".into(),
            vec![
                "log".into(),
                "trace".into(),
                "inspect".into(),
                "diagnose".into(),
            ],
        );

        // Testing
        synonyms.insert(
            "test".into(),
            vec![
                "spec".into(),
                "check".into(),
                "verify".into(),
                "assert".into(),
                "unittest".into(),
            ],
        );
        synonyms.insert(
            "mock".into(),
            vec!["stub".into(), "fake".into(), "spy".into(), "double".into()],
        );

        // Async operations
        synonyms.insert(
            "async".into(),
            vec![
                "await".into(),
                "concurrent".into(),
                "parallel".into(),
                "nonblocking".into(),
            ],
        );

        // Network operations
        synonyms.insert(
            "request".into(),
            vec![
                "call".into(),
                "invoke".into(),
                "fetch".into(),
                "http".into(),
            ],
        );
        synonyms.insert(
            "response".into(),
            vec![
                "reply".into(),
                "result".into(),
                "answer".into(),
                "return".into(),
            ],
        );

        // Database operations
        synonyms.insert(
            "query".into(),
            vec![
                "select".into(),
                "find".into(),
                "search".into(),
                "lookup".into(),
            ],
        );
        synonyms.insert(
            "database".into(),
            vec!["db".into(), "storage".into(), "store".into(), "repo".into()],
        );

        // Security
        synonyms.insert(
            "encrypt".into(),
            vec![
                "encode".into(),
                "cipher".into(),
                "secure".into(),
                "protect".into(),
            ],
        );
        synonyms.insert(
            "decrypt".into(),
            vec!["decode".into(), "decipher".into(), "unlock".into()],
        );

        // Utility patterns
        synonyms.insert(
            "util".into(),
            vec![
                "utility".into(),
                "helper".into(),
                "common".into(),
                "shared".into(),
            ],
        );
        synonyms.insert(
            "helper".into(),
            vec!["util".into(), "utility".into(), "assist".into()],
        );

        Self { synonyms }
    }

    /// Expands a query with synonym variations.
    ///
    /// Generates up to 5 alternative queries by replacing terms with their
    /// synonyms. The original query is always included as the first result.
    ///
    /// # Arguments
    ///
    /// * `query` - The original search query
    ///
    /// # Returns
    ///
    /// A vector of query variations, including the original query.
    /// The vector contains at most 5 unique queries.
    ///
    /// # Example
    ///
    /// ```rust
    /// use code_grapher_retriever::crag::QueryRefiner;
    ///
    /// let refiner = QueryRefiner::new();
    /// let variations = refiner.expand_query("create user");
    ///
    /// // Original query is always first
    /// assert_eq!(variations[0], "create user");
    ///
    /// // Variations include synonym replacements
    /// assert!(variations.iter().any(|v| v.contains("build") || v.contains("new")));
    /// ```
    #[must_use]
    pub fn expand_query(&self, query: &str) -> Vec<String> {
        let mut results = Vec::with_capacity(5);
        results.push(query.to_string());

        let words: Vec<&str> = query.split_whitespace().collect();

        // Find words that have synonyms
        for (word_idx, word) in words.iter().enumerate() {
            let word_lower = word.to_lowercase();

            if let Some(synonyms) = self.synonyms.get(&word_lower) {
                // Create variations by replacing this word with each synonym
                for synonym in synonyms {
                    if results.len() >= 5 {
                        break;
                    }

                    let variation: Vec<String> = words
                        .iter()
                        .enumerate()
                        .map(|(i, w)| {
                            if i == word_idx {
                                synonym.clone()
                            } else {
                                (*w).to_string()
                            }
                        })
                        .collect();

                    let variation_str = variation.join(" ");
                    if !results.contains(&variation_str) {
                        results.push(variation_str);
                    }
                }
            }
        }

        // If we still have room, try combining synonyms for multi-word queries
        if results.len() < 5 && words.len() >= 2 {
            self.add_combined_variations(&words, &mut results);
        }

        results
    }

    /// Adds combined synonym variations for multi-word queries.
    ///
    /// This is called when simple single-word replacements don't fill
    /// the result quota.
    fn add_combined_variations(&self, words: &[&str], results: &mut Vec<String>) {
        // Try replacing multiple words simultaneously
        for (i, word1) in words.iter().enumerate() {
            let word1_lower = word1.to_lowercase();
            if let Some(synonyms1) = self.synonyms.get(&word1_lower) {
                for (j, word2) in words.iter().enumerate() {
                    if i >= j || results.len() >= 5 {
                        continue;
                    }

                    let word2_lower = word2.to_lowercase();
                    if let Some(synonyms2) = self.synonyms.get(&word2_lower) {
                        // Replace both words
                        if let (Some(syn1), Some(syn2)) = (synonyms1.first(), synonyms2.first()) {
                            let variation: Vec<String> = words
                                .iter()
                                .enumerate()
                                .map(|(idx, w)| {
                                    if idx == i {
                                        syn1.clone()
                                    } else if idx == j {
                                        syn2.clone()
                                    } else {
                                        (*w).to_string()
                                    }
                                })
                                .collect();

                            let variation_str = variation.join(" ");
                            if !results.contains(&variation_str) {
                                results.push(variation_str);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Extracts key terms from a query, filtering stop words.
    ///
    /// Removes common stop words and very short terms (less than 2 characters)
    /// to focus on meaningful search terms.
    ///
    /// # Arguments
    ///
    /// * `query` - The query to extract terms from
    ///
    /// # Returns
    ///
    /// A vector of key terms in lowercase.
    ///
    /// # Example
    ///
    /// ```rust
    /// use code_grapher_retriever::crag::QueryRefiner;
    ///
    /// let refiner = QueryRefiner::new();
    /// let terms = refiner.extract_key_terms("find the function for error handling");
    ///
    /// // Stop words are filtered
    /// assert!(!terms.contains(&"find".to_string()));
    /// assert!(!terms.contains(&"the".to_string()));
    /// assert!(!terms.contains(&"for".to_string()));
    ///
    /// // Key terms remain
    /// assert!(terms.contains(&"function".to_string()));
    /// assert!(terms.contains(&"error".to_string()));
    /// assert!(terms.contains(&"handling".to_string()));
    /// ```
    #[must_use]
    pub fn extract_key_terms(&self, query: &str) -> Vec<String> {
        query
            .split_whitespace()
            .map(|s| s.to_lowercase())
            .filter(|word| {
                // Filter out stop words
                !STOP_WORDS.contains(&word.as_str())
            })
            .filter(|word| {
                // Filter out very short words
                word.len() >= 2
            })
            .filter(|word| {
                // Filter out purely numeric terms
                !word.chars().all(|c| c.is_ascii_digit())
            })
            .collect()
    }

    /// Suggests more specific query variations.
    ///
    /// Adds domain-specific suffixes to make queries more targeted.
    /// This helps users find specific code constructs like functions,
    /// classes, or handlers.
    ///
    /// # Arguments
    ///
    /// * `query` - The base query to expand
    ///
    /// # Returns
    ///
    /// A vector of more specific query suggestions (up to 5).
    ///
    /// # Example
    ///
    /// ```rust
    /// use code_grapher_retriever::crag::QueryRefiner;
    ///
    /// let refiner = QueryRefiner::new();
    /// let specifics = refiner.suggest_specifics("parse");
    ///
    /// // Suggestions include domain-specific suffixes
    /// assert!(specifics.iter().any(|s| s.contains("function")));
    /// assert!(specifics.iter().any(|s| s.contains("implementation")));
    /// ```
    #[must_use]
    pub fn suggest_specifics(&self, query: &str) -> Vec<String> {
        let query_lower = query.to_lowercase();
        let mut suggestions = Vec::with_capacity(5);

        // Check if query already ends with a specificity suffix
        let already_specific = SPECIFICITY_SUFFIXES.iter().any(|suffix| {
            query_lower.ends_with(suffix) || query_lower.contains(&format!(" {suffix}"))
        });

        if already_specific {
            // Query is already specific, return as-is
            suggestions.push(query.to_string());
            return suggestions;
        }

        // Add suffix variations
        for suffix in SPECIFICITY_SUFFIXES.iter().take(5) {
            suggestions.push(format!("{query} {suffix}"));
        }

        suggestions
    }

    /// Gets synonyms for a term, if available.
    ///
    /// # Arguments
    ///
    /// * `term` - The term to look up
    ///
    /// # Returns
    ///
    /// Optional reference to the synonym list.
    ///
    /// # Example
    ///
    /// ```rust
    /// use code_grapher_retriever::crag::QueryRefiner;
    ///
    /// let refiner = QueryRefiner::new();
    ///
    /// if let Some(synonyms) = refiner.get_synonyms("error") {
    ///     assert!(synonyms.contains(&"exception".to_string()));
    /// }
    /// ```
    #[must_use]
    pub fn get_synonyms(&self, term: &str) -> Option<&Vec<String>> {
        self.synonyms.get(&term.to_lowercase())
    }

    /// Checks if a term is a stop word.
    ///
    /// # Arguments
    ///
    /// * `term` - The term to check
    ///
    /// # Returns
    ///
    /// `true` if the term is a stop word.
    #[must_use]
    pub fn is_stop_word(&self, term: &str) -> bool {
        STOP_WORDS.contains(&term.to_lowercase().as_str())
    }

    /// Returns the number of synonym groups in the refiner.
    #[must_use]
    pub fn synonym_count(&self) -> usize {
        self.synonyms.len()
    }
}

impl Default for QueryRefiner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_creates_refiner_with_synonyms() {
        let refiner = QueryRefiner::new();
        assert!(
            refiner.synonym_count() >= 15,
            "Expected at least 15 synonym groups, got {}",
            refiner.synonym_count()
        );
    }

    #[test]
    fn test_default_is_same_as_new() {
        let default_refiner = QueryRefiner::default();
        let new_refiner = QueryRefiner::new();
        assert_eq!(default_refiner.synonym_count(), new_refiner.synonym_count());
    }

    #[test]
    fn test_expand_query_includes_original() {
        let refiner = QueryRefiner::new();
        let query = "handle error";
        let variations = refiner.expand_query(query);

        assert!(!variations.is_empty());
        assert_eq!(variations[0], query, "First variation should be original");
    }

    #[test]
    fn test_expand_query_generates_variations() {
        let refiner = QueryRefiner::new();
        let variations = refiner.expand_query("create user");

        assert!(
            variations.len() > 1,
            "Expected multiple variations for 'create user'"
        );
        assert!(
            variations.iter().any(|v| v.contains("new")
                || v.contains("build")
                || v.contains("make")
                || v.contains("construct")),
            "Expected synonym variations: {variations:?}"
        );
    }

    #[test]
    fn test_expand_query_limits_to_five() {
        let refiner = QueryRefiner::new();
        let variations = refiner.expand_query("create update delete get");

        assert!(
            variations.len() <= 5,
            "Expected at most 5 variations, got {}",
            variations.len()
        );
    }

    #[test]
    fn test_expand_query_no_duplicates() {
        let refiner = QueryRefiner::new();
        let variations = refiner.expand_query("handle error");

        let unique_count = variations
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len();
        assert_eq!(
            variations.len(),
            unique_count,
            "Variations should be unique"
        );
    }

    #[test]
    fn test_expand_query_no_synonyms_returns_original() {
        let refiner = QueryRefiner::new();
        let query = "foobar bazqux";
        let variations = refiner.expand_query(query);

        assert_eq!(variations.len(), 1);
        assert_eq!(variations[0], query);
    }

    #[test]
    fn test_extract_key_terms_filters_stop_words() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("find the function for error handling");

        assert!(!terms.contains(&"find".to_string()), "Should filter 'find'");
        assert!(!terms.contains(&"the".to_string()), "Should filter 'the'");
        assert!(!terms.contains(&"for".to_string()), "Should filter 'for'");
    }

    #[test]
    fn test_extract_key_terms_keeps_meaningful_terms() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("find the function for error handling");

        assert!(terms.contains(&"function".to_string()));
        assert!(terms.contains(&"error".to_string()));
        assert!(terms.contains(&"handling".to_string()));
    }

    #[test]
    fn test_extract_key_terms_lowercase() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("ERROR HANDLING Function");

        assert!(terms.contains(&"error".to_string()));
        assert!(terms.contains(&"handling".to_string()));
        assert!(terms.contains(&"function".to_string()));
    }

    #[test]
    fn test_extract_key_terms_filters_short_words() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("a b c error x y z handling");

        assert!(!terms.contains(&"a".to_string()));
        assert!(!terms.contains(&"b".to_string()));
        assert!(!terms.contains(&"x".to_string()));
        assert!(terms.contains(&"error".to_string()));
        assert!(terms.contains(&"handling".to_string()));
    }

    #[test]
    fn test_extract_key_terms_filters_numbers() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("error 123 handling 456");

        assert!(!terms.contains(&"123".to_string()));
        assert!(!terms.contains(&"456".to_string()));
        assert!(terms.contains(&"error".to_string()));
    }

    #[test]
    fn test_suggest_specifics_adds_suffixes() {
        let refiner = QueryRefiner::new();
        let suggestions = refiner.suggest_specifics("parse");

        assert!(!suggestions.is_empty());
        assert!(suggestions.iter().any(|s| s.contains("function")));
        assert!(suggestions.iter().any(|s| s.contains("method")));
        assert!(suggestions.iter().any(|s| s.contains("implementation")));
    }

    #[test]
    fn test_suggest_specifics_limits_to_five() {
        let refiner = QueryRefiner::new();
        let suggestions = refiner.suggest_specifics("validate");

        assert!(
            suggestions.len() <= 5,
            "Expected at most 5 suggestions, got {}",
            suggestions.len()
        );
    }

    #[test]
    fn test_suggest_specifics_already_specific() {
        let refiner = QueryRefiner::new();
        let suggestions = refiner.suggest_specifics("parse function");

        assert_eq!(suggestions.len(), 1);
        assert_eq!(suggestions[0], "parse function");
    }

    #[test]
    fn test_get_synonyms_returns_list() {
        let refiner = QueryRefiner::new();

        let synonyms = refiner.get_synonyms("error");
        assert!(synonyms.is_some());

        let synonyms = synonyms.unwrap();
        assert!(synonyms.contains(&"exception".to_string()));
        assert!(synonyms.contains(&"failure".to_string()));
    }

    #[test]
    fn test_get_synonyms_case_insensitive() {
        let refiner = QueryRefiner::new();

        assert!(refiner.get_synonyms("ERROR").is_some());
        assert!(refiner.get_synonyms("Error").is_some());
        assert!(refiner.get_synonyms("error").is_some());
    }

    #[test]
    fn test_get_synonyms_unknown_term() {
        let refiner = QueryRefiner::new();
        assert!(refiner.get_synonyms("xyznonexistent").is_none());
    }

    #[test]
    fn test_is_stop_word() {
        let refiner = QueryRefiner::new();

        assert!(refiner.is_stop_word("the"));
        assert!(refiner.is_stop_word("find"));
        assert!(refiner.is_stop_word("is"));
        assert!(refiner.is_stop_word("THE")); // case insensitive

        assert!(!refiner.is_stop_word("error"));
        assert!(!refiner.is_stop_word("function"));
    }

    #[test]
    fn test_synonym_coverage() {
        let refiner = QueryRefiner::new();

        // Verify key synonym groups exist
        let expected_terms = [
            "error", "handle", "create", "delete", "get", "update", "validate", "config", "auth",
            "api", "parse", "save", "cache", "log", "test",
        ];

        for term in expected_terms {
            assert!(
                refiner.get_synonyms(term).is_some(),
                "Expected synonyms for '{term}'"
            );
        }
    }

    #[test]
    fn test_expand_query_multi_word_variations() {
        let refiner = QueryRefiner::new();
        let variations = refiner.expand_query("create config");

        // Should have variations for both words
        let has_create_synonym = variations
            .iter()
            .any(|v| v.contains("build") || v.contains("new") || v.contains("make"));
        let has_config_synonym = variations
            .iter()
            .any(|v| v.contains("settings") || v.contains("configuration"));

        assert!(
            has_create_synonym || has_config_synonym,
            "Expected synonyms in variations: {variations:?}"
        );
    }

    #[test]
    fn test_expand_query_preserves_word_order() {
        let refiner = QueryRefiner::new();
        let variations = refiner.expand_query("validate user input");

        for variation in &variations {
            let words: Vec<&str> = variation.split_whitespace().collect();
            assert_eq!(words.len(), 3, "Should preserve word count");

            // Middle word should be "user" (no synonyms)
            assert_eq!(words[1], "user", "Non-synonym words should be preserved");
        }
    }

    #[test]
    fn test_extract_key_terms_empty_query() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("");
        assert!(terms.is_empty());
    }

    #[test]
    fn test_extract_key_terms_all_stop_words() {
        let refiner = QueryRefiner::new();
        let terms = refiner.extract_key_terms("find the code in the file");
        // All should be filtered except possibly longer words
        assert!(!terms.contains(&"find".to_string()), "Should filter 'find'");
        assert!(!terms.contains(&"the".to_string()), "Should filter 'the'");
        assert!(!terms.contains(&"code".to_string()), "Should filter 'code'");
        assert!(!terms.contains(&"in".to_string()), "Should filter 'in'");
        assert!(!terms.contains(&"file".to_string()), "Should filter 'file'");
    }

    #[test]
    fn test_suggest_specifics_empty_query() {
        let refiner = QueryRefiner::new();
        let suggestions = refiner.suggest_specifics("");

        // Should still add suffixes
        assert!(!suggestions.is_empty());
        assert!(suggestions[0].contains("function"));
    }
}
