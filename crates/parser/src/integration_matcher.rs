//! Integration Matcher with Hybrid Scoring
//!
//! Matches HTTP providers (FastAPI endpoints) with consumers (httpx/requests calls)
//! using a hybrid scoring algorithm that combines URL similarity, schema similarity,
//! and semantic similarity.
//!
//! # Scoring Components
//! - **URL Similarity (40%)**: Segment-wise path comparison with template support
//! - **Schema Similarity (40%)**: Jaccard index on field names + type compatibility
//! - **Semantic Similarity (20%)**: Embedding-based comparison (requires embeddings)
//!
//! # Example
//! ```ignore
//! use code_grapher_parser::IntegrationMatcher;
//!
//! let matcher = IntegrationMatcher::new()
//!     .with_threshold(0.75);
//!
//! let matches = matcher.match_integrations(&endpoints, &calls, None);
//! for m in matches {
//!     println!("Matched {} -> {} (score: {:.2})", m.endpoint.path, m.call.url_pattern, m.score);
//! }
//! ```

use code_grapher_core::{DetectedHttpCall, DetectedHttpEndpoint, HttpMethod, JsonSchema};
use std::collections::HashSet;

/// Integration matcher with hybrid scoring.
///
/// Uses a weighted combination of URL similarity, schema similarity,
/// and semantic similarity to match HTTP providers with consumers.
#[derive(Debug, Clone)]
pub struct IntegrationMatcher {
    /// URL similarity weight (default 0.4)
    pub url_weight: f32,
    /// Schema similarity weight (default 0.4)
    pub schema_weight: f32,
    /// Semantic similarity weight (default 0.2)
    pub semantic_weight: f32,
    /// Minimum threshold for match (default 0.75)
    pub threshold: f32,
}

impl Default for IntegrationMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl IntegrationMatcher {
    /// Create a new integration matcher with default weights.
    ///
    /// Default weights:
    /// - URL: 0.4 (40%)
    /// - Schema: 0.4 (40%)
    /// - Semantic: 0.2 (20%)
    /// - Threshold: 0.75
    #[must_use]
    pub fn new() -> Self {
        Self {
            url_weight: 0.4,
            schema_weight: 0.4,
            semantic_weight: 0.2,
            threshold: 0.75,
        }
    }

    /// Create a matcher with custom weights.
    ///
    /// Weights should sum to 1.0 for proper scoring.
    ///
    /// # Arguments
    /// * `url` - Weight for URL similarity (0.0 - 1.0)
    /// * `schema` - Weight for schema similarity (0.0 - 1.0)
    /// * `semantic` - Weight for semantic similarity (0.0 - 1.0)
    #[must_use]
    pub fn with_weights(url: f32, schema: f32, semantic: f32) -> Self {
        Self {
            url_weight: url,
            schema_weight: schema,
            semantic_weight: semantic,
            threshold: 0.75,
        }
    }

    /// Set the minimum threshold for a match.
    ///
    /// Matches with scores below this threshold will be filtered out.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f32) -> Self {
        self.threshold = threshold.clamp(0.0, 1.0);
        self
    }

    /// Match endpoints with calls.
    ///
    /// For each endpoint-call pair where HTTP methods match, computes
    /// a hybrid score and returns pairs above the threshold.
    ///
    /// # Arguments
    /// * `endpoints` - Detected HTTP endpoints (providers)
    /// * `calls` - Detected HTTP calls (consumers)
    /// * `schemas` - Optional additional schemas for enrichment
    ///
    /// # Returns
    /// Vector of `IntegrationMatch` sorted by score descending.
    #[must_use]
    pub fn match_integrations(
        &self,
        endpoints: &[DetectedHttpEndpoint],
        calls: &[DetectedHttpCall],
        _schemas: Option<&[JsonSchema]>,
    ) -> Vec<IntegrationMatch> {
        let mut matches = Vec::new();

        for endpoint in endpoints {
            for call in calls {
                // HTTP method must match exactly
                if endpoint.method != call.method {
                    continue;
                }

                // Compute hybrid score
                let (url_score, schema_score, semantic_score) =
                    self.compute_component_scores(endpoint, call);

                let score = self.url_weight * url_score
                    + self.schema_weight * schema_score
                    + self.semantic_weight * semantic_score;

                // Filter by threshold
                if score >= self.threshold {
                    matches.push(IntegrationMatch {
                        endpoint: endpoint.clone(),
                        call: call.clone(),
                        score,
                        url_score,
                        schema_score,
                        semantic_score,
                    });
                }
            }
        }

        // Sort by score descending
        matches.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        matches
    }

    /// Compute similarity between two HTTP signatures.
    ///
    /// Creates temporary signatures from method/path and computes
    /// the URL similarity component.
    ///
    /// # Arguments
    /// * `sig1` - First HTTP signature
    /// * `sig2` - Second HTTP signature
    ///
    /// # Returns
    /// Combined similarity score (0.0 - 1.0).
    #[must_use]
    pub fn compute_similarity(
        &self,
        method1: HttpMethod,
        path1: &str,
        request_schema1: Option<&JsonSchema>,
        method2: HttpMethod,
        path2: &str,
        request_schema2: Option<&JsonSchema>,
    ) -> f32 {
        // Methods must match
        if method1 != method2 {
            return 0.0;
        }

        let url_score = self.url_similarity(path1, path2);
        let schema_score = self.schema_similarity(request_schema1, request_schema2);
        // No semantic score without embeddings
        let semantic_score = 0.5; // Neutral

        self.url_weight * url_score
            + self.schema_weight * schema_score
            + self.semantic_weight * semantic_score
    }

    /// Compute individual component scores.
    fn compute_component_scores(
        &self,
        endpoint: &DetectedHttpEndpoint,
        call: &DetectedHttpCall,
    ) -> (f32, f32, f32) {
        let url_score = self.url_similarity(&endpoint.path, &call.url_pattern);

        let schema_score = self.schema_similarity(
            endpoint.request_model.as_ref().map(|m| &m.schema),
            call.request_model.as_ref().map(|m| &m.schema),
        );

        // Semantic score requires embeddings - use neutral value if not available
        let semantic_score = 0.5;

        (url_score, schema_score, semantic_score)
    }

    /// Compute URL path similarity.
    ///
    /// # Algorithm
    /// 1. Exact match returns 1.0
    /// 2. Segment-wise comparison with template support ({param})
    /// 3. Different segment counts return 0.0
    ///
    /// # Examples
    /// ```ignore
    /// assert_eq!(url_similarity("/users", "/users"), 1.0);
    /// assert_eq!(url_similarity("/users/{id}", "/users/{param}"), 1.0);
    /// assert_eq!(url_similarity("/users/123", "/users/{param}"), 1.0);
    /// assert_eq!(url_similarity("/users", "/orders"), 0.0);
    /// ```
    #[must_use]
    pub fn url_similarity(&self, path1: &str, path2: &str) -> f32 {
        // Exact match
        if path1 == path2 {
            return 1.0;
        }

        // Normalize paths
        let normalized1 = Self::normalize_path(path1);
        let normalized2 = Self::normalize_path(path2);

        // After normalization, check again
        if normalized1 == normalized2 {
            return 1.0;
        }

        // Split into segments
        let seg1: Vec<&str> = normalized1.split('/').filter(|s| !s.is_empty()).collect();
        let seg2: Vec<&str> = normalized2.split('/').filter(|s| !s.is_empty()).collect();

        // Different segment counts = no match
        if seg1.len() != seg2.len() {
            return 0.0;
        }

        // Empty paths
        if seg1.is_empty() {
            return 1.0;
        }

        // Count matching segments
        let matches = seg1
            .iter()
            .zip(&seg2)
            .filter(|(a, b)| Self::segments_match(a, b))
            .count();

        matches as f32 / seg1.len() as f32
    }

    /// Check if two path segments match.
    ///
    /// Segments match if:
    /// - They are exactly equal
    /// - Either is a template parameter ({param}, {id}, etc.)
    fn segments_match(seg1: &str, seg2: &str) -> bool {
        if seg1 == seg2 {
            return true;
        }

        // Check if either is a template parameter
        Self::is_template_param(seg1) || Self::is_template_param(seg2)
    }

    /// Check if a segment is a template parameter.
    fn is_template_param(segment: &str) -> bool {
        segment.starts_with('{') && segment.ends_with('}')
    }

    /// Normalize a path for comparison.
    ///
    /// - Removes trailing slashes
    /// - Converts all template params to {param}
    fn normalize_path(path: &str) -> String {
        let path = path.trim_end_matches('/');

        // Replace any {xxx} with {param}
        let mut result = String::with_capacity(path.len());
        let mut in_template = false;

        for ch in path.chars() {
            if ch == '{' {
                in_template = true;
                result.push_str("{param");
            } else if ch == '}' {
                in_template = false;
                result.push('}');
            } else if !in_template {
                result.push(ch);
            }
            // Skip characters inside template
        }

        result
    }

    /// Compute schema similarity using Jaccard index + type compatibility.
    ///
    /// # Algorithm
    /// 1. If both schemas are None: 0.5 (neutral)
    /// 2. If one is None: 0.3 (penalty)
    /// 3. If both have schemas: Jaccard(field_names) + type_bonus
    ///
    /// # Returns
    /// Similarity score (0.0 - 1.0).
    #[must_use]
    pub fn schema_similarity(
        &self,
        schema1: Option<&JsonSchema>,
        schema2: Option<&JsonSchema>,
    ) -> f32 {
        match (schema1, schema2) {
            (Some(s1), Some(s2)) => {
                // Get field names
                let fields1: HashSet<&String> = s1.fields.keys().collect();
                let fields2: HashSet<&String> = s2.fields.keys().collect();

                // Jaccard similarity
                let intersection = fields1.intersection(&fields2).count();
                let union = fields1.union(&fields2).count();

                if union == 0 {
                    // Both empty schemas
                    return 0.5;
                }

                let jaccard = intersection as f32 / union as f32;

                // Type compatibility bonus for common fields
                let type_bonus = if intersection > 0 {
                    let compatible_count = fields1
                        .intersection(&fields2)
                        .filter(|field| {
                            let type1 = s1.fields.get(**field).map(|f| f.type_name.as_str());
                            let type2 = s2.fields.get(**field).map(|f| f.type_name.as_str());
                            match (type1, type2) {
                                (Some(t1), Some(t2)) => self.types_compatible(t1, t2),
                                _ => false,
                            }
                        })
                        .count();
                    0.1 * (compatible_count as f32 / intersection as f32)
                } else {
                    0.0
                };

                (jaccard + type_bonus).min(1.0)
            }
            (None, None) => 0.5, // Neutral - both unknown
            _ => 0.3,            // Penalty - one has schema, other doesn't
        }
    }

    /// Check if two types are compatible.
    ///
    /// Types are compatible if:
    /// - They are exactly equal
    /// - One is a subtype/coercible to the other
    ///
    /// # Compatible pairs
    /// - uuid <-> str
    /// - int <-> str
    /// - float <-> int
    #[must_use]
    pub fn types_compatible(&self, type1: &str, type2: &str) -> bool {
        if type1 == type2 {
            return true;
        }

        let t1 = type1.to_lowercase();
        let t2 = type2.to_lowercase();

        // Direct match after lowercase
        if t1 == t2 {
            return true;
        }

        // Known compatible pairs
        let compatible_pairs = [
            ("uuid", "str"),
            ("int", "str"),
            ("float", "int"),
            ("integer", "int"),
            ("string", "str"),
            ("boolean", "bool"),
            ("number", "float"),
            ("number", "int"),
        ];

        for (a, b) in compatible_pairs {
            if (t1.contains(a) && t2.contains(b)) || (t1.contains(b) && t2.contains(a)) {
                return true;
            }
        }

        false
    }
}

/// Result of matching an endpoint with a call.
#[derive(Debug, Clone)]
pub struct IntegrationMatch {
    /// The matched endpoint (provider)
    pub endpoint: DetectedHttpEndpoint,
    /// The matched call (consumer)
    pub call: DetectedHttpCall,
    /// Combined score (0.0 - 1.0)
    pub score: f32,
    /// URL similarity component
    pub url_score: f32,
    /// Schema similarity component
    pub schema_score: f32,
    /// Semantic similarity component
    pub semantic_score: f32,
}

impl IntegrationMatch {
    /// Check if this is a high-confidence match.
    #[must_use]
    pub fn is_high_confidence(&self) -> bool {
        self.score >= 0.9
    }

    /// Get a description of the match.
    #[must_use]
    pub fn description(&self) -> String {
        format!(
            "{} {} -> {} (score: {:.2}, url: {:.2}, schema: {:.2})",
            self.endpoint.method.as_str(),
            self.endpoint.path,
            self.call.url_pattern,
            self.score,
            self.url_score,
            self.schema_score
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use code_grapher_core::PydanticModelRef;

    fn create_matcher() -> IntegrationMatcher {
        IntegrationMatcher::new()
    }

    // ========================================================================
    // URL Similarity Tests
    // ========================================================================

    #[test]
    fn test_url_similarity_exact_match() {
        let matcher = create_matcher();

        assert!((matcher.url_similarity("/users", "/users") - 1.0).abs() < f32::EPSILON);
        assert!(
            (matcher.url_similarity("/api/v1/orders", "/api/v1/orders") - 1.0).abs() < f32::EPSILON
        );
        assert!((matcher.url_similarity("/", "/") - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_url_similarity_template_match() {
        let matcher = create_matcher();

        // {id} matches {param}
        assert!(
            (matcher.url_similarity("/users/{id}", "/users/{param}") - 1.0).abs() < f32::EPSILON
        );

        // {user_id} matches {param}
        assert!(
            (matcher.url_similarity("/users/{user_id}", "/users/{param}") - 1.0).abs()
                < f32::EPSILON
        );

        // Multiple templates
        assert!(
            (matcher.url_similarity(
                "/orders/{order_id}/items/{item_id}",
                "/orders/{param}/items/{param}"
            ) - 1.0)
                .abs()
                < f32::EPSILON
        );
    }

    #[test]
    fn test_url_similarity_partial_match() {
        let matcher = create_matcher();

        // One segment matches, one doesn't
        let score = matcher.url_similarity("/users/list", "/users/detail");
        assert!((score - 0.5).abs() < f32::EPSILON);

        // Two segments match, one doesn't
        let score = matcher.url_similarity("/api/v1/users", "/api/v1/orders");
        assert!((score - 2.0 / 3.0).abs() < 0.01);
    }

    #[test]
    fn test_url_similarity_no_match() {
        let matcher = create_matcher();

        // Completely different paths
        assert!((matcher.url_similarity("/users", "/orders") - 0.0).abs() < f32::EPSILON);

        // Different segment counts
        assert!((matcher.url_similarity("/users", "/users/123") - 0.0).abs() < f32::EPSILON);
        assert!((matcher.url_similarity("/api/v1/users", "/users") - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_url_similarity_trailing_slash() {
        let matcher = create_matcher();

        // Trailing slash should be normalized
        assert!((matcher.url_similarity("/users/", "/users") - 1.0).abs() < f32::EPSILON);
        assert!((matcher.url_similarity("/users", "/users/") - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_url_similarity_empty_paths() {
        let matcher = create_matcher();

        assert!((matcher.url_similarity("", "") - 1.0).abs() < f32::EPSILON);
        assert!((matcher.url_similarity("/", "") - 1.0).abs() < f32::EPSILON);
    }

    // ========================================================================
    // Schema Similarity Tests
    // ========================================================================

    #[test]
    fn test_schema_similarity_both_none() {
        let matcher = create_matcher();

        let score = matcher.schema_similarity(None, None);
        assert!((score - 0.5).abs() < f32::EPSILON);
    }

    #[test]
    fn test_schema_similarity_one_none() {
        let matcher = create_matcher();

        let schema = JsonSchema::new("User")
            .with_required_field("id", "int")
            .with_required_field("name", "str");

        let score = matcher.schema_similarity(Some(&schema), None);
        assert!((score - 0.3).abs() < f32::EPSILON);

        let score = matcher.schema_similarity(None, Some(&schema));
        assert!((score - 0.3).abs() < f32::EPSILON);
    }

    #[test]
    fn test_schema_similarity_identical() {
        let matcher = create_matcher();

        let schema1 = JsonSchema::new("UserCreate")
            .with_required_field("name", "str")
            .with_required_field("email", "str");

        let schema2 = JsonSchema::new("UserCreate")
            .with_required_field("name", "str")
            .with_required_field("email", "str");

        let score = matcher.schema_similarity(Some(&schema1), Some(&schema2));
        // Jaccard = 1.0, type bonus = 0.1
        assert!(score > 0.9);
    }

    #[test]
    fn test_schema_similarity_partial_overlap() {
        let matcher = create_matcher();

        let schema1 = JsonSchema::new("Schema1")
            .with_required_field("id", "int")
            .with_required_field("name", "str")
            .with_required_field("email", "str");

        let schema2 = JsonSchema::new("Schema2")
            .with_required_field("id", "int")
            .with_required_field("name", "str")
            .with_required_field("age", "int");

        let score = matcher.schema_similarity(Some(&schema1), Some(&schema2));
        // Intersection: {id, name} = 2, Union: {id, name, email, age} = 4
        // Jaccard = 0.5
        assert!(score >= 0.5);
        assert!(score < 0.7);
    }

    #[test]
    fn test_schema_similarity_no_overlap() {
        let matcher = create_matcher();

        let schema1 = JsonSchema::new("Schema1")
            .with_required_field("foo", "str")
            .with_required_field("bar", "int");

        let schema2 = JsonSchema::new("Schema2")
            .with_required_field("baz", "str")
            .with_required_field("qux", "int");

        let score = matcher.schema_similarity(Some(&schema1), Some(&schema2));
        // Jaccard = 0
        assert!((score - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_schema_similarity_empty_schemas() {
        let matcher = create_matcher();

        let schema1 = JsonSchema::new("Empty1");
        let schema2 = JsonSchema::new("Empty2");

        let score = matcher.schema_similarity(Some(&schema1), Some(&schema2));
        assert!((score - 0.5).abs() < f32::EPSILON);
    }

    // ========================================================================
    // Type Compatibility Tests
    // ========================================================================

    #[test]
    fn test_types_compatible_exact() {
        let matcher = create_matcher();

        assert!(matcher.types_compatible("str", "str"));
        assert!(matcher.types_compatible("int", "int"));
        assert!(matcher.types_compatible("bool", "bool"));
        assert!(matcher.types_compatible("UUID", "UUID"));
    }

    #[test]
    fn test_types_compatible_case_insensitive() {
        let matcher = create_matcher();

        assert!(matcher.types_compatible("str", "STR"));
        assert!(matcher.types_compatible("Int", "int"));
        assert!(matcher.types_compatible("BOOL", "bool"));
    }

    #[test]
    fn test_types_compatible_uuid_str() {
        let matcher = create_matcher();

        assert!(matcher.types_compatible("uuid", "str"));
        assert!(matcher.types_compatible("str", "uuid"));
        assert!(matcher.types_compatible("UUID", "str"));
        assert!(matcher.types_compatible("uuid4", "str"));
    }

    #[test]
    fn test_types_compatible_int_str() {
        let matcher = create_matcher();

        assert!(matcher.types_compatible("int", "str"));
        assert!(matcher.types_compatible("str", "int"));
        assert!(matcher.types_compatible("integer", "str"));
    }

    #[test]
    fn test_types_compatible_float_int() {
        let matcher = create_matcher();

        assert!(matcher.types_compatible("float", "int"));
        assert!(matcher.types_compatible("int", "float"));
        assert!(matcher.types_compatible("number", "int"));
        assert!(matcher.types_compatible("number", "float"));
    }

    #[test]
    fn test_types_incompatible() {
        let matcher = create_matcher();

        assert!(!matcher.types_compatible("str", "list"));
        assert!(!matcher.types_compatible("dict", "str"));
        assert!(!matcher.types_compatible("CustomType", "OtherType"));
    }

    // ========================================================================
    // End-to-End Matching Tests
    // ========================================================================

    fn create_endpoint(
        method: HttpMethod,
        path: &str,
        handler_name: &str,
        request_model: Option<JsonSchema>,
    ) -> DetectedHttpEndpoint {
        let mut endpoint = DetectedHttpEndpoint::new(
            method,
            path,
            uuid::Uuid::new_v4(),
            handler_name,
            "routes.py",
            10,
        );
        if let Some(schema) = request_model {
            endpoint.request_model = Some(PydanticModelRef::new(
                schema.name.clone(),
                "models".to_string(),
                schema,
            ));
        }
        endpoint
    }

    fn create_call(
        method: HttpMethod,
        url_pattern: &str,
        caller_name: &str,
        request_model: Option<JsonSchema>,
    ) -> DetectedHttpCall {
        let mut call = DetectedHttpCall::new(
            method,
            url_pattern,
            uuid::Uuid::new_v4(),
            caller_name,
            "client.py",
            20,
        );
        if let Some(schema) = request_model {
            call.request_model = Some(PydanticModelRef::new(
                schema.name.clone(),
                "models".to_string(),
                schema,
            ));
        }
        call
    }

    #[test]
    fn test_match_integrations_exact_match() {
        let matcher = IntegrationMatcher::new().with_threshold(0.5);

        let endpoints = vec![create_endpoint(
            HttpMethod::Post,
            "/users",
            "create_user",
            Some(
                JsonSchema::new("UserCreate")
                    .with_required_field("name", "str")
                    .with_required_field("email", "str"),
            ),
        )];

        let calls = vec![create_call(
            HttpMethod::Post,
            "/users",
            "send_user",
            Some(
                JsonSchema::new("UserCreate")
                    .with_required_field("name", "str")
                    .with_required_field("email", "str"),
            ),
        )];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert_eq!(matches.len(), 1);

        let m = &matches[0];
        assert!(m.score > 0.8);
        assert!((m.url_score - 1.0).abs() < f32::EPSILON);
        assert!(m.schema_score > 0.9);
    }

    #[test]
    fn test_match_integrations_method_mismatch() {
        let matcher = IntegrationMatcher::new().with_threshold(0.0);

        let endpoints = vec![create_endpoint(
            HttpMethod::Post,
            "/users",
            "create_user",
            None,
        )];

        let calls = vec![create_call(HttpMethod::Get, "/users", "get_users", None)];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert!(matches.is_empty());
    }

    #[test]
    fn test_match_integrations_threshold_filter() {
        let matcher = IntegrationMatcher::new().with_threshold(0.9);

        let endpoints = vec![create_endpoint(
            HttpMethod::Get,
            "/users/list",
            "list_users",
            None,
        )];

        let calls = vec![create_call(
            HttpMethod::Get,
            "/users/detail",
            "get_user_detail",
            None,
        )];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        // URL similarity is 0.5 (1/2 segments match), below 0.9 threshold
        assert!(matches.is_empty());
    }

    #[test]
    fn test_match_integrations_template_matching() {
        let matcher = IntegrationMatcher::new().with_threshold(0.5);

        let endpoints = vec![create_endpoint(
            HttpMethod::Get,
            "/users/{user_id}",
            "get_user",
            None,
        )];

        let calls = vec![create_call(
            HttpMethod::Get,
            "/users/{param}",
            "fetch_user",
            None,
        )];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert_eq!(matches.len(), 1);
        assert!((matches[0].url_score - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_match_integrations_multiple() {
        let matcher = IntegrationMatcher::new().with_threshold(0.5);

        let endpoints = vec![
            create_endpoint(HttpMethod::Get, "/users", "list_users", None),
            create_endpoint(HttpMethod::Post, "/users", "create_user", None),
            create_endpoint(HttpMethod::Get, "/orders", "list_orders", None),
        ];

        let calls = vec![
            create_call(HttpMethod::Get, "/users", "fetch_users", None),
            create_call(HttpMethod::Post, "/users", "send_user", None),
        ];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        // Should match: GET /users -> GET /users, POST /users -> POST /users
        assert_eq!(matches.len(), 2);

        // Sorted by score descending
        assert!(matches[0].score >= matches[1].score);
    }

    #[test]
    fn test_match_integrations_no_matches() {
        let matcher = IntegrationMatcher::new().with_threshold(0.75);

        let endpoints = vec![create_endpoint(
            HttpMethod::Get,
            "/users",
            "list_users",
            None,
        )];

        let calls = vec![create_call(
            HttpMethod::Get,
            "/orders",
            "fetch_orders",
            None,
        )];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert!(matches.is_empty());
    }

    // ========================================================================
    // Integration Match Methods Tests
    // ========================================================================

    #[test]
    fn test_integration_match_is_high_confidence() {
        let matcher = IntegrationMatcher::new().with_threshold(0.0);

        let endpoints = vec![create_endpoint(
            HttpMethod::Get,
            "/users",
            "list_users",
            Some(
                JsonSchema::new("User")
                    .with_required_field("id", "int")
                    .with_required_field("name", "str"),
            ),
        )];

        let calls = vec![create_call(
            HttpMethod::Get,
            "/users",
            "fetch_users",
            Some(
                JsonSchema::new("User")
                    .with_required_field("id", "int")
                    .with_required_field("name", "str"),
            ),
        )];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert_eq!(matches.len(), 1);
        assert!(matches[0].is_high_confidence());
    }

    #[test]
    fn test_integration_match_description() {
        let matcher = IntegrationMatcher::new().with_threshold(0.0);

        let endpoints = vec![create_endpoint(
            HttpMethod::Post,
            "/orders",
            "create_order",
            None,
        )];

        let calls = vec![create_call(HttpMethod::Post, "/orders", "send_order", None)];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert_eq!(matches.len(), 1);

        let description = matches[0].description();
        assert!(description.contains("POST"));
        assert!(description.contains("/orders"));
        assert!(description.contains("score:"));
    }

    // ========================================================================
    // Custom Weights Tests
    // ========================================================================

    #[test]
    fn test_custom_weights() {
        // URL-only matching
        let matcher = IntegrationMatcher::with_weights(1.0, 0.0, 0.0).with_threshold(0.5);

        let endpoints = vec![create_endpoint(
            HttpMethod::Get,
            "/users",
            "list_users",
            None,
        )];

        let calls = vec![create_call(HttpMethod::Get, "/users", "fetch_users", None)];

        let matches = matcher.match_integrations(&endpoints, &calls, None);
        assert_eq!(matches.len(), 1);
        assert!((matches[0].score - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_compute_similarity_direct() {
        let matcher = create_matcher();

        let schema = JsonSchema::new("User")
            .with_required_field("id", "int")
            .with_required_field("name", "str");

        // Same method and path with schema
        let score = matcher.compute_similarity(
            HttpMethod::Get,
            "/users",
            Some(&schema),
            HttpMethod::Get,
            "/users",
            Some(&schema),
        );
        assert!(score > 0.9);

        // Different methods
        let score = matcher.compute_similarity(
            HttpMethod::Get,
            "/users",
            None,
            HttpMethod::Post,
            "/users",
            None,
        );
        assert!((score - 0.0).abs() < f32::EPSILON);
    }
}
