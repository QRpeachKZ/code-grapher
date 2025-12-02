//! Cross-project reference parsing from docstrings.
//!
//! Parses annotations like `[project-name]` or
//! `Integrates with: [user-service] via HTTP GET /api/users`
//! from docstrings to create cross-project edges.

use crate::entities::{IntegrationType, ProjectReference};
use lazy_static::lazy_static;
use regex::Regex;

lazy_static! {
    /// Pattern for simple project reference: `[project-name]`
    static ref SIMPLE_REF: Regex = Regex::new(r"\[([a-zA-Z0-9_-]+)\]").unwrap();

    /// Pattern for integration annotation:
    /// `Integrates with: [project] via HTTP GET /endpoint`
    /// `Depends on: [project] via gRPC service.Method`
    /// `Uses: [project] via Kafka topic-name`
    static ref INTEGRATION_REF: Regex = Regex::new(
        r"(?i)(?:Integrates\s+with|Depends\s+on|Uses|Calls|Connects\s+to):\s*\[([a-zA-Z0-9_-]+)\](?:\s+via\s+(.+))?"
    ).unwrap();

    /// Pattern for HTTP integration: `HTTP GET /api/users`
    static ref HTTP_PATTERN: Regex = Regex::new(
        r"(?i)HTTP\s+(GET|POST|PUT|DELETE|PATCH|HEAD|OPTIONS)\s+(/\S+)"
    ).unwrap();

    /// Pattern for gRPC integration: `gRPC ServiceName.MethodName`
    static ref GRPC_PATTERN: Regex = Regex::new(
        r"(?i)gRPC\s+(\w+)\.(\w+)"
    ).unwrap();

    /// Pattern for message queue: `Kafka topic-name` or `RabbitMQ queue-name`
    static ref MQ_PATTERN: Regex = Regex::new(
        r"(?i)(Kafka|RabbitMQ|SQS|Redis\s*Pub/?Sub)\s+(\S+)"
    ).unwrap();

    /// Pattern for database: `PostgreSQL` or `MongoDB` or `Redis`
    static ref DB_PATTERN: Regex = Regex::new(
        r"(?i)(PostgreSQL|Postgres|MySQL|MongoDB|Redis|SQLite|DynamoDB)"
    ).unwrap();
}

/// Parse cross-project references from a docstring.
///
/// Supports two formats:
/// 1. Simple: `[project-name]` - creates Generic integration
/// 2. Annotated: `Integrates with: [project] via HTTP GET /api/users`
///
/// # Arguments
/// * `docstring` - The docstring text to parse
///
/// # Returns
/// Vector of parsed `ProjectReference`
#[must_use]
pub fn parse_project_references(docstring: &str) -> Vec<ProjectReference> {
    let mut refs = Vec::new();
    let mut seen_projects = std::collections::HashSet::new();

    // First, try to find annotated references (more specific)
    for (line_num, line) in docstring.lines().enumerate() {
        if let Some(caps) = INTEGRATION_REF.captures(line) {
            let project_name = caps.get(1).map_or("", |m| m.as_str()).to_string();

            if seen_projects.insert(project_name.clone()) {
                let via_text = caps.get(2).map(|m| m.as_str());
                let integration_type = parse_integration_type(via_text);

                refs.push(ProjectReference {
                    project_name,
                    integration_type,
                    raw_annotation: line.trim().to_string(),
                    line: line_num + 1,
                });
            }
        }
    }

    // Then, find simple references not already captured
    for (line_num, line) in docstring.lines().enumerate() {
        // Skip lines that were already captured by integration pattern
        if INTEGRATION_REF.is_match(line) {
            continue;
        }

        for caps in SIMPLE_REF.captures_iter(line) {
            let project_name = caps.get(1).map_or("", |m| m.as_str()).to_string();

            // Skip common false positives
            if is_false_positive(&project_name) {
                continue;
            }

            if seen_projects.insert(project_name.clone()) {
                refs.push(ProjectReference {
                    project_name,
                    integration_type: IntegrationType::Generic,
                    raw_annotation: line.trim().to_string(),
                    line: line_num + 1,
                });
            }
        }
    }

    refs
}

/// Parse integration type from "via ..." text.
fn parse_integration_type(via_text: Option<&str>) -> IntegrationType {
    let Some(text) = via_text else {
        return IntegrationType::Generic;
    };

    // Try HTTP
    if let Some(caps) = HTTP_PATTERN.captures(text) {
        return IntegrationType::Http {
            method: caps.get(1).map(|m| m.as_str().to_uppercase()),
            endpoint: caps.get(2).map(|m| m.as_str().to_string()),
        };
    }

    // Try gRPC
    if let Some(caps) = GRPC_PATTERN.captures(text) {
        return IntegrationType::Grpc {
            service: caps.get(1).map(|m| m.as_str().to_string()),
            method: caps.get(2).map(|m| m.as_str().to_string()),
        };
    }

    // Try message queue
    if let Some(caps) = MQ_PATTERN.captures(text) {
        return IntegrationType::MessageQueue {
            queue_type: caps.get(1).map(|m| m.as_str().to_lowercase()),
            topic: caps.get(2).map(|m| m.as_str().to_string()),
        };
    }

    // Try database
    if let Some(caps) = DB_PATTERN.captures(text) {
        return IntegrationType::Database {
            db_type: caps.get(1).map(|m| m.as_str().to_lowercase()),
        };
    }

    // Check for "library" or "import"
    let text_lower = text.to_lowercase();
    if text_lower.contains("library")
        || text_lower.contains("import")
        || text_lower.contains("package")
    {
        return IntegrationType::Library;
    }

    IntegrationType::Generic
}

/// Check if a bracketed name is likely a false positive.
fn is_false_positive(name: &str) -> bool {
    let lower = name.to_lowercase();

    // Common documentation patterns that aren't project references
    let false_positives = [
        "note",
        "warning",
        "deprecated",
        "todo",
        "fixme",
        "hack",
        "xxx",
        "bug",
        "see",
        "link",
        "ref",
        "example",
        "param",
        "return",
        "returns",
        "raises",
        "throws",
        "type",
        "args",
        "kwargs",
        "optional",
        "required",
        "default",
    ];

    false_positives.contains(&lower.as_str())
}

/// Extract all unique project names referenced in a docstring.
#[must_use]
pub fn extract_project_names(docstring: &str) -> Vec<String> {
    parse_project_references(docstring)
        .into_iter()
        .map(|r| r.project_name)
        .collect()
}

/// Check if a docstring contains any cross-project references.
#[must_use]
pub fn has_project_references(docstring: &str) -> bool {
    // Quick check without full parsing
    if !docstring.contains('[') {
        return false;
    }

    !parse_project_references(docstring).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_reference() {
        let doc = "This function calls [user-service] to get user data.";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].project_name, "user-service");
        assert!(matches!(refs[0].integration_type, IntegrationType::Generic));
    }

    #[test]
    fn test_http_integration() {
        let doc = "Integrates with: [order-service] via HTTP GET /api/orders";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].project_name, "order-service");

        match &refs[0].integration_type {
            IntegrationType::Http { method, endpoint } => {
                assert_eq!(method, &Some("GET".to_string()));
                assert_eq!(endpoint, &Some("/api/orders".to_string()));
            }
            _ => panic!("Expected HTTP integration type"),
        }
    }

    #[test]
    fn test_grpc_integration() {
        let doc = "Depends on: [auth-service] via gRPC AuthService.ValidateToken";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].project_name, "auth-service");

        match &refs[0].integration_type {
            IntegrationType::Grpc { service, method } => {
                assert_eq!(service, &Some("AuthService".to_string()));
                assert_eq!(method, &Some("ValidateToken".to_string()));
            }
            _ => panic!("Expected gRPC integration type"),
        }
    }

    #[test]
    fn test_kafka_integration() {
        let doc = "Uses: [notification-service] via Kafka user-events";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].project_name, "notification-service");

        match &refs[0].integration_type {
            IntegrationType::MessageQueue { queue_type, topic } => {
                assert_eq!(queue_type, &Some("kafka".to_string()));
                assert_eq!(topic, &Some("user-events".to_string()));
            }
            _ => panic!("Expected MessageQueue integration type"),
        }
    }

    #[test]
    fn test_database_integration() {
        let doc = "Calls: [user-db] via PostgreSQL";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        match &refs[0].integration_type {
            IntegrationType::Database { db_type } => {
                assert_eq!(db_type, &Some("postgresql".to_string()));
            }
            _ => panic!("Expected Database integration type"),
        }
    }

    #[test]
    fn test_multiple_references() {
        let doc = r#"
            This function orchestrates several services:
            - Integrates with: [user-service] via HTTP GET /api/users
            - Uses: [cache-service] via Redis PubSub events
            - Also connects to [legacy-system]
        "#;
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 3);

        let names: Vec<_> = refs.iter().map(|r| r.project_name.as_str()).collect();
        assert!(names.contains(&"user-service"));
        assert!(names.contains(&"cache-service"));
        assert!(names.contains(&"legacy-system"));
    }

    #[test]
    fn test_false_positives_filtered() {
        let doc = r#"
            [Note]: This is important.
            [TODO]: Fix this later.
            See [example] for usage.
            This calls [real-service].
        "#;
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].project_name, "real-service");
    }

    #[test]
    fn test_duplicate_references() {
        let doc = r#"
            First call to [user-service].
            Second call to [user-service].
        "#;
        let refs = parse_project_references(doc);

        // Should deduplicate
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].project_name, "user-service");
    }

    #[test]
    fn test_no_references() {
        let doc = "This is a simple function with no external dependencies.";
        let refs = parse_project_references(doc);
        assert!(refs.is_empty());
    }

    #[test]
    fn test_has_project_references() {
        assert!(has_project_references("Uses [user-service]"));
        assert!(!has_project_references("No references here"));
        assert!(!has_project_references("[Note]: This is filtered"));
    }

    #[test]
    fn test_extract_project_names() {
        let doc = "Integrates with: [service-a] via HTTP GET /api\nAlso uses [service-b]";
        let names = extract_project_names(doc);

        assert_eq!(names.len(), 2);
        assert!(names.contains(&"service-a".to_string()));
        assert!(names.contains(&"service-b".to_string()));
    }

    #[test]
    fn test_line_numbers() {
        let doc = "Line 1\n[service-a] on line 2\nLine 3\n[service-b] on line 4";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 2);
        assert_eq!(refs[0].line, 2);
        assert_eq!(refs[1].line, 4);
    }

    #[test]
    fn test_library_integration() {
        let doc = "Depends on: [utils-lib] via library import";
        let refs = parse_project_references(doc);

        assert_eq!(refs.len(), 1);
        assert!(matches!(refs[0].integration_type, IntegrationType::Library));
    }
}
