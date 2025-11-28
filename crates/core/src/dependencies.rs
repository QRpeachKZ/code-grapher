use serde::{Deserialize, Serialize};

/// How a dependency is used in code
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum UsageType {
    /// Direct function/method call: `requests.get()`
    DirectCall,
    /// Type annotation: `param: np.ndarray`
    TypeAnnotation,
    /// Decorator: `@dataclass`
    Decorator,
    /// Inheritance: `class Foo(BaseModel)`
    Inheritance,
    /// Context manager: `with open() as f`
    ContextManager,
    /// Attribute access: `os.path.join`
    AttributeAccess,
    /// Import only (used in re-exports)
    ImportOnly,
}

/// Information about a single dependency usage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DependencyUsage {
    /// Library/package name (e.g., "requests", "numpy")
    pub library: String,

    /// Specific import path (e.g., "requests.Session", "numpy.ndarray")
    pub import_path: String,

    /// Alias used in code (e.g., "np" for numpy)
    pub alias: Option<String>,

    /// How this dependency is used
    pub usage_type: UsageType,

    /// Line number where used
    pub line: usize,

    /// Whether this is from standard library
    pub is_stdlib: bool,
}

/// Aggregated dependency information for a symbol
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DependencyInfo {
    /// Library name (normalized)
    pub library: String,

    /// Version constraint from requirements/Cargo.toml (if found)
    pub version: Option<String>,

    /// All import paths used from this library
    pub imports: Vec<String>,

    /// All usage types
    pub usage_types: Vec<UsageType>,

    /// Documentation URL (heuristic)
    pub doc_url: Option<String>,

    /// PyPI/crates.io URL
    pub package_url: Option<String>,

    /// Context7 library ID (if known)
    pub context7_id: Option<String>,
}

impl DependencyInfo {
    /// Generate documentation URL heuristically
    #[must_use]
    pub fn infer_doc_url(library: &str, language: &str) -> Option<String> {
        match language {
            "python" => {
                // Check for common patterns
                match library {
                    "requests" => Some("https://requests.readthedocs.io/".into()),
                    "numpy" | "np" => Some("https://numpy.org/doc/stable/".into()),
                    "pandas" | "pd" => Some("https://pandas.pydata.org/docs/".into()),
                    "pydantic" => Some("https://docs.pydantic.dev/".into()),
                    "fastapi" => Some("https://fastapi.tiangolo.com/".into()),
                    "sqlalchemy" => Some("https://docs.sqlalchemy.org/".into()),
                    "pytest" => Some("https://docs.pytest.org/".into()),
                    "torch" | "pytorch" => Some("https://pytorch.org/docs/".into()),
                    "tensorflow" | "tf" => Some("https://www.tensorflow.org/api_docs/".into()),
                    _ => Some(format!("https://pypi.org/project/{library}/")),
                }
            }
            "rust" => {
                Some(format!("https://docs.rs/{library}/latest/"))
            }
            _ => None,
        }
    }

    /// Generate Context7 library ID
    #[must_use]
    pub fn infer_context7_id(library: &str, language: &str) -> Option<String> {
        // Context7 uses format like "/org/project"
        // This is a heuristic - actual IDs should come from Context7 API
        match language {
            "python" => Some(format!("/pypi/{library}")),
            "rust" => Some(format!("/crates/{library}")),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infer_python_doc_urls() {
        assert_eq!(
            DependencyInfo::infer_doc_url("requests", "python"),
            Some("https://requests.readthedocs.io/".into())
        );
        assert_eq!(
            DependencyInfo::infer_doc_url("numpy", "python"),
            Some("https://numpy.org/doc/stable/".into())
        );
        assert_eq!(
            DependencyInfo::infer_doc_url("fastapi", "python"),
            Some("https://fastapi.tiangolo.com/".into())
        );
        assert_eq!(
            DependencyInfo::infer_doc_url("unknown-lib", "python"),
            Some("https://pypi.org/project/unknown-lib/".into())
        );
    }

    #[test]
    fn test_infer_rust_doc_urls() {
        assert_eq!(
            DependencyInfo::infer_doc_url("tokio", "rust"),
            Some("https://docs.rs/tokio/latest/".into())
        );
        assert_eq!(
            DependencyInfo::infer_doc_url("serde", "rust"),
            Some("https://docs.rs/serde/latest/".into())
        );
    }

    #[test]
    fn test_infer_context7_ids() {
        assert_eq!(
            DependencyInfo::infer_context7_id("requests", "python"),
            Some("/pypi/requests".into())
        );
        assert_eq!(
            DependencyInfo::infer_context7_id("tokio", "rust"),
            Some("/crates/tokio".into())
        );
    }
}
