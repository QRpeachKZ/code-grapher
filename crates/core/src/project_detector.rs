//! Project type detection from configuration files.
//!
//! Detects project type (Python, Rust, TypeScript) and extracts metadata
//! from configuration files like pyproject.toml, Cargo.toml, package.json.

use crate::entities::{ProjectNodeInfo, ProjectType};
use std::fs;
use std::path::{Path, PathBuf};

/// Result of project detection.
#[derive(Debug, Clone)]
pub struct DetectionResult {
    /// Detected project type
    pub project_type: ProjectType,
    /// Project name from config
    pub name: Option<String>,
    /// Version from config
    pub version: Option<String>,
    /// Description from config
    pub description: Option<String>,
    /// Detected framework
    pub framework: Option<String>,
    /// Entry points
    pub entry_points: Vec<PathBuf>,
    /// Primary language
    pub language: String,
}

impl Default for DetectionResult {
    fn default() -> Self {
        Self {
            project_type: ProjectType::Unknown,
            name: None,
            version: None,
            description: None,
            framework: None,
            entry_points: Vec::new(),
            language: String::from("unknown"),
        }
    }
}

/// Detect project type and metadata from a directory.
///
/// Checks for configuration files in the following order:
/// 1. Cargo.toml (Rust)
/// 2. pyproject.toml, setup.py, requirements.txt (Python)
/// 3. package.json (TypeScript/JavaScript)
///
/// # Arguments
/// * `root` - Path to the project root directory
///
/// # Returns
/// `DetectionResult` with project type and metadata
#[must_use]
pub fn detect_project(root: &Path) -> DetectionResult {
    // Try Rust first (Cargo.toml is definitive)
    if let Some(result) = detect_rust(root) {
        return result;
    }

    // Try Python
    if let Some(result) = detect_python(root) {
        return result;
    }

    // Try TypeScript/JavaScript
    if let Some(result) = detect_typescript(root) {
        return result;
    }

    // Unknown project type
    DetectionResult {
        name: root.file_name().and_then(|s| s.to_str()).map(String::from),
        ..Default::default()
    }
}

/// Create a `ProjectNodeInfo` from detection result.
#[must_use]
pub fn create_project_node_info(root: &Path, result: &DetectionResult) -> ProjectNodeInfo {
    ProjectNodeInfo {
        name: result.name.clone().unwrap_or_else(|| {
            root.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        }),
        root_path: root.to_path_buf(),
        project_type: result.project_type.clone(),
        language: result.language.clone(),
        version: result.version.clone(),
        description: result.description.clone(),
        entry_points: result.entry_points.clone(),
        framework: result.framework.clone(),
    }
}

/// Detect Rust project from Cargo.toml.
fn detect_rust(root: &Path) -> Option<DetectionResult> {
    let cargo_toml = root.join("Cargo.toml");
    if !cargo_toml.exists() {
        return None;
    }

    let content = fs::read_to_string(&cargo_toml).ok()?;

    // Parse basic fields using simple string matching
    // (avoiding toml crate dependency for now)
    let name = extract_toml_string(&content, "name");
    let version = extract_toml_string(&content, "version");
    let description = extract_toml_string(&content, "description");

    // Detect workspace
    let is_workspace = content.contains("[workspace]");

    // Detect lib/bin
    let has_lib = root.join("src/lib.rs").exists();
    let has_bin = root.join("src/main.rs").exists() || root.join("src/bin").exists();

    // Detect framework from dependencies
    let framework = detect_rust_framework(&content);

    // Find entry points
    let mut entry_points = Vec::new();
    if root.join("src/main.rs").exists() {
        entry_points.push(PathBuf::from("src/main.rs"));
    }
    if root.join("src/lib.rs").exists() {
        entry_points.push(PathBuf::from("src/lib.rs"));
    }

    Some(DetectionResult {
        project_type: ProjectType::Rust {
            is_workspace,
            has_lib,
            has_bin,
        },
        name,
        version,
        description,
        framework,
        entry_points,
        language: String::from("rust"),
    })
}

/// Detect Python project from pyproject.toml, setup.py, or requirements.txt.
fn detect_python(root: &Path) -> Option<DetectionResult> {
    let pyproject = root.join("pyproject.toml");
    let setup_py = root.join("setup.py");
    let requirements = root.join("requirements.txt");

    let has_pyproject = pyproject.exists();
    let has_setup_py = setup_py.exists();
    let has_requirements = requirements.exists();

    if !has_pyproject && !has_setup_py && !has_requirements {
        return None;
    }

    let mut name = None;
    let mut version = None;
    let mut description = None;
    let mut framework = None;

    // Parse pyproject.toml if available
    if has_pyproject {
        if let Ok(content) = fs::read_to_string(&pyproject) {
            name = extract_toml_string(&content, "name");
            version = extract_toml_string(&content, "version");
            description = extract_toml_string(&content, "description");
            framework = detect_python_framework(&content);
        }
    }

    // Fallback: detect framework from requirements.txt
    if framework.is_none() && has_requirements {
        if let Ok(content) = fs::read_to_string(&requirements) {
            framework = detect_python_framework(&content);
        }
    }

    // Find entry points
    let mut entry_points = Vec::new();
    if root.join("main.py").exists() {
        entry_points.push(PathBuf::from("main.py"));
    }
    if root.join("app.py").exists() {
        entry_points.push(PathBuf::from("app.py"));
    }
    if root.join("src/main.py").exists() {
        entry_points.push(PathBuf::from("src/main.py"));
    }

    Some(DetectionResult {
        project_type: ProjectType::Python {
            has_pyproject,
            has_requirements,
            has_setup_py,
        },
        name,
        version,
        description,
        framework,
        entry_points,
        language: String::from("python"),
    })
}

/// Detect TypeScript/JavaScript project from package.json.
fn detect_typescript(root: &Path) -> Option<DetectionResult> {
    let package_json = root.join("package.json");
    if !package_json.exists() {
        return None;
    }

    let content = fs::read_to_string(&package_json).ok()?;

    // Parse JSON fields
    let name = extract_json_string(&content, "name");
    let version = extract_json_string(&content, "version");
    let description = extract_json_string(&content, "description");

    // Detect monorepo
    let is_monorepo = root.join("packages").exists()
        || root.join("apps").exists()
        || content.contains("\"workspaces\"");

    // Detect framework
    let framework = detect_js_framework(&content);

    // Find entry points
    let mut entry_points = Vec::new();
    if root.join("src/index.ts").exists() {
        entry_points.push(PathBuf::from("src/index.ts"));
    } else if root.join("src/index.js").exists() {
        entry_points.push(PathBuf::from("src/index.js"));
    }
    if root.join("index.ts").exists() {
        entry_points.push(PathBuf::from("index.ts"));
    }

    Some(DetectionResult {
        project_type: ProjectType::TypeScript {
            has_package_json: true,
            is_monorepo,
        },
        name,
        version,
        description,
        framework,
        entry_points,
        language: String::from("typescript"),
    })
}

/// Detect Rust framework from Cargo.toml dependencies.
fn detect_rust_framework(content: &str) -> Option<String> {
    let frameworks = [
        ("actix-web", "Actix"),
        ("axum", "Axum"),
        ("rocket", "Rocket"),
        ("warp", "Warp"),
        ("tide", "Tide"),
        ("tokio", "Tokio"),
        ("tauri", "Tauri"),
        ("bevy", "Bevy"),
        ("yew", "Yew"),
        ("leptos", "Leptos"),
        ("dioxus", "Dioxus"),
    ];

    for (dep, name) in frameworks {
        if content.contains(dep) {
            return Some(name.to_string());
        }
    }
    None
}

/// Detect Python framework from dependencies.
fn detect_python_framework(content: &str) -> Option<String> {
    let content_lower = content.to_lowercase();
    let frameworks = [
        ("fastapi", "FastAPI"),
        ("django", "Django"),
        ("flask", "Flask"),
        ("starlette", "Starlette"),
        ("tornado", "Tornado"),
        ("aiohttp", "aiohttp"),
        ("pyramid", "Pyramid"),
        ("sanic", "Sanic"),
        ("streamlit", "Streamlit"),
        ("gradio", "Gradio"),
    ];

    for (dep, name) in frameworks {
        if content_lower.contains(dep) {
            return Some(name.to_string());
        }
    }
    None
}

/// Detect JavaScript/TypeScript framework from package.json.
fn detect_js_framework(content: &str) -> Option<String> {
    let frameworks = [
        ("next", "Next.js"),
        ("nuxt", "Nuxt"),
        ("react", "React"),
        ("vue", "Vue"),
        ("angular", "Angular"),
        ("svelte", "Svelte"),
        ("express", "Express"),
        ("fastify", "Fastify"),
        ("nestjs", "NestJS"),
        ("@nestjs", "NestJS"),
        ("hono", "Hono"),
        ("electron", "Electron"),
    ];

    for (dep, name) in frameworks {
        if content.contains(dep) {
            return Some(name.to_string());
        }
    }
    None
}

/// Extract a string value from TOML content.
/// Simple regex-free parsing for basic cases.
fn extract_toml_string(content: &str, key: &str) -> Option<String> {
    // Look for: key = "value" or key = 'value'
    let pattern = format!("{} = ", key);

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with(&pattern) {
            let value_part = trimmed.strip_prefix(&pattern)?;
            // Handle quoted strings
            if let Some(s) = value_part.strip_prefix('"') {
                return s.strip_suffix('"').map(String::from);
            }
            if let Some(s) = value_part.strip_prefix('\'') {
                return s.strip_suffix('\'').map(String::from);
            }
        }
    }
    None
}

/// Extract a string value from JSON content.
/// Simple parsing for basic cases.
fn extract_json_string(content: &str, key: &str) -> Option<String> {
    // Look for: "key": "value"
    let pattern = format!("\"{}\":", key);

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.contains(&pattern) {
            // Find the value after the key
            if let Some(idx) = trimmed.find(&pattern) {
                let after_key = &trimmed[idx + pattern.len()..];
                let after_key = after_key.trim();

                // Extract quoted string
                if let Some(s) = after_key.strip_prefix('"') {
                    // Find closing quote
                    if let Some(end_idx) = s.find('"') {
                        return Some(s[..end_idx].to_string());
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn create_temp_project() -> TempDir {
        TempDir::new().expect("Failed to create temp dir")
    }

    #[test]
    fn test_detect_rust_project() {
        let temp = create_temp_project();
        let root = temp.path();

        // Create Cargo.toml
        fs::write(
            root.join("Cargo.toml"),
            r#"
[package]
name = "my-rust-project"
version = "0.1.0"
description = "A test project"

[dependencies]
axum = "0.7"
"#,
        )
        .unwrap();

        // Create src/main.rs
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("src/main.rs"), "fn main() {}").unwrap();

        let result = detect_project(root);

        assert!(matches!(result.project_type, ProjectType::Rust { .. }));
        assert_eq!(result.name, Some("my-rust-project".to_string()));
        assert_eq!(result.version, Some("0.1.0".to_string()));
        assert_eq!(result.framework, Some("Axum".to_string()));
        assert_eq!(result.language, "rust");
    }

    #[test]
    fn test_detect_python_project() {
        let temp = create_temp_project();
        let root = temp.path();

        // Create pyproject.toml
        fs::write(
            root.join("pyproject.toml"),
            r#"
[project]
name = "my-python-project"
version = "1.0.0"
description = "A Python project"

[project.dependencies]
fastapi = "^0.100"
"#,
        )
        .unwrap();

        let result = detect_project(root);

        assert!(matches!(result.project_type, ProjectType::Python { .. }));
        assert_eq!(result.name, Some("my-python-project".to_string()));
        assert_eq!(result.framework, Some("FastAPI".to_string()));
        assert_eq!(result.language, "python");
    }

    #[test]
    fn test_detect_typescript_project() {
        let temp = create_temp_project();
        let root = temp.path();

        // Create package.json
        fs::write(
            root.join("package.json"),
            r#"{
  "name": "my-ts-project",
  "version": "2.0.0",
  "description": "A TypeScript project",
  "dependencies": {
    "next": "^14.0.0"
  }
}"#,
        )
        .unwrap();

        let result = detect_project(root);

        assert!(matches!(
            result.project_type,
            ProjectType::TypeScript { .. }
        ));
        assert_eq!(result.name, Some("my-ts-project".to_string()));
        assert_eq!(result.version, Some("2.0.0".to_string()));
        assert_eq!(result.framework, Some("Next.js".to_string()));
        assert_eq!(result.language, "typescript");
    }

    #[test]
    fn test_detect_unknown_project() {
        let temp = create_temp_project();
        let root = temp.path();

        let result = detect_project(root);

        assert!(matches!(result.project_type, ProjectType::Unknown));
    }

    #[test]
    fn test_extract_toml_string() {
        let content = r#"
[package]
name = "test-project"
version = "1.0.0"
"#;

        assert_eq!(
            extract_toml_string(content, "name"),
            Some("test-project".to_string())
        );
        assert_eq!(
            extract_toml_string(content, "version"),
            Some("1.0.0".to_string())
        );
        assert_eq!(extract_toml_string(content, "missing"), None);
    }

    #[test]
    fn test_extract_json_string() {
        let content = r#"{"name": "test", "version": "1.0"}"#;

        assert_eq!(
            extract_json_string(content, "name"),
            Some("test".to_string())
        );
        assert_eq!(
            extract_json_string(content, "version"),
            Some("1.0".to_string())
        );
        assert_eq!(extract_json_string(content, "missing"), None);
    }

    #[test]
    fn test_create_project_node_info() {
        let root = Path::new("/test/project");
        let result = DetectionResult {
            project_type: ProjectType::Rust {
                is_workspace: false,
                has_lib: true,
                has_bin: true,
            },
            name: Some("my-project".to_string()),
            version: Some("1.0.0".to_string()),
            description: Some("A test".to_string()),
            framework: Some("Axum".to_string()),
            entry_points: vec![PathBuf::from("src/main.rs")],
            language: String::from("rust"),
        };

        let info = create_project_node_info(root, &result);

        assert_eq!(info.name, "my-project");
        assert_eq!(info.version, Some("1.0.0".to_string()));
        assert_eq!(info.framework, Some("Axum".to_string()));
    }
}
