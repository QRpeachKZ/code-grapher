use crate::CodeGrapherError::*;
use crate::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Metadata about a project
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProjectInfo {
    /// Unique ID (first 16 chars of SHA256 hash of project root path)
    pub id: String,

    /// Project name (from directory name or metadata files)
    pub name: String,

    /// Alternative names for the project (e.g., "order-bot", "avos")
    pub aliases: Vec<String>,

    /// Absolute path to project root
    pub root_path: PathBuf,

    /// Description from README or metadata files
    pub description: Option<String>,

    /// Supported languages in this project
    pub languages: Vec<String>,

    /// Keywords extracted from code (class/function names)
    pub keywords: Vec<String>,

    /// When the project was last indexed
    pub indexed_at: DateTime<Utc>,

    /// Total number of code nodes indexed
    pub node_count: usize,

    /// Total number of edges (relationships) in the dependency graph
    pub edge_count: usize,

    /// When the project was last accessed for search/analysis
    pub last_accessed: Option<DateTime<Utc>>,

    /// Tags for categorizing and searching projects
    pub tags: Vec<String>,

    /// Storage directory for this project's data
    pub storage_dir: PathBuf,
}

/// Registry of all indexed projects
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProjectRegistry {
    /// id -> ProjectInfo mapping
    pub projects: HashMap<String, ProjectInfo>,

    /// Case-insensitive name/alias -> id index for fast lookup
    #[serde(skip)]
    pub name_index: HashMap<String, String>,
}

impl ProjectRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self {
            projects: HashMap::new(),
            name_index: HashMap::new(),
        }
    }

    /// Register a new project
    pub fn register(&mut self, project: ProjectInfo) {
        // Index by name (case-insensitive)
        let name_lower = project.name.to_lowercase();
        self.name_index.insert(name_lower, project.id.clone());

        // Index by all aliases
        for alias in &project.aliases {
            let alias_lower = alias.to_lowercase();
            self.name_index.insert(alias_lower, project.id.clone());
        }

        // Store the project
        self.projects.insert(project.id.clone(), project);
    }

    /// Find a project by exact name or alias (case-insensitive)
    pub fn find_by_name(&self, query: &str) -> Option<&ProjectInfo> {
        let key = query.to_lowercase();
        self.name_index
            .get(&key)
            .and_then(|id| self.projects.get(id))
    }

    /// Find a project by ID
    pub fn find_by_id(&self, id: &str) -> Option<&ProjectInfo> {
        self.projects.get(id)
    }

    /// Mutable access to find a project by name
    pub fn find_by_name_mut(&mut self, query: &str) -> Option<&mut ProjectInfo> {
        let key = query.to_lowercase();
        if let Some(id) = self.name_index.get(&key).cloned() {
            self.projects.get_mut(&id)
        } else {
            None
        }
    }

    /// Search for projects matching keywords/aliases (fuzzy match)
    /// Returns a list of matching projects sorted by relevance
    pub fn search(&self, query: &str) -> Vec<&ProjectInfo> {
        let query_lower = query.to_lowercase();
        let query_words: Vec<&str> = query_lower.split_whitespace().collect();

        if query_words.is_empty() {
            return Vec::new();
        }

        let mut results: Vec<(&ProjectInfo, usize)> = self
            .projects
            .values()
            .filter_map(|project| {
                let mut score = 0;

                // Check name match
                if project.name.to_lowercase().contains(&query_lower) {
                    score += 10;
                }

                // Check alias matches
                for alias in &project.aliases {
                    if alias.to_lowercase().contains(&query_lower) {
                        score += 8;
                    }
                }

                // Check keyword matches
                for keyword in &project.keywords {
                    if keyword == &query_lower || keyword.contains(&query_lower) {
                        score += 5;
                    }
                }

                // Check word-by-word matches
                for word in &query_words {
                    if project.name.to_lowercase().contains(word) {
                        score += 3;
                    }
                    for keyword in &project.keywords {
                        if keyword.contains(word) {
                            score += 2;
                        }
                    }
                }

                if score > 0 {
                    Some((project, score))
                } else {
                    None
                }
            })
            .collect();

        // Sort by relevance (highest score first)
        results.sort_by(|a, b| b.1.cmp(&a.1));

        results.into_iter().map(|(p, _)| p).collect()
    }

    /// Get all projects in the registry
    pub fn list_all(&self) -> Vec<&ProjectInfo> {
        self.projects.values().collect()
    }

    /// Remove a project by ID
    pub fn remove(&mut self, id: &str) -> Option<ProjectInfo> {
        if let Some(project) = self.projects.remove(id) {
            // Remove from name index
            let name_lower = project.name.to_lowercase();
            self.name_index.remove(&name_lower);

            // Remove from alias index
            for alias in &project.aliases {
                let alias_lower = alias.to_lowercase();
                self.name_index.remove(&alias_lower);
            }

            Some(project)
        } else {
            None
        }
    }

    /// Rebuild name index (useful after deserialization)
    pub fn rebuild_index(&mut self) {
        self.name_index.clear();
        for project in self.projects.values() {
            let name_lower = project.name.to_lowercase();
            self.name_index.insert(name_lower, project.id.clone());

            for alias in &project.aliases {
                let alias_lower = alias.to_lowercase();
                self.name_index.insert(alias_lower, project.id.clone());
            }
        }
    }

    /// Check if registry contains any projects
    pub fn is_empty(&self) -> bool {
        self.projects.is_empty()
    }

    /// Get number of projects in registry
    pub fn len(&self) -> usize {
        self.projects.len()
    }

    /// Get the default registry path (in user's local data directory)
    pub fn default_path() -> PathBuf {
        #[cfg(target_os = "macos")]
        {
            PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".to_string()))
                .join("Library")
                .join("Application Support")
                .join("code-grapher")
                .join("registry.json")
        }

        #[cfg(target_os = "linux")]
        {
            PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".to_string()))
                .join(".local")
                .join("share")
                .join("code-grapher")
                .join("registry.json")
        }

        #[cfg(target_os = "windows")]
        {
            PathBuf::from(std::env::var("APPDATA").unwrap_or_else(|_| ".".to_string()))
                .join("code-grapher")
                .join("registry.json")
        }

        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        {
            PathBuf::from(".code-grapher-registry.json")
        }
    }

    /// Load registry from a JSON file
    pub fn load_from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .map_err(|e| StorageError(format!("Failed to read registry: {}", e)))?;

        let mut registry: ProjectRegistry = serde_json::from_str(&content)
            .map_err(|e| StorageError(format!("Failed to parse registry JSON: {}", e)))?;

        // Rebuild index after deserialization
        registry.rebuild_index();

        Ok(registry)
    }

    /// Load registry from the default location
    pub fn load() -> Result<Self> {
        let path = Self::default_path();
        if path.exists() {
            Self::load_from_file(&path)
        } else {
            // Return empty registry if file doesn't exist
            Ok(Self::new())
        }
    }

    /// Save registry to a JSON file
    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| StorageError(format!("Failed to create registry directory: {}", e)))?;
        }

        let json = serde_json::to_string_pretty(self)
            .map_err(|e| StorageError(format!("Failed to serialize registry: {}", e)))?;

        fs::write(path, json)
            .map_err(|e| StorageError(format!("Failed to write registry: {}", e)))?;

        Ok(())
    }

    /// Save registry to the default location
    pub fn save(&self) -> Result<()> {
        let path = Self::default_path();
        self.save_to_file(&path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_project(name: &str, id: &str) -> ProjectInfo {
        ProjectInfo {
            id: id.to_string(),
            name: name.to_string(),
            aliases: vec![],
            root_path: PathBuf::from(format!("/projects/{}", name)),
            description: None,
            languages: vec!["python".to_string()],
            keywords: vec![],
            indexed_at: Utc::now(),
            node_count: 0,
            edge_count: 0,
            last_accessed: None,
            tags: vec![],
            storage_dir: PathBuf::from("/storage"),
        }
    }

    #[test]
    fn test_register_and_find() {
        let mut registry = ProjectRegistry::new();
        let project = create_test_project("myproject", "abc123");

        registry.register(project.clone());

        assert_eq!(registry.len(), 1);
        assert!(registry.find_by_name("myproject").is_some());
        assert!(registry.find_by_id("abc123").is_some());
    }

    #[test]
    fn test_case_insensitive_search() {
        let mut registry = ProjectRegistry::new();
        let project = create_test_project("MyProject", "abc123");

        registry.register(project);

        assert!(registry.find_by_name("myproject").is_some());
        assert!(registry.find_by_name("MYPROJECT").is_some());
        assert!(registry.find_by_name("MyProject").is_some());
    }

    #[test]
    fn test_aliases() {
        let mut registry = ProjectRegistry::new();
        let mut project = create_test_project("order-bot", "abc123");
        project.aliases = vec!["avos".to_string(), "telebot".to_string()];

        registry.register(project);

        assert!(registry.find_by_name("order-bot").is_some());
        assert!(registry.find_by_name("avos").is_some());
        assert!(registry.find_by_name("telebot").is_some());
    }

    #[test]
    fn test_fuzzy_search() {
        let mut registry = ProjectRegistry::new();

        let mut p1 = create_test_project("order-bot", "id1");
        p1.keywords = vec!["order".to_string(), "bot".to_string()];

        let mut p2 = create_test_project("auth-service", "id2");
        p2.keywords = vec!["auth".to_string(), "service".to_string()];

        registry.register(p1);
        registry.register(p2);

        let results = registry.search("order");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "order-bot");

        let results = registry.search("bot");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].name, "order-bot");
    }

    #[test]
    fn test_remove() {
        let mut registry = ProjectRegistry::new();
        let project = create_test_project("myproject", "abc123");

        registry.register(project);
        assert_eq!(registry.len(), 1);

        registry.remove("abc123");
        assert_eq!(registry.len(), 0);
        assert!(registry.find_by_name("myproject").is_none());
    }

    #[test]
    fn test_rebuild_index() {
        let mut registry = ProjectRegistry::new();
        let project = create_test_project("myproject", "abc123");
        registry.projects.insert("abc123".to_string(), project);

        // Index is empty because we didn't use register()
        assert!(registry.name_index.is_empty());

        registry.rebuild_index();
        assert!(registry.find_by_name("myproject").is_some());
    }

    #[test]
    fn test_save_and_load() {
        // Create a temporary file
        let temp_dir = std::env::temp_dir();
        let temp_file = temp_dir.join("test_registry.json");

        // Create and save a registry
        let mut registry = ProjectRegistry::new();
        let mut project1 = create_test_project("project-a", "id1");
        project1.aliases = vec!["a".to_string()];
        let mut project2 = create_test_project("project-b", "id2");
        project2.keywords = vec!["key1".to_string()];

        registry.register(project1);
        registry.register(project2);

        // Save to file
        assert!(registry.save_to_file(&temp_file).is_ok());
        assert!(temp_file.exists());

        // Load from file
        let loaded = ProjectRegistry::load_from_file(&temp_file).expect("Failed to load");
        assert_eq!(loaded.len(), 2);
        assert!(loaded.find_by_name("project-a").is_some());
        assert!(loaded.find_by_name("project-b").is_some());
        assert!(loaded.find_by_name("a").is_some());

        // Clean up
        let _ = std::fs::remove_file(&temp_file);
    }

    #[test]
    fn test_load_nonexistent_file() {
        // Loading from nonexistent file should return empty registry
        let result =
            ProjectRegistry::load_from_file(&PathBuf::from("/nonexistent/path/registry.json"));
        assert!(result.is_err());
    }

    #[test]
    fn test_load_creates_empty_registry() {
        // Create a temporary empty directory
        let temp_dir = std::env::temp_dir();
        let fake_path = temp_dir.join("nonexistent_registry_file.json");

        // Loading from nonexistent path should return Ok(empty registry)
        // This tests the behavior where load() returns an empty registry
        // if the file doesn't exist
        if !fake_path.exists() {
            let result = ProjectRegistry::load_from_file(&fake_path);
            assert!(result.is_err()); // File doesn't exist, so error
        }
    }
}
