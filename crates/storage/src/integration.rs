//! Integration Store - File-based storage for HTTP integrations.
//!
//! Stores integration points (HTTP endpoints) with provider/consumer links
//! across multiple projects. Uses JSON persistence for easy inspection.

use code_grapher_core::{
    CodeGrapherError, HttpMethod, IntegrationLink, IntegrationPoint, IntegrationRole, Result,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::RwLock;
use uuid::Uuid;

/// File format version for migration detection.
const STORE_VERSION: u32 = 1;

/// Serialized format for persistence.
#[derive(Debug, Serialize, Deserialize)]
struct StoredIntegrations {
    /// File format version
    version: u32,
    /// All integration points
    integrations: Vec<IntegrationPoint>,
}

impl Default for StoredIntegrations {
    fn default() -> Self {
        Self {
            version: STORE_VERSION,
            integrations: Vec::new(),
        }
    }
}

/// File-based integration store for HTTP endpoints.
///
/// Provides thread-safe storage for integration points with indexing
/// by path pattern and project. Persists to JSON for easy inspection.
///
/// # Example
///
/// ```ignore
/// use code_grapher_storage::IntegrationStore;
/// use code_grapher_core::{HttpMethod, IntegrationLink, IntegrationRole};
/// use std::path::PathBuf;
/// use uuid::Uuid;
///
/// # async fn example() -> code_grapher_core::Result<()> {
/// let store = IntegrationStore::load_or_create(PathBuf::from("/tmp/integrations")).await?;
///
/// let link = IntegrationLink::new(
///     "user-service",
///     Uuid::new_v4(),
///     "create_user",
///     "app/routes.py",
///     IntegrationRole::Provider,
/// );
///
/// let id = store.find_or_create(HttpMethod::Post, "/users", link).await?;
/// store.save().await?;
/// # Ok(())
/// # }
/// ```
pub struct IntegrationStore {
    /// All known integration points
    integrations: Arc<RwLock<HashMap<Uuid, IntegrationPoint>>>,

    /// Index: (method, path_pattern) -> integration_id
    path_index: Arc<RwLock<HashMap<(HttpMethod, String), Uuid>>>,

    /// Index: project_id -> related integration IDs
    project_index: Arc<RwLock<HashMap<String, HashSet<Uuid>>>>,

    /// Persistence path (directory)
    store_path: PathBuf,
}

impl IntegrationStore {
    /// Create a new empty store at the specified path.
    ///
    /// Does not load from disk. Use `load_or_create` for typical usage.
    ///
    /// # Arguments
    ///
    /// * `store_path` - Directory where integrations.json will be stored
    pub async fn new(store_path: PathBuf) -> Result<Self> {
        // Ensure directory exists
        if !store_path.exists() {
            tokio::fs::create_dir_all(&store_path).await.map_err(|e| {
                CodeGrapherError::StorageError(format!(
                    "Failed to create integration store directory: {}",
                    e
                ))
            })?;
        }

        Ok(Self {
            integrations: Arc::new(RwLock::new(HashMap::new())),
            path_index: Arc::new(RwLock::new(HashMap::new())),
            project_index: Arc::new(RwLock::new(HashMap::new())),
            store_path,
        })
    }

    /// Load existing store from disk or create a new one.
    ///
    /// This is the recommended way to create an `IntegrationStore`.
    ///
    /// # Arguments
    ///
    /// * `store_path` - Directory where integrations.json is stored
    pub async fn load_or_create(store_path: PathBuf) -> Result<Self> {
        let mut store = Self::new(store_path).await?;
        store.load_from_disk().await?;
        Ok(store)
    }

    /// Get the path to the integrations JSON file.
    fn get_integrations_file(&self) -> PathBuf {
        self.store_path.join("integrations.json")
    }

    /// Load integrations from disk.
    ///
    /// If the file does not exist, the store remains empty.
    async fn load_from_disk(&mut self) -> Result<()> {
        let file_path = self.get_integrations_file();

        if !file_path.exists() {
            return Ok(());
        }

        let data = tokio::fs::read_to_string(&file_path).await.map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to read integrations file: {}", e))
        })?;

        let stored: StoredIntegrations = serde_json::from_str(&data).map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to parse integrations JSON: {}", e))
        })?;

        // Check version for migration
        if stored.version != STORE_VERSION {
            // For now, just log and proceed. Future versions may need migration logic.
            tracing::warn!(
                "Integration store version mismatch: expected {}, got {}",
                STORE_VERSION,
                stored.version
            );
        }

        // Rebuild in-memory state
        let mut integrations = self.integrations.write().await;
        let mut path_index = self.path_index.write().await;
        let mut project_index = self.project_index.write().await;

        for integration in stored.integrations {
            let id = integration.id;
            let key = (integration.method, integration.path_pattern.clone());

            // Update path index
            path_index.insert(key, id);

            // Update project index
            for link in &integration.providers {
                project_index
                    .entry(link.project_id.clone())
                    .or_default()
                    .insert(id);
            }
            for link in &integration.consumers {
                project_index
                    .entry(link.project_id.clone())
                    .or_default()
                    .insert(id);
            }

            // Store integration
            integrations.insert(id, integration);
        }

        Ok(())
    }

    /// Find or create an integration point.
    ///
    /// If an integration with the same method and path pattern exists,
    /// the link is added to it. Otherwise, a new integration is created.
    ///
    /// # Arguments
    ///
    /// * `method` - HTTP method
    /// * `path_pattern` - Normalized path pattern (e.g., "/users/{id}")
    /// * `link` - Integration link to add
    ///
    /// # Returns
    ///
    /// The UUID of the integration point (existing or newly created)
    pub async fn find_or_create(
        &self,
        method: HttpMethod,
        path_pattern: &str,
        link: IntegrationLink,
    ) -> Result<Uuid> {
        let key = (method, path_pattern.to_string());

        // Check if integration exists
        let existing_id = {
            let path_index = self.path_index.read().await;
            path_index.get(&key).copied()
        };

        match existing_id {
            Some(id) => {
                // Add link to existing integration
                self.add_link(id, link).await?;
                Ok(id)
            }
            None => {
                // Create new integration
                let mut integration = IntegrationPoint::new(method, path_pattern);
                let id = integration.id;

                // Add the link
                match link.role {
                    IntegrationRole::Provider => integration.add_provider(link.clone()),
                    IntegrationRole::Consumer => integration.add_consumer(link.clone()),
                }

                // Update indices
                {
                    let mut path_index = self.path_index.write().await;
                    path_index.insert(key, id);
                }

                {
                    let mut project_index = self.project_index.write().await;
                    project_index
                        .entry(link.project_id.clone())
                        .or_default()
                        .insert(id);
                }

                // Store integration
                {
                    let mut integrations = self.integrations.write().await;
                    integrations.insert(id, integration);
                }

                Ok(id)
            }
        }
    }

    /// Add a link to an existing integration.
    ///
    /// # Arguments
    ///
    /// * `integration_id` - UUID of the integration point
    /// * `link` - Integration link to add
    pub async fn add_link(&self, integration_id: Uuid, link: IntegrationLink) -> Result<()> {
        let mut integrations = self.integrations.write().await;

        let integration = integrations.get_mut(&integration_id).ok_or_else(|| {
            CodeGrapherError::StorageError(format!("Integration not found: {}", integration_id))
        })?;

        // Check for duplicate link
        let links = match link.role {
            IntegrationRole::Provider => &integration.providers,
            IntegrationRole::Consumer => &integration.consumers,
        };

        let already_exists = links.iter().any(|existing| {
            existing.project_id == link.project_id && existing.node_id == link.node_id
        });

        if already_exists {
            return Ok(());
        }

        // Update project index
        {
            let mut project_index = self.project_index.write().await;
            project_index
                .entry(link.project_id.clone())
                .or_default()
                .insert(integration_id);
        }

        // Add link
        match link.role {
            IntegrationRole::Provider => integration.add_provider(link),
            IntegrationRole::Consumer => integration.add_consumer(link),
        }

        Ok(())
    }

    /// Remove all links for a project.
    ///
    /// Used when re-indexing a project to clear stale data.
    /// Empty integrations are removed after link cleanup.
    ///
    /// # Arguments
    ///
    /// * `project_id` - Project identifier to remove
    pub async fn remove_project(&self, project_id: &str) -> Result<()> {
        // Get integration IDs for this project
        let integration_ids: Vec<Uuid> = {
            let project_index = self.project_index.read().await;
            project_index
                .get(project_id)
                .map(|ids| ids.iter().copied().collect())
                .unwrap_or_default()
        };

        if integration_ids.is_empty() {
            return Ok(());
        }

        let mut integrations = self.integrations.write().await;
        let mut path_index = self.path_index.write().await;
        let mut project_index = self.project_index.write().await;

        // Remove links and empty integrations
        let mut integrations_to_remove = Vec::new();

        for id in integration_ids {
            if let Some(integration) = integrations.get_mut(&id) {
                // Remove provider links for this project
                integration
                    .providers
                    .retain(|link| link.project_id != project_id);

                // Remove consumer links for this project
                integration
                    .consumers
                    .retain(|link| link.project_id != project_id);

                // Mark for removal if empty
                if !integration.is_linked() {
                    integrations_to_remove.push(id);
                }
            }
        }

        // Remove empty integrations
        for id in integrations_to_remove {
            if let Some(integration) = integrations.remove(&id) {
                let key = (integration.method, integration.path_pattern);
                path_index.remove(&key);
            }
        }

        // Remove project from index
        project_index.remove(project_id);

        Ok(())
    }

    /// Get all integrations.
    pub async fn list_integrations(&self) -> Result<Vec<IntegrationPoint>> {
        let integrations = self.integrations.read().await;
        Ok(integrations.values().cloned().collect())
    }

    /// Get integrations filtered by project.
    ///
    /// Returns all integrations that have at least one link to the specified project.
    ///
    /// # Arguments
    ///
    /// * `project_id` - Project identifier to filter by
    pub async fn list_by_project(&self, project_id: &str) -> Result<Vec<IntegrationPoint>> {
        let project_index = self.project_index.read().await;

        let ids = match project_index.get(project_id) {
            Some(ids) => ids.clone(),
            None => return Ok(Vec::new()),
        };

        let integrations = self.integrations.read().await;

        let result: Vec<IntegrationPoint> = ids
            .iter()
            .filter_map(|id| integrations.get(id).cloned())
            .collect();

        Ok(result)
    }

    /// Get providers for a specific path.
    ///
    /// # Arguments
    ///
    /// * `method` - HTTP method
    /// * `path` - Path pattern to look up
    pub async fn get_providers(
        &self,
        method: HttpMethod,
        path: &str,
    ) -> Result<Vec<IntegrationLink>> {
        let key = (method, path.to_string());

        let path_index = self.path_index.read().await;
        let id = match path_index.get(&key) {
            Some(id) => *id,
            None => return Ok(Vec::new()),
        };
        drop(path_index);

        let integrations = self.integrations.read().await;
        Ok(integrations
            .get(&id)
            .map(|i| i.providers.clone())
            .unwrap_or_default())
    }

    /// Get consumers for a specific path.
    ///
    /// # Arguments
    ///
    /// * `method` - HTTP method
    /// * `path` - Path pattern to look up
    pub async fn get_consumers(
        &self,
        method: HttpMethod,
        path: &str,
    ) -> Result<Vec<IntegrationLink>> {
        let key = (method, path.to_string());

        let path_index = self.path_index.read().await;
        let id = match path_index.get(&key) {
            Some(id) => *id,
            None => return Ok(Vec::new()),
        };
        drop(path_index);

        let integrations = self.integrations.read().await;
        Ok(integrations
            .get(&id)
            .map(|i| i.consumers.clone())
            .unwrap_or_default())
    }

    /// Get a single integration point by ID.
    ///
    /// # Arguments
    ///
    /// * `id` - Integration point UUID
    pub async fn get(&self, id: Uuid) -> Result<Option<IntegrationPoint>> {
        let integrations = self.integrations.read().await;
        Ok(integrations.get(&id).cloned())
    }

    /// Get integration point by method and path.
    ///
    /// # Arguments
    ///
    /// * `method` - HTTP method
    /// * `path` - Path pattern
    pub async fn get_by_path(
        &self,
        method: HttpMethod,
        path: &str,
    ) -> Result<Option<IntegrationPoint>> {
        let key = (method, path.to_string());

        let path_index = self.path_index.read().await;
        let id = match path_index.get(&key) {
            Some(id) => *id,
            None => return Ok(None),
        };
        drop(path_index);

        self.get(id).await
    }

    /// Save store to disk.
    ///
    /// Should be called after modifications to persist changes.
    pub async fn save(&self) -> Result<()> {
        let integrations = self.integrations.read().await;

        let stored = StoredIntegrations {
            version: STORE_VERSION,
            integrations: integrations.values().cloned().collect(),
        };

        let json = serde_json::to_string_pretty(&stored).map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to serialize integrations: {}", e))
        })?;

        let file_path = self.get_integrations_file();
        tokio::fs::write(&file_path, json).await.map_err(|e| {
            CodeGrapherError::StorageError(format!("Failed to write integrations file: {}", e))
        })?;

        Ok(())
    }

    /// Get the number of stored integrations.
    pub async fn len(&self) -> usize {
        let integrations = self.integrations.read().await;
        integrations.len()
    }

    /// Check if the store is empty.
    pub async fn is_empty(&self) -> bool {
        let integrations = self.integrations.read().await;
        integrations.is_empty()
    }

    /// Get all project IDs that have integrations.
    pub async fn list_projects(&self) -> Vec<String> {
        let project_index = self.project_index.read().await;
        project_index.keys().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    async fn create_test_store() -> (IntegrationStore, TempDir) {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let store = IntegrationStore::new(temp_dir.path().to_path_buf())
            .await
            .expect("Failed to create store");
        (store, temp_dir)
    }

    fn create_test_link(project_id: &str, role: IntegrationRole) -> IntegrationLink {
        IntegrationLink::new(
            project_id,
            Uuid::new_v4(),
            "test_handler",
            "app/routes.py",
            role,
        )
    }

    #[tokio::test]
    async fn test_create_new_store() {
        let (store, _temp_dir) = create_test_store().await;
        assert!(store.is_empty().await);
        assert_eq!(store.len().await, 0);
    }

    #[tokio::test]
    async fn test_find_or_create_new_integration() {
        let (store, _temp_dir) = create_test_store().await;

        let link = create_test_link("user-service", IntegrationRole::Provider);
        let id = store
            .find_or_create(HttpMethod::Post, "/users", link)
            .await
            .expect("Failed to create integration");

        assert_eq!(store.len().await, 1);

        let integration = store.get(id).await.expect("Failed to get").unwrap();
        assert_eq!(integration.method, HttpMethod::Post);
        assert_eq!(integration.path_pattern, "/users");
        assert_eq!(integration.providers.len(), 1);
        assert!(integration.consumers.is_empty());
    }

    #[tokio::test]
    async fn test_find_or_create_existing_integration() {
        let (store, _temp_dir) = create_test_store().await;

        // Create first link
        let link1 = create_test_link("user-service", IntegrationRole::Provider);
        let id1 = store
            .find_or_create(HttpMethod::Get, "/users/{id}", link1)
            .await
            .expect("Failed to create first");

        // Create second link to same endpoint
        let link2 = create_test_link("order-service", IntegrationRole::Consumer);
        let id2 = store
            .find_or_create(HttpMethod::Get, "/users/{id}", link2)
            .await
            .expect("Failed to create second");

        // Should return same integration
        assert_eq!(id1, id2);
        assert_eq!(store.len().await, 1);

        let integration = store.get(id1).await.expect("Failed to get").unwrap();
        assert_eq!(integration.providers.len(), 1);
        assert_eq!(integration.consumers.len(), 1);
    }

    #[tokio::test]
    async fn test_add_link() {
        let (store, _temp_dir) = create_test_store().await;

        let link1 = create_test_link("user-service", IntegrationRole::Provider);
        let id = store
            .find_or_create(HttpMethod::Post, "/users", link1)
            .await
            .expect("Failed to create");

        let link2 = create_test_link("admin-service", IntegrationRole::Consumer);
        store.add_link(id, link2).await.expect("Failed to add link");

        let integration = store.get(id).await.expect("Failed to get").unwrap();
        assert_eq!(integration.providers.len(), 1);
        assert_eq!(integration.consumers.len(), 1);
    }

    #[tokio::test]
    async fn test_add_link_duplicate_ignored() {
        let (store, _temp_dir) = create_test_store().await;

        let node_id = Uuid::new_v4();
        let link1 = IntegrationLink::new(
            "user-service",
            node_id,
            "handler",
            "routes.py",
            IntegrationRole::Provider,
        );
        let id = store
            .find_or_create(HttpMethod::Get, "/users", link1)
            .await
            .expect("Failed to create");

        // Add duplicate
        let link2 = IntegrationLink::new(
            "user-service",
            node_id, // Same node ID
            "handler",
            "routes.py",
            IntegrationRole::Provider,
        );
        store
            .add_link(id, link2)
            .await
            .expect("Failed to add duplicate");

        let integration = store.get(id).await.expect("Failed to get").unwrap();
        assert_eq!(integration.providers.len(), 1); // Still 1
    }

    #[tokio::test]
    async fn test_remove_project() {
        let (store, _temp_dir) = create_test_store().await;

        // Create integrations with multiple projects
        let link1 = create_test_link("user-service", IntegrationRole::Provider);
        store
            .find_or_create(HttpMethod::Get, "/users", link1)
            .await
            .expect("Failed to create 1");

        let link2 = create_test_link("order-service", IntegrationRole::Consumer);
        store
            .find_or_create(HttpMethod::Get, "/users", link2)
            .await
            .expect("Failed to create 2");

        let link3 = create_test_link("user-service", IntegrationRole::Provider);
        store
            .find_or_create(HttpMethod::Post, "/users", link3)
            .await
            .expect("Failed to create 3");

        assert_eq!(store.len().await, 2);

        // Remove user-service
        store
            .remove_project("user-service")
            .await
            .expect("Failed to remove");

        // GET /users should still exist (has order-service consumer)
        // POST /users should be removed (only had user-service provider)
        assert_eq!(store.len().await, 1);

        let integration = store
            .get_by_path(HttpMethod::Get, "/users")
            .await
            .expect("Failed to get")
            .expect("Integration should exist");
        assert!(integration.providers.is_empty());
        assert_eq!(integration.consumers.len(), 1);
    }

    #[tokio::test]
    async fn test_list_by_project() {
        let (store, _temp_dir) = create_test_store().await;

        // Create integrations
        let link1 = create_test_link("user-service", IntegrationRole::Provider);
        store
            .find_or_create(HttpMethod::Get, "/users", link1)
            .await
            .expect("Failed to create 1");

        let link2 = create_test_link("order-service", IntegrationRole::Consumer);
        store
            .find_or_create(HttpMethod::Get, "/users", link2)
            .await
            .expect("Failed to create 2");

        let link3 = create_test_link("order-service", IntegrationRole::Provider);
        store
            .find_or_create(HttpMethod::Get, "/orders", link3)
            .await
            .expect("Failed to create 3");

        // Check user-service integrations
        let user_integrations = store
            .list_by_project("user-service")
            .await
            .expect("Failed to list");
        assert_eq!(user_integrations.len(), 1);

        // Check order-service integrations
        let order_integrations = store
            .list_by_project("order-service")
            .await
            .expect("Failed to list");
        assert_eq!(order_integrations.len(), 2);
    }

    #[tokio::test]
    async fn test_get_providers_and_consumers() {
        let (store, _temp_dir) = create_test_store().await;

        let link1 = create_test_link("user-service", IntegrationRole::Provider);
        store
            .find_or_create(HttpMethod::Get, "/users", link1)
            .await
            .expect("Failed to create 1");

        let link2 = create_test_link("order-service", IntegrationRole::Consumer);
        store
            .find_or_create(HttpMethod::Get, "/users", link2)
            .await
            .expect("Failed to create 2");

        let providers = store
            .get_providers(HttpMethod::Get, "/users")
            .await
            .expect("Failed to get providers");
        assert_eq!(providers.len(), 1);
        assert_eq!(providers[0].project_id, "user-service");

        let consumers = store
            .get_consumers(HttpMethod::Get, "/users")
            .await
            .expect("Failed to get consumers");
        assert_eq!(consumers.len(), 1);
        assert_eq!(consumers[0].project_id, "order-service");
    }

    #[tokio::test]
    async fn test_save_and_load() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let store_path = temp_dir.path().to_path_buf();

        // Create and populate store
        {
            let store = IntegrationStore::new(store_path.clone())
                .await
                .expect("Failed to create store");

            let link1 = create_test_link("user-service", IntegrationRole::Provider);
            store
                .find_or_create(HttpMethod::Post, "/users", link1)
                .await
                .expect("Failed to create 1");

            let link2 = create_test_link("order-service", IntegrationRole::Consumer);
            store
                .find_or_create(HttpMethod::Post, "/users", link2)
                .await
                .expect("Failed to create 2");

            store.save().await.expect("Failed to save");
        }

        // Load store
        {
            let store = IntegrationStore::load_or_create(store_path)
                .await
                .expect("Failed to load store");

            assert_eq!(store.len().await, 1);

            let integration = store
                .get_by_path(HttpMethod::Post, "/users")
                .await
                .expect("Failed to get")
                .expect("Integration should exist");

            assert_eq!(integration.providers.len(), 1);
            assert_eq!(integration.consumers.len(), 1);
            assert_eq!(integration.providers[0].project_id, "user-service");
            assert_eq!(integration.consumers[0].project_id, "order-service");
        }
    }

    #[tokio::test]
    async fn test_list_projects() {
        let (store, _temp_dir) = create_test_store().await;

        let link1 = create_test_link("user-service", IntegrationRole::Provider);
        store
            .find_or_create(HttpMethod::Get, "/users", link1)
            .await
            .expect("Failed to create 1");

        let link2 = create_test_link("order-service", IntegrationRole::Consumer);
        store
            .find_or_create(HttpMethod::Get, "/orders", link2)
            .await
            .expect("Failed to create 2");

        let projects = store.list_projects().await;
        assert_eq!(projects.len(), 2);
        assert!(projects.contains(&"user-service".to_string()));
        assert!(projects.contains(&"order-service".to_string()));
    }

    #[tokio::test]
    async fn test_empty_results() {
        let (store, _temp_dir) = create_test_store().await;

        // Non-existent path
        let providers = store
            .get_providers(HttpMethod::Get, "/nonexistent")
            .await
            .expect("Failed to get");
        assert!(providers.is_empty());

        // Non-existent project
        let integrations = store
            .list_by_project("nonexistent")
            .await
            .expect("Failed to list");
        assert!(integrations.is_empty());
    }
}
