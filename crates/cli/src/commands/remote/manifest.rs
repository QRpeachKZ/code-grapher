use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Result;
use code_grapher_git_provider::{BranchTag, GitProviderKind};
use serde::{Deserialize, Serialize};
use tracing::warn;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct IndexedRemote {
    pub provider: GitProviderKind,
    pub owner: String,
    pub repo: String,
    pub branch: String,
    pub tag: BranchTag,
    pub clone_url: String,
    pub commit_sha: String,
    pub indexed_at: String,
}

pub(super) fn manifest_path() -> Result<PathBuf> {
    let dirs = directories::ProjectDirs::from("", "", "code-grapher")
        .ok_or_else(|| anyhow::anyhow!("Failed to get project directories"))?;
    Ok(dirs.config_dir().join("indexed_remotes.json"))
}

pub(super) fn load_manifest(path: &Path) -> Vec<IndexedRemote> {
    let result = std::fs::read_to_string(path)
        .map_err(anyhow::Error::from)
        .and_then(|content| serde_json::from_str(&content).map_err(anyhow::Error::from));
    match result {
        Ok(entries) => entries,
        Err(error) => {
            warn!(
                "Cannot load remote manifest at {}: {}. Starting empty.",
                path.display(),
                error
            );
            Vec::new()
        }
    }
}

/// Track each branch/tag independently, replacing only its last successful index.
pub(super) fn update_manifest(path: &Path, entry: IndexedRemote) -> Result<()> {
    let mut entries = load_manifest(path);
    if let Some(existing) = entries.iter_mut().find(|existing| {
        existing.provider == entry.provider
            && existing.owner == entry.owner
            && existing.repo == entry.repo
            && existing.branch == entry.branch
            && existing.tag == entry.tag
    }) {
        *existing = entry;
    } else {
        entries.push(entry);
    }

    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Invalid manifest path"))?;
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    serde_json::to_writer_pretty(&mut file, &entries)?;
    file.write_all(b"\n")?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

/// Provider credentials belong in providers.json, never in the index manifest.
pub(super) fn credential_free_url(clone_url: &str) -> Result<String> {
    let mut url = url::Url::parse(clone_url)?;
    url.set_username("")
        .map_err(|_| anyhow::anyhow!("Invalid clone URL"))?;
    url.set_password(None)
        .map_err(|_| anyhow::anyhow!("Invalid clone URL"))?;
    url.set_query(None);
    url.set_fragment(None);
    Ok(url.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry() -> IndexedRemote {
        IndexedRemote {
            provider: GitProviderKind::GitHub,
            owner: "owner".into(),
            repo: "repo".into(),
            branch: "main".into(),
            tag: BranchTag::Main,
            clone_url: "https://github.com/owner/repo.git".into(),
            commit_sha: "abc123".into(),
            indexed_at: "2026-12-09T00:00:00Z".into(),
        }
    }

    #[test]
    fn manifest_round_trip_and_update() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("config/indexed_remotes.json");
        let mut first = entry();
        update_manifest(&path, first.clone()).unwrap();
        assert_eq!(load_manifest(&path), vec![first.clone()]);
        let mut second = first.clone();
        second.branch = "develop".into();
        second.tag = BranchTag::Develop;
        update_manifest(&path, second.clone()).unwrap();
        first.commit_sha = "def456".into();
        first.indexed_at = "2026-12-10T00:00:00Z".into();
        update_manifest(&path, first.clone()).unwrap();
        assert_eq!(load_manifest(&path), vec![first, second]);
    }

    #[test]
    fn missing_and_corrupt_manifest_start_empty() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("indexed_remotes.json");
        assert!(load_manifest(&path).is_empty());
        for content in ["invalid json", "{}", r#"[{"provider":"unknown"}]"#] {
            std::fs::write(&path, content).unwrap();
            assert!(load_manifest(&path).is_empty());
        }
        update_manifest(&path, entry()).unwrap();
        assert_eq!(load_manifest(&path), vec![entry()]);
    }

    #[test]
    fn clone_url_does_not_persist_credentials() {
        assert_eq!(
            credential_free_url(
                "https://user:secret@github.com/owner/repo.git?token=secret#secret"
            )
            .unwrap(),
            "https://github.com/owner/repo.git"
        );
    }
}
