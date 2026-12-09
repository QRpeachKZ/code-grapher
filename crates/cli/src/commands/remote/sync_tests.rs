use super::*;
use code_grapher_git_provider::{BranchInfo, RemoteProject};
use std::cell::Cell;

struct MockProvider {
    branches: Vec<BranchInfo>,
}

#[async_trait::async_trait]
impl GitProvider for MockProvider {
    fn kind(&self) -> GitProviderKind {
        GitProviderKind::GitHub
    }

    async fn list_branches(
        &self,
        _owner: &str,
        repo: &str,
    ) -> code_grapher_git_provider::Result<Vec<BranchInfo>> {
        if repo == "api-error" {
            return Err(code_grapher_git_provider::Error::Api("API failed".into()));
        }
        Ok(self.branches.clone())
    }

    async fn validate_credentials(&self) -> code_grapher_git_provider::Result<bool> {
        unreachable!("Sync must not validate credentials")
    }

    async fn list_projects(&self) -> code_grapher_git_provider::Result<Vec<RemoteProject>> {
        unreachable!("Sync must not discover projects")
    }

    async fn list_repositories(
        &self,
        _project: &str,
    ) -> code_grapher_git_provider::Result<Vec<RemoteRepo>> {
        unreachable!("Sync must not discover repositories")
    }

    async fn list_all_repositories(&self) -> code_grapher_git_provider::Result<Vec<RemoteRepo>> {
        unreachable!("Sync must not discover repositories")
    }

    async fn get_repository(
        &self,
        _owner: &str,
        _repo: &str,
    ) -> code_grapher_git_provider::Result<RemoteRepo> {
        unreachable!("Skip must not fetch clone metadata")
    }

    fn authenticated_clone_url(&self, _repo: &RemoteRepo) -> String {
        unreachable!("Skip must not request a clone URL")
    }
}

fn mock_provider(sha: &str) -> MockProvider {
    MockProvider {
        branches: vec![BranchInfo::new("main".into(), sha.into(), true)],
    }
}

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

#[tokio::test]
async fn skips_unchanged_without_indexing_or_manifest_update() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("indexed_remotes.json");
    let entry = entry();
    update_manifest(&path, entry.clone()).unwrap();
    let original = std::fs::read(&path).unwrap();
    let provider = mock_provider(&entry.commit_sha);
    assert!(!sync_one(&entry, &provider, false, || async {
        panic!("Unchanged branch must not be indexed")
    })
    .await
    .unwrap());
    assert_eq!(std::fs::read(&path).unwrap(), original);
}

#[tokio::test]
async fn reindexes_changed_and_forced_unchanged_commits() {
    for (sha, force) in [("def456", false), ("abc123", true)] {
        let entry = entry();
        let provider = mock_provider(sha);
        let calls = Cell::new(0);
        assert!(sync_one(&entry, &provider, force, || async {
            calls.set(calls.get() + 1);
            Ok(())
        })
        .await
        .unwrap());
        assert_eq!(calls.get(), 1);
    }
}

#[tokio::test]
async fn tracks_exact_branch_not_default_or_tag() {
    let mut entry = entry();
    entry.branch = "release/stable".into();
    let mut provider = mock_provider("different-default-sha");
    provider.branches.push(BranchInfo::new(
        entry.branch.clone(),
        entry.commit_sha.clone(),
        false,
    ));
    assert!(!sync_one(&entry, &provider, false, || async {
        panic!("Tracked branch is unchanged")
    })
    .await
    .unwrap());
}

#[tokio::test]
async fn missing_branch_fails_even_with_force() {
    for force in [false, true] {
        let entry = entry();
        let provider = MockProvider { branches: vec![] };
        let err = sync_one(&entry, &provider, force, || async {
            panic!("Missing branch must not be indexed")
        })
        .await
        .unwrap_err();
        assert!(err.to_string().contains("Tracked branch 'main' not found"));
    }
}

#[tokio::test]
async fn filters_providers_before_processing() {
    let entries: Vec<_> = [
        GitProviderKind::GitHub,
        GitProviderKind::GitLab,
        GitProviderKind::Bitbucket,
    ]
    .into_iter()
    .map(|provider| IndexedRemote {
        provider,
        ..entry()
    })
    .collect();
    for filter in [
        None,
        Some(GitProviderKind::GitHub),
        Some(GitProviderKind::GitLab),
        Some(GitProviderKind::Bitbucket),
        Some(GitProviderKind::Generic),
    ] {
        let calls = Cell::new(0);
        let summary = sync_entries(&entries, filter, |entry| {
            assert!(filter.is_none() || filter == Some(entry.provider));
            calls.set(calls.get() + 1);
            std::future::ready(Ok(true))
        })
        .await;
        let expected = match filter {
            None => 3,
            Some(GitProviderKind::Generic) => 0,
            Some(_) => 1,
        };
        assert_eq!(calls.get(), expected);
        assert_eq!(summary.synced, expected);
        summary.result().unwrap();
    }
}

#[tokio::test]
async fn aggregates_failures_and_continues_to_later_repositories() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("indexed_remotes.json");
    let entries: Vec<_> = [
        "api-error",
        "index-error",
        "persist-error",
        "skipped",
        "synced",
    ]
    .into_iter()
    .map(|repo| IndexedRemote {
        repo: repo.into(),
        ..entry()
    })
    .collect();
    for entry in &entries {
        update_manifest(&path, entry.clone()).unwrap();
    }
    let calls = Cell::new(0);
    let summary = sync_entries(&entries, None, |entry| {
        let path = &path;
        let invalid_path = temp.path();
        let calls = &calls;
        async move {
            calls.set(calls.get() + 1);
            let provider = mock_provider(if entry.repo == "skipped" {
                "abc123"
            } else {
                "def456"
            });
            sync_one(&entry, &provider, false, || async {
                if entry.repo == "index-error" {
                    anyhow::bail!("Index failed");
                }
                let mut updated = entry.clone();
                updated.commit_sha = "actual-cloned-sha".into();
                // A directory cannot be replaced by a manifest file.
                let target = if entry.repo == "persist-error" {
                    invalid_path
                } else {
                    path
                };
                update_manifest(target, updated)?;
                Ok(())
            })
            .await
        }
    })
    .await;
    assert_eq!(calls.get(), 5);
    assert_eq!(
        summary,
        SyncSummary {
            synced: 1,
            skipped: 1,
            failed: 3
        }
    );
    assert!(summary.result().is_err());
    let stored = load_manifest(&path);
    assert!(stored[..4].iter().all(|entry| entry.commit_sha == "abc123"));
    assert_eq!(stored[4].commit_sha, "actual-cloned-sha");
}

#[tokio::test]
async fn empty_and_skip_only_summaries_succeed() {
    let summary = sync_entries(&[], None, |_| async {
        panic!("Empty manifest must not invoke providers")
    })
    .await;
    assert_eq!(summary, SyncSummary::default());
    summary.result().unwrap();
    let summary = sync_entries(&[entry()], None, |_| async { Ok(false) }).await;
    assert_eq!(summary.skipped, 1);
    summary.result().unwrap();
}

#[derive(clap::Parser)]
struct TestCli {
    #[command(flatten)]
    remote: RemoteCommand,
}

#[test]
fn sync_cli_accepts_provider_and_force_and_rejects_unknown_provider() {
    use clap::Parser;
    for provider in ["github", "gitlab", "bitbucket"] {
        let cli =
            TestCli::try_parse_from(["remote", "sync", "--provider", provider, "--force"]).unwrap();
        match cli.remote.command {
            RemoteSubcommand::Sync {
                provider: actual,
                force,
            } => {
                assert_eq!(actual.as_deref(), Some(provider));
                assert!(force);
            }
            _ => panic!("Expected sync command"),
        }
    }
    assert!(TestCli::try_parse_from(["remote", "sync", "--provider", "invalid"]).is_err());
    let cli = TestCli::try_parse_from(["remote", "sync"]).unwrap();
    assert!(matches!(
        cli.remote.command,
        RemoteSubcommand::Sync {
            provider: None,
            force: false
        }
    ));
}

#[tokio::test]
async fn provider_configuration_failure_does_not_abort_run() {
    let entries = [
        IndexedRemote {
            provider: GitProviderKind::GitLab,
            ..entry()
        },
        entry(),
    ];
    let summary = sync_entries(&entries, None, |entry| async move {
        if entry.provider == GitProviderKind::GitLab {
            anyhow::bail!("Missing provider credentials");
        }
        Ok(true)
    })
    .await;
    assert_eq!(
        summary,
        SyncSummary {
            synced: 1,
            skipped: 0,
            failed: 1
        }
    );
    assert!(summary.result().is_err());
}
