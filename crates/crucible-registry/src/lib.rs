//! File-backed registry for Crucible audit packs + champion aliases.
//!
//! # Why this exists
//!
//! The orchestrator needs to remember things across runs:
//!
//! * Every audit pack ever emitted, retrievable by `pack_id`.
//! * Which pack id is the *current champion* for each project (the
//!   alias the inference layer points at).
//! * The chain of prior promotions for a project (lineage), so the
//!   audit pack's `promotion_history` and `revert_instructions`
//!   slots can be populated automatically rather than hand-supplied.
//!
//! [`FileRegistry`] is the local-disk implementation — a single
//! directory tree, no daemon, no database. Production deploys swap
//! to S3-backed or registry-service-backed implementations behind
//! the same trait surface (next slice).
//!
//! # Layout
//!
//! Given a registry rooted at `<root>/`:
//!
//! ```text
//! <root>/
//! ├── packs/
//! │   ├── <pack_id>.json         the canonical pack bytes
//! │   └── <pack_id>.json.sig     detached signature envelope
//! └── champions/
//!     └── <project>.txt          a single line: pack_id of the live champion
//! ```
//!
//! `pack_id` filenames are taken at face value — registries that
//! accept untrusted input from the network must validate the form
//! at the boundary; this crate trusts what the orchestrator hands
//! in (UUIDv7-shaped strings in practice).
//!
//! # Atomic writes
//!
//! Every write goes through [`atomic_write`] — write to a sibling
//! `*.tmp` file, then `rename(tmp, final)`. POSIX `rename(2)` is
//! atomic on the same filesystem, and Windows `MoveFileEx` with
//! `MOVEFILE_REPLACE_EXISTING` is the same. A torn write across
//! a crash leaves either the previous file or the new one — never
//! a half-written turd. The champion-alias swap relies on this.
//!
//! # Idempotency
//!
//! [`FileRegistry::put_pack`] is idempotent **on the bytes**: putting
//! the same `pack_id` twice with byte-identical content is a no-op
//! return; putting the same `pack_id` with *different* bytes is a
//! [`RegistryError::Conflict`]. That's load-bearing for crash
//! recovery — a retry after a partial-write doesn't need
//! reconciliation; it just re-puts and the registry confirms the
//! prior write succeeded.
//!
//! # What's not here
//!
//! * Concurrent-writer locking — the file system is single-writer
//!   in practice for the orchestrator's deploy shape (one process
//!   per project). Multi-writer comes with a real backend.
//! * GC / retention — packs accumulate forever today. A retention
//!   policy lives one slice up.
//! * Index / search — `list_pack_ids` walks the directory; if
//!   that's slow at scale we add an index file. Today it isn't.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crucible_core::{
    AuditPack, AuditSignature, PromotionDecision, PromotionRecord, RevertInstructions,
};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors from `FileRegistry` operations.
#[derive(Debug, Error)]
pub enum RegistryError {
    /// Filesystem I/O failure. The wrapped `io::Error` carries the
    /// kind (NotFound, PermissionDenied, etc.) for callers that need
    /// to branch.
    #[error("io error at {path}: {source}")]
    Io {
        /// Filesystem path the operation was on.
        path: String,
        /// Underlying io::Error.
        #[source]
        source: io::Error,
    },

    /// Pack id is empty or contains characters that wouldn't be
    /// safe as a filename component (`/`, `\`, `..`, ASCII control).
    #[error("pack id {id:?} contains characters that are not safe for the registry layout")]
    UnsafePackId {
        /// The offending id.
        id: String,
    },

    /// Project name is empty or contains unsafe characters.
    #[error(
        "project name {project:?} contains characters that are not safe for the registry layout"
    )]
    UnsafeProjectName {
        /// The offending name.
        project: String,
    },

    /// `put_pack` was called with an id that already exists, but the
    /// stored bytes don't match the bytes about to be written. The
    /// registry refuses rather than overwriting — a real conflict
    /// means the orchestrator's run-id allocation has collided.
    #[error("pack id {id:?} already exists with different content (existing digest: {existing_digest:?}, new digest: {new_digest:?})")]
    Conflict {
        /// The clashing pack id.
        id: String,
        /// SHA-256 of the existing bytes (`sha256:<hex>`).
        existing_digest: String,
        /// SHA-256 of the new bytes (`sha256:<hex>`).
        new_digest: String,
    },

    /// Serialize failed (practically unreachable for well-formed
    /// `AuditPack` / `AuditSignature`; surfaced for defence-in-depth).
    #[error("serialization failed: {0}")]
    Serialize(#[from] serde_json::Error),

    /// On-disk pack bytes failed to deserialize. Indicates corruption
    /// or someone editing files by hand.
    #[error("pack {id:?} on disk failed to deserialize: {detail}")]
    CorruptPack {
        /// Pack id.
        id: String,
        /// Parser detail.
        detail: String,
    },

    /// On-disk signature bytes failed to deserialize.
    #[error("signature for pack {id:?} on disk failed to deserialize: {detail}")]
    CorruptSignature {
        /// Pack id.
        id: String,
        /// Parser detail.
        detail: String,
    },
}

// ---------------------------------------------------------------------------
// FileRegistry
// ---------------------------------------------------------------------------

/// File-backed registry. Cheap to construct (just stores a root
/// path); `new()` ensures the layout subdirectories exist.
#[derive(Debug, Clone)]
pub struct FileRegistry {
    root: PathBuf,
}

impl FileRegistry {
    /// Open (or create) a registry rooted at `root`. The directory
    /// is created if missing along with the `packs/` and `champions/`
    /// subdirectories.
    pub fn new(root: impl AsRef<Path>) -> Result<Self, RegistryError> {
        let root = root.as_ref().to_path_buf();
        Self::ensure_dir(&root)?;
        Self::ensure_dir(&root.join("packs"))?;
        Self::ensure_dir(&root.join("champions"))?;
        Ok(Self { root })
    }

    /// Filesystem root of the registry.
    pub fn root(&self) -> &Path {
        &self.root
    }

    // ---- pack operations ----

    /// Persist a pack + its signature. Idempotent on bytes; conflicts
    /// on byte-mismatch.
    pub fn put_pack(&self, pack: &AuditPack, sig: &AuditSignature) -> Result<(), RegistryError> {
        check_pack_id(&pack.pack_id)?;
        let pack_bytes = pack.to_canonical_json().map_err(|e| {
            // AuditError → RegistryError::Serialize via its embedded serde_json error
            // is awkward; convert through serde_json instead.
            RegistryError::Serialize(serde_json::Error::io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("canonical_json: {e}"),
            )))
        })?;
        let sig_bytes = serde_json::to_vec_pretty(sig)?;

        let pack_path = self.pack_path(&pack.pack_id);
        let sig_path = self.sig_path(&pack.pack_id);

        // If the pack already exists, only accept identical content.
        if pack_path.exists() {
            let existing = fs::read(&pack_path).map_err(|e| io_err(&pack_path, e))?;
            if existing != pack_bytes {
                return Err(RegistryError::Conflict {
                    id: pack.pack_id.clone(),
                    existing_digest: crucible_core::audit::sha256_digest_string(&existing),
                    new_digest: crucible_core::audit::sha256_digest_string(&pack_bytes),
                });
            }
            // Bytes match; nothing to do for the pack file. The sig
            // path is overwritten because the signature envelope
            // could in principle differ in the JSON-prettyprint shape
            // even with identical content (e.g. trailing newline). We
            // re-write atomically anyway.
        }

        atomic_write(&pack_path, &pack_bytes)?;
        atomic_write(&sig_path, &sig_bytes)?;
        Ok(())
    }

    /// Retrieve a pack + its signature by id. Returns `Ok(None)` for
    /// a missing pack (not an error).
    pub fn get_pack(
        &self,
        pack_id: &str,
    ) -> Result<Option<(AuditPack, AuditSignature)>, RegistryError> {
        check_pack_id(pack_id)?;
        let pack_path = self.pack_path(pack_id);
        if !pack_path.exists() {
            return Ok(None);
        }
        let pack_json = fs::read_to_string(&pack_path).map_err(|e| io_err(&pack_path, e))?;
        let pack: AuditPack =
            AuditPack::from_json(&pack_json).map_err(|e| RegistryError::CorruptPack {
                id: pack_id.to_string(),
                detail: e.to_string(),
            })?;

        let sig_path = self.sig_path(pack_id);
        let sig_json = fs::read_to_string(&sig_path).map_err(|e| io_err(&sig_path, e))?;
        let sig: AuditSignature =
            AuditSignature::from_json(&sig_json).map_err(|e| RegistryError::CorruptSignature {
                id: pack_id.to_string(),
                detail: e.to_string(),
            })?;

        Ok(Some((pack, sig)))
    }

    /// List every pack id stored in the registry, sorted lexically.
    /// Walks the `packs/` directory — O(n) on the number of packs.
    pub fn list_pack_ids(&self) -> Result<Vec<String>, RegistryError> {
        let dir = self.root.join("packs");
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir).map_err(|e| io_err(&dir, e))? {
            let entry = entry.map_err(|e| io_err(&dir, e))?;
            let name = entry.file_name();
            // Look for `<id>.json` only; skip `.sig` and stray files.
            if let Some(s) = name.to_str() {
                if let Some(stem) = s.strip_suffix(".json") {
                    out.push(stem.to_string());
                }
            }
        }
        out.sort();
        Ok(out)
    }

    // ---- champion alias ----

    /// Set the current champion for `project`. Atomic on the same
    /// filesystem (tmp+rename).
    pub fn set_champion(&self, project: &str, pack_id: &str) -> Result<(), RegistryError> {
        check_project(project)?;
        check_pack_id(pack_id)?;
        let path = self.champion_path(project);
        // Newline at end so `cat` from a shell prints cleanly.
        let mut bytes = pack_id.as_bytes().to_vec();
        bytes.push(b'\n');
        atomic_write(&path, &bytes)
    }

    /// Get the current champion's pack id for `project`. `Ok(None)`
    /// if no champion is set yet.
    pub fn get_champion(&self, project: &str) -> Result<Option<String>, RegistryError> {
        check_project(project)?;
        let path = self.champion_path(project);
        if !path.exists() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path).map_err(|e| io_err(&path, e))?;
        Ok(Some(raw.trim().to_string()))
    }

    // ---- internal helpers ----

    fn pack_path(&self, id: &str) -> PathBuf {
        self.root.join("packs").join(format!("{id}.json"))
    }

    fn sig_path(&self, id: &str) -> PathBuf {
        self.root.join("packs").join(format!("{id}.json.sig"))
    }

    fn champion_path(&self, project: &str) -> PathBuf {
        self.root.join("champions").join(format!("{project}.txt"))
    }

    fn ensure_dir(p: &Path) -> Result<(), RegistryError> {
        fs::create_dir_all(p).map_err(|e| io_err(p, e))
    }
}

// ---------------------------------------------------------------------------
// prepare_lineage
// ---------------------------------------------------------------------------

/// Build the `promotion_history` + `revert_instructions` slots for a
/// new pack from the previous champion. Stateless — no I/O — so the
/// orchestrator can call this with whatever previous-champion bytes
/// it has on hand.
///
/// The returned `Vec<PromotionRecord>` is the full chain:
/// `prev.promotion_history + [PromotionRecord::from(prev)]`. Newest
/// entry last, matching the field's documented convention.
///
/// The returned `Option<RevertInstructions>` is `Some` iff
/// `prev.training_config` is populated (we need the URI + digest to
/// fill the rollback fields). `alias_swap_command` is constructed
/// from `project` and the prev pack id.
pub fn prepare_lineage(
    prev: &AuditPack,
    project: &str,
) -> (Vec<PromotionRecord>, Option<RevertInstructions>) {
    let mut history = prev.promotion_history.clone();
    history.push(PromotionRecord {
        pack_id: prev.pack_id.clone(),
        created_at: prev.created_at.clone(),
        decision: decision_label(&prev.promotion_decision).to_string(),
        // `None` when prev didn't carry a training_config — honest
        // "unknown" rather than a fake-defaulted empty string.
        // Validation accepts None; serde skips serializing.
        model_digest: prev
            .training_config
            .as_ref()
            .map(|t| t.model_digest.clone()),
        parent_pack_id: history.last().map(|r| r.pack_id.clone()),
    });

    let revert = prev.training_config.as_ref().map(|tc| RevertInstructions {
        previous_champion_pack_id: prev.pack_id.clone(),
        previous_champion_model_uri: tc.model_uri.clone(),
        previous_champion_digest: tc.model_digest.clone(),
        alias_swap_command: format!(
            "crucible registry alias-swap {project} --to {pack_id}",
            pack_id = prev.pack_id
        ),
        notes: None,
    });

    (history, revert)
}

fn decision_label(d: &PromotionDecision) -> &'static str {
    match d {
        PromotionDecision::Promote { .. } => "promote",
        PromotionDecision::Reject { .. } => "reject",
        PromotionDecision::NeedsReview { .. } => "needsReview",
    }
}

// ---------------------------------------------------------------------------
// Atomic write helper
// ---------------------------------------------------------------------------

/// Write `bytes` to `path` atomically — write to `<path>.tmp`, fsync,
/// then `rename`. POSIX rename(2) is atomic on the same filesystem,
/// and Windows `MoveFileEx` with `MOVEFILE_REPLACE_EXISTING` matches
/// — `std::fs::rename` uses the latter on Windows.
pub fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), RegistryError> {
    let tmp = tmp_path(path);
    {
        let mut f = fs::File::create(&tmp).map_err(|e| io_err(&tmp, e))?;
        f.write_all(bytes).map_err(|e| io_err(&tmp, e))?;
        // fsync the data so a crash between rename and the kernel's
        // writeback doesn't surface a 0-byte file post-recovery.
        // Windows fsync is sync_data on the handle; std::fs::File::sync_data
        // delegates appropriately.
        f.sync_data().map_err(|e| io_err(&tmp, e))?;
    }
    fs::rename(&tmp, path).map_err(|e| io_err(path, e))?;
    Ok(())
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

fn io_err(path: &Path, source: io::Error) -> RegistryError {
    RegistryError::Io {
        path: path.display().to_string(),
        source,
    }
}

// ---------------------------------------------------------------------------
// Input validation
// ---------------------------------------------------------------------------

fn check_pack_id(id: &str) -> Result<(), RegistryError> {
    if !is_safe_id(id) {
        return Err(RegistryError::UnsafePackId { id: id.to_string() });
    }
    Ok(())
}

fn check_project(project: &str) -> Result<(), RegistryError> {
    if !is_safe_id(project) {
        return Err(RegistryError::UnsafeProjectName {
            project: project.to_string(),
        });
    }
    Ok(())
}

/// Allow alphanumerics, `-`, `_`, `.`. Reject `/`, `\`, ASCII control,
/// path-traversal `..`, and the empty string. UUIDv7 ids and our
/// `support-triage`-style project names both pass.
fn is_safe_id(s: &str) -> bool {
    if s.is_empty() || s == "." || s == ".." {
        return false;
    }
    s.chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !s.contains("..")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_core::{
        AdapterSpec, AuditPack, AuditSignature, CheckKind, CheckOutcome, EvalSetRef, ModelRef,
        PromotionDecision, Reason, TrainingConfig, SCHEMA_VERSION,
    };
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn fixture_signing_key_hex() -> String {
        let mut s = String::with_capacity(64);
        use std::fmt::Write;
        for b in 0u8..32 {
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn make_pack(pack_id: &str, with_training_config: bool) -> AuditPack {
        AuditPack {
            schema_version: SCHEMA_VERSION.into(),
            pack_id: pack_id.into(),
            created_at: "2026-04-24T12:00:00Z".to_string(),
            model_ref: ModelRef {
                name: "test-model".into(),
                base: "meta-llama/Llama-3.1-8B-Instruct".into(),
                version: "v1".into(),
                format: "safetensors".into(),
                adapter: None,
            },
            eval_set_ref: EvalSetRef {
                id: "eval-test".into(),
                version: "1".into(),
            },
            promotion_decision: PromotionDecision::Promote {
                reasons: vec![Reason {
                    metric: None,
                    check: CheckKind::MinEvalSize { required: 1 },
                    outcome: CheckOutcome::Passed,
                    detail: "ok".into(),
                }],
            },
            drift_trigger: None,
            data_provenance: None,
            training_config: if with_training_config {
                Some(TrainingConfig {
                    run_id: format!("run-{pack_id}"),
                    base_model: "meta-llama/Llama-3.1-8B-Instruct".into(),
                    adapter: AdapterSpec {
                        kind: "lora".into(),
                        r: 16,
                        alpha: 32,
                    },
                    epochs: 3,
                    batch_size: 16,
                    seed_material: format!("seed-{pack_id}"),
                    total_steps: 100,
                    model_digest: format!("sha256:digest-{pack_id}"),
                    model_uri: format!("s3://bucket/{pack_id}/final.safetensors"),
                })
            } else {
                None
            },
            promotion_history: Vec::new(),
            revert_instructions: None,
            extensions: BTreeMap::new(),
        }
    }

    fn sign_pack(pack: &AuditPack) -> AuditSignature {
        crucible_core::audit::sign(pack, &fixture_signing_key_hex()).unwrap()
    }

    // ---- basics ----

    #[test]
    fn new_creates_layout_dirs() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        assert!(r.root().join("packs").is_dir());
        assert!(r.root().join("champions").is_dir());
    }

    #[test]
    fn put_then_get_round_trips() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        let pack = make_pack("pack-001", true);
        let sig = sign_pack(&pack);
        r.put_pack(&pack, &sig).unwrap();
        let (got_pack, got_sig) = r.get_pack("pack-001").unwrap().unwrap();
        assert_eq!(got_pack, pack);
        assert_eq!(got_sig, sig);
    }

    #[test]
    fn get_missing_returns_none() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        assert!(r.get_pack("not-there").unwrap().is_none());
    }

    // ---- idempotency + conflict ----

    #[test]
    fn put_idempotent_on_identical_bytes() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        let pack = make_pack("pack-002", false);
        let sig = sign_pack(&pack);
        r.put_pack(&pack, &sig).unwrap();
        // Same bytes twice — no-op, no error.
        r.put_pack(&pack, &sig).unwrap();
    }

    #[test]
    fn put_conflicts_on_different_bytes_for_same_id() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        let pack_a = make_pack("pack-003", false);
        let sig_a = sign_pack(&pack_a);
        r.put_pack(&pack_a, &sig_a).unwrap();

        // Different content under the same id → Conflict.
        let mut pack_b = pack_a.clone();
        pack_b.created_at = "2099-01-01T00:00:00Z".into();
        let sig_b = sign_pack(&pack_b);
        let err = r.put_pack(&pack_b, &sig_b).unwrap_err();
        match err {
            RegistryError::Conflict {
                id,
                existing_digest,
                new_digest,
            } => {
                assert_eq!(id, "pack-003");
                assert!(existing_digest.starts_with("sha256:"));
                assert!(new_digest.starts_with("sha256:"));
                assert_ne!(existing_digest, new_digest);
            }
            other => panic!("expected Conflict, got {other:?}"),
        }
    }

    // ---- list ----

    #[test]
    fn list_pack_ids_returns_sorted() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        for id in ["c", "a", "b"] {
            let p = make_pack(id, false);
            let s = sign_pack(&p);
            r.put_pack(&p, &s).unwrap();
        }
        assert_eq!(r.list_pack_ids().unwrap(), vec!["a", "b", "c"]);
    }

    // ---- champion alias ----

    #[test]
    fn champion_set_get_round_trips() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        assert!(r.get_champion("support-triage").unwrap().is_none());
        r.set_champion("support-triage", "pack-007").unwrap();
        assert_eq!(
            r.get_champion("support-triage").unwrap(),
            Some("pack-007".to_string())
        );
        // Overwrite — atomic-write should replace, not duplicate.
        r.set_champion("support-triage", "pack-008").unwrap();
        assert_eq!(
            r.get_champion("support-triage").unwrap(),
            Some("pack-008".to_string())
        );
    }

    // ---- safety ----

    #[test]
    fn rejects_unsafe_pack_ids() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        for bad in ["", ".", "..", "../escape", "a/b", "a\\b", "with space"] {
            let err = r.get_pack(bad).unwrap_err();
            assert!(
                matches!(err, RegistryError::UnsafePackId { .. }),
                "expected UnsafePackId for {bad:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn rejects_unsafe_project_names() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        for bad in ["", "..", "a/b"] {
            let err = r.set_champion(bad, "pack-001").unwrap_err();
            assert!(matches!(err, RegistryError::UnsafeProjectName { .. }));
        }
    }

    // ---- prepare_lineage ----

    #[test]
    fn prepare_lineage_first_promotion_no_history() {
        // Fresh project — no previous pack at all. `prepare_lineage`
        // is only called when there IS a previous champion, but the
        // case where prev itself has empty history exercises the
        // entry-creation path.
        let prev = make_pack("pack-root", true);
        let (history, revert) = prepare_lineage(&prev, "support-triage");
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].pack_id, "pack-root");
        assert_eq!(history[0].decision, "promote");
        assert!(history[0].parent_pack_id.is_none());
        let r = revert.expect("training_config supplied → revert instructions");
        assert_eq!(r.previous_champion_pack_id, "pack-root");
        assert!(r.previous_champion_digest.starts_with("sha256:"));
        assert!(r.alias_swap_command.contains("support-triage"));
        assert!(r.alias_swap_command.contains("pack-root"));
    }

    #[test]
    fn prepare_lineage_appends_to_existing_history() {
        let mut prev = make_pack("pack-current", true);
        prev.promotion_history = vec![
            PromotionRecord {
                pack_id: "pack-grand".into(),
                created_at: "2026-01-01T00:00:00Z".into(),
                decision: "promote".into(),
                model_digest: Some("sha256:grand".into()),
                parent_pack_id: None,
            },
            PromotionRecord {
                pack_id: "pack-parent".into(),
                created_at: "2026-02-01T00:00:00Z".into(),
                decision: "promote".into(),
                model_digest: Some("sha256:parent".into()),
                parent_pack_id: Some("pack-grand".into()),
            },
        ];
        let (history, _) = prepare_lineage(&prev, "support-triage");
        assert_eq!(history.len(), 3);
        assert_eq!(history[2].pack_id, "pack-current");
        assert_eq!(
            history[2].parent_pack_id.as_deref(),
            Some("pack-parent"),
            "newest entry should chain to the prior newest"
        );
    }

    #[test]
    fn prepare_lineage_no_training_config_yields_no_revert() {
        let prev = make_pack("pack-no-tc", false);
        let (_history, revert) = prepare_lineage(&prev, "support-triage");
        assert!(
            revert.is_none(),
            "without training_config the registry can't fill revert URI / digest"
        );
    }

    #[test]
    fn prepare_lineage_decision_label_matches_promote_reject_review() {
        for (decision, expected) in [
            (PromotionDecision::Promote { reasons: vec![] }, "promote"),
            (PromotionDecision::Reject { reasons: vec![] }, "reject"),
            (
                PromotionDecision::NeedsReview { reasons: vec![] },
                "needsReview",
            ),
        ] {
            let mut prev = make_pack("pack-x", true);
            prev.promotion_decision = decision;
            let (history, _) = prepare_lineage(&prev, "p");
            assert_eq!(history.last().unwrap().decision, expected);
        }
    }

    // ---- end-to-end: register → swap champion → fetch chain ----

    #[test]
    fn full_promotion_lineage_round_trips_through_registry() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();

        // Pack A (root)
        let pack_a = make_pack("pack-A", true);
        let sig_a = sign_pack(&pack_a);
        r.put_pack(&pack_a, &sig_a).unwrap();
        r.set_champion("support-triage", &pack_a.pack_id).unwrap();

        // Pack B (promotes off A)
        let prev_id = r.get_champion("support-triage").unwrap().unwrap();
        let (prev_pack, _) = r.get_pack(&prev_id).unwrap().unwrap();
        let (history_b, revert_b) = prepare_lineage(&prev_pack, "support-triage");
        let mut pack_b = make_pack("pack-B", true);
        pack_b.promotion_history = history_b;
        pack_b.revert_instructions = revert_b;
        let sig_b = sign_pack(&pack_b);
        r.put_pack(&pack_b, &sig_b).unwrap();
        r.set_champion("support-triage", &pack_b.pack_id).unwrap();

        // Pack C (promotes off B). The chain in C should be [A, B].
        let prev_id = r.get_champion("support-triage").unwrap().unwrap();
        let (prev_pack, _) = r.get_pack(&prev_id).unwrap().unwrap();
        let (history_c, revert_c) = prepare_lineage(&prev_pack, "support-triage");
        assert_eq!(history_c.len(), 2);
        assert_eq!(history_c[0].pack_id, "pack-A");
        assert_eq!(history_c[1].pack_id, "pack-B");
        assert_eq!(
            history_c[1].parent_pack_id.as_deref(),
            Some("pack-A"),
            "newest history entry chains backward"
        );
        assert!(revert_c.is_some());
        let revert_c = revert_c.unwrap();
        assert_eq!(revert_c.previous_champion_pack_id, "pack-B");
    }

    // ---- corruption surface ----

    #[test]
    fn corrupt_pack_on_disk_returns_typed_error() {
        let tmp = TempDir::new().unwrap();
        let r = FileRegistry::new(tmp.path()).unwrap();
        // Hand-write a non-JSON file at the pack path.
        let path = tmp.path().join("packs").join("bad.json");
        fs::write(&path, b"{not json").unwrap();
        let sig_path = tmp.path().join("packs").join("bad.json.sig");
        fs::write(&sig_path, b"{}").unwrap();
        let err = r.get_pack("bad").unwrap_err();
        assert!(matches!(err, RegistryError::CorruptPack { .. }));
    }
}
