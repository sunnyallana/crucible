//! Tauri-side application logic for Crucible Studio.
//!
//! IPC surface:
//!
//! * `read_document(path)` — reads + parses + validates one of the
//!   five Crucible document types and returns it as a tagged
//!   [`LoadedDocument`]. The frontend dispatches to the right
//!   viewer on the variant tag. JSON files (audit packs) and YAML
//!   files (everything else) are both supported; we sniff by trying
//!   to parse and use the first variant that fits.
//! * `read_signature(path)` — pulls a sibling `<path>.sig` envelope
//!   when present so the UI can display signature status alongside
//!   an audit pack.
//!
//! Signature *verification* is intentionally not here — that needs
//! key-management UX (which key to verify against, how the user
//! supplied it) that the studio doesn't have yet.

use std::path::PathBuf;

use crucible_core::{
    audit, drift, eval, promotion, validate as validate_pipeline, AuditPack, AuditSignature,
    DriftDoc, EvalSet, Pipeline, PromotionRule,
};
use serde::Serialize;
use thiserror::Error;

/// Errors surfaced to the frontend. `serde::Serialize` so they cross
/// the IPC boundary; the JSON-encoded variant tag drives the
/// frontend's error rendering.
#[derive(Debug, Error, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum StudioError {
    /// Filesystem read failed (bad path, permission denied, etc.).
    #[error("read {path}: {message}")]
    Io {
        /// Path the operation was on.
        path: String,
        /// Human-readable detail.
        message: String,
    },

    /// File didn't parse as any of the supported document types.
    /// The detail enumerates each candidate's parser error so an
    /// operator can see why nothing matched (e.g. "tried as
    /// audit-pack: missing field `packId`").
    #[error("unrecognised document at {path}: {message}")]
    Unrecognised {
        /// Path the operation was on.
        path: String,
        /// Per-candidate parser-error detail.
        message: String,
    },

    /// File parsed but failed structural validation for its type.
    #[error("validate {path}: {message}")]
    Validate {
        /// Path the operation was on.
        path: String,
        /// Validation error.
        message: String,
    },
}

fn io(path: &PathBuf, e: std::io::Error) -> StudioError {
    StudioError::Io {
        path: path.display().to_string(),
        message: e.to_string(),
    }
}

fn validate(path: &str, e: impl std::fmt::Display) -> StudioError {
    StudioError::Validate {
        path: path.to_string(),
        message: e.to_string(),
    }
}

/// One parsed Crucible document, tagged by kind. The frontend
/// dispatches viewers on `kind`. Order of variants here is also the
/// order of try-parse attempts in [`read_document`] — most-distinctive
/// schemas first so disambiguation is unambiguous.
#[derive(Debug, Clone, Serialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase"
)]
pub enum LoadedDocument {
    /// Signed audit pack (`.json`). The variant carries the pack and
    /// any sibling signature envelope so the frontend doesn't need a
    /// second IPC round-trip.
    AuditPack {
        pack: AuditPack,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<AuditSignature>,
    },
    /// `.crucible.yaml` pipeline.
    Pipeline { pipeline: Pipeline },
    /// `.eval.yaml` eval set.
    EvalSet { eval_set: EvalSet },
    /// `.drift.yaml` drift document.
    DriftDoc { drift_doc: DriftDoc },
    /// `.model.yaml` promotion rule.
    PromotionRule { promotion_rule: PromotionRule },
}

/// Read + validate a document. Tries audit-pack JSON first (the
/// only natively-JSON document), then attempts each YAML type in
/// turn. The first parse that succeeds AND validates wins.
#[tauri::command]
fn read_document(path: String) -> Result<LoadedDocument, StudioError> {
    let p = PathBuf::from(&path);
    let body = std::fs::read_to_string(&p).map_err(|e| io(&p, e))?;

    let mut errors: Vec<String> = Vec::new();

    // Audit pack (JSON). Cheap to try first because the file is
    // either JSON or it isn't — failure is immediate.
    match AuditPack::from_json(&body) {
        Ok(pack) => match audit::validate(&pack) {
            Ok(()) => {
                let signature = read_signature_inner(&path)?;
                return Ok(LoadedDocument::AuditPack { pack, signature });
            }
            Err(e) => return Err(validate(&path, e)),
        },
        Err(e) => errors.push(format!("audit-pack: {e}")),
    }

    // YAML candidates. serde_yaml ignores unknown fields by default,
    // so the disambiguation rests on the *required* fields being
    // disjoint across types — see commit notes on each Crucible doc
    // type. We still validate after parse, so a "successful" parse
    // that misses semantic invariants surfaces as Validate error.
    match serde_yaml::from_str::<Pipeline>(&body) {
        Ok(pipeline) => match validate_pipeline(&pipeline) {
            Ok(()) => return Ok(LoadedDocument::Pipeline { pipeline }),
            Err(e) => errors.push(format!("pipeline-validate: {e}")),
        },
        Err(e) => errors.push(format!("pipeline-parse: {e}")),
    }

    match serde_yaml::from_str::<EvalSet>(&body) {
        Ok(eval_set) => match eval::validate(&eval_set) {
            Ok(()) => return Ok(LoadedDocument::EvalSet { eval_set }),
            Err(e) => errors.push(format!("eval-validate: {e}")),
        },
        Err(e) => errors.push(format!("eval-parse: {e}")),
    }

    match serde_yaml::from_str::<DriftDoc>(&body) {
        Ok(drift_doc) => match drift::validate(&drift_doc) {
            Ok(()) => return Ok(LoadedDocument::DriftDoc { drift_doc }),
            Err(e) => errors.push(format!("drift-validate: {e}")),
        },
        Err(e) => errors.push(format!("drift-parse: {e}")),
    }

    match serde_yaml::from_str::<PromotionRule>(&body) {
        Ok(promotion_rule) => match promotion::validate(&promotion_rule) {
            Ok(()) => return Ok(LoadedDocument::PromotionRule { promotion_rule }),
            Err(e) => errors.push(format!("promotion-validate: {e}")),
        },
        Err(e) => errors.push(format!("promotion-parse: {e}")),
    }

    Err(StudioError::Unrecognised {
        path,
        message: errors.join("; "),
    })
}

fn read_signature_inner(pack_path: &str) -> Result<Option<AuditSignature>, StudioError> {
    let p = PathBuf::from(format!("{pack_path}.sig"));
    if !p.exists() {
        return Ok(None);
    }
    let json = std::fs::read_to_string(&p).map_err(|e| io(&p, e))?;
    AuditSignature::from_json(&json)
        .map(Some)
        .map_err(|e| StudioError::Unrecognised {
            path: p.display().to_string(),
            message: format!("signature-parse: {e}"),
        })
}

/// Read the detached signature envelope for an audit pack, if
/// present. Kept as a separate command so the frontend can re-fetch
/// when the user explicitly opens a `.sig` (rare).
#[tauri::command]
fn read_signature(path: String) -> Result<Option<AuditSignature>, StudioError> {
    read_signature_inner(&path)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![read_document, read_signature])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
