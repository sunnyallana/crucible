//! Audit packs — the signed bundle emitted on every promotion.
//!
//! # The USP, in one artifact
//!
//! Every auto-promotion produces one of these. An auditor opens a
//! pack and reads:
//!
//! 1. What model was promoted, and from what base.
//! 2. What eval set scored it.
//! 3. The promotion rule that was applied and how the challenger
//!    cleared it — pre-formatted reason strings, no prose writing.
//! 4. If drift triggered the run, the drift signals and their
//!    values at fire time.
//! 5. When the pack was written, in caller-supplied ISO-8601.
//! 6. A SHA-256 fingerprint of the canonical content, plus a
//!    detached ed25519 signature.
//!
//! The auditor's tooling verifies the signature and the digest
//! independently, then reads the content. "Could this pack have
//! been tampered with between emit and audit?" is answered by
//! cryptography, not by trust in the platform.
//!
//! # Byte-reproducibility
//!
//! Two emits of the same logical event produce byte-identical
//! packs. That's load-bearing — regulators compare packs from
//! different archival systems and expect a match. We achieve it by:
//!
//! * Using `BTreeMap` for every map-shaped field, so JSON keys
//!   serialize in sorted order.
//! * Using `serde_json`'s `to_vec` (ryu-backed float formatting is
//!   deterministic per f64 value).
//! * Taking `createdAt` as an input rather than calling
//!   `SystemTime::now()` — the caller owns wall-clock time so the
//!   pack stays a pure function of its inputs.
//! * Relying on the upstream deterministic bootstrap in
//!   `crucible-core::promotion::decide` — the promotion decision
//!   record is already byte-stable for the same score inputs.
//!
//! # Article 11 Annex IV — typed content
//!
//! The pack carries four typed slots beyond the core decision:
//! [`DataProvenance`] (datasets + digests + consent basis),
//! [`TrainingConfig`] (deterministic training record),
//! `promotion_history: Vec<`[`PromotionRecord`]`>` (lineage), and
//! [`RevertInstructions`] (operator rollback runbook). Each slot is
//! optional / Vec — minimal packs (created before a registry layer
//! is wired up) serialize without those keys, so committed minimal
//! packs stay byte-reproducible.
//!
//! # Still deferred
//!
//! PDF rendering and tar bundling are presentation-layer work — the
//! signed JSON is what auditor tooling actually ingests; nicer
//! formats are downstream. The cosign OCI envelope wraps the same
//! ed25519 primitives we already emit; swap is transparent to the
//! signed content. The free-form `extensions` bag survives so
//! one-off content can land without a schema-version bump.

use std::collections::BTreeMap;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::drift::DriftReport;
use crate::promotion::PromotionDecision;
use crate::SCHEMA_VERSION;

/// Ed25519 algorithm identifier in signature envelopes. Encoded per
/// [JOSE alg](https://www.rfc-editor.org/rfc/rfc8037), lowercased to
/// keep cosign/sigstore parsers happy.
const ALG_ED25519: &str = "ed25519";

/// SHA-256 prefix used in the digest envelope — matches
/// sigstore/cosign convention so audit tooling doesn't need a
/// Crucible-specific parser.
const DIGEST_PREFIX_SHA256: &str = "sha256:";

// ---------------------------------------------------------------------------
// Document types
// ---------------------------------------------------------------------------

/// The audit pack content — everything the auditor reads.
///
/// Serializes to canonical JSON via [`AuditPack::to_canonical_json`].
/// That byte stream is what gets digested and signed; don't invent
/// another serializer for it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[schemars(
    title = "AuditPack",
    description = "A Crucible audit pack — signed bundle emitted on every promotion"
)]
pub struct AuditPack {
    /// Document schema version. Must equal [`crate::SCHEMA_VERSION`].
    pub schema_version: String,

    /// Stable pack id. Typically a UUIDv7 minted at emit time by the
    /// caller — NOT derived from the content so two different emits
    /// of the same logical event are still distinguishable in the
    /// registry. (The content digest handles content equality.)
    pub pack_id: String,

    /// Caller-supplied wall-clock time the pack was emitted, as an
    /// ISO-8601 / RFC-3339 string. Captured exactly as provided —
    /// no parsing, no normalization, no default.
    pub created_at: String,

    /// Pointer to the model this pack certifies. Weights aren't in
    /// the pack; a registry-resolvable ref is.
    pub model_ref: ModelRef,

    /// Pointer to the eval set the decision ran against.
    pub eval_set_ref: EvalSetRef,

    /// The full promotion decision — variant (Promote / Reject /
    /// NeedsReview) plus per-check Reason records. Lifted verbatim
    /// from `crucible-core::promotion::decide`.
    pub promotion_decision: PromotionDecision,

    /// Optional drift report if the run was drift-triggered. Absent
    /// for cron / manual runs; present for `Trigger::DriftSignal`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_trigger: Option<DriftReport>,

    /// Article 11 Annex IV — *data and data governance*. Which
    /// datasets fed training, with content digests, redaction info,
    /// consent basis, and capture timestamps. Optional today
    /// because there's no dataset registry to source it from
    /// automatically; populated by the orchestrator when one lands.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data_provenance: Option<DataProvenance>,

    /// Article 11 Annex IV — *training process*. The deterministic
    /// record of "what was trained, how" — base model, adapter,
    /// hyperparameters, deterministic seed, total steps actually
    /// executed, content digest of the produced weights. Populated
    /// by the orchestrator from `TrainingRequest` + `Completion`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_config: Option<TrainingConfig>,

    /// Article 11 Annex IV / SR 11-7 — *change history*. Newest-last
    /// list of prior promotion records in this lineage so the
    /// auditor can walk the chain without a registry round-trip.
    /// Each entry has a parent_pack_id pointing further backward.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promotion_history: Vec<PromotionRecord>,

    /// Operator-facing rollback recipe — what to do if this
    /// promotion has to be undone. Carried in the pack so an
    /// auditor reading it months later can verify the rollback path
    /// existed at the time of promotion (and was not reconstructed
    /// post-hoc).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revert_instructions: Option<RevertInstructions>,

    /// Free-form extension bag for one-off content that doesn't
    /// justify a typed slot yet. Empty by default. New, well-known
    /// content keys should graduate to a typed field via a schema
    /// version bump rather than living here forever.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

// ---------------------------------------------------------------------------
// Article 11 Annex IV — typed pack content
// ---------------------------------------------------------------------------

/// Data-and-governance section. One entry per dataset that
/// contributed to training.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DataProvenance {
    /// Datasets used. Order is preserved for reproducible packs.
    pub datasets: Vec<DatasetRef>,
}

/// One dataset reference inside [`DataProvenance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct DatasetRef {
    /// Stable id — `"tickets.prod"`, `"hr.bench.v3"`, etc.
    pub id: String,
    /// Version pin at training time (commit, snapshot id, semver).
    pub version: String,
    /// Content digest of the dataset bytes, `sha256:<hex>` form.
    /// Two trainings of "the same dataset" with different digests
    /// produce different audit packs — an auditable property.
    pub content_digest: String,
    /// Records actually used (after sampling / filtering). Comparing
    /// to row counts in the source dataset surfaces silent drops.
    pub sample_count: u64,
    /// PII / sensitive fields stripped before training. Lifted
    /// verbatim from the connector configuration (e.g. `redactPII:
    /// true` on `source.servicenow` in the pipeline document).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub redacted_fields: Vec<String>,
    /// Legal/consent basis the auditor will check. Free-form string
    /// because the right phrasing varies by jurisdiction (`"GDPR
    /// Article 6(1)(f) — legitimate interest"`, `"HIPAA covered
    /// entity, treatment use"`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consent_basis: Option<String>,
    /// ISO-8601 capture timestamp — when this snapshot of the
    /// dataset was pulled. Caller-supplied for byte-reproducibility.
    pub captured_at: String,
}

/// Training-process section. Mirrors what was supplied to (and
/// returned by) the trainer worker — the orchestrator collapses
/// `TrainingRequest` + `Completion` into this one struct.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct TrainingConfig {
    /// Run id the orchestrator assigned at dispatch.
    pub run_id: String,
    /// Base model the trainer started from (resolved name).
    pub base_model: String,
    /// Adapter family + hyperparameters.
    pub adapter: AdapterSpec,
    /// Number of training epochs requested.
    pub epochs: u32,
    /// Per-step batch size requested.
    pub batch_size: u32,
    /// Determinism seed — the same string passed in `seed_material`
    /// of `TrainingRequest`. Two runs with this seed produce
    /// byte-identical weights.
    pub seed_material: String,
    /// Total steps actually executed (from the `Completion` event).
    pub total_steps: u64,
    /// Content digest of the produced weights (`sha256:<hex>`).
    pub model_digest: String,
    /// Object-store URI where the weights were registered.
    pub model_uri: String,
}

/// LoRA / QLoRA / full-finetune adapter specification, as the
/// trainer worker's `AdapterConfig` carried it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct AdapterSpec {
    /// `"lora" | "qlora" | "full"`.
    pub kind: String,
    /// LoRA / QLoRA rank.
    pub r: u32,
    /// LoRA / QLoRA alpha scaling factor.
    pub alpha: u32,
}

/// One entry in the change history. Each entry pins what was
/// promoted (model digest, when known), when (`created_at`), and
/// what came before (`parent_pack_id`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct PromotionRecord {
    /// Pack id of the prior promotion event.
    pub pack_id: String,
    /// ISO-8601 timestamp of the prior event.
    pub created_at: String,
    /// `"promote" | "reject" | "needsReview"`.
    pub decision: String,
    /// Content digest of the model under that promotion. `None`
    /// when the predecessor pack didn't carry a `training_config`
    /// — an honest "we don't know" rather than fake-defaulting.
    /// When `Some`, must be `sha256:`-prefixed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_digest: Option<String>,
    /// Parent pack id — the promotion this one replaced. `None`
    /// only at the chain root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_pack_id: Option<String>,
}

/// Operator runbook for undoing this promotion. Carried in the
/// pack rather than the registry so the auditor can verify the
/// runbook existed at promotion time, not reconstructed after.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct RevertInstructions {
    /// Pack id to roll back to.
    pub previous_champion_pack_id: String,
    /// Object-store URI of the previous champion's weights.
    pub previous_champion_model_uri: String,
    /// Content digest of those weights.
    pub previous_champion_digest: String,
    /// Concrete shell command (or registry call) to execute the
    /// alias swap. Free-form because the shape varies by deploy
    /// target — Kubernetes Service patch, Bentoml alias swap,
    /// `crucible registry alias-swap …`, etc.
    pub alias_swap_command: String,
    /// Optional human-facing notes (TTL, rollback validation steps,
    /// who to notify).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Model pointer inside an audit pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct ModelRef {
    /// Human-facing name.
    pub name: String,
    /// Base model id (e.g. `"meta-llama/Llama-3.1-8B-Instruct"`).
    pub base: String,
    /// Version / lineage identifier.
    pub version: String,
    /// Weight format — matches `PLAN.md` §8 ModelRef format set.
    pub format: String,
    /// Optional adapter ref (LoRA / QLoRA / full-finetune identifier).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
}

/// Eval-set pointer inside an audit pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct EvalSetRef {
    /// Eval-set id.
    pub id: String,
    /// Eval-set version. Promotions resolve against a single version.
    pub version: String,
}

// ---------------------------------------------------------------------------
// Signature envelope
// ---------------------------------------------------------------------------

/// Detached signature envelope. Written alongside the pack as a
/// separate file (`<pack>.sig`) so the auditor's tooling can verify
/// without parsing the pack itself first.
///
/// Structure matches sigstore's "simple signing" shape: `{algorithm,
/// publicKey, digest, signature}` with hex encoding. Hex over base64
/// so that the file is grep-able and a human can eyeball-compare two
/// signatures for drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct AuditSignature {
    /// Algorithm identifier. Always `"ed25519"` in v1.
    pub algorithm: String,
    /// Signer's verifying key, hex-encoded (32 bytes → 64 chars).
    pub public_key: String,
    /// Content digest in `"sha256:<hex>"` form — matches cosign.
    pub digest: String,
    /// Ed25519 signature, hex-encoded (64 bytes → 128 chars).
    pub signature: String,
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Errors from emitting or verifying an audit pack.
#[derive(Debug, Error)]
pub enum AuditError {
    /// Signing-key material couldn't be decoded from hex.
    #[error("signing key: expected 32 bytes of hex, got {len} chars")]
    BadSigningKeyLength {
        /// Character count seen.
        len: usize,
    },

    /// Verifying-key material couldn't be decoded.
    #[error("verifying key: expected 32 bytes of hex, got {len} chars")]
    BadVerifyingKeyLength {
        /// Character count seen.
        len: usize,
    },

    /// Signature material couldn't be decoded.
    #[error("signature: expected 64 bytes of hex, got {len} chars")]
    BadSignatureLength {
        /// Character count seen.
        len: usize,
    },

    /// Hex decode failed on one of the above fields.
    #[error("invalid hex in {field}: {detail}")]
    BadHex {
        /// Which field failed.
        field: &'static str,
        /// Parser detail.
        detail: String,
    },

    /// Signature envelope declared an algorithm this build can't
    /// verify.
    #[error("unsupported signature algorithm {alg:?}, expected {expected:?}")]
    UnsupportedAlgorithm {
        /// Algorithm found.
        alg: String,
        /// Algorithm supported.
        expected: &'static str,
    },

    /// Envelope `digest` didn't match the recomputed digest of the
    /// pack bytes. Distinct from signature failure — this catches
    /// "pack was modified after digesting, before signing" cases
    /// before the crypto check does.
    #[error("digest mismatch: envelope {envelope:?} vs recomputed {recomputed:?}")]
    DigestMismatch {
        /// Digest from the signature envelope.
        envelope: String,
        /// Digest recomputed from the pack bytes.
        recomputed: String,
    },

    /// ed25519 verification returned an error (wrong key, tampered
    /// content, bogus signature — the library doesn't distinguish).
    #[error("signature verification failed")]
    BadSignature,

    /// Underlying crypto library couldn't construct a key from the
    /// supplied bytes.
    #[error("key construction failed: {0}")]
    BadKey(String),

    /// Canonical serialization of the pack failed. Practically
    /// impossible for well-typed content, but we forward the serde
    /// error verbatim if it ever happens.
    #[error("canonical serialization failed: {0}")]
    SerializationFailed(String),
}

/// Document-validation errors for the audit pack itself (distinct
/// from signature errors above).
#[derive(Debug, Error, PartialEq)]
pub enum AuditValidationError {
    /// Document declared a schema version this build can't read.
    #[error("schemaVersion {found:?} is not supported (this build reads {expected:?})")]
    SchemaVersion {
        /// Version from the document.
        found: String,
        /// Version this build supports.
        expected: &'static str,
    },

    /// `packId` is empty.
    #[error("packId is empty")]
    EmptyPackId,

    /// `createdAt` is empty — caller must always supply a timestamp.
    #[error("createdAt is empty")]
    EmptyCreatedAt,

    /// Model ref is missing a required field.
    #[error("modelRef field {field:?} is empty")]
    EmptyModelRefField {
        /// Offending field name.
        field: &'static str,
    },

    /// Eval-set ref is missing a required field.
    #[error("evalSetRef field {field:?} is empty")]
    EmptyEvalSetRefField {
        /// Offending field name.
        field: &'static str,
    },

    /// `dataProvenance.datasets` is present but empty. We only
    /// reject the empty-list case — a pack with no provenance at
    /// all is fine (the field is omitted), but `{"datasets": []}` is
    /// almost always a misconfigured emit.
    #[error("dataProvenance.datasets is empty (omit the field instead)")]
    EmptyDataProvenance,

    /// A dataset entry has an empty required field.
    #[error("dataProvenance.datasets[{index}] field {field:?} is empty")]
    EmptyDatasetField {
        /// Index of the offending entry.
        index: usize,
        /// Field name.
        field: &'static str,
    },

    /// A dataset's `content_digest` doesn't start with `"sha256:"`.
    /// Loose validation — we don't recompute the hash, but a
    /// malformed prefix is almost always a bug.
    #[error(
        "dataProvenance.datasets[{index}] content_digest must start with 'sha256:', got {got:?}"
    )]
    BadDatasetDigest {
        /// Index of the offending entry.
        index: usize,
        /// Value seen.
        got: String,
    },

    /// `trainingConfig` has an empty required field.
    #[error("trainingConfig field {field:?} is empty")]
    EmptyTrainingConfigField {
        /// Field name.
        field: &'static str,
    },

    /// `trainingConfig.modelDigest` doesn't start with `"sha256:"`.
    #[error("trainingConfig.modelDigest must start with 'sha256:', got {got:?}")]
    BadTrainingConfigDigest {
        /// Value seen.
        got: String,
    },

    /// A `promotionHistory` entry has an empty required field.
    #[error("promotionHistory[{index}] field {field:?} is empty")]
    EmptyPromotionHistoryField {
        /// Index of the offending entry.
        index: usize,
        /// Field name.
        field: &'static str,
    },

    /// A `promotionHistory` entry has a non-canonical `decision` value.
    #[error(
        "promotionHistory[{index}] decision must be one of \"promote\", \"reject\", \
         \"needsReview\"; got {got:?}"
    )]
    BadPromotionHistoryDecision {
        /// Index of the offending entry.
        index: usize,
        /// Value seen.
        got: String,
    },

    /// A `promotionHistory` entry has a `model_digest` that doesn't
    /// start with `"sha256:"`. `None` is allowed (the honest
    /// "unknown" form); only Some-with-bad-prefix is rejected.
    #[error("promotionHistory[{index}] model_digest must start with 'sha256:', got {got:?}")]
    BadPromotionHistoryDigest {
        /// Index of the offending entry.
        index: usize,
        /// Value seen.
        got: String,
    },

    /// `revertInstructions` has an empty required field.
    #[error("revertInstructions field {field:?} is empty")]
    EmptyRevertInstructionsField {
        /// Field name.
        field: &'static str,
    },
}

// ---------------------------------------------------------------------------
// Canonical serialization + digest
// ---------------------------------------------------------------------------

impl AuditPack {
    /// Serialize to canonical JSON bytes. This is the byte stream
    /// that gets digested and signed — don't substitute another
    /// serializer or two emits won't byte-match.
    ///
    /// Key ordering is guaranteed by the `BTreeMap` fields in the
    /// type and by `serde_json::Map` defaulting to BTreeMap-backed
    /// sorted order. Float formatting is by ryu and is deterministic
    /// per f64 value.
    pub fn to_canonical_json(&self) -> Result<Vec<u8>, AuditError> {
        serde_json::to_vec(self).map_err(|e| AuditError::SerializationFailed(e.to_string()))
    }

    /// SHA-256 of the canonical bytes, formatted `"sha256:<hex>"`.
    /// Matches the digest-string convention sigstore/cosign emit.
    pub fn content_digest(&self) -> Result<String, AuditError> {
        let bytes = self.to_canonical_json()?;
        Ok(sha256_digest_string(&bytes))
    }
}

/// SHA-256 over raw bytes, formatted `"sha256:<hex>"`.
pub fn sha256_digest_string(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let out = hasher.finalize();
    let mut s = String::with_capacity(DIGEST_PREFIX_SHA256.len() + 64);
    s.push_str(DIGEST_PREFIX_SHA256);
    for b in out.iter() {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// Sign / verify
// ---------------------------------------------------------------------------

/// Generate a fresh ed25519 keypair using the OS CSPRNG. Returns
/// `(signing_key_hex, verifying_key_hex)` — both 64-char lowercase
/// hex, ready to round-trip through [`sign`] and [`verify`].
///
/// The signing key is the 32-byte ed25519 seed; the verifying key
/// is the corresponding 32-byte public key. Callers that store the
/// signing key in a secret manager (OS keyring, vault, HSM) should
/// hex-encode it on store and hex-decode on retrieve so the on-wire
/// format never sees raw bytes.
pub fn generate_keypair() -> (String, String) {
    let mut csprng = rand_core::OsRng;
    let sk = SigningKey::generate(&mut csprng);
    let vk: VerifyingKey = sk.verifying_key();
    (hex_encode(&sk.to_bytes()), hex_encode(vk.as_bytes()))
}

/// Derive the verifying key from a hex-encoded signing key. Used
/// when an operator has the signing key in a keyring and wants to
/// confirm which verifying key it pairs with — without round-tripping
/// through a sign call.
pub fn derive_verifying_key(signing_key_hex: &str) -> Result<String, AuditError> {
    let sk_bytes = decode_key_hex(signing_key_hex, "signingKey", 32)?;
    let sk_arr: [u8; 32] = sk_bytes
        .try_into()
        .map_err(|_| AuditError::BadSigningKeyLength {
            len: signing_key_hex.len(),
        })?;
    let sk = SigningKey::from_bytes(&sk_arr);
    let vk: VerifyingKey = sk.verifying_key();
    Ok(hex_encode(vk.as_bytes()))
}

/// Sign a pack with `signing_key_hex` (32 bytes, hex-encoded) and
/// return the detached envelope.
pub fn sign(pack: &AuditPack, signing_key_hex: &str) -> Result<AuditSignature, AuditError> {
    let sk_bytes = decode_key_hex(signing_key_hex, "signingKey", 32)?;
    let sk_arr: [u8; 32] = sk_bytes
        .try_into()
        .map_err(|_| AuditError::BadSigningKeyLength {
            len: signing_key_hex.len(),
        })?;
    let sk = SigningKey::from_bytes(&sk_arr);
    let vk: VerifyingKey = sk.verifying_key();

    let bytes = pack.to_canonical_json()?;
    let digest = sha256_digest_string(&bytes);
    let sig: Signature = sk.sign(&bytes);

    metrics::counter!("crucible_audit_packs_emitted_total").increment(1);

    Ok(AuditSignature {
        algorithm: ALG_ED25519.into(),
        public_key: hex_encode(vk.as_bytes()),
        digest,
        signature: hex_encode(&sig.to_bytes()),
    })
}

/// Verify a pack against its envelope. Returns `Ok(())` when every
/// check passes. Mismatch errors are typed so the CLI can surface a
/// specific failure reason rather than a generic "bad signature".
pub fn verify(pack: &AuditPack, envelope: &AuditSignature) -> Result<(), AuditError> {
    if envelope.algorithm != ALG_ED25519 {
        return Err(AuditError::UnsupportedAlgorithm {
            alg: envelope.algorithm.clone(),
            expected: ALG_ED25519,
        });
    }

    // Digest check first — catches tampering before the crypto layer
    // does, with a more specific error message.
    let bytes = pack.to_canonical_json()?;
    let recomputed = sha256_digest_string(&bytes);
    if recomputed != envelope.digest {
        return Err(AuditError::DigestMismatch {
            envelope: envelope.digest.clone(),
            recomputed,
        });
    }

    // Decode key + signature, then verify.
    let vk_bytes = decode_key_hex(&envelope.public_key, "publicKey", 32)?;
    let vk_arr: [u8; 32] = vk_bytes
        .try_into()
        .map_err(|_| AuditError::BadVerifyingKeyLength {
            len: envelope.public_key.len(),
        })?;
    let vk = VerifyingKey::from_bytes(&vk_arr).map_err(|e| AuditError::BadKey(e.to_string()))?;

    let sig_bytes = decode_key_hex(&envelope.signature, "signature", 64)?;
    let sig_arr: [u8; 64] = sig_bytes
        .try_into()
        .map_err(|_| AuditError::BadSignatureLength {
            len: envelope.signature.len(),
        })?;
    let sig = Signature::from_bytes(&sig_arr);

    vk.verify(&bytes, &sig)
        .map_err(|_| AuditError::BadSignature)
}

// ---------------------------------------------------------------------------
// Parse helpers
// ---------------------------------------------------------------------------

impl AuditPack {
    /// Parse from canonical JSON bytes (round-trip from
    /// [`AuditPack::to_canonical_json`]).
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

impl AuditSignature {
    /// Parse from the `.sig` JSON file.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Shape-validate an audit pack. Signature checks are separate —
/// call [`verify`] for those.
pub fn validate(pack: &AuditPack) -> Result<(), AuditValidationError> {
    if pack.schema_version != SCHEMA_VERSION {
        return Err(AuditValidationError::SchemaVersion {
            found: pack.schema_version.clone(),
            expected: SCHEMA_VERSION,
        });
    }
    if pack.pack_id.is_empty() {
        return Err(AuditValidationError::EmptyPackId);
    }
    if pack.created_at.is_empty() {
        return Err(AuditValidationError::EmptyCreatedAt);
    }
    if pack.model_ref.name.is_empty() {
        return Err(AuditValidationError::EmptyModelRefField { field: "name" });
    }
    if pack.model_ref.base.is_empty() {
        return Err(AuditValidationError::EmptyModelRefField { field: "base" });
    }
    if pack.model_ref.version.is_empty() {
        return Err(AuditValidationError::EmptyModelRefField { field: "version" });
    }
    if pack.model_ref.format.is_empty() {
        return Err(AuditValidationError::EmptyModelRefField { field: "format" });
    }
    if pack.eval_set_ref.id.is_empty() {
        return Err(AuditValidationError::EmptyEvalSetRefField { field: "id" });
    }
    if pack.eval_set_ref.version.is_empty() {
        return Err(AuditValidationError::EmptyEvalSetRefField { field: "version" });
    }
    if let Some(prov) = &pack.data_provenance {
        validate_data_provenance(prov)?;
    }
    if let Some(tc) = &pack.training_config {
        validate_training_config(tc)?;
    }
    for (i, rec) in pack.promotion_history.iter().enumerate() {
        validate_promotion_record(rec, i)?;
    }
    if let Some(rev) = &pack.revert_instructions {
        validate_revert_instructions(rev)?;
    }
    Ok(())
}

fn validate_data_provenance(p: &DataProvenance) -> Result<(), AuditValidationError> {
    if p.datasets.is_empty() {
        return Err(AuditValidationError::EmptyDataProvenance);
    }
    for (index, ds) in p.datasets.iter().enumerate() {
        let bad = |field: &'static str| -> Result<(), AuditValidationError> {
            Err(AuditValidationError::EmptyDatasetField { index, field })
        };
        if ds.id.is_empty() {
            bad("id")?;
        }
        if ds.version.is_empty() {
            bad("version")?;
        }
        if ds.captured_at.is_empty() {
            bad("capturedAt")?;
        }
        if ds.content_digest.is_empty() {
            bad("contentDigest")?;
        }
        if !ds.content_digest.starts_with(DIGEST_PREFIX_SHA256) {
            return Err(AuditValidationError::BadDatasetDigest {
                index,
                got: ds.content_digest.clone(),
            });
        }
    }
    Ok(())
}

fn validate_training_config(tc: &TrainingConfig) -> Result<(), AuditValidationError> {
    let bad = |field: &'static str| -> Result<(), AuditValidationError> {
        Err(AuditValidationError::EmptyTrainingConfigField { field })
    };
    if tc.run_id.is_empty() {
        bad("runId")?;
    }
    if tc.base_model.is_empty() {
        bad("baseModel")?;
    }
    if tc.adapter.kind.is_empty() {
        bad("adapter.kind")?;
    }
    if tc.seed_material.is_empty() {
        bad("seedMaterial")?;
    }
    if tc.model_uri.is_empty() {
        bad("modelUri")?;
    }
    if tc.model_digest.is_empty() {
        bad("modelDigest")?;
    }
    if !tc.model_digest.starts_with(DIGEST_PREFIX_SHA256) {
        return Err(AuditValidationError::BadTrainingConfigDigest {
            got: tc.model_digest.clone(),
        });
    }
    Ok(())
}

fn validate_promotion_record(
    r: &PromotionRecord,
    index: usize,
) -> Result<(), AuditValidationError> {
    let bad = |field: &'static str| -> Result<(), AuditValidationError> {
        Err(AuditValidationError::EmptyPromotionHistoryField { index, field })
    };
    if r.pack_id.is_empty() {
        bad("packId")?;
    }
    if r.created_at.is_empty() {
        bad("createdAt")?;
    }
    // `model_digest` is Option — Some must be sha256-prefixed; None
    // is the honest "we don't know" form (predecessor pack didn't
    // carry training_config).
    if let Some(d) = &r.model_digest {
        if d.is_empty() {
            bad("modelDigest")?;
        }
        if !d.starts_with(DIGEST_PREFIX_SHA256) {
            return Err(AuditValidationError::BadPromotionHistoryDigest {
                index,
                got: d.clone(),
            });
        }
    }
    match r.decision.as_str() {
        "promote" | "reject" | "needsReview" => {}
        other => {
            return Err(AuditValidationError::BadPromotionHistoryDecision {
                index,
                got: other.to_string(),
            });
        }
    }
    Ok(())
}

fn validate_revert_instructions(r: &RevertInstructions) -> Result<(), AuditValidationError> {
    let bad = |field: &'static str| -> Result<(), AuditValidationError> {
        Err(AuditValidationError::EmptyRevertInstructionsField { field })
    };
    if r.previous_champion_pack_id.is_empty() {
        bad("previousChampionPackId")?;
    }
    if r.previous_champion_model_uri.is_empty() {
        bad("previousChampionModelUri")?;
    }
    if r.previous_champion_digest.is_empty() {
        bad("previousChampionDigest")?;
    }
    if r.alias_swap_command.is_empty() {
        bad("aliasSwapCommand")?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Hex helpers — tiny, inline, avoids a hex crate dep
// ---------------------------------------------------------------------------

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn decode_key_hex(s: &str, field: &'static str, want: usize) -> Result<Vec<u8>, AuditError> {
    if s.len() != want * 2 {
        return match field {
            "signingKey" => Err(AuditError::BadSigningKeyLength { len: s.len() }),
            "publicKey" => Err(AuditError::BadVerifyingKeyLength { len: s.len() }),
            "signature" => Err(AuditError::BadSignatureLength { len: s.len() }),
            _ => Err(AuditError::BadHex {
                field,
                detail: format!("wrong length: {}", s.len()),
            }),
        };
    }
    let mut out = Vec::with_capacity(want);
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let hi = hex_nibble(bytes[i]).ok_or_else(|| AuditError::BadHex {
            field,
            detail: format!("non-hex char at position {i}"),
        })?;
        let lo = hex_nibble(bytes[i + 1]).ok_or_else(|| AuditError::BadHex {
            field,
            detail: format!("non-hex char at position {}", i + 1),
        })?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(10 + b - b'a'),
        b'A'..=b'F' => Some(10 + b - b'A'),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::promotion::{CheckKind, CheckOutcome, PromotionDecision, Reason};

    /// Deterministic test key. 32 bytes derived from a known seed; NOT
    /// for production. Matches the seed used in `examples/audit-signing.key`.
    fn test_signing_key_bytes() -> [u8; 32] {
        let mut k = [0u8; 32];
        for (i, b) in k.iter_mut().enumerate() {
            *b = i as u8;
        }
        k
    }

    fn test_signing_key_hex() -> String {
        hex_encode(&test_signing_key_bytes())
    }

    fn sample_pack() -> AuditPack {
        AuditPack {
            schema_version: SCHEMA_VERSION.into(),
            pack_id: "018f5a3c-e7b7-7b7b-a003-000000000000".into(),
            created_at: "2026-04-24T12:00:00Z".into(),
            model_ref: ModelRef {
                name: "Support triage classifier".into(),
                base: "meta-llama/Llama-3.1-8B-Instruct".into(),
                version: "v17".into(),
                format: "safetensors".into(),
                adapter: Some("lora-r16-a32".into()),
            },
            eval_set_ref: EvalSetRef {
                id: "eval-support-v7".into(),
                version: "7".into(),
            },
            promotion_decision: PromotionDecision::Promote {
                reasons: vec![Reason {
                    metric: Some("categoryExactMatch".into()),
                    check: CheckKind::MustBeat {
                        delta: 0.01,
                        confidence: 0.95,
                    },
                    outcome: CheckOutcome::Passed,
                    detail: "categoryExactMatch: mean Δ +0.0500 — passed".into(),
                }],
            },
            drift_trigger: None,
            data_provenance: None,
            training_config: None,
            promotion_history: Vec::new(),
            revert_instructions: None,
            extensions: BTreeMap::new(),
        }
    }

    fn sample_dataset() -> DatasetRef {
        DatasetRef {
            id: "tickets.prod".into(),
            version: "2026-04-24".into(),
            content_digest: "sha256:c0ffee".into(),
            sample_count: 12_345,
            redacted_fields: vec!["email".into(), "phone".into()],
            consent_basis: Some("GDPR Article 6(1)(f)".into()),
            captured_at: "2026-04-24T11:30:00Z".into(),
        }
    }

    fn sample_training_config() -> TrainingConfig {
        TrainingConfig {
            run_id: "run-loop-demo".into(),
            base_model: "meta-llama/Llama-3.1-8B-Instruct".into(),
            adapter: AdapterSpec {
                kind: "lora".into(),
                r: 16,
                alpha: 32,
            },
            epochs: 3,
            batch_size: 16,
            seed_material: "seed-c0ffee".into(),
            total_steps: 1500,
            model_digest: "sha256:beefface".into(),
            model_uri: "s3://crucible/models/run-loop-demo/final.safetensors".into(),
        }
    }

    fn sample_revert() -> RevertInstructions {
        RevertInstructions {
            previous_champion_pack_id: "018f5a3c-e7b7-7b7b-a003-prev0000000".into(),
            previous_champion_model_uri: "s3://crucible/models/v16/final.safetensors".into(),
            previous_champion_digest: "sha256:01dface0".into(),
            alias_swap_command:
                "crucible registry alias-swap support-triage --to 018f5a3c-…-prev0000000".into(),
            notes: Some("validate via /healthz before declaring done".into()),
        }
    }

    // ---- shape + validation ----

    #[test]
    fn pack_roundtrips_through_json() {
        let p = sample_pack();
        let bytes = p.to_canonical_json().unwrap();
        let s = std::str::from_utf8(&bytes).unwrap();
        let p2 = AuditPack::from_json(s).unwrap();
        assert_eq!(p, p2);
    }

    #[test]
    fn valid_pack_validates() {
        assert_eq!(validate(&sample_pack()), Ok(()));
    }

    #[test]
    fn rejects_bad_schema_version() {
        let mut p = sample_pack();
        p.schema_version = "0.9".into();
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::SchemaVersion { .. })
        ));
    }

    #[test]
    fn rejects_empty_pack_id() {
        let mut p = sample_pack();
        p.pack_id.clear();
        assert_eq!(validate(&p), Err(AuditValidationError::EmptyPackId));
    }

    #[test]
    fn rejects_empty_created_at() {
        let mut p = sample_pack();
        p.created_at.clear();
        assert_eq!(validate(&p), Err(AuditValidationError::EmptyCreatedAt));
    }

    #[test]
    fn rejects_empty_model_ref_field() {
        let mut p = sample_pack();
        p.model_ref.base.clear();
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::EmptyModelRefField { field: "base" })
        ));
    }

    // ---- typed-content fields: round-trip + validation ----

    #[test]
    fn rich_pack_roundtrips_through_json() {
        let mut p = sample_pack();
        p.data_provenance = Some(DataProvenance {
            datasets: vec![sample_dataset()],
        });
        p.training_config = Some(sample_training_config());
        p.promotion_history = vec![PromotionRecord {
            pack_id: "018f5a3c-e7b7-7b7b-a003-parent00000".into(),
            created_at: "2026-04-17T12:00:00Z".into(),
            decision: "promote".into(),
            model_digest: Some("sha256:01dbeef".into()),
            parent_pack_id: None,
        }];
        p.revert_instructions = Some(sample_revert());
        let bytes = p.to_canonical_json().unwrap();
        let s = std::str::from_utf8(&bytes).unwrap();
        let p2 = AuditPack::from_json(s).unwrap();
        assert_eq!(p, p2);
        assert_eq!(validate(&p), Ok(()));
    }

    #[test]
    fn empty_data_provenance_datasets_rejects() {
        let mut p = sample_pack();
        p.data_provenance = Some(DataProvenance { datasets: vec![] });
        assert_eq!(validate(&p), Err(AuditValidationError::EmptyDataProvenance));
    }

    #[test]
    fn dataset_missing_field_rejects() {
        let mut p = sample_pack();
        let mut ds = sample_dataset();
        ds.id.clear();
        p.data_provenance = Some(DataProvenance { datasets: vec![ds] });
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::EmptyDatasetField {
                index: 0,
                field: "id"
            })
        ));
    }

    #[test]
    fn dataset_bad_digest_prefix_rejects() {
        let mut p = sample_pack();
        let mut ds = sample_dataset();
        ds.content_digest = "md5:abcdef".into();
        p.data_provenance = Some(DataProvenance { datasets: vec![ds] });
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::BadDatasetDigest { .. })
        ));
    }

    #[test]
    fn training_config_missing_field_rejects() {
        let mut p = sample_pack();
        let mut tc = sample_training_config();
        tc.base_model.clear();
        p.training_config = Some(tc);
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::EmptyTrainingConfigField { field: "baseModel" })
        ));
    }

    #[test]
    fn training_config_bad_digest_prefix_rejects() {
        let mut p = sample_pack();
        let mut tc = sample_training_config();
        tc.model_digest = "blake3:c0ffee".into();
        p.training_config = Some(tc);
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::BadTrainingConfigDigest { .. })
        ));
    }

    #[test]
    fn promotion_history_bad_decision_rejects() {
        let mut p = sample_pack();
        p.promotion_history = vec![PromotionRecord {
            pack_id: "x".into(),
            created_at: "y".into(),
            decision: "yolo".into(),
            model_digest: Some("sha256:beef".into()),
            parent_pack_id: None,
        }];
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::BadPromotionHistoryDecision { index: 0, .. })
        ));
    }

    #[test]
    fn revert_instructions_missing_command_rejects() {
        let mut p = sample_pack();
        let mut r = sample_revert();
        r.alias_swap_command.clear();
        p.revert_instructions = Some(r);
        assert!(matches!(
            validate(&p),
            Err(AuditValidationError::EmptyRevertInstructionsField {
                field: "aliasSwapCommand"
            })
        ));
    }

    #[test]
    fn minimal_pack_serializes_without_new_fields() {
        // The new typed fields must serialize as absent when None /
        // empty — otherwise existing committed packs would byte-mismatch
        // a fresh emit.
        let p = sample_pack();
        let bytes = p.to_canonical_json().unwrap();
        let s = std::str::from_utf8(&bytes).unwrap();
        for absent in &[
            "dataProvenance",
            "trainingConfig",
            "promotionHistory",
            "revertInstructions",
        ] {
            assert!(
                !s.contains(absent),
                "minimal pack must not serialize {absent:?} key, got: {s}"
            );
        }
    }

    #[test]
    fn rich_pack_signs_and_verifies() {
        let mut p = sample_pack();
        p.data_provenance = Some(DataProvenance {
            datasets: vec![sample_dataset()],
        });
        p.training_config = Some(sample_training_config());
        p.revert_instructions = Some(sample_revert());
        let env = sign(&p, &test_signing_key_hex()).unwrap();
        verify(&p, &env).expect("rich pack must sign + verify");
    }

    // ---- reproducibility ----

    #[test]
    fn canonical_bytes_byte_reproducible() {
        let p = sample_pack();
        let a = p.to_canonical_json().unwrap();
        let b = p.to_canonical_json().unwrap();
        assert_eq!(a, b, "two serializations must byte-match");
    }

    #[test]
    fn content_digest_matches_sha256_of_bytes() {
        let p = sample_pack();
        let bytes = p.to_canonical_json().unwrap();
        let expected = sha256_digest_string(&bytes);
        assert_eq!(p.content_digest().unwrap(), expected);
    }

    #[test]
    fn digest_starts_with_sha256_prefix() {
        let d = sample_pack().content_digest().unwrap();
        assert!(d.starts_with("sha256:"));
        // 7 (prefix) + 64 (hex) = 71 chars
        assert_eq!(d.len(), 71);
    }

    // ---- sign / verify ----

    #[test]
    fn sign_then_verify_succeeds() {
        let p = sample_pack();
        let env = sign(&p, &test_signing_key_hex()).unwrap();
        assert_eq!(env.algorithm, ALG_ED25519);
        assert_eq!(env.public_key.len(), 64);
        assert_eq!(env.signature.len(), 128);
        assert!(env.digest.starts_with("sha256:"));
        verify(&p, &env).expect("valid pack + envelope must verify");
    }

    #[test]
    fn verify_detects_tampered_content() {
        let p = sample_pack();
        let env = sign(&p, &test_signing_key_hex()).unwrap();
        let mut tampered = p.clone();
        tampered.model_ref.version = "v18".into();
        // Digest check catches it before the ed25519 check does —
        // more specific error for the auditor.
        assert!(matches!(
            verify(&tampered, &env),
            Err(AuditError::DigestMismatch { .. })
        ));
    }

    #[test]
    fn verify_detects_tampered_signature() {
        let p = sample_pack();
        let mut env = sign(&p, &test_signing_key_hex()).unwrap();
        // Flip the first hex char of the signature — digest still
        // matches the unchanged pack, so ed25519 verification is
        // what catches the tampering.
        let mut chars: Vec<char> = env.signature.chars().collect();
        chars[0] = if chars[0] == '0' { '1' } else { '0' };
        env.signature = chars.into_iter().collect();
        assert!(matches!(verify(&p, &env), Err(AuditError::BadSignature)));
    }

    #[test]
    fn verify_rejects_unknown_algorithm() {
        let p = sample_pack();
        let mut env = sign(&p, &test_signing_key_hex()).unwrap();
        env.algorithm = "ecdsa-p256".into();
        assert!(matches!(
            verify(&p, &env),
            Err(AuditError::UnsupportedAlgorithm { .. })
        ));
    }

    #[test]
    fn sign_with_bad_key_length_fails() {
        let p = sample_pack();
        assert!(matches!(
            sign(&p, "abcd"),
            Err(AuditError::BadSigningKeyLength { .. })
        ));
    }

    #[test]
    fn generate_keypair_round_trips_through_sign_and_verify() {
        let (sk, vk) = generate_keypair();
        // Hex shape: 64 chars each (32 bytes hex-encoded).
        assert_eq!(sk.len(), 64);
        assert_eq!(vk.len(), 64);
        // Derived VK matches the one returned alongside the SK.
        assert_eq!(derive_verifying_key(&sk).unwrap(), vk);
        // End-to-end: sign with the fresh key, verify the envelope.
        let p = sample_pack();
        let env = sign(&p, &sk).unwrap();
        assert_eq!(env.public_key, vk);
        verify(&p, &env).expect("freshly generated key signs+verifies");
    }

    #[test]
    fn generate_keypair_yields_fresh_keys_each_call() {
        // OsRng — two consecutive calls must not collide. (One-in-2^256
        // odds; if this flakes the heat death of the universe is
        // already a concern.)
        let (a, _) = generate_keypair();
        let (b, _) = generate_keypair();
        assert_ne!(a, b, "consecutive generate_keypair calls collided");
    }

    #[test]
    fn derive_verifying_key_rejects_bad_input() {
        assert!(matches!(
            derive_verifying_key("abcd"),
            Err(AuditError::BadSigningKeyLength { .. })
        ));
    }

    #[test]
    fn sign_is_deterministic_for_same_inputs() {
        // Ed25519 signatures are deterministic per RFC 8032 — two
        // signings of the same content with the same key produce
        // byte-identical signatures. Load-bearing for byte-reproducible
        // audit packs.
        let p = sample_pack();
        let e1 = sign(&p, &test_signing_key_hex()).unwrap();
        let e2 = sign(&p, &test_signing_key_hex()).unwrap();
        assert_eq!(e1, e2);
    }

    // ---- hex helpers ----

    /// Pins the committed fixture keys under `examples/` to the seed
    /// used in [`test_signing_key_bytes`]. If someone regenerates the
    /// fixture from a different seed, this test catches the drift
    /// before the CI smoke test fails with a cryptic verify error.
    #[test]
    fn fixture_keys_match_committed_hex() {
        let sk = SigningKey::from_bytes(&test_signing_key_bytes());
        let vk = sk.verifying_key();
        assert_eq!(
            hex_encode(&sk.to_bytes()),
            "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
        );
        assert_eq!(
            hex_encode(vk.as_bytes()),
            "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8"
        );
    }

    #[test]
    fn hex_roundtrips() {
        let bytes: Vec<u8> = (0..=255).collect();
        let s = hex_encode(&bytes);
        assert_eq!(s.len(), 512);
        let decoded = decode_key_hex(&s, "publicKey", 256).unwrap();
        assert_eq!(decoded, bytes);
    }

    #[test]
    fn hex_rejects_non_hex() {
        // 64 chars exactly, but 'g' is non-hex.
        let s = format!("g{}", "0".repeat(63));
        assert!(matches!(
            decode_key_hex(&s, "publicKey", 32),
            Err(AuditError::BadHex { .. })
        ));
    }
}
