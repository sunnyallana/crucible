//! Eval set documents — the `.eval.yaml` shape.
//!
//! In Crucible, the eval set is the **center of the product**, not a
//! report card you look at after training. It's a versioned bundle of
//! goldens (test cases) plus the metric catalog that scores them.
//!
//! Every promotion decision resolves against a specific eval-set
//! version. That's load-bearing: a candidate model can only "beat"
//! the champion if they were both scored against the same eval-set
//! version. Bump the eval set (add goldens, change a rubric) and you
//! must re-score the champion against the new version before the
//! next challenger is allowed to compete.
//!
//! # Phase 2 scope
//!
//! Types + serde + JSON Schema derive + topology validation (no
//! metric execution yet). Metric execution — scoring a candidate
//! against the goldens — lands in Phase 2 alongside the `eval.run`
//! operator and its workers.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// An eval set — a versioned collection of goldens plus the metric
/// catalog that scores them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[schemars(
    title = "EvalSet",
    description = "A Crucible eval set document (.eval.yaml)"
)]
pub struct EvalSet {
    /// Document schema version. Must equal [`crate::SCHEMA_VERSION`].
    pub schema_version: String,

    /// Stable unique id — typically a UUID.
    pub id: String,

    /// Human-facing name.
    pub name: String,

    /// Optional description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// Metric catalog keyed by metric id. Goldens reference these by
    /// id in their `metrics` field.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metrics: BTreeMap<String, Metric>,

    /// Test cases. Order matters only for display; promotion logic
    /// aggregates over the whole set.
    pub goldens: Vec<Golden>,
}

/// One test case in an eval set.
///
/// `input` and `expected` are intentionally typed as `serde_json::Value`
/// so goldens can carry either plain text (LLM prompts) or structured
/// payloads (tool-call fixtures, multi-field expected outputs) without
/// the type system forcing a single shape prematurely.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Golden {
    /// Stable id unique within the eval set.
    pub id: String,

    /// Input that will be fed to the model at eval time.
    pub input: serde_json::Value,

    /// Expected output / reference answer / structured assertion.
    /// Shape depends on which metrics apply.
    pub expected: serde_json::Value,

    /// Metric ids (keys in `EvalSet::metrics`) this golden is scored
    /// against. Empty means "score against every metric in the set".
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub metrics: Vec<String>,

    /// Optional free-form metadata — source record id, capture date,
    /// annotator, etc. Carried through to eval reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

/// A named metric — a scoring function plus the arguments it needs.
///
/// Metric *execution* lives in the eval worker; this type is just the
/// declaration of what to run. New metric kinds get new enum
/// variants; serde's `kind` tag keeps YAML authoring readable.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Metric {
    /// Exact string equality on a given field of `expected` /
    /// candidate output. Case-sensitive unless `caseInsensitive` is set.
    ExactMatch {
        /// Field on the expected/candidate payload to compare.
        on: String,
        /// Case-folding before compare. Defaults to `false`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        case_insensitive: Option<bool>,
    },

    /// Candidate's value for `on` must be one of the elements listed
    /// under `on` in the expected payload.
    SetMembership {
        /// Field to pull both candidate and expected-set from.
        on: String,
    },

    /// Candidate's value for `on` must match the regex.
    Regex {
        /// Field to pull candidate value from.
        on: String,
        /// Regex (Rust `regex` crate syntax).
        pattern: String,
    },

    /// Cosine similarity between candidate and expected embeddings
    /// must be above `threshold`. Embedding model configured at the
    /// operator level.
    EmbeddingSimilarity {
        /// Field to pull text to embed from (on both sides).
        on: String,
        /// Similarity floor in [0, 1].
        threshold: f64,
    },

    /// Run an LLM-as-judge with the rubric and return a pass/fail or
    /// graded score. Rubric can be a path to a Markdown file or
    /// inline text.
    LlmJudge {
        /// Rubric reference (file path or inline markdown).
        rubric: String,
        /// Output scale — e.g. `"1-5"`, `"pass-fail"`. Free-form;
        /// the judge worker parses it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scale: Option<String>,
        /// Minimum acceptable score (inclusive). Optional; defaults
        /// to "non-zero".
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threshold: Option<f64>,
    },

    /// ROUGE-N or ROUGE-L over text outputs. Variant selected by
    /// `variant` (e.g. `"rouge-1"`, `"rouge-2"`, `"rouge-l"`).
    /// `on` selects a string field on expected/candidate; when `None`
    /// the value at the root must be a JSON string.
    Rouge {
        /// Which ROUGE variant to compute.
        variant: String,
        /// Field to pull text from. `None` = the value at root.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on: Option<String>,
        /// Minimum acceptable score.
        threshold: f64,
    },

    /// BLEU-4 over text outputs (sentence-level — single
    /// candidate/reference pair). `on` selects a string field;
    /// `None` = the value at root.
    Bleu {
        /// Field to pull text from. `None` = the value at root.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        on: Option<String>,
        /// Minimum acceptable score.
        threshold: f64,
    },

    /// BERTScore on text outputs (needs a scoring model configured
    /// at the operator level).
    BertScore {
        /// Minimum acceptable F1.
        threshold: f64,
    },

    /// A tool-call assertion — the candidate's tool-call sequence
    /// must match the expected sequence by name (optionally by args).
    ToolCallMatch {
        /// When `true`, argument equality is also required.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        match_args: Option<bool>,
    },
}

impl EvalSet {
    /// Parse an eval set from a YAML string.
    pub fn from_yaml(yaml: &str) -> Result<Self, serde_yaml::Error> {
        serde_yaml::from_str(yaml)
    }

    /// Serialize the eval set to a YAML string.
    pub fn to_yaml(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/// Errors surfaced by [`validate`]. Formatted for direct CLI display.
#[derive(Debug, Error, PartialEq)]
pub enum EvalValidationError {
    /// Document declared a schema version this build can't read.
    #[error("schemaVersion {found:?} is not supported (this build reads {expected:?})")]
    SchemaVersion {
        /// Version from the document.
        found: String,
        /// Version this build supports.
        expected: &'static str,
    },

    /// Eval set has no goldens. Legal on disk, but a promotion rule
    /// against an empty eval set is always undefined; reject here.
    #[error("eval set has no goldens")]
    NoGoldens,

    /// Two or more goldens share an id.
    #[error("duplicate golden id {id:?}")]
    DuplicateGoldenId {
        /// The clashing id.
        id: String,
    },

    /// A golden declared an empty id.
    #[error("golden has empty id")]
    EmptyGoldenId,

    /// A golden references a metric id that isn't in the catalog.
    #[error("golden {golden:?} references unknown metric {metric:?}")]
    UnknownMetric {
        /// Golden id.
        golden: String,
        /// The missing metric id.
        metric: String,
    },
}

/// Validate an eval set document.
pub fn validate(eval: &EvalSet) -> Result<(), EvalValidationError> {
    if eval.schema_version != crate::SCHEMA_VERSION {
        return Err(EvalValidationError::SchemaVersion {
            found: eval.schema_version.clone(),
            expected: crate::SCHEMA_VERSION,
        });
    }
    if eval.goldens.is_empty() {
        return Err(EvalValidationError::NoGoldens);
    }

    let mut seen = std::collections::HashSet::with_capacity(eval.goldens.len());
    for g in &eval.goldens {
        if g.id.is_empty() {
            return Err(EvalValidationError::EmptyGoldenId);
        }
        if !seen.insert(g.id.as_str()) {
            return Err(EvalValidationError::DuplicateGoldenId { id: g.id.clone() });
        }
        for metric_ref in &g.metrics {
            if !eval.metrics.contains_key(metric_ref) {
                return Err(EvalValidationError::UnknownMetric {
                    golden: g.id.clone(),
                    metric: metric_ref.clone(),
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_yaml() -> &'static str {
        r#"
schemaVersion: "1.0"
id: eval-1
name: Support triage eval
metrics:
  categoryExactMatch: { kind: exactMatch, on: category }
  urgencyWithinSet:   { kind: setMembership, on: urgency }
  helpfulness:
    kind: llmJudge
    rubric: ./rubrics/helpful.md
    scale: "1-5"
    threshold: 3.0
goldens:
  - id: g1
    input: "My printer is offline and I need to print by 5pm"
    expected:
      category: Hardware
      urgency: [high, critical]
    metrics: [categoryExactMatch, urgencyWithinSet, helpfulness]
"#
    }

    #[test]
    fn minimal_eval_roundtrips() {
        let e = EvalSet::from_yaml(minimal_yaml()).expect("parses");
        assert_eq!(e.schema_version, "1.0");
        assert_eq!(e.goldens.len(), 1);
        assert_eq!(e.metrics.len(), 3);
        let out = e.to_yaml().unwrap();
        let e2 = EvalSet::from_yaml(&out).unwrap();
        assert_eq!(e, e2);
    }

    #[test]
    fn metric_variants_tag_correctly() {
        let e = EvalSet::from_yaml(minimal_yaml()).expect("parses");
        assert!(matches!(
            e.metrics["categoryExactMatch"],
            Metric::ExactMatch { .. }
        ));
        assert!(matches!(
            e.metrics["urgencyWithinSet"],
            Metric::SetMembership { .. }
        ));
        assert!(matches!(e.metrics["helpfulness"], Metric::LlmJudge { .. }));
    }

    #[test]
    fn valid_eval_passes_validation() {
        let e = EvalSet::from_yaml(minimal_yaml()).unwrap();
        assert_eq!(validate(&e), Ok(()));
    }

    #[test]
    fn rejects_bad_schema_version() {
        let mut e = EvalSet::from_yaml(minimal_yaml()).unwrap();
        e.schema_version = "0.9".into();
        assert!(matches!(
            validate(&e),
            Err(EvalValidationError::SchemaVersion { .. })
        ));
    }

    #[test]
    fn rejects_no_goldens() {
        let mut e = EvalSet::from_yaml(minimal_yaml()).unwrap();
        e.goldens.clear();
        assert_eq!(validate(&e), Err(EvalValidationError::NoGoldens));
    }

    #[test]
    fn rejects_duplicate_golden_ids() {
        let mut e = EvalSet::from_yaml(minimal_yaml()).unwrap();
        let dup = e.goldens[0].clone();
        e.goldens.push(dup);
        assert!(matches!(
            validate(&e),
            Err(EvalValidationError::DuplicateGoldenId { .. })
        ));
    }

    #[test]
    fn rejects_unknown_metric_ref() {
        let mut e = EvalSet::from_yaml(minimal_yaml()).unwrap();
        e.goldens[0].metrics.push("ghostMetric".into());
        assert!(matches!(
            validate(&e),
            Err(EvalValidationError::UnknownMetric { .. })
        ));
    }
}
