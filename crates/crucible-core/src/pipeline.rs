//! Pipeline document — the `.crucible.yaml` shape.
//!
//! This is a Phase-0 stub. It models enough structure to parse the
//! example pipeline and drive validation (graph-level — DAG-ness,
//! dangling edges, unique ids). Operator configs stay as an opaque
//! `serde_json::Value` until we register a kind registry; mapping
//! each kind to a typed config schema lands with the trainer /
//! evaluator / promote / audit operators in Phase 1–6.
//!
//! We use `serde_json::Value` (not `serde_yaml::Value`) for opaque
//! config fields — it round-trips through YAML via serde's own
//! visitors and plays nicely with `schemars::JsonSchema` derivation.
//! The cost is losing YAML-specific features (anchors, tagged
//! scalars) inside config blocks, which no operator config needs.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The root pipeline document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
#[schemars(
    title = "Pipeline",
    description = "A Crucible pipeline document (.crucible.yaml)"
)]
pub struct Pipeline {
    /// Document schema version. Must equal [`crate::SCHEMA_VERSION`].
    pub schema_version: String,

    /// Stable unique id (UUIDv4/v7 recommended).
    pub id: String,

    /// Human-facing pipeline name.
    pub name: String,

    /// Optional long description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// Declared parameters, resolved at run time.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub parameters: Vec<Parameter>,

    /// Triggers that fire the pipeline without user interaction.
    /// An empty list means the pipeline is manual-only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub triggers: Vec<Trigger>,

    /// Operator instances that make up the graph.
    pub nodes: Vec<Node>,

    /// Directed edges between node ports.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub edges: Vec<Edge>,

    /// Free-form metadata. Never load-bearing for execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

/// A declared pipeline parameter, bound at run time from the run
/// context.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Parameter {
    /// Parameter identifier — referenced as `${name}` inside configs.
    pub name: String,

    /// Declared type. Validation that values match their declared
    /// type happens at `resolve` time in the orchestrator, not here.
    #[serde(rename = "type")]
    pub kind: String,

    /// Optional default when the run context doesn't supply a value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<serde_json::Value>,

    /// Human-facing description shown in the UI.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,

    /// When `true`, the run context must supply a value; `default` is
    /// ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<bool>,
}

/// One operator instance in the pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Node {
    /// Stable id, unique within the pipeline.
    pub id: String,

    /// Operator kind discriminant (`source.csv`, `train.hf.causalLM`,
    /// `eval.run`, `promote.decide`, `audit.emit`, …). Open string —
    /// validated against the registered operator set at load time.
    pub kind: String,

    /// Optional display name shown on the canvas. Falls back to
    /// `kind` when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// Canvas position. UI hint only — never load-bearing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position: Option<Position>,

    /// Operator-specific configuration. Shape depends on `kind`.
    /// Validated against the operator's registered config schema by
    /// the runtime — this crate doesn't introspect it.
    #[serde(default, skip_serializing_if = "is_null_value")]
    pub config: serde_json::Value,
}

fn is_null_value(v: &serde_json::Value) -> bool {
    v.is_null()
}

/// A node's canvas position, in flow-space pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Position {
    /// Horizontal coordinate.
    pub x: f64,
    /// Vertical coordinate.
    pub y: f64,
}

/// A directed connection between two ports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub struct Edge {
    /// Stable id, unique within the pipeline.
    pub id: String,

    /// Upstream port.
    pub from: PortRef,

    /// Downstream port.
    pub to: PortRef,
}

/// A reference to a specific port on a specific node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PortRef {
    /// Node id the port belongs to.
    pub node: String,
    /// Port name (e.g. `in`, `out`, `model`, `train`, `test`).
    pub port: String,
}

/// Triggers fire a pipeline without a human clicking Run.
///
/// `DriftSignal` is the interesting one — see `PLAN.md` §2. Cron is
/// there because it's expected; `Manual` and `Webhook` round out the
/// set of common run initiators.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum Trigger {
    /// Quartz-style 7-field CRON: `sec min hour dom month dow year`.
    Cron {
        /// The cron expression.
        cron: String,
    },

    /// Fire when a drift signal over `dataset` crosses `threshold`.
    DriftSignal {
        /// Signal name (e.g. `embeddingMMD`, `evalScorePSI`,
        /// `feedbackScore`, `nullRate`).
        signal: String,
        /// Named dataset the signal is computed over.
        dataset: String,
        /// Trigger threshold — signal value must exceed this to fire.
        threshold: f64,
        /// Rolling window the signal is averaged over (e.g. `7d`).
        window: String,
        /// Minimum gap between two consecutive fires (e.g. `24h`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cooldown: Option<String>,
    },

    /// Human-initiated only — never fires on its own.
    Manual,

    /// HTTP POST to a caller-provided URL fires the pipeline.
    Webhook {
        /// Target URL.
        url: String,
    },
}

impl Pipeline {
    /// Parse a pipeline from a YAML string.
    ///
    /// Returns a typed error suitable for CLI display.
    pub fn from_yaml(yaml: &str) -> Result<Self, serde_yaml::Error> {
        serde_yaml::from_str(yaml)
    }

    /// Serialize the pipeline to a YAML string.
    pub fn to_yaml(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimal_pipeline_roundtrips() {
        let yaml = r#"
schemaVersion: "1.0"
id: 018f5a3c-e7b7-7b7b-a000-000000000000
name: tiny
nodes:
  - id: src
    kind: source.csv
    config: { path: in.csv }
  - id: sink
    kind: sink.csv
    config: { path: out.csv }
edges:
  - id: e1
    from: { node: src, port: out }
    to:   { node: sink, port: in }
"#;
        let p = Pipeline::from_yaml(yaml).expect("parses");
        assert_eq!(p.schema_version, "1.0");
        assert_eq!(p.nodes.len(), 2);
        assert_eq!(p.edges.len(), 1);
        // Round-trip preserves shape (field order may differ, so
        // reparse rather than string-compare).
        let out = p.to_yaml().unwrap();
        let p2 = Pipeline::from_yaml(&out).unwrap();
        assert_eq!(p, p2);
    }

    #[test]
    fn trigger_variants_tag_correctly() {
        let yaml = r#"
schemaVersion: "1.0"
id: x
name: t
triggers:
  - kind: cron
    cron: "0 3 * * * * *"
  - kind: driftSignal
    signal: embeddingMMD
    dataset: tickets.prod
    threshold: 0.08
    window: 7d
  - kind: manual
nodes: []
"#;
        let p = Pipeline::from_yaml(yaml).expect("parses");
        assert_eq!(p.triggers.len(), 3);
        assert!(matches!(p.triggers[0], Trigger::Cron { .. }));
        assert!(matches!(p.triggers[1], Trigger::DriftSignal { .. }));
        assert!(matches!(p.triggers[2], Trigger::Manual));
    }
}
