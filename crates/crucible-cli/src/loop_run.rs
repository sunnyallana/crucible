//! `loop run` — drive `execute_loop` end-to-end from a YAML config.
//!
//! The config bundles every input the orchestrator needs (ids,
//! timestamps, refs, trigger, rule, scores, driver choices, signing
//! key, output path). Paths inside the YAML are resolved relative
//! to the YAML file's parent directory so the fixture set stays
//! relocatable.
//!
//! Driver choices today are [`TrainerConfig::Fixed`] (pre-computed
//! training outcome) and [`EvalConfig::Fixed`] (pre-computed
//! challenger scores). Real gRPC and real eval-operator drivers slot
//! in as new variants when they ship — the CLI matches on `kind`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use crucible_core::{
    audit::{EvalSetRef, ModelRef},
    drift::{DriftDoc, DriftSamples},
    eval::EvalSet,
    promotion::{PromotionRule, ScoreMatrix},
    SCHEMA_VERSION,
};
use crucible_evaluator::LocalEvalDriver;
use crucible_loop::{
    drivers::{
        fixed::{FixedEvaluator, FixedTrainer},
        grpc::{GrpcAdapterConfig, GrpcTrainer, GrpcTrainerRequest},
    },
    execute_loop, EvalDriver, LoopConfig, LoopOutcome, LoopTrigger, TrainedModel, TrainingDriver,
};
use serde::Deserialize;
use std::collections::BTreeMap;

/// The `loop.yaml` document. `deny_unknown_fields` catches typos —
/// an accidental `outPath` instead of `out` becomes a parse error
/// instead of a silent miss.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct LoopYaml {
    schema_version: String,
    run_id: String,
    pack_id: String,
    created_at: String,
    model_ref: ModelRef,
    eval_set_ref: EvalSetRef,
    trigger: TriggerYaml,
    promotion_rule: PathBuf,
    champion_scores: PathBuf,
    trainer: TrainerYaml,
    evaluator: EvalYaml,
    signing_key: PathBuf,
    out: PathBuf,
    /// Optional registry block. When present, the CLI reads the
    /// previous champion via [`crucible_registry::FileRegistry`],
    /// calls [`crucible_registry::prepare_lineage`] to populate the
    /// new pack's `promotion_history` + `revert_instructions`, then
    /// puts the new pack and swaps the champion alias on a Promote
    /// outcome. Loop core stays pure — all I/O lives in the CLI.
    #[serde(default)]
    registry: Option<RegistryYaml>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RegistryYaml {
    /// Filesystem root of the registry. Resolved relative to the
    /// loop yaml's parent. Created on first use.
    path: PathBuf,
    /// Project name — keys the champion alias.
    project: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum TriggerYaml {
    Drift {
        doc: PathBuf,
        reference: PathBuf,
        current: PathBuf,
    },
    Scheduled,
    Manual,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum TrainerYaml {
    /// Return a pre-computed `TrainedModel` without real compute.
    /// CPU-only demo path; pairs with `evaluator.kind: fixed | local`.
    Fixed {
        model_uri: String,
        digest: String,
        total_steps: u64,
    },
    /// Drive a live Python worker over gRPC. Auto-prefixes
    /// `host:port` with `http://`. The orchestrator owns retry
    /// policy: the driver fails closed; the connect timeout is
    /// configurable but defaults to 5 s.
    Grpc {
        addr: String,
        request: GrpcRequestYaml,
        #[serde(default)]
        connect_timeout_secs: Option<u64>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GrpcRequestYaml {
    base_model: String,
    adapter: GrpcAdapterYaml,
    dataset_ref: String,
    epochs: u32,
    batch_size: u32,
    seed_material: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GrpcAdapterYaml {
    kind: String,
    r: u32,
    alpha: u32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(
    tag = "kind",
    rename_all = "camelCase",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum EvalYaml {
    /// Return a pre-computed `ScoreMatrix` from a JSON file. Use
    /// when challenger scoring happens upstream (other CI step,
    /// notebook, snapshot fixture).
    Fixed { scores: PathBuf },
    /// Run the metric operators in `crucible-evaluator` against an
    /// eval set + per-golden candidate outputs JSON, producing the
    /// score matrix locally. CPU-only operators today (ExactMatch,
    /// SetMembership, Regex, ToolCallMatch); LlmJudge / embedding /
    /// rouge / bleu / bertScore variants fail closed.
    Local {
        eval_set: PathBuf,
        candidate_outputs: PathBuf,
    },
}

pub fn run(config_path: &Path) -> Result<ExitCode> {
    let yaml = std::fs::read_to_string(config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let cfg: LoopYaml = serde_yaml::from_str(&yaml)
        .with_context(|| format!("failed to parse {} as a loop config", config_path.display()))?;
    if cfg.schema_version != SCHEMA_VERSION {
        bail!(
            "schemaVersion {:?} is not supported (this build reads {:?})",
            cfg.schema_version,
            SCHEMA_VERSION
        );
    }

    // Every path in the YAML is resolved relative to the YAML file's
    // parent — otherwise `cargo run -- loop run --config x.yaml`
    // interprets paths relative to the cwd, which is confusing.
    let base = config_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let resolve = |p: &Path| base.join(p);

    // Load sibling documents.
    let rule_path = resolve(&cfg.promotion_rule);
    let rule_yaml = std::fs::read_to_string(&rule_path)
        .with_context(|| format!("failed to read {}", rule_path.display()))?;
    let promotion_rule: PromotionRule =
        PromotionRule::from_yaml(&rule_yaml).with_context(|| {
            format!(
                "failed to parse {} as a promotion rule",
                rule_path.display()
            )
        })?;

    let champ_path = resolve(&cfg.champion_scores);
    let champ_json = std::fs::read_to_string(&champ_path)
        .with_context(|| format!("failed to read {}", champ_path.display()))?;
    let champion_scores: ScoreMatrix = ScoreMatrix::from_json(&champ_json)
        .with_context(|| format!("failed to parse {}", champ_path.display()))?;

    let trigger = build_trigger(&cfg.trigger, &base)?;
    let (mut trainer, trained_model_for_log) = build_trainer(&cfg.trainer);
    let mut evaluator: Box<dyn EvalDriver> = build_evaluator(&cfg.evaluator, &base)?;

    let signing_key_hex = read_signing_key(&resolve(&cfg.signing_key))?;

    // Open the registry (if configured) and pre-load lineage from
    // the previous champion. The loop crate stays pure — only the
    // CLI touches the registry filesystem.
    let registry_handle = match &cfg.registry {
        Some(reg) => Some(open_registry(reg, &base)?),
        None => None,
    };
    let (promotion_history, revert_instructions) = match &registry_handle {
        Some(rh) => match rh.registry.get_champion(&rh.project)? {
            Some(prev_id) => match rh.registry.get_pack(&prev_id)? {
                Some((prev_pack, _sig)) => {
                    let (h, r) = crucible_registry::prepare_lineage(&prev_pack, &rh.project);
                    (h, r)
                }
                None => {
                    // Registry pointed at a champion that's been
                    // GC'd or never committed — fail closed rather
                    // than emit a pack with broken lineage.
                    bail!(
                        "registry champion alias for project {:?} points at pack {:?}, \
                         but the pack is missing from the registry",
                        rh.project,
                        prev_id
                    );
                }
            },
            None => (Vec::new(), None),
        },
        None => (Vec::new(), None),
    };

    let loop_cfg = LoopConfig {
        run_id: cfg.run_id.clone(),
        trigger,
        model_ref: cfg.model_ref,
        eval_set_ref: cfg.eval_set_ref,
        promotion_rule,
        champion_scores,
        created_at: cfg.created_at,
        pack_id: cfg.pack_id.clone(),
        signing_key_hex,
        data_provenance: None,
        training_config: None,
        promotion_history,
        revert_instructions,
    };

    // Local single-threaded runtime keeps the rest of the CLI
    // synchronous — matches `trainer health`'s pattern.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;

    let outcome = rt
        .block_on(async { execute_loop(loop_cfg, trainer.as_mut(), evaluator.as_mut()).await })
        .context("execute_loop")?;

    // Write to disk (and persist to registry on a Promote).
    let exit = emit_outcome(
        &outcome,
        &resolve(&cfg.out),
        &cfg.run_id,
        trained_model_for_log,
    )?;
    if let (Some(rh), LoopOutcome::Promoted { pack, envelope, .. }) = (&registry_handle, &outcome) {
        rh.registry.put_pack(pack, envelope)?;
        rh.registry.set_champion(&rh.project, &cfg.pack_id)?;
        println!(
            "[{}] registered → {} (champion: {})",
            cfg.run_id,
            rh.registry.root().display(),
            rh.project
        );
    }
    Ok(exit)
}

struct RegistryHandle {
    registry: crucible_registry::FileRegistry,
    project: String,
}

fn open_registry(reg: &RegistryYaml, base: &Path) -> Result<RegistryHandle> {
    let path = base.join(&reg.path);
    let registry = crucible_registry::FileRegistry::new(&path)
        .with_context(|| format!("opening registry at {}", path.display()))?;
    Ok(RegistryHandle {
        registry,
        project: reg.project.clone(),
    })
}

fn build_trigger(t: &TriggerYaml, base: &Path) -> Result<LoopTrigger> {
    match t {
        TriggerYaml::Scheduled => Ok(LoopTrigger::Scheduled),
        TriggerYaml::Manual => Ok(LoopTrigger::Manual),
        TriggerYaml::Drift {
            doc,
            reference,
            current,
        } => {
            let doc_path = base.join(doc);
            let doc_yaml = std::fs::read_to_string(&doc_path)
                .with_context(|| format!("failed to read {}", doc_path.display()))?;
            let doc: DriftDoc = DriftDoc::from_yaml(&doc_yaml)
                .with_context(|| format!("failed to parse {}", doc_path.display()))?;

            let ref_path = base.join(reference);
            let ref_json = std::fs::read_to_string(&ref_path)
                .with_context(|| format!("failed to read {}", ref_path.display()))?;
            let reference: DriftSamples = DriftSamples::from_json(&ref_json)
                .with_context(|| format!("failed to parse {}", ref_path.display()))?;

            let cur_path = base.join(current);
            let cur_json = std::fs::read_to_string(&cur_path)
                .with_context(|| format!("failed to read {}", cur_path.display()))?;
            let current: DriftSamples = DriftSamples::from_json(&cur_json)
                .with_context(|| format!("failed to parse {}", cur_path.display()))?;

            Ok(LoopTrigger::Drift {
                doc,
                reference,
                current,
            })
        }
    }
}

fn build_trainer(t: &TrainerYaml) -> (Box<dyn TrainingDriver>, Option<TrainedModel>) {
    match t {
        TrainerYaml::Fixed {
            model_uri,
            digest,
            total_steps,
        } => {
            let m = TrainedModel {
                model_uri: model_uri.clone(),
                digest: digest.clone(),
                total_steps: *total_steps,
            };
            (Box::new(FixedTrainer::ok(m.clone())), Some(m))
        }
        TrainerYaml::Grpc {
            addr,
            request,
            connect_timeout_secs,
        } => {
            let req = GrpcTrainerRequest {
                base_model: request.base_model.clone(),
                adapter: GrpcAdapterConfig {
                    kind: request.adapter.kind.clone(),
                    r: request.adapter.r,
                    alpha: request.adapter.alpha,
                },
                dataset_ref: request.dataset_ref.clone(),
                epochs: request.epochs,
                batch_size: request.batch_size,
                seed_material: request.seed_material.clone(),
            };
            let driver = match connect_timeout_secs {
                Some(secs) => GrpcTrainer::with_connect_timeout(
                    addr.clone(),
                    req,
                    std::time::Duration::from_secs(*secs),
                ),
                None => GrpcTrainer::new(addr.clone(), req),
            };
            // The grpc driver doesn't know the trained-model details
            // until it's drained the stream; the log line at exit
            // skips the digest hint.
            (Box::new(driver), None)
        }
    }
}

fn build_evaluator(e: &EvalYaml, base: &Path) -> Result<Box<dyn EvalDriver>> {
    match e {
        EvalYaml::Fixed { scores } => {
            let path = base.join(scores);
            let json = std::fs::read_to_string(&path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            let scores: ScoreMatrix = ScoreMatrix::from_json(&json)
                .with_context(|| format!("failed to parse {}", path.display()))?;
            Ok(Box::new(FixedEvaluator::ok(scores)))
        }
        EvalYaml::Local {
            eval_set,
            candidate_outputs,
        } => {
            let es_path = base.join(eval_set);
            let es_yaml = std::fs::read_to_string(&es_path)
                .with_context(|| format!("failed to read {}", es_path.display()))?;
            let es: EvalSet = EvalSet::from_yaml(&es_yaml)
                .with_context(|| format!("failed to parse {}", es_path.display()))?;
            crucible_core::eval::validate(&es)
                .with_context(|| format!("eval set invalid: {}", es_path.display()))?;

            let outs_path = base.join(candidate_outputs);
            let outs_json = std::fs::read_to_string(&outs_path)
                .with_context(|| format!("failed to read {}", outs_path.display()))?;
            let outs: BTreeMap<String, serde_json::Value> = serde_json::from_str(&outs_json)
                .with_context(|| {
                    format!(
                        "failed to parse {} as a {{golden_id: candidate_output}} JSON map",
                        outs_path.display()
                    )
                })?;

            let driver = LocalEvalDriver::new(es, outs)
                .context("constructing LocalEvalDriver (regex compile or metric bind)")?;
            Ok(Box::new(driver))
        }
    }
}

fn read_signing_key(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read signing key {}", path.display()))?;
    Ok(raw.trim().to_string())
}

fn emit_outcome(
    outcome: &LoopOutcome,
    out_path: &Path,
    run_id: &str,
    trained: Option<TrainedModel>,
) -> Result<ExitCode> {
    match outcome {
        LoopOutcome::NoDriftDetected { report } => {
            println!(
                "[{run_id}] no-drift — nothing to do ({} signal(s) checked, none tripped)",
                report.scores.len()
            );
            Ok(ExitCode::SUCCESS)
        }
        LoopOutcome::TrainingFailed { error, .. } => {
            eprintln!(
                "[{run_id}] training failed: {} (recoverable: {})",
                error.reason, error.recoverable
            );
            Ok(ExitCode::from(4))
        }
        LoopOutcome::EvalFailed { error, trained, .. } => {
            eprintln!(
                "[{run_id}] eval failed after training to {}: {}",
                trained.digest, error.reason
            );
            Ok(ExitCode::from(5))
        }
        LoopOutcome::Promoted { pack, envelope, .. }
        | LoopOutcome::Rejected { pack, envelope, .. }
        | LoopOutcome::NeedsReview { pack, envelope, .. } => {
            // Serialize via `to_canonical_json` — same bytes as the
            // signing path, so the sig we write next matches the
            // content we just wrote.
            let bytes = pack
                .to_canonical_json()
                .context("serialize canonical JSON")?;
            std::fs::write(out_path, &bytes)
                .with_context(|| format!("failed to write {}", out_path.display()))?;

            let sig_path = sig_path_for(out_path);
            let sig_json =
                serde_json::to_string_pretty(envelope).context("serialize signature envelope")?;
            std::fs::write(&sig_path, sig_json.as_bytes())
                .with_context(|| format!("failed to write {}", sig_path.display()))?;

            let label = match outcome {
                LoopOutcome::Promoted { .. } => "promoted",
                LoopOutcome::Rejected { .. } => "rejected",
                LoopOutcome::NeedsReview { .. } => "needs-review",
                _ => unreachable!(),
            };
            let trained_digest = trained
                .as_ref()
                .map(|m| m.digest.as_str())
                .unwrap_or("<n/a>");
            println!(
                "[{run_id}] {label} — trained {} | pack {} ({} bytes) + {}",
                trained_digest,
                out_path.display(),
                bytes.len(),
                sig_path.display()
            );

            Ok(match outcome {
                LoopOutcome::Promoted { .. } => ExitCode::SUCCESS,
                LoopOutcome::Rejected { .. } => ExitCode::from(2),
                LoopOutcome::NeedsReview { .. } => ExitCode::from(3),
                _ => unreachable!(),
            })
        }
    }
}

fn sig_path_for(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".sig");
    PathBuf::from(s)
}
