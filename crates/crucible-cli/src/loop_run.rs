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
    /// Signing-key reference. Accepts a bare path, a `file:<path>`
    /// URI, or `keyring:<service>:<account>` to pull from the OS
    /// keyring.
    signing_key: String,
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

// Variants are parsed once at CLI startup, never in a hot path —
// the size delta between Fixed and Grpc (with TLS) is irrelevant.
#[allow(clippy::large_enum_variant)]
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
    /// policy: the driver fails closed.
    ///
    /// Three independent deadlines, each optional:
    /// * `connectTimeoutSecs` — bound on dialing the worker
    ///   (defaults to 5 s).
    /// * `requestDeadlineSecs` — bound on the initial
    ///   StartTraining RPC (server returning a streaming response).
    ///   Propagated server-side via tonic's `grpc-timeout` header.
    /// * `eventDeadlineSecs` — bound on the gap between two
    ///   consecutive progress events. Catches a stalled server
    ///   mid-stream where the connection is alive but training has
    ///   wedged. Suitable values are minutes, not seconds — real
    ///   training has natural quiet periods between checkpoints.
    Grpc {
        addr: String,
        request: GrpcRequestYaml,
        #[serde(default)]
        connect_timeout_secs: Option<u64>,
        #[serde(default)]
        request_deadline_secs: Option<u64>,
        #[serde(default)]
        event_deadline_secs: Option<u64>,
        /// Optional mTLS material. When present, the driver dials
        /// over HTTPS and presents the supplied client cert. All
        /// three PEM paths resolve relative to the YAML's parent
        /// (matching the rest of the file).
        #[serde(default)]
        tls: Option<TlsYaml>,
    },
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TlsYaml {
    /// Path to the CA bundle the client trusts to sign the
    /// server's cert. PEM-encoded.
    ca_pem: PathBuf,
    /// Path to the client cert presented for mutual auth. PEM.
    client_cert_pem: PathBuf,
    /// Path to the client key paired with `client_cert_pem`. PEM.
    client_key_pem: PathBuf,
    /// Optional explicit SAN to validate against the server cert.
    /// When omitted, the host portion of `addr` is used — fine for
    /// hostname connects, required when dialing by IP without a
    /// matching IP SAN on the cert.
    #[serde(default)]
    domain_name: Option<String>,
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

pub fn run(config_path: &Path, metrics_addr: Option<&str>) -> Result<ExitCode> {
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
    let (mut trainer, trained_model_for_log) = build_trainer(&cfg.trainer, &base)?;
    let mut evaluator: Box<dyn EvalDriver> = build_evaluator(&cfg.evaluator, &base)?;

    // Bare paths in `signingKey` resolve relative to the YAML's
    // parent (matching the rest of the file); `keyring:…` URIs go
    // through the OS keyring instead.
    let signing_key_hex = crate::signing_key::resolve_uri(&cfg.signing_key, Some(&base))
        .context("resolve signingKey reference")?;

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

    // Multi-thread when the Prometheus exporter is wired up so the
    // exporter's HTTP listener and the loop's gRPC client can run
    // concurrently. Default current_thread otherwise — same shape
    // as before, no overhead added.
    let rt = if metrics_addr.is_some() {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .context("build multi-thread tokio runtime")?
    } else {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("build current_thread tokio runtime")?
    };

    let metrics_addr_owned = metrics_addr.map(|s| s.to_string());
    let cfg_pack_id = cfg.pack_id.clone();
    let cfg_run_id = cfg.run_id.clone();
    let out_path = resolve(&cfg.out);

    let exit = rt.block_on(async move {
        // Install the Prometheus exporter inside the runtime so its
        // HTTP listener spawns on a runtime-owned task. Failure here
        // is fatal — silently degrading to no metrics would hide a
        // misconfigured deploy.
        if let Some(addr) = metrics_addr_owned.as_deref() {
            install_prometheus_exporter(addr)
                .with_context(|| format!("install Prometheus exporter on {addr}"))?;
            eprintln!("metrics endpoint: http://{addr}/metrics");
        }

        let outcome = execute_loop(loop_cfg, trainer.as_mut(), evaluator.as_mut())
            .await
            .context("execute_loop")?;

        let exit = emit_outcome(&outcome, &out_path, &cfg_run_id, trained_model_for_log)?;
        if let (Some(rh), LoopOutcome::Promoted { pack, envelope, .. }) =
            (&registry_handle, &outcome)
        {
            rh.registry.put_pack(pack, envelope)?;
            rh.registry.set_champion(&rh.project, &cfg_pack_id)?;
            println!(
                "[{}] registered → {} (champion: {})",
                cfg_run_id,
                rh.registry.root().display(),
                rh.project
            );
        }

        // Keep the exporter alive for scraping after the loop has
        // produced its terminal counters. Without this the CLI would
        // exit before a scraper polls /metrics — usually within
        // milliseconds of the loop finishing.
        if let Some(addr) = metrics_addr_owned.as_deref() {
            eprintln!("loop done — exporter still serving on {addr}; Ctrl-C to exit");
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("shutting down exporter");
        }
        Ok::<_, anyhow::Error>(exit)
    })?;

    Ok(exit)
}

fn install_prometheus_exporter(addr: &str) -> Result<()> {
    use std::net::SocketAddr;
    let parsed: SocketAddr = addr
        .parse()
        .with_context(|| format!("parse metrics-addr {addr:?} as host:port"))?;
    metrics_exporter_prometheus::PrometheusBuilder::new()
        .with_http_listener(parsed)
        .install()
        .map_err(|e| anyhow::anyhow!("install Prometheus exporter: {e}"))?;
    Ok(())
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

fn build_trainer(
    t: &TrainerYaml,
    base: &Path,
) -> Result<(Box<dyn TrainingDriver>, Option<TrainedModel>)> {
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
            Ok((Box::new(FixedTrainer::ok(m.clone())), Some(m)))
        }
        TrainerYaml::Grpc {
            addr,
            request,
            connect_timeout_secs,
            request_deadline_secs,
            event_deadline_secs,
            tls,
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
            let connect = connect_timeout_secs
                .map(std::time::Duration::from_secs)
                .unwrap_or(std::time::Duration::from_secs(5));
            let request_deadline = request_deadline_secs.map(std::time::Duration::from_secs);
            let event_deadline = event_deadline_secs.map(std::time::Duration::from_secs);
            let mut driver = if request_deadline.is_some() || event_deadline.is_some() {
                GrpcTrainer::with_deadlines(
                    addr.clone(),
                    req,
                    connect,
                    request_deadline,
                    event_deadline,
                )
            } else {
                GrpcTrainer::with_connect_timeout(addr.clone(), req, connect)
            };
            if let Some(t) = tls {
                let ca_pem = std::fs::read(base.join(&t.ca_pem))
                    .with_context(|| format!("read TLS ca_pem {}", t.ca_pem.display()))?;
                let client_cert_pem =
                    std::fs::read(base.join(&t.client_cert_pem)).with_context(|| {
                        format!("read TLS client_cert_pem {}", t.client_cert_pem.display())
                    })?;
                let client_key_pem =
                    std::fs::read(base.join(&t.client_key_pem)).with_context(|| {
                        format!("read TLS client_key_pem {}", t.client_key_pem.display())
                    })?;
                driver = driver.with_tls(crucible_loop::drivers::grpc::GrpcTlsConfig {
                    ca_pem,
                    client_cert_pem,
                    client_key_pem,
                    domain_name: t.domain_name.clone(),
                });
            }
            // The grpc driver doesn't know the trained-model details
            // until it's drained the stream; the log line at exit
            // skips the digest hint.
            Ok((Box::new(driver), None))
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
