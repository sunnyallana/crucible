//! `crucible` — the CLI.
//!
//! Subcommand set evolves with the roadmap in `PLAN.md` §14. Each
//! addition gets its own match arm; keep them small so `main.rs`
//! stays readable.
//!
//! Exit codes:
//!   0  — success (or `promote-check` Promote, or `drift-check` no trip,
//!        or `audit verify` valid, or `loop run` Promoted / NoDrift)
//!   1  — validation / runtime error (printed to stderr)
//!   2  — usage error (clap handles these) / `promote-check` Reject /
//!        `drift-check` any signal tripped / `audit verify` tampered or
//!        invalid signature / `loop run` Rejected
//!   3  — `promote-check` NeedsReview / `drift-check` insufficient data
//!        with no trip / `loop run` NeedsReview
//!   4  — `loop run` training driver failure
//!   5  — `loop run` eval driver failure

mod loop_run;
mod signing_key;

use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use crucible_core::{
    audit, drift, eval, promotion, validate, AuditPack, AuditSignature, DriftDoc, DriftReport,
    DriftSamples, EvalSet, EvalSetRef, ModelRef, Pipeline, PromotionDecision, PromotionRule,
    ScoreMatrix, TripOutcome, SCHEMA_VERSION,
};

#[derive(Parser)]
#[command(
    name = "crucible",
    version,
    about = "Closed-loop LLMOps for regulated industries.",
    long_about = None,
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Parse and validate a pipeline document (.crucible.yaml).
    Validate {
        /// Path to a .crucible.yaml file.
        path: PathBuf,
    },

    /// Parse and validate an eval-set document (.eval.yaml).
    EvalValidate {
        /// Path to a .eval.yaml file.
        path: PathBuf,
    },

    /// Emit the JSON Schema for a document kind to stdout.
    ///
    /// Useful for keeping `schemas/*.json` in sync with the Rust
    /// types — `crucible schema pipeline > schemas/crucible-pipeline-1.0.json`.
    Schema {
        /// Which document's schema to emit.
        kind: SchemaKind,
    },

    /// Execute a pipeline. Phase 1 deliverable; today this is a stub
    /// that validates the document and reports that execution isn't
    /// wired up yet. Keeps the command in the UI + docs so Phase 1
    /// can land incrementally.
    Run {
        /// Path to a .crucible.yaml file.
        path: PathBuf,
    },

    /// Evaluate a promotion rule against champion + challenger score
    /// matrices. Prints the decision (Promote / Reject / NeedsReview)
    /// plus one line per check, and exits with a status code the
    /// orchestrator (or a shell caller) can branch on.
    PromoteCheck {
        /// Path to a .model.yaml file (promotion rule).
        rule: PathBuf,
        /// Path to a JSON file with champion scores:
        /// `{ "metricId": { "goldenId": score, ... }, ... }`.
        champion: PathBuf,
        /// Path to a JSON file with challenger scores (same shape).
        challenger: PathBuf,
    },

    /// Evaluate a drift document against reference + current sample
    /// sets. Prints one line per signal (OK / TRIP / INSF) and exits
    /// 0 on no-trip, 2 on any trip, 3 on insufficient-without-trip.
    DriftCheck {
        /// Path to a .drift.yaml file.
        spec: PathBuf,
        /// Path to a JSON file with the reference-window samples,
        /// keyed by signal id: `{ "signal_id": { "kind": "...", ... }, ... }`.
        reference: PathBuf,
        /// Path to a JSON file with the current-window samples (same shape).
        current: PathBuf,
    },

    /// Audit-pack operations — emit / verify.
    ///
    /// Emits produce a canonical JSON pack plus a detached `.sig`
    /// signature envelope. Verifies consume both plus a public key
    /// and report a pass/fail.
    #[command(subcommand)]
    Audit(AuditCommand),

    /// Trainer-worker operations (Rust-side gRPC client).
    #[command(subcommand)]
    Trainer(TrainerCommand),

    /// Closed-loop orchestrator — `loop run` drives drift → train →
    /// eval → promote → audit from a YAML config.
    #[command(subcommand)]
    Loop(LoopCommand),

    /// File-backed audit-pack registry inspection — list / get /
    /// verify packs, get/set champion alias, walk a lineage chain.
    #[command(subcommand)]
    Registry(RegistryCommand),
}

#[derive(Subcommand)]
enum RegistryCommand {
    /// List every pack id stored in the registry, sorted.
    List {
        /// Filesystem root of the registry.
        #[arg(long)]
        root: PathBuf,
    },

    /// Print one pack's canonical JSON to stdout. Pipe to `jq` for
    /// readable inspection.
    Get {
        /// Filesystem root of the registry.
        #[arg(long)]
        root: PathBuf,
        /// Pack id to fetch.
        pack_id: String,
    },

    /// Verify the signature on a stored pack. Exits 0 valid,
    /// 2 invalid.
    Verify {
        /// Filesystem root of the registry.
        #[arg(long)]
        root: PathBuf,
        /// Pack id to verify.
        pack_id: String,
        /// Path to the verifying key (hex-encoded ed25519 public key).
        #[arg(long)]
        verifying_key: PathBuf,
    },

    /// Champion alias inspection / mutation.
    #[command(subcommand)]
    Champion(ChampionCommand),

    /// Walk the lineage chain of the current champion for `project`,
    /// newest-first. Prints one row per ancestor.
    Walk {
        /// Filesystem root of the registry.
        #[arg(long)]
        root: PathBuf,
        /// Project whose champion's chain to walk.
        project: String,
    },
}

#[derive(Subcommand)]
enum ChampionCommand {
    /// Print the current champion's pack id for `project`.
    /// Empty stdout + exit 3 if no champion is set.
    Get {
        /// Filesystem root of the registry.
        #[arg(long)]
        root: PathBuf,
        /// Project name.
        project: String,
    },

    /// Set the champion alias for `project` to `pack_id`.
    /// Atomic on the same filesystem (tmp+rename).
    Set {
        /// Filesystem root of the registry.
        #[arg(long)]
        root: PathBuf,
        /// Project name.
        project: String,
        /// Pack id to point the alias at.
        pack_id: String,
    },
}

#[derive(Subcommand)]
enum LoopCommand {
    /// Run the loop end-to-end from a config file.
    Run {
        /// Path to a loop config YAML — see `examples/support.loop.yaml`.
        #[arg(long)]
        config: PathBuf,

        /// Optional `host:port` to expose Prometheus `/metrics` on.
        /// When set, the CLI installs a Prometheus recorder for the
        /// duration of the run, runs the loop, and then **stays
        /// alive until Ctrl-C** so a scraper can pull the final
        /// counters. When omitted, metrics are emitted as no-ops
        /// (zero overhead) and the CLI exits as soon as the loop
        /// completes.
        #[arg(long)]
        metrics_addr: Option<String>,
    },
}

#[derive(Subcommand)]
enum TrainerCommand {
    /// Connect to a trainer worker and print its health-check
    /// response. Exit 0 on healthy, 1 on connection failure.
    Health {
        /// Worker address. Accepts either a bare `host:port` or a
        /// full `http://host:port` URI — the bare form is rewritten
        /// to `http://` before dialing.
        #[arg(long, default_value = "127.0.0.1:50051")]
        addr: String,

        /// Optional per-RPC deadline in seconds. When set, the call
        /// fails (exit 1) with `DeadlineExceeded` rather than hanging
        /// against an unresponsive but reachable worker.
        #[arg(long)]
        timeout_secs: Option<u64>,
    },
}

#[derive(Subcommand)]
enum AuditCommand {
    /// Emit a signed audit pack from a promotion decision and
    /// supporting context. Writes `<out>` and `<out>.sig`.
    Emit {
        /// Path to a JSON file with a `PromotionDecision` (as
        /// emitted by `promote-check`'s internal decision type).
        #[arg(long)]
        promotion: PathBuf,
        /// Optional path to a `DriftReport` JSON (drift-triggered
        /// runs only).
        #[arg(long)]
        drift: Option<PathBuf>,
        /// Path to a JSON file with audit context — `packId`,
        /// `createdAt`, `modelRef`, `evalSetRef`. See the example
        /// `examples/support.audit-context.json`.
        #[arg(long)]
        context: PathBuf,
        /// Signing-key reference. Accepts:
        /// * a path to a file containing the hex-encoded 32-byte
        ///   ed25519 signing key (legacy form);
        /// * `file:<path>` — same as above, with explicit scheme;
        /// * `keyring:<service>:<account>` — fetch from the OS
        ///   keyring (mint via `audit keygen --keyring …`).
        #[arg(long)]
        signing_key: String,
        /// Output path. The detached signature is written to
        /// `<out>.sig`.
        #[arg(long)]
        out: PathBuf,
    },
    /// Verify a signed audit pack. Exits 0 on valid, 2 on invalid
    /// (tampered content, wrong key, bad signature).
    Verify {
        /// Path to the audit pack JSON.
        pack: PathBuf,
        /// Path to the detached signature (`<pack>.sig`).
        signature: PathBuf,
        /// Path to the verifying key (hex-encoded ed25519 public key).
        #[arg(long)]
        verifying_key: PathBuf,
    },
    /// Mint a fresh ed25519 signing keypair. Writes the verifying
    /// key (public; safe to commit / distribute) to a file. The
    /// signing key (private) is written to a file path AND/OR the
    /// OS keyring depending on which destination flags are passed —
    /// at least one must be set.
    ///
    /// Use this once per environment (dev / staging / prod) to
    /// produce the keys subsequent `audit emit` and `loop run`
    /// invocations sign with.
    Keygen {
        /// Path to write the verifying key to. Hex-encoded, single
        /// line, no trailing newline. Refused if the file already
        /// exists (cowardly default — `--force` to overwrite).
        #[arg(long)]
        verifying_key_out: PathBuf,
        /// Optional path to write the signing key to. Same format
        /// as the verifying key file. Either `--signing-key-out` or
        /// `--keyring` (or both) must be set.
        #[arg(long)]
        signing_key_out: Option<PathBuf>,
        /// Optional `<service>:<account>` to store the signing key
        /// under in the OS keyring.
        #[arg(long)]
        keyring: Option<String>,
        /// Permit overwriting an existing `--verifying-key-out` /
        /// `--signing-key-out` file.
        #[arg(long)]
        force: bool,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum SchemaKind {
    /// JSON Schema for a pipeline document (.crucible.yaml).
    Pipeline,
    /// JSON Schema for an eval-set document (.eval.yaml).
    Eval,
    /// JSON Schema for a promotion-rule document (.model.yaml).
    Promotion,
    /// JSON Schema for a drift document (.drift.yaml).
    Drift,
    /// JSON Schema for an audit pack (signed on emit).
    Audit,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(code) => code,
        Err(err) => {
            // `{:#}` prints the whole anyhow chain with `: ` between
            // layers — good "caused by" readability without a full
            // backtrace dump in the common case.
            eprintln!("error: {err:#}");
            ExitCode::from(1)
        }
    }
}

fn dispatch(cli: Cli) -> Result<ExitCode> {
    match cli.command {
        Command::Validate { path } => cmd_validate(&path).map(|()| ExitCode::SUCCESS),
        Command::EvalValidate { path } => cmd_eval_validate(&path).map(|()| ExitCode::SUCCESS),
        Command::Schema { kind } => cmd_schema(kind).map(|()| ExitCode::SUCCESS),
        Command::Run { path } => cmd_run(&path).map(|()| ExitCode::SUCCESS),
        Command::PromoteCheck {
            rule,
            champion,
            challenger,
        } => cmd_promote_check(&rule, &champion, &challenger),
        Command::DriftCheck {
            spec,
            reference,
            current,
        } => cmd_drift_check(&spec, &reference, &current),
        Command::Audit(sub) => match sub {
            AuditCommand::Emit {
                promotion,
                drift,
                context,
                signing_key,
                out,
            } => cmd_audit_emit(&promotion, drift.as_deref(), &context, &signing_key, &out)
                .map(|()| ExitCode::SUCCESS),
            AuditCommand::Verify {
                pack,
                signature,
                verifying_key,
            } => cmd_audit_verify(&pack, &signature, &verifying_key),
            AuditCommand::Keygen {
                verifying_key_out,
                signing_key_out,
                keyring,
                force,
            } => cmd_audit_keygen(
                &verifying_key_out,
                signing_key_out.as_deref(),
                keyring.as_deref(),
                force,
            )
            .map(|()| ExitCode::SUCCESS),
        },
        Command::Trainer(sub) => match sub {
            TrainerCommand::Health { addr, timeout_secs } => {
                cmd_trainer_health(&addr, timeout_secs)
            }
        },
        Command::Loop(sub) => match sub {
            LoopCommand::Run {
                config,
                metrics_addr,
            } => cmd_loop_run(&config, metrics_addr.as_deref()),
        },
        Command::Registry(sub) => cmd_registry(sub),
    }
}

fn cmd_validate(path: &std::path::Path) -> Result<()> {
    let yaml = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let pipeline: Pipeline = Pipeline::from_yaml(&yaml)
        .with_context(|| format!("failed to parse {} as a pipeline", path.display()))?;

    validate(&pipeline).with_context(|| format!("validation failed for {}", path.display()))?;

    // Keep the success output terse — this is the shape of pipeline
    // summaries we'll reuse from the `run` command's dry-run mode.
    println!(
        "ok  {}  ({} nodes, {} edges, {} triggers)",
        pipeline.name,
        pipeline.nodes.len(),
        pipeline.edges.len(),
        pipeline.triggers.len(),
    );
    Ok(())
}

fn cmd_eval_validate(path: &std::path::Path) -> Result<()> {
    let yaml = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    let eval_set: EvalSet = EvalSet::from_yaml(&yaml)
        .with_context(|| format!("failed to parse {} as an eval set", path.display()))?;

    eval::validate(&eval_set)
        .with_context(|| format!("eval-set validation failed for {}", path.display()))?;

    println!(
        "ok  {}  ({} goldens, {} metrics)",
        eval_set.name,
        eval_set.goldens.len(),
        eval_set.metrics.len(),
    );
    Ok(())
}

fn cmd_schema(kind: SchemaKind) -> Result<()> {
    let schema = match kind {
        SchemaKind::Pipeline => schemars::schema_for!(Pipeline),
        SchemaKind::Eval => schemars::schema_for!(EvalSet),
        SchemaKind::Promotion => schemars::schema_for!(PromotionRule),
        SchemaKind::Drift => schemars::schema_for!(DriftDoc),
        SchemaKind::Audit => schemars::schema_for!(AuditPack),
    };
    let pretty =
        serde_json::to_string_pretty(&schema).context("failed to serialize JSON Schema")?;
    println!("{pretty}");
    Ok(())
}

fn cmd_run(path: &std::path::Path) -> Result<()> {
    // Validate first — surfaces topology errors at the CLI layer
    // regardless of where the executor eventually lives.
    cmd_validate(path)?;
    // Deliberate Phase-0 stub. The Rust-side orchestrator + the
    // Python-worker gRPC contract land in Phase 1 per PLAN.md §14.
    // Returning Ok keeps `run` usable in smoke tests and CI without
    // implying the pipeline actually executed.
    println!("execution: not yet implemented (Phase 1 deliverable — see PLAN.md §14)");
    Ok(())
}

fn cmd_promote_check(
    rule_path: &std::path::Path,
    champion_path: &std::path::Path,
    challenger_path: &std::path::Path,
) -> Result<ExitCode> {
    let rule_yaml = std::fs::read_to_string(rule_path)
        .with_context(|| format!("failed to read {}", rule_path.display()))?;
    let rule = PromotionRule::from_yaml(&rule_yaml).with_context(|| {
        format!(
            "failed to parse {} as a promotion rule",
            rule_path.display()
        )
    })?;
    promotion::validate(&rule)
        .with_context(|| format!("promotion rule invalid: {}", rule_path.display()))?;

    let champion = load_scores(champion_path, "champion")?;
    let challenger = load_scores(challenger_path, "challenger")?;

    let decision = promotion::decide(&rule, &champion, &challenger);

    // Print the decision header then each reason as a single line.
    // Matches how `validate` prints "ok  <name>  (…)" — terse, grep-able.
    let (label, reasons, code) = match &decision {
        PromotionDecision::Promote { reasons } => ("promote", reasons, ExitCode::SUCCESS),
        PromotionDecision::Reject { reasons } => ("reject", reasons, ExitCode::from(2)),
        PromotionDecision::NeedsReview { reasons } => ("needs-review", reasons, ExitCode::from(3)),
    };
    println!("decision: {label}");
    for r in reasons {
        let outcome = match r.outcome {
            crucible_core::CheckOutcome::Passed => "PASS",
            crucible_core::CheckOutcome::Failed => "FAIL",
            crucible_core::CheckOutcome::Insufficient => "INSF",
        };
        println!("  [{outcome}] {}", r.detail);
    }
    Ok(code)
}

fn load_scores(path: &std::path::Path, label: &str) -> Result<ScoreMatrix> {
    let json = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {} scores from {}", label, path.display()))?;
    ScoreMatrix::from_json(&json)
        .with_context(|| format!("failed to parse {} scores from {}", label, path.display()))
}

fn cmd_drift_check(
    spec_path: &std::path::Path,
    reference_path: &std::path::Path,
    current_path: &std::path::Path,
) -> Result<ExitCode> {
    let spec_yaml = std::fs::read_to_string(spec_path)
        .with_context(|| format!("failed to read {}", spec_path.display()))?;
    let doc = DriftDoc::from_yaml(&spec_yaml)
        .with_context(|| format!("failed to parse {} as a drift doc", spec_path.display()))?;
    drift::validate(&doc).with_context(|| format!("drift doc invalid: {}", spec_path.display()))?;

    let reference = load_samples(reference_path, "reference")?;
    let current = load_samples(current_path, "current")?;

    let report = drift::evaluate(&doc, &reference, &current);

    println!(
        "report: {}  (signals: {})",
        if report.tripped {
            "TRIPPED"
        } else if report.insufficient {
            "insufficient"
        } else {
            "ok"
        },
        report.scores.len()
    );
    for s in &report.scores {
        let tag = match s.outcome {
            TripOutcome::Ok => "OK  ",
            TripOutcome::Tripped => "TRIP",
            TripOutcome::Insufficient => "INSF",
        };
        println!("  [{tag}] {}", s.detail);
    }

    let code = if report.tripped {
        ExitCode::from(2)
    } else if report.insufficient {
        ExitCode::from(3)
    } else {
        ExitCode::SUCCESS
    };
    Ok(code)
}

fn load_samples(path: &std::path::Path, label: &str) -> Result<DriftSamples> {
    let json = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {} samples from {}", label, path.display()))?;
    DriftSamples::from_json(&json)
        .with_context(|| format!("failed to parse {} samples from {}", label, path.display()))
}

/// Context fields supplied by the caller at emit time — the bits of
/// the pack that can't be derived from the promotion decision or the
/// drift report. Kept in its own struct (rather than a pile of CLI
/// flags) so callers ship one file; by the time this goes to
/// production it'll be emitted by the orchestrator.
///
/// The four typed-content fields (`data_provenance`, `training_config`,
/// `promotion_history`, `revert_instructions`) are optional — omitted
/// from the JSON they default to None / empty and the resulting pack
/// serializes byte-identically to the older minimal shape.
#[derive(Debug, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AuditContext {
    pack_id: String,
    created_at: String,
    model_ref: ModelRef,
    eval_set_ref: EvalSetRef,
    #[serde(default)]
    data_provenance: Option<crucible_core::DataProvenance>,
    #[serde(default)]
    training_config: Option<crucible_core::TrainingConfig>,
    #[serde(default)]
    promotion_history: Vec<crucible_core::PromotionRecord>,
    #[serde(default)]
    revert_instructions: Option<crucible_core::RevertInstructions>,
}

fn cmd_audit_emit(
    promotion_path: &std::path::Path,
    drift_path: Option<&std::path::Path>,
    context_path: &std::path::Path,
    signing_key_uri: &str,
    out_path: &std::path::Path,
) -> Result<()> {
    let promotion_json = std::fs::read_to_string(promotion_path)
        .with_context(|| format!("failed to read {}", promotion_path.display()))?;
    let promotion_decision: PromotionDecision = serde_json::from_str(&promotion_json)
        .with_context(|| format!("failed to parse {}", promotion_path.display()))?;

    let drift_trigger = match drift_path {
        Some(p) => {
            let s = std::fs::read_to_string(p)
                .with_context(|| format!("failed to read {}", p.display()))?;
            Some(
                serde_json::from_str::<DriftReport>(&s)
                    .with_context(|| format!("failed to parse {}", p.display()))?,
            )
        }
        None => None,
    };

    let context_json = std::fs::read_to_string(context_path)
        .with_context(|| format!("failed to read {}", context_path.display()))?;
    let context: AuditContext = serde_json::from_str(&context_json)
        .with_context(|| format!("failed to parse {}", context_path.display()))?;

    // Bare paths from the CLI flag resolve relative to the cwd
    // (matching prior behaviour); `keyring:…` URIs go through the OS
    // secret store. `file:…` is accepted as an explicit scheme.
    let signing_key_hex = signing_key::resolve_uri(signing_key_uri, None)
        .context("resolve --signing-key reference")?;

    let pack = AuditPack {
        schema_version: SCHEMA_VERSION.into(),
        pack_id: context.pack_id,
        created_at: context.created_at,
        model_ref: context.model_ref,
        eval_set_ref: context.eval_set_ref,
        promotion_decision,
        drift_trigger,
        data_provenance: context.data_provenance,
        training_config: context.training_config,
        promotion_history: context.promotion_history,
        revert_instructions: context.revert_instructions,
        extensions: Default::default(),
    };
    audit::validate(&pack).context("audit pack failed validation")?;

    let bytes = pack
        .to_canonical_json()
        .context("serialize canonical JSON")?;
    std::fs::write(out_path, &bytes)
        .with_context(|| format!("failed to write {}", out_path.display()))?;

    let envelope = audit::sign(&pack, &signing_key_hex).context("sign audit pack")?;
    let sig_path = sig_path_for(out_path);
    let sig_json =
        serde_json::to_string_pretty(&envelope).context("serialize signature envelope")?;
    std::fs::write(
        &sig_path,
        sig_json.as_bytes(), /* don't append newline */
    )
    .with_context(|| format!("failed to write {}", sig_path.display()))?;

    println!(
        "ok  wrote {} ({} bytes) + {}",
        out_path.display(),
        bytes.len(),
        sig_path.display()
    );
    Ok(())
}

fn cmd_audit_verify(
    pack_path: &std::path::Path,
    sig_path: &std::path::Path,
    verifying_key_path: &std::path::Path,
) -> Result<ExitCode> {
    let pack_json = std::fs::read_to_string(pack_path)
        .with_context(|| format!("failed to read {}", pack_path.display()))?;
    let pack = AuditPack::from_json(&pack_json)
        .with_context(|| format!("failed to parse {}", pack_path.display()))?;

    let sig_json = std::fs::read_to_string(sig_path)
        .with_context(|| format!("failed to read {}", sig_path.display()))?;
    let envelope = AuditSignature::from_json(&sig_json)
        .with_context(|| format!("failed to parse {}", sig_path.display()))?;

    // Caller-supplied public key must match the one in the envelope
    // — otherwise the verify would pass against whatever the envelope
    // declared, defeating the point of passing --verifying-key.
    let expected_vk = read_key_file(verifying_key_path)?;
    if expected_vk != envelope.public_key {
        println!(
            "INVALID  public key mismatch: envelope {} vs expected {}",
            envelope.public_key, expected_vk
        );
        return Ok(ExitCode::from(2));
    }

    match audit::verify(&pack, &envelope) {
        Ok(()) => {
            println!(
                "ok  valid signature over {} ({}) by {}",
                pack_path.display(),
                envelope.digest,
                short(&envelope.public_key)
            );
            Ok(ExitCode::SUCCESS)
        }
        Err(err) => {
            println!("INVALID  {err}");
            Ok(ExitCode::from(2))
        }
    }
}

fn cmd_audit_keygen(
    verifying_key_out: &std::path::Path,
    signing_key_out: Option<&std::path::Path>,
    keyring_uri: Option<&str>,
    force: bool,
) -> Result<()> {
    if signing_key_out.is_none() && keyring_uri.is_none() {
        bail!("must specify at least one signing-key destination: --signing-key-out or --keyring");
    }

    // Optional keyring URI — `<service>:<account>` (no `keyring:`
    // prefix here; the flag context is unambiguous).
    let keyring_target = keyring_uri
        .map(|s| {
            s.split_once(':')
                .map(|(svc, acct)| (svc.to_string(), acct.to_string()))
                .ok_or_else(|| anyhow::anyhow!("--keyring must be <service>:<account>, got {s:?}"))
        })
        .transpose()?;
    if let Some((svc, acct)) = &keyring_target {
        if svc.is_empty() || acct.is_empty() {
            bail!("--keyring service and account must both be non-empty");
        }
    }

    // Refuse to clobber a key file unless --force is passed. Losing
    // a signing key by overwriting it is the kind of mistake we
    // should make impossible by default.
    if !force {
        if verifying_key_out.exists() {
            bail!(
                "verifying-key file already exists at {} (re-run with --force to overwrite)",
                verifying_key_out.display()
            );
        }
        if let Some(p) = signing_key_out {
            if p.exists() {
                bail!(
                    "signing-key file already exists at {} (re-run with --force to overwrite)",
                    p.display()
                );
            }
        }
    }

    let (sk_hex, vk_hex) = audit::generate_keypair();

    std::fs::write(verifying_key_out, vk_hex.as_bytes())
        .with_context(|| format!("write verifying key to {}", verifying_key_out.display()))?;

    if let Some(p) = signing_key_out {
        std::fs::write(p, sk_hex.as_bytes())
            .with_context(|| format!("write signing key to {}", p.display()))?;
    }

    if let Some((svc, acct)) = &keyring_target {
        signing_key::store_keyring(svc, acct, &sk_hex)
            .with_context(|| format!("store signing key in keyring {svc}:{acct}"))?;
    }

    // Tell the operator exactly where each artifact landed. The
    // verifying-key destination is always present; signing-key dests
    // depend on the flags they passed.
    println!("ok  generated ed25519 keypair");
    println!(
        "    verifying key (public)  → {}",
        verifying_key_out.display()
    );
    if let Some(p) = signing_key_out {
        println!("    signing key (private)   → {}", p.display());
    }
    if let Some((svc, acct)) = &keyring_target {
        println!("    signing key (private)   → keyring {svc}:{acct}");
    }
    Ok(())
}

/// First 8 + last 4 chars of a hex string, joined by `…`. Cheap
/// identification for CLI output without dumping 64 chars per line.
fn short(hex: &str) -> String {
    if hex.len() <= 16 {
        return hex.to_string();
    }
    format!("{}…{}", &hex[..8], &hex[hex.len() - 4..])
}

fn read_key_file(path: &std::path::Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read key file {}", path.display()))?;
    // Tolerate a trailing newline + incidental whitespace so key files
    // round-trip through editors without breaking the hex-length check.
    Ok(raw.trim().to_string())
}

fn sig_path_for(out: &std::path::Path) -> PathBuf {
    let mut s = out.as_os_str().to_owned();
    s.push(".sig");
    PathBuf::from(s)
}

fn cmd_loop_run(config_path: &std::path::Path, metrics_addr: Option<&str>) -> Result<ExitCode> {
    loop_run::run(config_path, metrics_addr)
}

fn cmd_trainer_health(addr: &str, timeout_secs: Option<u64>) -> Result<ExitCode> {
    // Local tokio runtime — keeps the rest of the CLI synchronous.
    // `current_thread` is enough; we only run one blocking async call.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;
    let uri = if addr.starts_with("http://") || addr.starts_with("https://") {
        addr.to_string()
    } else {
        format!("http://{addr}")
    };
    let resp = rt.block_on(async {
        let mut client = crucible_worker_client::TrainerClient::connect(uri.clone())
            .await
            .with_context(|| format!("connect to trainer at {uri}"))?;
        match timeout_secs {
            Some(secs) => client
                .health_check_with_timeout(std::time::Duration::from_secs(secs))
                .await
                .context("HealthCheck RPC failed"),
            None => client
                .health_check()
                .await
                .context("HealthCheck RPC failed"),
        }
    })?;
    println!(
        "ok  {}  ({})",
        resp.version,
        if resp.capabilities.is_empty() {
            "no capabilities advertised".to_string()
        } else {
            resp.capabilities.join(", ")
        }
    );
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// registry
// ---------------------------------------------------------------------------

fn cmd_registry(sub: RegistryCommand) -> Result<ExitCode> {
    match sub {
        RegistryCommand::List { root } => cmd_registry_list(&root),
        RegistryCommand::Get { root, pack_id } => cmd_registry_get(&root, &pack_id),
        RegistryCommand::Verify {
            root,
            pack_id,
            verifying_key,
        } => cmd_registry_verify(&root, &pack_id, &verifying_key),
        RegistryCommand::Champion(c) => match c {
            ChampionCommand::Get { root, project } => cmd_registry_champion_get(&root, &project),
            ChampionCommand::Set {
                root,
                project,
                pack_id,
            } => cmd_registry_champion_set(&root, &project, &pack_id),
        },
        RegistryCommand::Walk { root, project } => cmd_registry_walk(&root, &project),
    }
}

fn open_registry(root: &std::path::Path) -> Result<crucible_registry::FileRegistry> {
    crucible_registry::FileRegistry::new(root)
        .with_context(|| format!("opening registry at {}", root.display()))
}

fn cmd_registry_list(root: &std::path::Path) -> Result<ExitCode> {
    let r = open_registry(root)?;
    let ids = r.list_pack_ids().context("list packs")?;
    if ids.is_empty() {
        eprintln!("no packs at {}", root.display());
        return Ok(ExitCode::SUCCESS);
    }
    // One line per pack: id  decision  created-at  digest. Tab-separated
    // so callers can pipe to `column -t` or grep.
    println!("PACK_ID\tDECISION\tCREATED_AT\tMODEL_DIGEST");
    for id in &ids {
        match r.get_pack(id) {
            Ok(Some((pack, _sig))) => {
                let decision = match &pack.promotion_decision {
                    crucible_core::PromotionDecision::Promote { .. } => "promote",
                    crucible_core::PromotionDecision::Reject { .. } => "reject",
                    crucible_core::PromotionDecision::NeedsReview { .. } => "needsReview",
                };
                let digest = pack
                    .training_config
                    .as_ref()
                    .map(|tc| tc.model_digest.as_str())
                    .unwrap_or("-");
                println!(
                    "{}\t{}\t{}\t{}",
                    pack.pack_id, decision, pack.created_at, digest
                );
            }
            Ok(None) => println!("{id}\t<missing>\t-\t-"),
            Err(e) => println!("{id}\t<corrupt: {e}>\t-\t-"),
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn cmd_registry_get(root: &std::path::Path, pack_id: &str) -> Result<ExitCode> {
    let r = open_registry(root)?;
    match r.get_pack(pack_id).context("get pack")? {
        Some((pack, _sig)) => {
            let bytes = pack
                .to_canonical_json()
                .context("serialize canonical JSON")?;
            std::io::Write::write_all(&mut std::io::stdout(), &bytes).context("write to stdout")?;
            println!();
            Ok(ExitCode::SUCCESS)
        }
        None => {
            eprintln!("no pack {pack_id:?} in {}", root.display());
            Ok(ExitCode::from(2))
        }
    }
}

fn cmd_registry_verify(
    root: &std::path::Path,
    pack_id: &str,
    verifying_key_path: &std::path::Path,
) -> Result<ExitCode> {
    let r = open_registry(root)?;
    let (pack, sig) = match r.get_pack(pack_id).context("get pack")? {
        Some(p) => p,
        None => {
            eprintln!("no pack {pack_id:?} in {}", root.display());
            return Ok(ExitCode::from(2));
        }
    };
    let expected_vk = read_key_file(verifying_key_path)?;
    if expected_vk != sig.public_key {
        println!(
            "INVALID  public key mismatch: stored {} vs expected {}",
            sig.public_key, expected_vk
        );
        return Ok(ExitCode::from(2));
    }
    match crucible_core::audit::verify(&pack, &sig) {
        Ok(()) => {
            println!(
                "ok  valid signature over pack {} ({}) by {}",
                pack.pack_id,
                sig.digest,
                short(&sig.public_key)
            );
            Ok(ExitCode::SUCCESS)
        }
        Err(err) => {
            println!("INVALID  {err}");
            Ok(ExitCode::from(2))
        }
    }
}

fn cmd_registry_champion_get(root: &std::path::Path, project: &str) -> Result<ExitCode> {
    let r = open_registry(root)?;
    match r.get_champion(project).context("get champion")? {
        Some(id) => {
            println!("{id}");
            Ok(ExitCode::SUCCESS)
        }
        None => {
            eprintln!("no champion set for {project:?}");
            // Exit 3 = "valid query but no result" — matches the
            // NeedsReview / no-trip slots in the rest of the CLI.
            Ok(ExitCode::from(3))
        }
    }
}

fn cmd_registry_champion_set(
    root: &std::path::Path,
    project: &str,
    pack_id: &str,
) -> Result<ExitCode> {
    let r = open_registry(root)?;
    // Defensive: refuse to point the alias at a pack that isn't in
    // the registry. The orchestrator should have put_pack'd before
    // set_champion'ing; a manual override should fail loud if the
    // operator typo'd a pack id.
    if r.get_pack(pack_id).context("get pack")?.is_none() {
        bail!(
            "refusing to point champion {:?} at pack {:?}: pack is not in the registry",
            project,
            pack_id
        );
    }
    r.set_champion(project, pack_id).context("set champion")?;
    println!("ok  {project} → {pack_id}");
    Ok(ExitCode::SUCCESS)
}

fn cmd_registry_walk(root: &std::path::Path, project: &str) -> Result<ExitCode> {
    let r = open_registry(root)?;
    let champion = match r.get_champion(project).context("get champion")? {
        Some(id) => id,
        None => {
            eprintln!("no champion set for {project:?}");
            return Ok(ExitCode::from(3));
        }
    };
    let (pack, _sig) = match r.get_pack(&champion).context("get champion pack")? {
        Some(p) => p,
        None => {
            bail!("champion alias for {project:?} points at {champion:?}, but the pack is missing");
        }
    };

    // Build the chain newest-first: current champion + every entry
    // from its promotion_history reversed.
    println!("WHEN\tDECISION\tPACK_ID\tDIGEST");
    let cur_decision = match &pack.promotion_decision {
        crucible_core::PromotionDecision::Promote { .. } => "promote",
        crucible_core::PromotionDecision::Reject { .. } => "reject",
        crucible_core::PromotionDecision::NeedsReview { .. } => "needsReview",
    };
    let cur_digest = pack
        .training_config
        .as_ref()
        .map(|tc| tc.model_digest.as_str())
        .unwrap_or("-");
    println!(
        "{}\t{}\t{}\t{}  ← champion",
        pack.created_at, cur_decision, pack.pack_id, cur_digest
    );
    for ancestor in pack.promotion_history.iter().rev() {
        let digest = ancestor.model_digest.as_deref().unwrap_or("-");
        println!(
            "{}\t{}\t{}\t{}",
            ancestor.created_at, ancestor.decision, ancestor.pack_id, digest
        );
    }
    Ok(ExitCode::SUCCESS)
}
