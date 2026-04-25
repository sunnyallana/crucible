//! Cross-language integration test — Rust client ↔ Python trainer.
//!
//! Gated `#[ignore]` so the default `cargo test` runs don't need
//! Python. The CI `cross-lang` job starts the Python worker as a
//! background process, sets `CRUCIBLE_TRAINER_ADDR=127.0.0.1:<port>`,
//! then invokes `cargo test --test cross_language -- --ignored`.
//!
//! The assertions deliberately mirror the pytest suite in
//! `workers/trainer/tests/test_server.py`. If they disagree, the
//! cross-language contract has drifted — fix the proto, regenerate
//! both sides, restore parity.

use crucible_worker_client::proto::training_progress::Phase;
use crucible_worker_client::{AdapterConfig, TrainerClient, TrainingRequest};

/// Read the address the CI harness (or a local dev) wrote into the
/// environment. Missing → the test can't run; returning None lets
/// each test short-circuit with a clear skip message.
fn worker_addr() -> Option<String> {
    std::env::var("CRUCIBLE_TRAINER_ADDR").ok().map(|a| {
        if a.starts_with("http://") || a.starts_with("https://") {
            a
        } else {
            format!("http://{a}")
        }
    })
}

fn require_addr() -> String {
    worker_addr().expect(
        "CRUCIBLE_TRAINER_ADDR not set — start the Python worker and \
         export the address before running --ignored integration tests.",
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs a running Python trainer; run with --ignored in the cross-lang CI job"]
async fn rust_client_health_check_against_python_server() {
    let addr = require_addr();
    let mut client = TrainerClient::connect(addr).await.expect("connect");
    let resp = client.health_check().await.expect("health_check");
    // The Python stub advertises `<pkg_version>-cpu-stub` for
    // version and only `cpu-dry-run` as a capability — mirrors the
    // pytest expectations so the two languages stay in lockstep.
    assert!(
        resp.version.contains("cpu-stub"),
        "expected cpu-stub marker in version, got {:?}",
        resp.version
    );
    assert_eq!(resp.capabilities, vec!["cpu-dry-run".to_string()]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs a running Python trainer; run with --ignored in the cross-lang CI job"]
async fn rust_client_start_training_against_python_server() {
    use tokio_stream::StreamExt;

    let addr = require_addr();
    let mut client = TrainerClient::connect(addr).await.expect("connect");
    let req = TrainingRequest {
        run_id: "cross-lang-run".into(),
        base_model: "meta-llama/Llama-3.1-8B-Instruct".into(),
        adapter: Some(AdapterConfig {
            kind: "lora".into(),
            r: 16,
            alpha: 32,
        }),
        dataset_ref: "tickets.prod@cross-lang".into(),
        epochs: 1,
        batch_size: 4,
        seed_material: "cross-lang-seed".into(),
    };
    let mut stream = client.start_training(req).await.expect("start_training");
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        events.push(item.expect("stream item"));
    }

    // Python schedule: Init + 5 Step + 1 Checkpoint (at step 5) +
    // Completion. Same shape as test_server.py asserts.
    assert_eq!(events.len(), 1 + 5 + 1 + 1);
    assert!(matches!(events[0].phase, Some(Phase::Init(_))));
    let step_count = events
        .iter()
        .filter(|e| matches!(e.phase, Some(Phase::Step(_))))
        .count();
    assert_eq!(step_count, 5);
    let checkpoint_count = events
        .iter()
        .filter(|e| matches!(e.phase, Some(Phase::Checkpoint(_))))
        .count();
    assert_eq!(checkpoint_count, 1);
    assert!(matches!(
        events.last().unwrap().phase,
        Some(Phase::Completion(_))
    ));
    assert!(events.iter().all(|e| e.run_id == "cross-lang-run"));
}
