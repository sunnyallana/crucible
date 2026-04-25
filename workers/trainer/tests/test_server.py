"""In-process RPC tests for the trainer stub.

Every test spins up the gRPC server on localhost, runs the RPCs
against it, and asserts on the stream of responses. We don't mock
grpc — the whole point is to exercise the real
request/response/streaming machinery end-to-end so the scaffolding
catches wire-level drift when the proto changes.

Tests are CPU-only and run in a few hundred milliseconds total.
"""

from __future__ import annotations

import pathlib
import socket
from contextlib import closing, contextmanager

import grpc
import pytest

from crucible_trainer import __version__
from crucible_trainer.generated import crucible_trainer_v1_pb2 as pb
from crucible_trainer.generated import crucible_trainer_v1_pb2_grpc as pb_grpc
from crucible_trainer.server import TlsConfig, serve

# Repo-root-relative path to the committed test PKI.
# Re-mint with `cargo run --example gen_test_certs -- examples/tls`.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_TLS_DIR = _REPO_ROOT / "examples" / "tls"


def _free_port() -> int:
    """Ask the kernel for an ephemeral port so parallel test runs
    don't clash on a hard-coded port."""
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def running_trainer():
    """Spin the server on an ephemeral port; yield a ready stub.

    ``grpc.Server.start`` is non-blocking so we don't need a separate
    thread; the channel connects happily once we're past ``start``.
    """
    port = _free_port()
    server = serve(bind_address=f"127.0.0.1:{port}")
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield pb_grpc.TrainerStub(channel)
    finally:
        channel.close()
        server.stop(grace=1.0).wait()


# ---------------------------------------------------------------------------
# HealthCheck
# ---------------------------------------------------------------------------


def test_health_check_returns_version_and_capabilities():
    with running_trainer() as stub:
        resp = stub.HealthCheck(pb.HealthCheckRequest())
    assert resp.version.startswith(__version__)
    assert "cpu-stub" in resp.version  # honest about what this is
    assert "cpu-dry-run" in resp.capabilities


def test_health_check_capabilities_do_not_overclaim():
    """The scripted backend advertises exactly one capability — if it
    ever claims `cuda` or similar without a real trainer behind it,
    that's an auditability problem."""
    with running_trainer() as stub:
        resp = stub.HealthCheck(pb.HealthCheckRequest())
    assert set(resp.capabilities) == {"cpu-dry-run"}


# ---------------------------------------------------------------------------
# StartTraining — stream shape
# ---------------------------------------------------------------------------


def _sample_training_request(run_id: str = "run-abc") -> pb.TrainingRequest:
    return pb.TrainingRequest(
        run_id=run_id,
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        adapter=pb.AdapterConfig(kind="lora", r=16, alpha=32),
        dataset_ref="tickets.prod@2026-04-24",
        epochs=1,
        batch_size=4,
        seed_material="deterministic-test-seed",
    )


def test_start_training_emits_expected_event_sequence():
    with running_trainer() as stub:
        events = list(stub.StartTraining(_sample_training_request()))

    # Expected: Init + 5 Step + Checkpoint (at step 5) + Completion.
    assert len(events) == 1 + 5 + 1 + 1
    assert events[0].WhichOneof("phase") == "init"
    step_events = [e for e in events if e.WhichOneof("phase") == "step"]
    assert [s.step.step for s in step_events] == [1, 2, 3, 4, 5]
    checkpoints = [e for e in events if e.WhichOneof("phase") == "checkpoint"]
    assert len(checkpoints) == 1
    assert checkpoints[0].checkpoint.step == 5
    assert events[-1].WhichOneof("phase") == "completion"


def test_start_training_run_id_is_echoed_on_every_event():
    with running_trainer() as stub:
        events = list(stub.StartTraining(_sample_training_request(run_id="audit-run-42")))
    assert all(e.run_id == "audit-run-42" for e in events)


def test_start_training_init_carries_total_steps():
    with running_trainer() as stub:
        events = list(stub.StartTraining(_sample_training_request()))
    init = events[0].init
    assert init.total_steps == 5
    assert init.base_model_resolved.endswith("@dry-run")


def test_start_training_step_metrics_are_plausible_and_monotone():
    """Loss in the scripted schedule decays monotonically — if a real
    trainer swap ever breaks that expectation, this is the fast
    warning bell."""
    with running_trainer() as stub:
        events = list(stub.StartTraining(_sample_training_request()))
    losses = [e.step.loss for e in events if e.WhichOneof("phase") == "step"]
    assert losses == sorted(losses, reverse=True)
    # And loss should be strictly non-negative.
    assert all(loss >= 0.0 for loss in losses)


def test_start_training_completion_digest_is_deterministic():
    """Two runs with identical inputs produce identical completion
    digests. Load-bearing for audit-pack byte-reproducibility — the
    digest ends up in the signed pack via the future trainer emit."""
    req = _sample_training_request(run_id="repro-run")
    with running_trainer() as stub:
        digest_a = [e for e in stub.StartTraining(req) if e.WhichOneof("phase") == "completion"][
            0
        ].completion.digest
    with running_trainer() as stub:
        digest_b = [e for e in stub.StartTraining(req) if e.WhichOneof("phase") == "completion"][
            0
        ].completion.digest
    assert digest_a == digest_b
    assert digest_a.startswith("sha256:")


def test_start_training_completion_digest_changes_with_run_id():
    """Flip side — different run_id inputs produce different digests,
    so the determinism above isn't just a constant."""
    with running_trainer() as stub:
        a = [
            e
            for e in stub.StartTraining(_sample_training_request(run_id="A"))
            if e.WhichOneof("phase") == "completion"
        ][0].completion.digest
    with running_trainer() as stub:
        b = [
            e
            for e in stub.StartTraining(_sample_training_request(run_id="B"))
            if e.WhichOneof("phase") == "completion"
        ][0].completion.digest
    assert a != b


# ---------------------------------------------------------------------------
# Error surface
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (_TLS_DIR / "server.crt").exists(),
    reason=f"TLS fixtures not minted; run cargo example gen_test_certs (looked under {_TLS_DIR})",
)
def test_mtls_server_accepts_a_valid_client_cert():
    """End-to-end mTLS: server requires client auth, client presents
    a cert signed by the same CA, the RPC succeeds. Validates the
    Python serve()'s TLS plumbing matches what the Rust client
    expects on the wire."""
    port = _free_port()
    server = serve(
        bind_address=f"127.0.0.1:{port}",
        tls=TlsConfig(
            server_cert=str(_TLS_DIR / "server.crt"),
            server_key=str(_TLS_DIR / "server.key"),
            client_ca=str(_TLS_DIR / "ca.crt"),
        ),
    )
    try:
        ca_pem = (_TLS_DIR / "ca.crt").read_bytes()
        client_cert = (_TLS_DIR / "client.crt").read_bytes()
        client_key = (_TLS_DIR / "client.key").read_bytes()
        creds = grpc.ssl_channel_credentials(
            root_certificates=ca_pem,
            private_key=client_key,
            certificate_chain=client_cert,
        )
        # Override the SNI / authority to match the server cert's
        # DNS SAN. The cert's IP SAN covers 127.0.0.1, but using
        # the DNS form keeps this aligned with how the Rust client
        # behaves when an explicit `domain_name` is set.
        opts = (("grpc.ssl_target_name_override", "localhost"),)
        channel = grpc.secure_channel(f"127.0.0.1:{port}", creds, options=opts)
        stub = pb_grpc.TrainerStub(channel)
        resp = stub.HealthCheck(pb.HealthCheckRequest())
        assert "cpu-dry-run" in resp.capabilities
        channel.close()
    finally:
        server.stop(grace=1.0).wait()


@pytest.mark.skipif(
    not (_TLS_DIR / "server.crt").exists(),
    reason=f"TLS fixtures not minted; run cargo example gen_test_certs (looked under {_TLS_DIR})",
)
def test_mtls_server_rejects_a_plain_client():
    """Same server config but the client connects on an insecure
    channel — the server must refuse, not silently downgrade."""
    port = _free_port()
    server = serve(
        bind_address=f"127.0.0.1:{port}",
        tls=TlsConfig(
            server_cert=str(_TLS_DIR / "server.crt"),
            server_key=str(_TLS_DIR / "server.key"),
            client_ca=str(_TLS_DIR / "ca.crt"),
        ),
    )
    try:
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = pb_grpc.TrainerStub(channel)
        with pytest.raises(grpc.RpcError):
            stub.HealthCheck(
                pb.HealthCheckRequest(),
                timeout=2.0,
            )
        channel.close()
    finally:
        server.stop(grace=1.0).wait()


def test_start_training_propagates_server_stop_to_client():
    """Closing the server mid-stream should surface a
    ``grpc.RpcError`` client-side, not a silent empty stream."""
    port = _free_port()
    server = serve(bind_address=f"127.0.0.1:{port}")
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    stub = pb_grpc.TrainerStub(channel)
    try:
        it = stub.StartTraining(_sample_training_request())
        next(it)  # one event pulled — server confirmed alive
        server.stop(grace=0.0).wait()
        with pytest.raises(grpc.RpcError):
            # Drain — at some point the truncated stream raises.
            for _ in it:
                pass
    finally:
        channel.close()
