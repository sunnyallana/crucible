"""Crucible training worker.

Python process that speaks the ``crucible.trainer.v1`` gRPC service
to the Rust orchestrator. See ``proto/crucible-trainer-v1.proto`` for
the wire contract and ``PLAN.md`` §5 for the Rust↔Python boundary.
"""

__version__ = "0.1.0"
