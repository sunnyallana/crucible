//! Ready-to-use driver implementations.
//!
//! Two trainer drivers ship today:
//!
//! * [`fixed`] — pre-computed responses, deterministic, no I/O.
//!   The CPU-only demo path. Use it when training happens
//!   somewhere else (snapshot fixture, notebook, golden file).
//! * [`grpc`] — wraps `crucible_worker_client::TrainerClient` and
//!   drains a streaming `StartTraining` to a terminal
//!   `TrainedModel`. Use it against a live Python worker (real
//!   training when a GPU's wired up; the dry-run worker today).
//!
//! Eval drivers ship out of the `crucible-evaluator` crate
//! (`LocalEvalDriver` runs ExactMatch / SetMembership / Regex /
//! ToolCallMatch operators); callers needing other shapes
//! implement [`crate::EvalDriver`] directly.

pub mod fixed;
pub mod grpc;
