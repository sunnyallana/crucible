//! Test fixtures + helpers shared across Crucible crates.
//!
//! Loaders that read from the repo's `examples/` directory so every
//! crate's tests can agree on a canonical sample. When the example
//! pipelines or eval sets evolve, the tests that consume them update
//! in lockstep.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use crucible_core::{EvalSet, Pipeline};

/// Repository root — `crates/crucible-testkit/../..`.
///
/// Uses `CARGO_MANIFEST_DIR` at compile time, which points at the
/// testkit crate's directory. Walking up two levels lands at the
/// workspace root regardless of the caller's cwd.
pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .canonicalize()
        .expect("repo_root: canonicalize failed")
}

/// Path to `examples/<name>` relative to the repo root.
pub fn example_path(name: &str) -> PathBuf {
    repo_root().join("examples").join(name)
}

/// Load and parse `examples/<name>.crucible.yaml` — returns the
/// typed Pipeline.
pub fn load_example_pipeline(stem: &str) -> Result<Pipeline> {
    let path = example_path(&format!("{stem}.crucible.yaml"));
    let yaml =
        std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    Pipeline::from_yaml(&yaml).with_context(|| format!("parse {}", path.display()))
}

/// Load and parse `examples/<name>.eval.yaml` — returns the typed
/// EvalSet.
pub fn load_example_eval(stem: &str) -> Result<EvalSet> {
    let path = example_path(&format!("{stem}.eval.yaml"));
    let yaml =
        std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    EvalSet::from_yaml(&yaml).with_context(|| format!("parse {}", path.display()))
}

/// Convenience: check a path exists and is a file, returning a
/// typed error rather than panicking.
pub fn require_file(path: &Path) -> Result<()> {
    if !path.is_file() {
        anyhow::bail!("expected file at {}", path.display());
    }
    Ok(())
}
