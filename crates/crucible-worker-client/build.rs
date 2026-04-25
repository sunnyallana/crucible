//! Build script — compile the Trainer proto into Rust client +
//! server code via `tonic-build`.
//!
//! We point `PROTOC` at the vendored binary shipped by
//! `protoc-bin-vendored` so no system install is required. Output
//! lands in `OUT_DIR` and is pulled into the crate via
//! `tonic::include_proto!` at lib-root.

use std::env;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let protoc = protoc_bin_vendored::protoc_bin_path()?;
    env::set_var("PROTOC", protoc);

    let proto = "../../proto/crucible-trainer-v1.proto";

    // Rerun only when the proto changes. Without this the build
    // script reruns on every incremental compile, which chains into a
    // full `tonic-build` regeneration — noisy + slow.
    println!("cargo:rerun-if-changed={proto}");
    println!("cargo:rerun-if-changed=build.rs");

    tonic_build::configure()
        .build_server(true) // mock server used by the unit tests
        .build_client(true)
        .compile_protos(&[proto], &["../../proto"])?;

    Ok(())
}
