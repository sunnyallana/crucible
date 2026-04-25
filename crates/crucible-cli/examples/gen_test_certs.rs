//! Mint the test mTLS PKI under a target directory.
//!
//! Generates:
//!
//! * `ca.crt` / `ca.key` — root CA used to sign both ends.
//! * `server.crt` / `server.key` — server cert with `127.0.0.1` +
//!   `localhost` SANs so the loopback dev flow validates without
//!   override flags.
//! * `client.crt` / `client.key` — client cert presented by the
//!   Rust trainer driver to the Python worker for mutual auth.
//!
//! Production deployments use the operator's existing PKI, not these
//! fixtures. The committed PEMs under `examples/tls/` exist purely
//! for the dev / CI smoke loop. Re-mint with:
//!
//! ```text
//! cargo run --example gen_test_certs -- examples/tls
//! ```
//!
//! Each run mints fresh keys, so the committed PEMs change byte-wise
//! after every regeneration — that's intended; it ensures rotation
//! exercises the whole pipeline.

use std::path::{Path, PathBuf};

use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, DnType, ExtendedKeyUsagePurpose, IsCa,
    KeyPair, KeyUsagePurpose, SanType,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out: PathBuf = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .ok_or("usage: gen_test_certs <output_dir>")?;
    std::fs::create_dir_all(&out)?;

    // ---- Root CA -----------------------------------------------------
    let mut ca_params = CertificateParams::new(Vec::new())?;
    ca_params.distinguished_name = dn("Crucible Test Root CA");
    ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca_params.key_usages = vec![
        KeyUsagePurpose::DigitalSignature,
        KeyUsagePurpose::KeyCertSign,
        KeyUsagePurpose::CrlSign,
    ];
    let ca_key = KeyPair::generate()?;
    let ca_cert = ca_params.self_signed(&ca_key)?;

    write(&out, "ca.crt", ca_cert.pem().as_bytes())?;
    write(&out, "ca.key", ca_key.serialize_pem().as_bytes())?;

    // ---- Server cert -------------------------------------------------
    let mut srv_params = CertificateParams::new(Vec::new())?;
    srv_params.distinguished_name = dn("crucible-trainer.test");
    srv_params.subject_alt_names = vec![
        SanType::DnsName("localhost".try_into()?),
        SanType::IpAddress("127.0.0.1".parse()?),
        SanType::IpAddress("::1".parse()?),
    ];
    srv_params.key_usages = vec![
        KeyUsagePurpose::DigitalSignature,
        KeyUsagePurpose::KeyEncipherment,
    ];
    srv_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    let srv_key = KeyPair::generate()?;
    let srv_cert = srv_params.signed_by(&srv_key, &ca_cert, &ca_key)?;
    write(&out, "server.crt", srv_cert.pem().as_bytes())?;
    write(&out, "server.key", srv_key.serialize_pem().as_bytes())?;

    // ---- Client cert -------------------------------------------------
    let mut cli_params = CertificateParams::new(Vec::new())?;
    cli_params.distinguished_name = dn("crucible-orchestrator.test");
    cli_params.key_usages = vec![
        KeyUsagePurpose::DigitalSignature,
        KeyUsagePurpose::KeyEncipherment,
    ];
    cli_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
    let cli_key = KeyPair::generate()?;
    let cli_cert = cli_params.signed_by(&cli_key, &ca_cert, &ca_key)?;
    write(&out, "client.crt", cli_cert.pem().as_bytes())?;
    write(&out, "client.key", cli_key.serialize_pem().as_bytes())?;

    println!("wrote test mTLS PKI to {}", out.display());
    println!("  ca.crt / ca.key");
    println!("  server.crt / server.key  (SAN: localhost, 127.0.0.1, ::1)");
    println!("  client.crt / client.key  (clientAuth EKU)");
    Ok(())
}

fn dn(common_name: &str) -> DistinguishedName {
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, common_name);
    dn.push(DnType::OrganizationName, "Crucible (test)");
    dn
}

fn write(dir: &Path, name: &str, data: &[u8]) -> std::io::Result<()> {
    let path = dir.join(name);
    std::fs::write(&path, data)
}
