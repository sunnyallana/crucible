//! Resolve a signing-key reference into a hex-encoded ed25519 seed.
//!
//! The CLI accepts a single `--signing-key` flag (for `audit emit`) or
//! a single `signingKey` YAML string (for `loop run`). To support
//! both file-based and OS-keyring-backed storage without doubling the
//! flag surface, the value is interpreted as a URI:
//!
//! * `keyring:<service>:<account>` — fetch from the OS-native keyring
//!   (Windows Credential Manager / macOS Keychain / linux-keyutils).
//! * `file:<path>` — read from the named file (trim trailing
//!   whitespace).
//! * Anything else — treat as a bare path (back-compat with the
//!   prior CLI, where every value was a path).
//!
//! Stored value (regardless of source) is the hex-encoded 32-byte
//! ed25519 seed exactly as `audit::sign` consumes it. The keyring
//! never sees raw bytes — `audit::generate_keypair` returns the hex
//! form and the keygen CLI stores it directly.
//!
//! No keyring dependency leaks here at the API level; callers see
//! `Result<String, anyhow::Error>` and know nothing about backends.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

/// Where the signing key lives. Built by parsing a URI string at the
/// CLI layer; resolved into a hex string by [`resolve`].
#[derive(Debug, Clone)]
pub enum SigningKeyRef {
    /// `keyring:<service>:<account>` — backed by the OS keyring.
    Keyring { service: String, account: String },
    /// `file:<path>` or a bare path — backed by the filesystem.
    File(PathBuf),
}

impl SigningKeyRef {
    /// Parse a URI string. The `base` is used to resolve relative
    /// file paths — typically the parent directory of the YAML the
    /// reference came from. For CLI flags pass `None` to make
    /// relative paths resolve against the cwd.
    pub fn parse(value: &str, base: Option<&Path>) -> Result<Self> {
        if let Some(rest) = value.strip_prefix("keyring:") {
            // Format: keyring:<service>:<account>. Both halves are
            // required + non-empty so a typo doesn't silently pull
            // an empty service / account name from the OS keyring.
            let (service, account) = rest.split_once(':').with_context(|| {
                format!("malformed keyring URI {value:?}: expected keyring:<service>:<account>")
            })?;
            if service.is_empty() || account.is_empty() {
                bail!(
                    "malformed keyring URI {value:?}: service and account must both be non-empty"
                );
            }
            return Ok(Self::Keyring {
                service: service.to_string(),
                account: account.to_string(),
            });
        }
        let path_str = value.strip_prefix("file:").unwrap_or(value);
        let path = match base {
            Some(b) => b.join(path_str),
            None => PathBuf::from(path_str),
        };
        Ok(Self::File(path))
    }
}

/// Resolve a [`SigningKeyRef`] to the hex-encoded signing key.
pub fn resolve(reference: &SigningKeyRef) -> Result<String> {
    match reference {
        SigningKeyRef::File(path) => read_key_file(path),
        SigningKeyRef::Keyring { service, account } => read_keyring(service, account),
    }
}

/// Convenience: parse + resolve in one step. `base` per
/// [`SigningKeyRef::parse`].
pub fn resolve_uri(value: &str, base: Option<&Path>) -> Result<String> {
    resolve(&SigningKeyRef::parse(value, base)?)
}

fn read_key_file(path: &Path) -> Result<String> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read signing key {}", path.display()))?;
    Ok(raw.trim().to_string())
}

fn read_keyring(service: &str, account: &str) -> Result<String> {
    let entry = keyring::Entry::new(service, account)
        .with_context(|| format!("open keyring entry {service}:{account}"))?;
    entry
        .get_password()
        .with_context(|| format!("read keyring entry {service}:{account}"))
}

/// Store `signing_key_hex` in the OS keyring under `service:account`.
/// Used by `audit keygen --keyring …`.
pub fn store_keyring(service: &str, account: &str, signing_key_hex: &str) -> Result<()> {
    let entry = keyring::Entry::new(service, account)
        .with_context(|| format!("open keyring entry {service}:{account}"))?;
    entry
        .set_password(signing_key_hex)
        .with_context(|| format!("write keyring entry {service}:{account}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_bare_path_relative_to_base() {
        let base = PathBuf::from("/tmp/cfg");
        let r = SigningKeyRef::parse("./key.hex", Some(&base)).unwrap();
        match r {
            SigningKeyRef::File(p) => assert_eq!(p, PathBuf::from("/tmp/cfg/./key.hex")),
            other => panic!("expected File, got {other:?}"),
        }
    }

    #[test]
    fn parse_file_scheme_strips_prefix() {
        let r = SigningKeyRef::parse("file:/abs/key.hex", None).unwrap();
        match r {
            SigningKeyRef::File(p) => assert_eq!(p, PathBuf::from("/abs/key.hex")),
            other => panic!("expected File, got {other:?}"),
        }
    }

    #[test]
    fn parse_keyring_uri_extracts_service_and_account() {
        let r = SigningKeyRef::parse("keyring:crucible:default", None).unwrap();
        match r {
            SigningKeyRef::Keyring { service, account } => {
                assert_eq!(service, "crucible");
                assert_eq!(account, "default");
            }
            other => panic!("expected Keyring, got {other:?}"),
        }
    }

    #[test]
    fn parse_keyring_rejects_missing_account() {
        let err = SigningKeyRef::parse("keyring:onlyService", None).unwrap_err();
        assert!(err
            .to_string()
            .contains("expected keyring:<service>:<account>"));
    }

    #[test]
    fn parse_keyring_rejects_empty_halves() {
        let err = SigningKeyRef::parse("keyring::default", None).unwrap_err();
        assert!(err.to_string().contains("non-empty"));
        let err = SigningKeyRef::parse("keyring:svc:", None).unwrap_err();
        assert!(err.to_string().contains("non-empty"));
    }
}
