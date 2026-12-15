//! Reading Glossarion's encrypted (`ENC:`) API keys.
//!
//! PySide6 (`src/api_key_encryption.py`) stores an encrypted key as `"ENC:" + base64(token)`,
//! where `token` is a Fernet token (`cryptography.fernet.Fernet.encrypt`, itself URL-safe
//! base64 text). Fernet is version byte 0x80, an 8-byte timestamp, a 16-byte IV, AES-128-CBC
//! cipher text with PKCS7 padding and an HMAC-SHA256 over everything before it. The 32-byte key
//! is URL-safe base64: its first half signs, its second half encrypts. PySide6 decrypts without a
//! TTL, so the timestamp is not checked here either.
//!
//! Where PySide6 keeps the key (`APIKeyEncryption._active_key_material` / `_init_cipher` /
//! `_get_or_create_cipher`): the `GLOSSARION_API_KEY_FERNET` environment variable when it holds a
//! valid key; otherwise a key file in the folder of `config.json` (next to the exe in a frozen
//! Windows/Linux build, next to the sources in a source run): `.glossarion_key`, or
//! `glossarion_key.txt` on macOS, where a frozen build uses
//! `~/Library/Application Support/Glossarion/`. When that folder is read-only PySide6 writes
//! `~/.glossarion_key` (macOS: `~/glossarion_key.txt`) instead.

use std::path::{Path, PathBuf};

use base64::alphabet;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use base64::Engine as _;
use cbc::cipher::{block_padding::Pkcs7, BlockDecryptMut, KeyIvInit};
use hmac::{Hmac, Mac};
use sha2::Sha256;

/// Environment variable PySide6 reads first (`_active_key_material`).
pub const FERNET_ENV: &str = "GLOSSARION_API_KEY_FERNET";

/// The key file names PySide6 writes: `.glossarion_key` (Windows, Linux, old macOS builds) and
/// `glossarion_key.txt` (macOS).
pub const KEY_FILE_NAMES: [&str; 2] = [".glossarion_key", "glossarion_key.txt"];

const LENIENT: GeneralPurposeConfig =
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent);
const URL_SAFE: GeneralPurpose = GeneralPurpose::new(&alphabet::URL_SAFE, LENIENT);
const STANDARD: GeneralPurpose = GeneralPurpose::new(&alphabet::STANDARD, LENIENT);

/// A Fernet key and where it was found (shown in the import log).
#[derive(Clone)]
pub struct FernetKey {
    pub source: String,
    key: [u8; 32],
}

impl std::fmt::Debug for FernetKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print the key itself.
        f.debug_struct("FernetKey").field("source", &self.source).finish()
    }
}

impl FernetKey {
    /// Parses key material as PySide6's `_normalize_key_material` does: 32 raw bytes, or a
    /// URL-safe base64 Fernet key that decodes to 32 bytes (surrounding whitespace ignored).
    pub fn parse(raw: &[u8], source: impl Into<String>) -> Option<Self> {
        let key = if raw.len() == 32 {
            let mut k = [0u8; 32];
            k.copy_from_slice(raw);
            k
        } else {
            let text = std::str::from_utf8(raw).ok()?.trim();
            let bytes = URL_SAFE.decode(text.as_bytes()).ok()?;
            if bytes.len() != 32 {
                return None;
            }
            let mut k = [0u8; 32];
            k.copy_from_slice(&bytes);
            k
        };
        Some(Self { source: source.into(), key })
    }

    /// Decrypts a Fernet token (its URL-safe base64 text). `None` when the token is malformed,
    /// signed with another key, or the plain text is not UTF-8.
    pub fn decrypt_token(&self, token: &[u8]) -> Option<String> {
        let token = std::str::from_utf8(token).ok()?.trim();
        let data = URL_SAFE.decode(token.as_bytes()).ok()?;
        // version (1) + timestamp (8) + IV (16) + at least one block (16) + HMAC (32)
        if data.len() < 1 + 8 + 16 + 16 + 32 || data[0] != 0x80 {
            return None;
        }
        let (signed, tag) = data.split_at(data.len() - 32);
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&self.key[..16]).ok()?;
        mac.update(signed);
        mac.verify_slice(tag).ok()?;
        let iv = &signed[9..25];
        let cipher_text = &signed[25..];
        if cipher_text.len() % 16 != 0 {
            return None;
        }
        let mut buf = cipher_text.to_vec();
        let plain = cbc::Decryptor::<aes::Aes128>::new_from_slices(&self.key[16..], iv)
            .ok()?
            .decrypt_padded_mut::<Pkcs7>(&mut buf)
            .ok()?;
        String::from_utf8(plain.to_vec()).ok()
    }

    /// Decrypts a PySide6 `ENC:` value (`decrypt_value`): `"ENC:" + base64(token)`.
    pub fn decrypt_enc_value(&self, value: &str) -> Option<String> {
        let b64 = value.strip_prefix("ENC:")?;
        let token = STANDARD.decode(b64.trim().as_bytes()).ok()?;
        self.decrypt_token(&token)
    }
}

/// Reads a key file. `None` when it is missing or holds no valid key.
pub fn read_key_file(path: &Path) -> Option<FernetKey> {
    let raw = std::fs::read(path).ok()?;
    FernetKey::parse(&raw, path.display().to_string())
}

fn home_dir() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"]
        .iter()
        .filter_map(|v| std::env::var_os(v))
        .map(PathBuf::from)
        .find(|p| !p.as_os_str().is_empty())
}

/// The key files PySide6 could have used for a `config.json` in `config_dir`, in the order
/// they are tried: the config's folder and its parent (a source run keeps the key next to the
/// sources, which is the config's folder; the parent covers a config copied into a subfolder),
/// macOS's Application Support folder, then the home-folder fallbacks.
pub fn key_file_candidates(config_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = config_dir {
        let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        let dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        if let Some(parent) = dir.parent() {
            let parent = parent.to_path_buf();
            dirs.push(dir);
            dirs.push(parent);
        } else {
            dirs.push(dir);
        }
    }
    let home = home_dir();
    if let Some(home) = &home {
        dirs.push(home.join("Library").join("Application Support").join("Glossarion"));
    }
    let mut out: Vec<PathBuf> = Vec::new();
    for dir in &dirs {
        for name in KEY_FILE_NAMES {
            let p = dir.join(name);
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }
    if let Some(home) = &home {
        for name in KEY_FILE_NAMES {
            let p = home.join(name);
            if !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out
}

/// Every key that could decrypt a Glossarion config: `explicit` first (a key file or key text
/// the user chose), then `GLOSSARION_API_KEY_FERNET` when valid (as PySide6, which prefers it),
/// then the key files of [`key_file_candidates`]. Duplicates are dropped.
pub fn find_keys(config_dir: Option<&Path>, explicit: Vec<FernetKey>) -> Vec<FernetKey> {
    let mut keys = explicit;
    if let Ok(env) = std::env::var(FERNET_ENV) {
        let env = env.trim();
        if !env.is_empty() {
            match FernetKey::parse(env.as_bytes(), FERNET_ENV) {
                Some(k) => keys.push(k),
                None => tracing::warn!("{FERNET_ENV} is not a valid Fernet key; ignored"),
            }
        }
    }
    for path in key_file_candidates(config_dir) {
        if let Some(k) = read_key_file(&path) {
            keys.push(k);
        }
    }
    let mut unique: Vec<FernetKey> = Vec::new();
    for k in keys {
        if !unique.iter().any(|u| u.key == k.key) {
            unique.push(k);
        }
    }
    unique
}

/// Decrypts `value` with the first key that verifies it; returns the plain text and that key's
/// source.
pub fn decrypt_with_any<'a>(value: &str, keys: &'a [FernetKey]) -> Option<(String, &'a str)> {
    keys.iter()
        .find_map(|k| k.decrypt_enc_value(value).map(|plain| (plain, k.source.as_str())))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The Fernet specification's test secret and token (plain text "hello"), wrapped as PySide6
    // stores it ("ENC:" + base64(token)); and a two-block value made with
    // `Fernet(KEY)._encrypt_from_parts(b"sk-test-0123...", 499162800, bytes(range(16)))`.
    const KEY: &str = "cw_0x689RpI-jtRR7oE8h_eQsKImvJapLeSbXpwF4e4=";
    const HELLO: &str = "ENC:Z0FBQUFBQWR3SjZ3QUFFQ0F3UUZCZ2NJQ1FvTERBME9EeTAyMWNwR1ZXS1pfZUV3Q0dNNEJMTEZfNUNWOWRPUG1yaHVWVVBnSm9id096N0pjYm1yUjY0alZtcFU0SXdxREE9PQ==";
    const LONG: &str = "ENC:Z0FBQUFBQWR3SjZ3QUFFQ0F3UUZCZ2NJQ1FvTERBME9EMEFUVFY1aWVTZUtQQk9BRzBNLWhFQng4bVJSVVJVNXhoTWhhVkZTSzZ5Vi1VajN2UmhmaHNJcU5FNTNYaGNudnZBbXZ6OHFEYlRybWU1UFFYXy1OZ2tmUExlUmM0MnVDUjRCNHZEM0p5WXA=";
    const OTHER_KEY: &str = "SosZDR9Nm3k1CCBDX3OERABtjw5YeiiLkGvCyfOWswc=";

    #[test]
    fn decrypts_pyside6_enc_values() {
        let k = FernetKey::parse(KEY.as_bytes(), "test").unwrap();
        assert_eq!(k.decrypt_enc_value(HELLO).as_deref(), Some("hello"));
        assert_eq!(
            k.decrypt_enc_value(LONG).as_deref(),
            Some("sk-test-0123456789abcdefghijklmnopqrstuvwxyz")
        );
    }

    #[test]
    fn wrong_key_or_tampered_token_does_not_decrypt() {
        let other = FernetKey::parse(OTHER_KEY.as_bytes(), "other").unwrap();
        assert!(other.decrypt_enc_value(HELLO).is_none());
        let k = FernetKey::parse(KEY.as_bytes(), "test").unwrap();
        let mut tampered = HELLO.to_string();
        tampered.replace_range(40..41, if &HELLO[40..41] == "A" { "B" } else { "A" });
        assert!(k.decrypt_enc_value(&tampered).is_none());
        assert!(k.decrypt_enc_value("ENC:not-base64!!").is_none());
        assert!(k.decrypt_enc_value("plain").is_none());
    }

    #[test]
    fn parses_keys_like_normalize_key_material() {
        assert!(FernetKey::parse(format!("  {KEY}\n").as_bytes(), "t").is_some());
        assert!(FernetKey::parse(&[7u8; 32], "raw").is_some());
        assert!(FernetKey::parse(b"short", "t").is_none());
    }

    #[test]
    fn finds_the_key_file_next_to_the_config_and_tries_every_key() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join(".glossarion_key"), KEY).unwrap();
        let keys = find_keys(Some(&src), vec![FernetKey::parse(OTHER_KEY.as_bytes(), "picked").unwrap()]);
        assert!(keys.len() >= 2);
        assert_eq!(keys[0].source, "picked");
        let (plain, source) = decrypt_with_any(HELLO, &keys).unwrap();
        assert_eq!(plain, "hello");
        assert!(source.ends_with(".glossarion_key"), "{source}");

        // A config copied into a subfolder still finds the key one folder up.
        let sub = src.join("backup");
        std::fs::create_dir_all(&sub).unwrap();
        let keys = find_keys(Some(&sub), Vec::new());
        assert!(decrypt_with_any(HELLO, &keys).is_some());
    }
}
