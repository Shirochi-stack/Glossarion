//! Send (send.vis.ee): end-to-end encrypted share links with the timvisee/send protocol (v3).
//! Port of `src/share_hosting_send.py`; its docstring has the protocol notes.
//!
//! The file is encrypted here (RFC 8188 `aes128gcm`, 64 KiB records); the server only stores
//! ciphertext. The 16-byte secret travels only in the link's fragment (`.../download/<id>/#<secret>`).

use crate::share::{guess_mime, UploadResult};
use aes_gcm::aead::{Aead, KeyInit};
use aes_gcm::{Aes128Gcm, Nonce};
use anyhow::{anyhow, bail, Result};
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use hkdf::Hkdf;
use rand::RngCore;
use serde_json::{json, Value};
use sha2::Sha256;
use std::path::Path;
use std::time::Duration;
use tokio_tungstenite::tungstenite::Message;

pub const BASE_URL: &str = "https://send.vis.ee";
pub const RECORD_SIZE: usize = 64 * 1024;
const TAG_LENGTH: usize = 16;
const KEY_LENGTH: usize = 16;
const NONCE_LENGTH: usize = 12;
pub const MAX_DOWNLOADS: u32 = 20;
pub const MAX_EXPIRE: u64 = 3 * 24 * 3600;
pub const DEFAULT_EXPIRE: u64 = MAX_EXPIRE;
pub const DEFAULT_DOWNLOADS: u32 = MAX_DOWNLOADS;
pub const EXPIRY_CHOICES: &[u64] = &[300, 3600, 86400, MAX_EXPIRE];
pub const DOWNLOAD_CHOICES: &[u32] = &[1, 2, 3, 5, 10, 20];

pub fn b64url(data: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(data)
}

fn hkdf_expand(ikm: &[u8], salt: &[u8], info: &[u8], out: &mut [u8]) -> Result<()> {
    let salt_opt = if salt.is_empty() { None } else { Some(salt) };
    let hk = Hkdf::<Sha256>::new(salt_opt, ikm);
    hk.expand(info, out).map_err(|_| anyhow!("HKDF output length is invalid"))
}

/// The upload's secret and the keys derived from it (`app/keychain.js`).
pub struct Keychain {
    pub secret: [u8; KEY_LENGTH],
    meta_key: [u8; 16],
    auth_key: [u8; 64],
}

impl Keychain {
    pub fn new(secret: Option<[u8; KEY_LENGTH]>) -> Result<Self> {
        let secret = match secret {
            Some(s) => s,
            None => {
                let mut s = [0u8; KEY_LENGTH];
                rand::rng().fill_bytes(&mut s);
                s
            }
        };
        let mut meta_key = [0u8; 16];
        let mut auth_key = [0u8; 64];
        hkdf_expand(&secret, &[], b"metadata", &mut meta_key)?;
        hkdf_expand(&secret, &[], b"authentication", &mut auth_key)?;
        Ok(Self { secret, meta_key, auth_key })
    }

    pub fn secret_b64(&self) -> String {
        b64url(&self.secret)
    }

    pub fn authorization(&self) -> String {
        format!("send-v1 {}", b64url(&self.auth_key))
    }

    pub fn encrypt_metadata(&self, name: &str, size: u64, mime: &str) -> Result<Vec<u8>> {
        let cipher = Aes128Gcm::new_from_slice(&self.meta_key).map_err(|e| anyhow!("{e}"))?;
        let nonce = [0u8; NONCE_LENGTH];
        cipher
            .encrypt(Nonce::from_slice(&nonce), metadata_json(name, size, mime).as_slice())
            .map_err(|_| anyhow!("Could not encrypt the file's metadata"))
    }
}

/// `Keychain.encryptMetadata`'s plaintext: the JSON of the archive metadata (one file).
pub fn metadata_json(name: &str, size: u64, mime: &str) -> Vec<u8> {
    let mime = if mime.is_empty() { "application/octet-stream" } else { mime };
    let entry = json!({ "name": name, "size": size, "type": mime });
    let payload = json!({
        "name": name, "size": size, "type": mime,
        "manifest": { "files": [entry] },
    });
    serde_json::to_vec(&payload).unwrap_or_default()
}

/// The RFC 8188 header (salt, record size, key-id length 0) followed by one encrypted record per chunk.
pub fn ece_encrypt(data: &[u8], ikm: &[u8], salt: [u8; 16], rs: usize) -> Result<Vec<Vec<u8>>> {
    if rs < TAG_LENGTH + 2 {
        bail!("record size out of range");
    }
    let mut key = [0u8; 16];
    let mut nonce_base = [0u8; NONCE_LENGTH];
    hkdf_expand(ikm, &salt, b"Content-Encoding: aes128gcm\x00", &mut key)?;
    hkdf_expand(ikm, &salt, b"Content-Encoding: nonce\x00", &mut nonce_base)?;
    let cipher = Aes128Gcm::new_from_slice(&key).map_err(|e| anyhow!("{e}"))?;
    let mut out: Vec<Vec<u8>> = Vec::new();
    let mut header = Vec::with_capacity(21);
    header.extend_from_slice(&salt);
    header.extend_from_slice(&(rs as u32).to_be_bytes());
    header.push(0);
    out.push(header);
    let chunk = rs - TAG_LENGTH - 1;
    let records = if data.is_empty() { 0 } else { data.len().div_ceil(chunk) };
    for seq in 0..records {
        let start = seq * chunk;
        let end = (start + chunk).min(data.len());
        let want = end - start;
        let last = seq == records - 1;
        let mut padded = Vec::with_capacity(rs - TAG_LENGTH);
        padded.extend_from_slice(&data[start..end]);
        if last {
            padded.push(0x02);
        } else {
            padded.push(0x01);
            padded.resize(rs - TAG_LENGTH, 0);
        }
        let _ = want;
        let mut nonce = nonce_base;
        let tail = u32::from_be_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]) ^ (seq as u32);
        nonce[8..12].copy_from_slice(&tail.to_be_bytes());
        let enc = cipher
            .encrypt(Nonce::from_slice(&nonce), padded.as_slice())
            .map_err(|_| anyhow!("Could not encrypt the file"))?;
        out.push(enc);
    }
    Ok(out)
}

/// Header + data + (tag + delimiter) per record.
pub fn encrypted_size(size: u64, rs: usize) -> u64 {
    let meta = (TAG_LENGTH + 1) as u64;
    let chunk = rs as u64 - meta;
    let records = if size == 0 { 0 } else { size.div_ceil(chunk) };
    (KEY_LENGTH + 5) as u64 + size + meta * records
}

/// `(expire seconds, download limit)` clamped to the instance's limits.
pub fn clamp_options(expire: Option<u64>, downloads: Option<u32>) -> (u64, u32) {
    let e = expire.unwrap_or(DEFAULT_EXPIRE).clamp(60, MAX_EXPIRE);
    let d = downloads.unwrap_or(DEFAULT_DOWNLOADS).clamp(1, MAX_DOWNLOADS);
    (e, d)
}

fn server_error(code: &Value) -> anyhow::Error {
    let status = code
        .as_u64()
        .or_else(|| code.as_str().and_then(|s| s.parse::<u64>().ok()))
        .unwrap_or(0);
    match status {
        413 => anyhow!("The file is larger than this Send server allows."),
        400 => anyhow!("This Send server refused the expiry or download limit."),
        401 | 403 => anyhow!("This Send server only accepts uploads from signed-in accounts."),
        _ => anyhow!("The Send server could not store the file (error {code})."),
    }
}

fn valid_hex_id(s: &str, max: usize) -> bool {
    s.len() >= 8 && s.len() <= max && s.chars().all(|c| c.is_ascii_hexdigit())
}

async fn next_json<S>(ws: &mut S, secs: u64, stage: &str) -> Result<Value>
where
    S: futures::Stream<Item = std::result::Result<Message, tokio_tungstenite::tungstenite::Error>> + Unpin,
{
    loop {
        let item = tokio::time::timeout(Duration::from_secs(secs), ws.next())
            .await
            .map_err(|_| anyhow!("The Send server did not answer ({stage}). Try again."))?;
        let msg = match item {
            Some(Ok(m)) => m,
            _ => bail!("The connection to the Send server closed ({stage}). Try again."),
        };
        let text = match msg {
            Message::Text(t) => t.to_string(),
            Message::Binary(b) => String::from_utf8_lossy(&b).into_owned(),
            Message::Close(_) => bail!("The connection to the Send server closed ({stage}). Try again."),
            _ => continue,
        };
        let payload: Value = serde_json::from_str(&text)
            .map_err(|_| anyhow!("The Send server sent an unexpected answer"))?;
        if !payload.is_object() {
            bail!("The Send server sent an unexpected answer");
        }
        if let Some(err) = payload.get("error") {
            if !(err.is_null() || err == &Value::Bool(false) || err == &json!("")) {
                return Err(server_error(err));
            }
        }
        return Ok(payload);
    }
}

pub async fn upload(
    path: &Path,
    name: &str,
    expire: Option<u64>,
    downloads: Option<u32>,
) -> Result<UploadResult> {
    upload_to(BASE_URL, path, name, expire, downloads).await
}

pub async fn upload_to(
    base_url: &str,
    path: &Path,
    name: &str,
    expire: Option<u64>,
    downloads: Option<u32>,
) -> Result<UploadResult> {
    let base = base_url.trim_end_matches('/').to_string();
    let ws_url = format!(
        "{}/api/ws",
        base.replacen("https://", "wss://", 1).replacen("http://", "ws://", 1)
    );
    if !ws_url.starts_with("wss://") {
        bail!("Only secure (wss) connections are allowed");
    }
    let (expire, downloads) = clamp_options(expire, downloads);
    let data = tokio::fs::read(path)
        .await
        .map_err(|e| anyhow!("Could not read the file: {e}"))?;
    let keychain = Keychain::new(None)?;
    let metadata = keychain.encrypt_metadata(name, data.len() as u64, guess_mime(name))?;
    let mut salt = [0u8; 16];
    rand::rng().fill_bytes(&mut salt);
    let records = ece_encrypt(&data, &keychain.secret, salt, RECORD_SIZE)?;
    drop(data);

    let (mut ws, _) = tokio::time::timeout(Duration::from_secs(15), tokio_tungstenite::connect_async(ws_url.as_str()))
        .await
        .map_err(|_| anyhow!("Could not reach the Send server (timed out)"))?
        .map_err(|e| anyhow!("Could not reach the Send server ({e})"))?;
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);

    let hello = json!({
        "fileMetadata": b64url(&metadata),
        "authorization": keychain.authorization(),
        "timeLimit": expire,
        "dlimit": downloads,
    });
    ws.send(Message::Text(hello.to_string().into()))
        .await
        .map_err(|_| anyhow!("The connection to the Send server closed. Try again."))?;
    let info = next_json(&mut ws, 30, "before the upload").await?;
    let file_id = info.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let owner = info.get("ownerToken").and_then(|v| v.as_str()).unwrap_or("").to_string();
    if !valid_hex_id(&file_id, 64) || !valid_hex_id(&owner, 128) {
        bail!("The Send server's answer had no file id");
    }
    for chunk in records {
        ws.send(Message::Binary(chunk.into()))
            .await
            .map_err(|_| anyhow!("The connection to the Send server broke during the upload. Try again."))?;
    }
    ws.send(Message::Binary(vec![0u8].into()))
        .await
        .map_err(|_| anyhow!("The connection to the Send server broke at the end. Try again."))?;
    let done = next_json(&mut ws, 120, "after the upload").await?;
    let _ = ws.close(None).await;
    if done.get("ok") != Some(&Value::Bool(true)) {
        bail!("The Send server did not confirm the upload");
    }
    // The link always points at the configured host, whatever URL the server returned.
    let link = format!("{base}/download/{file_id}/#{}", keychain.secret_b64());
    Ok(UploadResult {
        url: link,
        remote_id: file_id.clone(),
        delete_handle: Some(json!({ "id": file_id, "owner": owner })),
        expires: Some(started + expire as f64),
        downloads_limit: Some(downloads),
        account_token: None,
    })
}

/// true when deleted, false when the server no longer had it.
pub async fn delete(http: &reqwest::Client, handle: &Value) -> Result<bool> {
    delete_at(http, BASE_URL, handle).await
}

pub async fn delete_at(http: &reqwest::Client, base_url: &str, handle: &Value) -> Result<bool> {
    let id = handle.get("id").and_then(|v| v.as_str()).unwrap_or("");
    let owner = handle.get("owner").and_then(|v| v.as_str()).unwrap_or("");
    if !valid_hex_id(id, 64) || owner.is_empty() {
        bail!("This Send link has no owner token to delete it with.");
    }
    let resp = http
        .post(format!("{}/api/delete/{id}", base_url.trim_end_matches('/')))
        .json(&json!({ "owner_token": owner }))
        .send()
        .await?;
    let status = resp.status().as_u16();
    match status {
        200 | 204 => Ok(true),
        404 => Ok(false),
        401 | 403 => bail!("The Send server refused to delete this link."),
        _ => bail!("The Send server could not delete the link (HTTP {status})."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_size_matches_the_records() {
        for size in [0u64, 1, 100, 65_000, 65_519, 65_520, 200_000] {
            let data = vec![7u8; size as usize];
            let recs = ece_encrypt(&data, &[1u8; 16], [2u8; 16], RECORD_SIZE).unwrap();
            let total: usize = recs.iter().map(|r| r.len()).sum();
            // every record but the last is full-size; the last holds its bytes + delimiter + tag
            assert_eq!(total as u64, encrypted_size(size, RECORD_SIZE), "size {size}");
        }
    }

    #[test]
    fn header_carries_salt_and_record_size() {
        let recs = ece_encrypt(b"hello", &[9u8; 16], [3u8; 16], RECORD_SIZE).unwrap();
        let head = &recs[0];
        assert_eq!(&head[..16], &[3u8; 16]);
        assert_eq!(u32::from_be_bytes([head[16], head[17], head[18], head[19]]) as usize, RECORD_SIZE);
        assert_eq!(head[20], 0);
        assert_eq!(recs.len(), 2);
    }

    #[test]
    fn records_decrypt_with_the_derived_key() {
        let ikm = [5u8; 16];
        let salt = [6u8; 16];
        let recs = ece_encrypt(b"secret text", &ikm, salt, RECORD_SIZE).unwrap();
        let mut key = [0u8; 16];
        let mut nonce = [0u8; 12];
        hkdf_expand(&ikm, &salt, b"Content-Encoding: aes128gcm\x00", &mut key).unwrap();
        hkdf_expand(&ikm, &salt, b"Content-Encoding: nonce\x00", &mut nonce).unwrap();
        let cipher = Aes128Gcm::new_from_slice(&key).unwrap();
        let plain = cipher.decrypt(Nonce::from_slice(&nonce), recs[1].as_slice()).unwrap();
        assert_eq!(plain, b"secret text\x02");
    }

    #[test]
    fn options_are_clamped() {
        assert_eq!(clamp_options(None, None), (MAX_EXPIRE, 20));
        assert_eq!(clamp_options(Some(5), Some(0)), (60, 1));
        assert_eq!(clamp_options(Some(10_000_000), Some(99)), (MAX_EXPIRE, 20));
    }

    #[test]
    fn keychain_authorization_is_deterministic_for_a_secret() {
        let a = Keychain::new(Some([1u8; 16])).unwrap();
        let b = Keychain::new(Some([1u8; 16])).unwrap();
        assert_eq!(a.authorization(), b.authorization());
        assert!(a.authorization().starts_with("send-v1 "));
    }
}
