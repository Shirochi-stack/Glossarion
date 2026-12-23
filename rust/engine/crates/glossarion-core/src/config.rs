use crate::db::Db;
use anyhow::Result;
use chrono::Utc;
use rusqlite::params;
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const SECRET_MASK: &str = "••••••••";

pub const POOL_ARRAY_KEYS: &[&str] = &[
    "multi_api_keys",
    "fallback_keys",
    "fallback_api_keys",
    "glossary_keys",
    "glossary_refinement_keys",
    "refinement_keys",
    "qa_scan_keys",
    "metadata_keys",
    "rolling_summary_keys",
    "truncation_retry_keys",
    "ai_truncation_detection_keys",
    "inpainter_keys",
    "tts_keys",
    "transcription_keys",
];

fn is_secret_key(key: &str) -> bool {
    if POOL_ARRAY_KEYS.contains(&key) || key == "provider_keys" {
        return false;
    }
    let k = key.to_ascii_lowercase();
    k == "api_key"
        || k.ends_with("_api_key")
        || k.ends_with("_secret")
        || k.ends_with("_token")
        || k.contains("api_key")
}

pub fn mask_secret(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let tail: String = raw
        .chars()
        .rev()
        .take(4)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if raw.chars().count() > 4 {
        format!("{SECRET_MASK}{tail}")
    } else {
        SECRET_MASK.to_string()
    }
}

fn mask_value_for_key(key: &str, v: &mut Value) {
    if key == "provider_keys" {
        if let Value::Object(map) = v {
            for (_, pv) in map.iter_mut() {
                if let Value::String(s) = pv {
                    *s = mask_secret(s);
                }
            }
        }
        return;
    }
    if POOL_ARRAY_KEYS.iter().any(|&pk| pk == key) {
        if let Value::Array(arr) = v {
            for entry in arr.iter_mut() {
                if let Value::Object(obj) = entry {
                    for (ek, ev) in obj.iter_mut() {
                        if is_secret_key(ek) {
                            if let Value::String(s) = ev {
                                *s = mask_secret(s);
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    if is_secret_key(key) {
        if let Value::String(s) = v {
            *s = mask_secret(s);
        }
    }
}

/// Merge incoming secret-containing structures without clobbering real secrets with `SECRET_MASK`.
fn preserve_masked_secrets(key: &str, incoming: &Value, existing: Option<&Value>) -> Option<Value> {
    if is_secret_key(key) {
        if let Value::String(s) = incoming {
            if s.starts_with(SECRET_MASK) {
                return None; // skip overwriting
            }
        }
        return Some(incoming.clone());
    }
    if key == "provider_keys" {
        if let Value::Object(in_map) = incoming {
            let mut out = existing
                .and_then(|v| v.as_object())
                .cloned()
                .unwrap_or_default();
            for (pk, pv) in in_map {
                if let Value::String(s) = pv {
                    if s.starts_with(SECRET_MASK) {
                        continue;
                    }
                }
                out.insert(pk.clone(), pv.clone());
            }
            return Some(Value::Object(out));
        }
    }
    if POOL_ARRAY_KEYS.iter().any(|&pk| pk == key) {
        if let Value::Array(in_arr) = incoming {
            let ex_arr = existing.and_then(|v| v.as_array());
            let mut out = Vec::with_capacity(in_arr.len());
            for (idx, item) in in_arr.iter().enumerate() {
                if let Value::Object(obj) = item {
                    let mut cloned = obj.clone();
                    for (ek, ev) in cloned.iter_mut() {
                        if is_secret_key(ek) {
                            if let Value::String(s) = ev {
                                if s.starts_with(SECRET_MASK) {
                                    if let Some(prev) = ex_arr
                                        .and_then(|a| a.get(idx))
                                        .and_then(|e| e.get(ek))
                                        .and_then(|v| v.as_str())
                                    {
                                        *s = prev.to_string();
                                    }
                                }
                            }
                        }
                    }
                    out.push(Value::Object(cloned));
                } else {
                    out.push(item.clone());
                }
            }
            return Some(Value::Array(out));
        }
    }
    Some(incoming.clone())
}

/// Canonical alias pairs kept synchronized whenever either key is written.
const ALIAS_PAIRS: &[(&str, &str)] = &[
    // PySide6 saves the Balanced/Full glossary prompt under both keys (store_glossary_prompt_current);
    // a run sends `manual_glossary_prompt` (run_env GLOSSARY_SYSTEM_PROMPT).
    ("manual_glossary_prompt3", "manual_glossary_prompt"),
    ("batch_translation", "enable_batch_translation"),
    ("manual_chunk_size", "chunk_size"),
    ("fallback_keys", "fallback_api_keys"),
    ("prompt_profiles", "system_prompt_profiles"),
    ("output_sdlxliff", "write_sdlxliff"),
    ("scan_phase_enabled", "post_qa_scan"),
];

fn expand_aliases(updates: &Map<String, Value>) -> Map<String, Value> {
    let mut expanded = updates.clone();
    // Selecting an Output mode sets the flags that follow it (PySide6 `apply_output_mode`).
    crate::output_mode::mirror_output_mode(updates, &mut expanded);
    for &(a, b) in ALIAS_PAIRS {
        if let Some(v) = updates.get(a) {
            if !updates.contains_key(b) {
                expanded.insert(b.to_string(), v.clone());
            }
        } else if let Some(v) = updates.get(b) {
            if !updates.contains_key(a) {
                expanded.insert(a.to_string(), v.clone());
            }
        }
    }
    // Sync REMOVE_AI_ARTIFACTS (bool) <-> remove_ai_artifacts ("off" | "medium")
    if let Some(Value::Bool(b)) = updates.get("REMOVE_AI_ARTIFACTS") {
        if !updates.contains_key("remove_ai_artifacts") {
            expanded.insert(
                "remove_ai_artifacts".into(),
                Value::String(if *b { "medium" } else { "off" }.into()),
            );
        }
    } else if let Some(Value::String(s)) = updates.get("remove_ai_artifacts") {
        if !updates.contains_key("REMOVE_AI_ARTIFACTS") {
            let enabled = !matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "off" | "none" | "false" | ""
            );
            expanded.insert("REMOVE_AI_ARTIFACTS".into(), Value::Bool(enabled));
        }
    }
    // Flatten nested objects for dotted-namespace roots (qa_scanner_settings, manga_settings, ai_hunter_config)
    // so both flat dotted keys and nested object updates stay consistent.
    for root in ["qa_scanner_settings", "manga_settings", "ai_hunter_config"] {
        if let Some(Value::Object(obj)) = updates.get(root) {
            for (sub_k, sub_v) in obj {
                let dotted = format!("{root}.{sub_k}");
                if !expanded.contains_key(&dotted) {
                    expanded.insert(dotted, sub_v.clone());
                }
            }
        }
    }
    expanded
}

fn field_list(value: Option<&Value>) -> Vec<String> {
    match value {
        Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        Some(Value::String(s)) => serde_json::from_str::<Vec<String>>(s).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// `glossary_document.custom_fields_flag_updates`: an edit of the Custom Fields list that removes the
/// description column sets `custom_field_description_removed` (start-up then no longer adds it back),
/// one that adds it clears the flag; None when the list keeps or lacks it as before. The old list is
/// the one in effect (PySide6 start-up seeds ['description'] while it is empty and not removed).
fn description_removed_update(existing: &Map<String, Value>, new_fields: &Value) -> Option<bool> {
    let mut old = field_list(existing.get("custom_glossary_fields"));
    let removed = existing
        .get("custom_field_description_removed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if old.is_empty() && !removed {
        old.push("description".into());
    }
    let new = field_list(Some(new_fields));
    let mut flag = None;
    for f in &old {
        if !new.contains(f) && f.to_lowercase() == "description" {
            flag = Some(true);
        }
    }
    for f in &new {
        if !old.contains(f) && f.to_lowercase() == "description" {
            flag = Some(false);
        }
    }
    flag
}

/// Takes the `ENC:` values out of a Glossarion `config.json` (or a bundle's `settings`) without
/// trying any key: [`decrypt_encrypted_values`] with no keys.
///
/// Returns the cleaned settings and the places that were skipped (`api_key`,
/// `multi_api_keys[0].api_key`, ...).
pub fn strip_encrypted_values(settings: Map<String, Value>) -> (Map<String, Value>, Vec<String>) {
    let out = decrypt_encrypted_values(settings, &[]);
    (out.settings, out.skipped)
}

/// What [`decrypt_encrypted_values`] did to a Glossarion config.
#[derive(Debug, Default)]
pub struct EncryptedValues {
    /// The settings with every `ENC:` value decrypted or taken out.
    pub settings: Map<String, Value>,
    /// The places decrypted (`api_key`, `multi_api_keys[0].api_key`, ...).
    pub decrypted: Vec<String>,
    /// The key that decrypted them (a file path or `GLOSSARION_API_KEY_FERNET`), first one used.
    pub key_source: Option<String>,
    /// The places no key could decrypt; they were left out.
    pub skipped: Vec<String>,
}

/// Decrypts the `ENC:` values of a Glossarion `config.json` (or a bundle's `settings`) with
/// Glossarion's Fernet key, as PySide6's `decrypt_config` does when it loads the config
/// (`src/api_key_encryption.py`; [`crate::fernet`] says where the key is looked for).
///
/// Every `ENC:` string is tried with each of `keys`, so keys of every place PySide6 encrypts
/// (`api_key`, `replicate_api_key`, the SDLXLIFF machine-translation keys and the `api_key` of
/// every key pool entry) come back. A value no key decrypts cannot be used: saving it as it is
/// would store the cipher text as if it were the key, and every request with it would fail
/// authentication. A top-level or nested-object value like that is left out; an `api_key` in a
/// key pool entry is emptied, so the entry (name, model, endpoint) is kept and only the key has
/// to be entered again.
pub fn decrypt_encrypted_values(
    settings: Map<String, Value>,
    keys: &[crate::fernet::FernetKey],
) -> EncryptedValues {
    fn clean_object(
        obj: &mut Map<String, Value>,
        path: &str,
        in_array: bool,
        keys: &[crate::fernet::FernetKey],
        out: &mut EncryptedValues,
    ) {
        let names: Vec<String> = obj.keys().cloned().collect();
        for k in names {
            let here = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
            let enc = match obj.get(&k) {
                Some(Value::String(s)) if s.starts_with("ENC:") => Some(s.clone()),
                _ => None,
            };
            if let Some(enc) = enc {
                if let Some((plain, source)) = crate::fernet::decrypt_with_any(&enc, keys) {
                    obj.insert(k, Value::String(plain));
                    out.decrypted.push(here);
                    if out.key_source.is_none() {
                        out.key_source = Some(source.to_string());
                    }
                } else {
                    out.skipped.push(here);
                    if in_array {
                        obj.insert(k, Value::String(String::new()));
                    } else {
                        obj.remove(&k);
                    }
                }
                continue;
            }
            match obj.get_mut(&k) {
                Some(Value::Object(inner)) => clean_object(inner, &here, false, keys, out),
                Some(Value::Array(arr)) => {
                    for (idx, item) in arr.iter_mut().enumerate() {
                        if let Value::Object(entry) = item {
                            clean_object(entry, &format!("{here}[{idx}]"), true, keys, out);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut out = EncryptedValues::default();
    let mut clean = settings;
    clean_object(&mut clean, "", false, keys, &mut out);
    out.settings = clean;
    out
}

/// True when any string in `settings` (at any depth) is an `ENC:` value.
pub fn has_encrypted_values(settings: &Map<String, Value>) -> bool {
    fn any(v: &Value) -> bool {
        match v {
            Value::String(s) => s.starts_with("ENC:"),
            Value::Array(a) => a.iter().any(any),
            Value::Object(o) => o.values().any(any),
            _ => false,
        }
    }
    settings.values().any(any)
}

/// The `YYYYMMDD_HHMMSS_mmm` stamp of a backup file `<prefix>_<stamp>.json.bak`.
fn backup_stamp(path: &Path) -> String {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let parts: Vec<&str> = name.split('.').next().unwrap_or("").rsplitn(4, '_').take(3).collect();
    parts.into_iter().rev().collect::<Vec<_>>().join("_")
}

/// SQLite-backed key-value settings store with recursive secret masking,
/// alias synchronization, automatic versioned backups, and legacy JSON import.
#[derive(Clone)]
pub struct ConfigStore {
    db: Db,
    backups_dir: Option<PathBuf>,
    /// Values this handle reads instead of the saved ones ([`ConfigStore::with_values`]).
    values: Option<Arc<Map<String, Value>>>,
}

impl ConfigStore {
    pub fn new(db: Db) -> Self {
        Self {
            db,
            backups_dir: None,
            values: None,
        }
    }

    pub fn with_backups_dir(db: Db, backups_dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&backups_dir);
        Self {
            db,
            backups_dir: Some(backups_dir),
            values: None,
        }
    }

    pub fn backups_dir(&self) -> Option<&Path> {
        self.backups_dir.as_deref()
    }

    /// The same settings, except that `values` are read instead of the saved ones: the settings of one part of a
    /// run (a video's output language). Nothing of them is saved.
    pub fn with_values(&self, values: Map<String, Value>) -> Self {
        let mut all = self.values.as_deref().cloned().unwrap_or_default();
        all.extend(values);
        Self { values: Some(Arc::new(all)), ..self.clone() }
    }

    pub fn get_all(&self) -> Result<Map<String, Value>> {
        let mut all = self.saved()?;
        if let Some(values) = &self.values {
            all.extend(values.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        Ok(all)
    }

    fn saved(&self) -> Result<Map<String, Value>> {
        self.db.with_conn(|c| {
            let mut stmt = c.prepare("SELECT key, value_json FROM settings")?;
            let rows = stmt.query_map([], |r| {
                let k: String = r.get(0)?;
                let v: String = r.get(1)?;
                Ok((k, v))
            })?;
            let mut map = Map::new();
            for row in rows {
                let (k, raw) = row?;
                if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                    map.insert(k, val);
                }
            }
            Ok(map)
        })
    }

    pub fn get_all_masked(&self) -> Result<Map<String, Value>> {
        let mut map = self.get_all()?;
        for (k, v) in map.iter_mut() {
            mask_value_for_key(k, v);
        }
        Ok(map)
    }

    pub fn get(&self, key: &str) -> Result<Option<Value>> {
        if let Some(value) = self.values.as_ref().and_then(|v| v.get(key)) {
            return Ok(Some(value.clone()));
        }
        let direct = self.db.with_conn(|c| {
            let mut stmt = c.prepare("SELECT value_json FROM settings WHERE key = ?1")?;
            let mut rows = stmt.query_map(params![key], |r| r.get::<_, String>(0))?;
            match rows.next().transpose()? {
                Some(raw) => Ok(Some(serde_json::from_str(&raw)?)),
                None => Ok(None),
            }
        })?;
        if direct.is_some() {
            return Ok(direct);
        }
        // Fallback: if querying a dotted key like `qa_scanner_settings.foreign_char_threshold`,
        // also check nested object stored under `qa_scanner_settings`.
        if let Some((root, rest)) = key.split_once('.') {
            if let Ok(Some(root_val)) = self.get(root) {
                if let Some(obj) = root_val.as_object() {
                    if let Some(found) = obj.get(rest) {
                        return Ok(Some(found.clone()));
                    }
                    let mut walk: Option<&Value> = Some(&root_val);
                    for seg in rest.split('.') {
                        walk = walk.and_then(|w| w.get(seg));
                    }
                    if let Some(found) = walk {
                        return Ok(Some(found.clone()));
                    }
                }
            }
        }
        Ok(None)
    }

    pub fn get_str(&self, key: &str) -> Option<String> {
        self.get(key)
            .ok()
            .flatten()
            .and_then(|v| v.as_str().map(|s| s.to_string()))
    }

    pub fn get_str_any(&self, keys: &[&str]) -> Option<String> {
        for k in keys {
            if let Some(s) = self.get_str(k) {
                if !s.trim().is_empty() {
                    return Some(s);
                }
            }
        }
        None
    }

    pub fn get_bool_any(&self, keys: &[&str], default: bool) -> bool {
        for k in keys {
            if let Ok(Some(v)) = self.get(k) {
                if let Some(b) = v.as_bool() {
                    return b;
                }
                if let Some(n) = v.as_i64() {
                    return n != 0;
                }
                if let Some(s) = v.as_str() {
                    match s.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" | "yes" | "on" => return true,
                        "false" | "0" | "no" | "off" => return false,
                        _ => {}
                    }
                }
            }
        }
        default
    }

    pub fn get_u64_any(&self, keys: &[&str], default: u64) -> u64 {
        for k in keys {
            if let Ok(Some(v)) = self.get(k) {
                if let Some(n) = v.as_u64() {
                    return n;
                }
                if let Some(n) = v.as_i64() {
                    if n >= 0 {
                        return n as u64;
                    }
                }
                if let Some(f) = v.as_f64() {
                    if f >= 0.0 {
                        return f.round() as u64;
                    }
                }
                if let Some(s) = v.as_str() {
                    if let Ok(n) = s.trim().parse::<u64>() {
                        return n;
                    }
                }
            }
        }
        default
    }

    pub fn get_f64_any(&self, keys: &[&str], default: f64) -> f64 {
        for k in keys {
            if let Ok(Some(v)) = self.get(k) {
                if let Some(f) = v.as_f64() {
                    return f;
                }
                if let Some(s) = v.as_str() {
                    if let Ok(f) = s.trim().parse::<f64>() {
                        return f;
                    }
                }
            }
        }
        default
    }

    /// Snapshot current settings into `backups_dir` if configured and non-empty.
    /// Retains all backups from the last 72 hours plus at least the newest 10 distinct backups.
    pub fn create_backup(&self, prefix: &str) -> Option<String> {
        let dir = self.backups_dir.as_ref()?;
        let current = self.get_all().ok()?;
        if current.is_empty() {
            return None;
        }
        let encoded = serde_json::to_string_pretty(&current).ok()?;
        let _ = std::fs::create_dir_all(dir);

        // Avoid creating duplicate consecutive backups with identical content
        if let Some(latest_path) = self.latest_backup_path() {
            if let Ok(prev) = std::fs::read_to_string(&latest_path) {
                if prev == encoded {
                    return latest_path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned());
                }
            }
        }

        let name = format!(
            "{prefix}_{}.json.bak",
            Utc::now().format("%Y%m%d_%H%M%S_%3f")
        );
        let path = dir.join(&name);
        let tmp = dir.join(format!(".{name}.tmp.{}", std::process::id()));
        if std::fs::write(&tmp, &encoded).is_ok() {
            if std::fs::rename(&tmp, &path).is_err() {
                let _ = std::fs::remove_file(&tmp);
                let _ = std::fs::write(&path, &encoded);
            }
        }
        self.prune_backups();
        Some(name)
    }

    fn latest_backup_path(&self) -> Option<PathBuf> {
        let dir = self.backups_dir.as_ref()?;
        let items: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(dir)
            .ok()?
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if !p.is_file() {
                    return None;
                }
                let name = e.file_name().to_string_lossy().to_string();
                if name.starts_with('.') {
                    return None;
                }
                let mtime = e.metadata().ok()?.modified().ok()?;
                Some((mtime, p))
            })
            .collect();
        // two saves a few ms apart can share a modification time: then the stamp in the name decides
        items.into_iter().max_by_key(|(mtime, p)| (*mtime, backup_stamp(p))).map(|(_, p)| p)
    }

    fn prune_backups(&self) {
        let Some(dir) = self.backups_dir.as_ref() else {
            return;
        };
        let mut items: Vec<(std::time::SystemTime, PathBuf)> = match std::fs::read_dir(dir) {
            Ok(rd) => rd
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let name = e.file_name().to_string_lossy().to_string();
                    if !p.is_file() || name.starts_with('.') {
                        return None;
                    }
                    let mtime = e.metadata().ok()?.modified().ok()?;
                    Some((mtime, p))
                })
                .collect(),
            Err(_) => return,
        };
        items.sort_by(|a, b| b.0.cmp(&a.0));
        let cutoff = std::time::SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(72 * 3600))
            .unwrap_or(std::time::UNIX_EPOCH);
        for (idx, (mtime, path)) in items.into_iter().enumerate() {
            if idx >= 10 && mtime < cutoff {
                let _ = std::fs::remove_file(path);
            }
        }
    }

    pub fn patch_with_backup(
        &self,
        updates: &Map<String, Value>,
    ) -> Result<(Map<String, Value>, Option<String>)> {
        let backup = if !updates.is_empty() {
            self.create_backup("config")
        } else {
            None
        };
        let mut expanded = expand_aliases(updates);
        let existing = self.get_all().unwrap_or_default();
        expanded.extend(crate::relations_settings::dependent_updates(&existing, updates));
        if !updates.contains_key("custom_field_description_removed") {
            if let Some(new_fields) = updates.get("custom_glossary_fields") {
                if let Some(flag) = description_removed_update(&existing, new_fields) {
                    expanded.insert("custom_field_description_removed".into(), Value::Bool(flag));
                }
            }
        }
        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            {
                let mut stmt = tx.prepare(
                    r#"
                    INSERT INTO settings (key, value_json, updated_at)
                    VALUES (?1, ?2, ?3)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    "#,
                )?;
                for (k, v) in &expanded {
                    let Some(final_val) = preserve_masked_secrets(k, v, existing.get(k)) else {
                        continue;
                    };
                    let encoded = serde_json::to_string(&final_val)?;
                    stmt.execute(params![k, encoded, now])?;
                }
            }
            tx.commit()?;
            Ok(())
        })?;
        Ok((self.get_all_masked()?, backup))
    }

    pub fn patch(&self, updates: &Map<String, Value>) -> Result<Map<String, Value>> {
        let (masked, _) = self.patch_with_backup(updates)?;
        Ok(masked)
    }

    /// Replace the entire settings store atomically from a backup file (defaults to newest backup if `name` is None/empty).
    pub fn restore_backup(&self, name: Option<&str>) -> Result<(String, Map<String, Value>)> {
        let dir = self
            .backups_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Backups directory not configured"))?;
        let target = match name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(n) => dir.join(n),
            None => self
                .latest_backup_path()
                .ok_or_else(|| anyhow::anyhow!("No config backups available"))?,
        };
        if !target.is_file() {
            anyhow::bail!("Backup not found: {}", target.display());
        }
        let text = std::fs::read_to_string(&target)?;
        let parsed: Value = serde_json::from_str(&text)?;
        let map = parsed
            .get("settings")
            .and_then(|v| v.as_object())
            .or_else(|| parsed.as_object())
            .ok_or_else(|| anyhow::anyhow!("Backup file is not a valid JSON object"))?;

        // Save a pre-restore safety snapshot
        let _ = self.create_backup("pre_restore");

        let now = Utc::now().timestamp();
        self.db.with_conn(|c| {
            let tx = c.unchecked_transaction()?;
            tx.execute("DELETE FROM settings", [])?;
            {
                let mut stmt = tx.prepare(
                    "INSERT INTO settings (key, value_json, updated_at) VALUES (?1, ?2, ?3)",
                )?;
                for (k, v) in map {
                    let encoded = serde_json::to_string(v)?;
                    stmt.execute(params![k, encoded, now])?;
                }
            }
            tx.commit()?;
            Ok(())
        })?;

        let restored_name = target
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        Ok((restored_name, self.get_all_masked()?))
    }

    /// Reset all keys belonging to a taxonomy category back to their default values.
    pub fn reset_category(&self, category_id: &str) -> Result<(usize, Map<String, Value>)> {
        let tax: Value = serde_json::from_str(crate::taxonomy::TAXONOMY_JSON)?;
        let mut updates = Map::new();
        if let Some(cats) = tax.get("categories").and_then(|v| v.as_array()) {
            for cat in cats {
                let cid = cat.get("id").and_then(|v| v.as_str()).unwrap_or("");
                if !category_id.is_empty() && cid != category_id {
                    continue;
                }
                if let Some(subs) = cat.get("subcategories").and_then(|v| v.as_array()) {
                    for sub in subs {
                        if let Some(items) = sub.get("settings").and_then(|v| v.as_array()) {
                            for item in items {
                                if let Some(key) = item.get("key").and_then(|v| v.as_str()) {
                                    // Never wipe API keys when resetting a category
                                    if is_secret_key(key)
                                        || key == "provider_keys"
                                        || POOL_ARRAY_KEYS.contains(&key)
                                    {
                                        continue;
                                    }
                                    if let Some(def) = item.get("default") {
                                        updates.insert(key.to_string(), def.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let reset_count = updates.len();
        let cfg = if reset_count > 0 {
            self.patch(&updates)?
        } else {
            self.get_all_masked()?
        };
        Ok((reset_count, cfg))
    }

    /// Import a legacy Glossarion `config.json` file, returning `(imported_count, encrypted_key_warnings)`.
    pub fn import_legacy_json_detailed(&self, path: &Path) -> Result<(usize, Vec<String>)> {
        if !path.is_file() {
            return Ok((0, Vec::new()));
        }
        let text = std::fs::read_to_string(path)?;
        let parsed: Value = serde_json::from_str(&text)?;
        if let Value::Object(obj) = parsed {
            // Glossarion's own key file sits next to its config.json (or the env var / home
            // fallbacks PySide6 uses), so `ENC:` keys come back when it is there.
            let keys = if has_encrypted_values(&obj) {
                crate::fernet::find_keys(path.parent(), Vec::new())
            } else {
                Vec::new()
            };
            let dec = decrypt_encrypted_values(obj, &keys);
            if !dec.decrypted.is_empty() {
                tracing::info!(
                    "decrypted {} ENC: API key(s) from {} with {}",
                    dec.decrypted.len(),
                    path.display(),
                    dec.key_source.as_deref().unwrap_or("?")
                );
            }
            let (mut clean, encrypted_warnings) = (dec.settings, dec.skipped);
            // PySide6's one-time upgrades of old keys (legacy_structure, strict gender matching, XHTML PDF mode)
            crate::legacy_settings::upgrade_legacy_settings(&mut clean);
            crate::relations_settings::apply_fresh_defaults(&mut clean);
            let count = clean.len();
            self.patch(&clean)?;
            return Ok((count, encrypted_warnings));
        }
        Ok((0, Vec::new()))
    }

    /// One-time import from a legacy Glossarion `config.json` file.
    pub fn import_legacy_json(&self, path: &Path) -> Result<usize> {
        let (count, _) = self.import_legacy_json_detailed(path)?;
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn custom_fields_edits_keep_the_description_removed_flag() {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let set = |v: Value| {
            let mut m = Map::new();
            m.insert("custom_glossary_fields".into(), v);
            cfg.patch(&m).unwrap();
        };
        let flag = || cfg.get("custom_field_description_removed").unwrap();
        // Nothing saved: the list in effect is ['description'], so adding a column changes no flag.
        set(json!(["description", "power"]));
        assert_eq!(flag(), None);
        set(json!(["power"]));
        assert_eq!(flag(), Some(json!(true)));
        set(json!(["power", "rank"]));
        assert_eq!(flag(), Some(json!(true)));
        set(json!(["Description", "power"]));
        assert_eq!(flag(), Some(json!(false)));
    }

    #[test]
    fn a_run_reads_its_own_values_and_saves_none() {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let values = |pairs: Value| pairs.as_object().unwrap().clone();
        cfg.patch(&values(json!({"output_language": "English", "delay": 2}))).unwrap();
        let korean = cfg.with_values(values(json!({"output_language": "Korean"}))).with_values(values(json!({"extra": true})));
        assert_eq!(korean.get_str("output_language").as_deref(), Some("Korean"));
        assert_eq!((korean.get("delay").unwrap(), korean.get_bool_any(&["extra"], false)), (Some(json!(2)), true));
        assert_eq!(korean.get_all().unwrap()["output_language"], "Korean");
        assert_eq!(cfg.get_str("output_language").as_deref(), Some("English"));
    }

    #[test]
    fn a_videos_languages_stay_out_of_the_library_and_go_with_it() {
        let db = Db::open_in_memory().unwrap();
        for id in ["v", "v::en", "v::ko", "w::en"] {
            let row = json!({"id": id, "title": id, "translated_title": null, "author": "", "source_path": "", "output_folder": "",
                "cover_href": null, "accent": "", "total_chapters": 0, "completed_chapters": 0, "status": "pending",
                "created_at": 0, "updated_at": 0});
            db.upsert_book(&serde_json::from_value(row).unwrap()).unwrap();
        }
        let listed: Vec<String> = db.list_books().unwrap().into_iter().map(|b| b.id).collect();
        assert_eq!(listed, ["v"]);
        assert_eq!(db.language_books("v").unwrap(), ["v::en", "v::ko"]);
        assert!(db.delete_book("v").unwrap());
        assert!(db.get_book("v::en").unwrap().is_none() && db.get_book("w::en").unwrap().is_some());
    }

    #[test]
    fn balanced_glossary_prompt_is_saved_under_both_pyside6_keys() {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut m = Map::new();
        m.insert("manual_glossary_prompt3".into(), json!("Extract {entries}"));
        cfg.patch(&m).unwrap();
        assert_eq!(cfg.get_str("manual_glossary_prompt").as_deref(), Some("Extract {entries}"));
    }

    #[test]
    fn the_retired_ner_toggle_is_dropped_from_the_store_once() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("g.db");
        {
            let cfg = ConfigStore::new(Db::open(&path).unwrap());
            let mut m = Map::new();
            m.insert("glossary_name_check_use_ner".into(), json!(false));
            m.insert("glossary_name_check".into(), json!(true));
            cfg.patch(&m).unwrap();
            assert_eq!(cfg.get("glossary_name_check_use_ner").unwrap(), Some(json!(false)));
        }
        let cfg = ConfigStore::new(Db::open(&path).unwrap());
        assert_eq!(cfg.get("glossary_name_check_use_ner").unwrap(), None);
        assert_eq!(cfg.get("glossary_name_check").unwrap(), Some(json!(true)));
        // a PySide6 config.json import does not bring it back
        let legacy = tmp.path().join("config.json");
        std::fs::write(&legacy, r#"{"glossary_name_check_use_ner": true, "glossary_name_check_mode": "review"}"#).unwrap();
        cfg.import_legacy_json_detailed(&legacy).unwrap();
        assert_eq!(cfg.get("glossary_name_check_use_ner").unwrap(), None);
        assert_eq!(cfg.get_str("glossary_name_check_mode").as_deref(), Some("review"));
    }

    #[test]
    fn the_name_check_mode_moves_to_review_first_once() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("g.db");
        let set = |cfg: &ConfigStore, k: &str, v: Value| {
            let mut m = Map::new();
            m.insert(k.into(), v);
            cfg.patch(&m).unwrap();
        };
        {
            let cfg = ConfigStore::new(Db::open(&path).unwrap());
            // a store from before the migration: drop its record, save Auto-fix
            cfg.db
                .with_conn(|c| Ok(c.execute("DELETE FROM settings WHERE key = 'glossary_name_check_migrations'", [])?))
                .unwrap();
            set(&cfg, "glossary_name_check_mode", json!("auto"));
        }
        let cfg = ConfigStore::new(Db::open(&path).unwrap());
        assert_eq!(cfg.get_str("glossary_name_check_mode").as_deref(), Some("review"));
        assert_eq!(cfg.get("glossary_name_check_migrations").unwrap(), Some(json!(["mode_review_default"])));
        // Auto-fix chosen afterwards is kept
        set(&cfg, "glossary_name_check_mode", json!("auto"));
        drop(cfg);
        let cfg = ConfigStore::new(Db::open(&path).unwrap());
        assert_eq!(cfg.get_str("glossary_name_check_mode").as_deref(), Some("auto"));
        // a PySide6 config.json import: with the id its mode is kept, without it Auto-fix moves
        let legacy = tmp.path().join("config.json");
        std::fs::write(&legacy, r#"{"glossary_name_check_mode": "auto", "glossary_name_check_migrations": ["mode_review_default"]}"#).unwrap();
        cfg.import_legacy_json_detailed(&legacy).unwrap();
        assert_eq!(cfg.get_str("glossary_name_check_mode").as_deref(), Some("auto"));
        std::fs::write(&legacy, r#"{"glossary_name_check_mode": "auto"}"#).unwrap();
        cfg.import_legacy_json_detailed(&legacy).unwrap();
        assert_eq!(cfg.get_str("glossary_name_check_mode").as_deref(), Some("review"));
    }

    #[test]
    fn masks_nested_pool_and_provider_keys_and_preserves_on_patch() {
        let db = Db::open_in_memory().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::with_backups_dir(db, tmp.path().join("backups"));

        let mut updates = Map::new();
        updates.insert("api_key".into(), json!("sk-main-secret-1234"));
        updates.insert(
            "provider_keys".into(),
            json!({ "openai": "sk-oai-9999", "anthropic": "sk-ant-8888" }),
        );
        updates.insert(
            "multi_api_keys".into(),
            json!([{ "name": "K1", "provider": "openai", "api_key": "sk-pool-7777" }]),
        );
        updates.insert("batch_translation".into(), json!(true));
        let masked = cfg.patch(&updates).unwrap();

        // Masked view must NEVER expose raw keys
        assert!(!masked["api_key"].as_str().unwrap().contains("main-secret"));
        assert!(!masked["provider_keys"]["openai"]
            .as_str()
            .unwrap()
            .contains("sk-oai"));
        assert!(!masked["multi_api_keys"][0]["api_key"]
            .as_str()
            .unwrap()
            .contains("sk-pool"));

        // Alias sync worked
        assert_eq!(cfg.get_bool_any(&["enable_batch_translation"], false), true);

        // Re-patching masked values back must NOT clobber real secrets
        cfg.patch(&masked).unwrap();
        let raw = cfg.get_all().unwrap();
        assert_eq!(raw["api_key"], "sk-main-secret-1234");
        assert_eq!(raw["provider_keys"]["openai"], "sk-oai-9999");
        assert_eq!(raw["multi_api_keys"][0]["api_key"], "sk-pool-7777");
    }

    #[test]
    fn strip_encrypted_values_skips_enc_keys_and_keeps_pool_entries() {
        let input = json!({
            "model": "gpt-4o",
            "api_key": "ENC:Z0FBQUFB",
            "replicate_api_key": "plain-key",
            "provider_keys": { "openai": "ENC:abc", "gemini": "AIza-plain" },
            "multi_api_keys": [
                { "name": "k1", "api_key": "ENC:xyz", "model": "gpt-4o" },
                { "name": "k2", "api_key": "sk-plain", "model": "gpt-4o" }
            ]
        });
        let (clean, skipped) = strip_encrypted_values(input.as_object().unwrap().clone());
        assert_eq!(clean["model"], "gpt-4o");
        assert!(clean.get("api_key").is_none());
        assert_eq!(clean["replicate_api_key"], "plain-key");
        assert!(clean["provider_keys"].get("openai").is_none());
        assert_eq!(clean["provider_keys"]["gemini"], "AIza-plain");
        assert_eq!(clean["multi_api_keys"][0]["api_key"], "");
        assert_eq!(clean["multi_api_keys"][0]["name"], "k1");
        assert_eq!(clean["multi_api_keys"][1]["api_key"], "sk-plain");
        assert_eq!(skipped.len(), 3);
        assert!(skipped.contains(&"api_key".to_string()));
        assert!(skipped.contains(&"provider_keys.openai".to_string()));
        assert!(skipped.contains(&"multi_api_keys[0].api_key".to_string()));
    }

    // The Fernet specification's test secret, and "hello" encrypted with it as PySide6 stores
    // it ("ENC:" + base64(token)).
    const FERNET_KEY: &str = "cw_0x689RpI-jtRR7oE8h_eQsKImvJapLeSbXpwF4e4=";
    const ENC_HELLO: &str = "ENC:Z0FBQUFBQWR3SjZ3QUFFQ0F3UUZCZ2NJQ1FvTERBME9EeTAyMWNwR1ZXS1pfZUV3Q0dNNEJMTEZfNUNWOWRPUG1yaHVWVVBnSm9id096N0pjYm1yUjY0alZtcFU0SXdxREE9PQ==";

    #[test]
    fn decrypt_encrypted_values_restores_keys_and_pool_entries() {
        let key = crate::fernet::FernetKey::parse(FERNET_KEY.as_bytes(), "test-key").unwrap();
        let input = json!({
            "api_key": ENC_HELLO,
            "sdlxliff_machine_translation_deepl_api_key": ENC_HELLO,
            "multi_api_keys": [{ "name": "k1", "api_key": ENC_HELLO }],
            "replicate_api_key": "ENC:Z0FBQUFB"
        });
        let out = decrypt_encrypted_values(input.as_object().unwrap().clone(), &[key]);
        assert_eq!(out.settings["api_key"], "hello");
        assert_eq!(out.settings["sdlxliff_machine_translation_deepl_api_key"], "hello");
        assert_eq!(out.settings["multi_api_keys"][0]["api_key"], "hello");
        assert!(out.settings.get("replicate_api_key").is_none());
        assert_eq!(out.decrypted.len(), 3);
        assert_eq!(out.skipped, vec!["replicate_api_key".to_string()]);
        assert_eq!(out.key_source.as_deref(), Some("test-key"));
    }

    #[test]
    fn legacy_import_uses_the_key_file_next_to_config_json() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join(".glossarion_key"), FERNET_KEY).unwrap();
        let path = tmp.path().join("config.json");
        std::fs::write(
            &path,
            serde_json::to_string(&json!({ "api_key": ENC_HELLO, "model": "gpt-4o" })).unwrap(),
        )
        .unwrap();
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let (_, skipped) = cfg.import_legacy_json_detailed(&path).unwrap();
        assert!(skipped.is_empty(), "{skipped:?}");
        assert_eq!(cfg.get_str("api_key").as_deref(), Some("hello"));
    }

    #[test]
    fn the_latest_backup_of_two_with_one_modification_time_is_the_newer_stamp() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("backups");
        let cfg = ConfigStore::with_backups_dir(Db::open_in_memory().unwrap(), dir.clone());
        let when = std::time::SystemTime::now();
        // neither the order by whole name nor the order written gives the answer
        for name in ["pre_restore_20261222_042830_100.json.bak", "config_20261222_042830_104.json.bak", "config_20261222_042830_102.json.bak"] {
            std::fs::write(dir.join(name), "{}").unwrap();
            std::fs::File::options().write(true).open(dir.join(name)).unwrap().set_modified(when).unwrap();
        }
        assert_eq!(cfg.latest_backup_path().unwrap(), dir.join("config_20261222_042830_104.json.bak"));
    }

    #[test]
    fn creates_automatic_backups_and_restores_latest() {
        let db = Db::open_in_memory().unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::with_backups_dir(db, tmp.path().join("backups"));

        let mut u1 = Map::new();
        u1.insert("model".into(), json!("gpt-4o"));
        cfg.patch(&u1).unwrap();

        let mut u2 = Map::new();
        u2.insert("model".into(), json!("claude-sonnet-4"));
        let (_, bak) = cfg.patch_with_backup(&u2).unwrap();
        assert!(bak.is_some());
        assert_eq!(cfg.get_str("model").as_deref(), Some("claude-sonnet-4"));

        let (restored_name, _) = cfg.restore_backup(None).unwrap();
        assert!(!restored_name.is_empty());
        assert_eq!(cfg.get_str("model").as_deref(), Some("gpt-4o"));
    }
}
