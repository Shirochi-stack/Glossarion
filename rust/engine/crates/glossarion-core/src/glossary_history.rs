//! Glossary change history: every saved version of a glossary, with GitHub-style per-entry and
//! per-line diffs between versions (adapted from Legacy `glossary_history.py`).
//!
//! Opt-in via `glossary_diff_tracking` (off by default). When enabled, versions are stored under
//! `<glossary_folder>/Backups/History/<file_name>/`:
//! - `index.json`: ordered version rows (oldest first on disk, returned newest first)
//! - `<id>.json`: snapshot containing `{ text, entries, path }`

use crate::config::ConfigStore;
use crate::glossary::{GlossaryTerm, NewGlossaryTerm};
use anyhow::{anyhow, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub const SETTING_TRACKING: &str = "glossary_diff_tracking";
pub const SETTING_MAX_VERSIONS: &str = "glossary_diff_max_versions";
pub const DEFAULT_MAX_VERSIONS: usize = 500;
const INDEX_FILE: &str = "index.json";

fn history_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

pub fn operation_label(operation: &str) -> String {
    match operation {
        "baseline" => "Tracking started".into(),
        "editor_save" => "Saved in the Glossary Editor".into(),
        "extraction" => "Glossary extraction".into(),
        "refinement" => "Glossary refinement".into(),
        "outside" => "Changed outside the editor".into(),
        "restore_version" => "Restored an earlier version".into(),
        "opened" => "Found when the history was opened".into(),
        other => {
            let clean = other.replace('_', " ");
            let mut chars = clean.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => "Change".into(),
            }
        }
    }
}

pub fn is_enabled(config: &ConfigStore) -> bool {
    config.get_bool_any(&[SETTING_TRACKING], false)
}

pub fn max_versions(config: &ConfigStore) -> usize {
    config.get_u64_any(&[SETTING_MAX_VERSIONS], DEFAULT_MAX_VERSIONS as u64) as usize
}

/// `<glossary_folder>/Backups/History/<file_name>`
pub fn history_dir(glossary_path: &Path) -> PathBuf {
    let abs = std::fs::canonicalize(glossary_path).unwrap_or_else(|_| glossary_path.to_path_buf());
    let folder = abs.parent().unwrap_or_else(|| Path::new("."));
    let name = abs
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "glossary.csv".into());
    folder.join("Backups").join("History").join(name)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SnapshotEntry {
    pub raw_name: String,
    pub translated_name: String,
    #[serde(rename = "type", default)]
    pub entry_type: String,
    #[serde(default)]
    pub gender: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default = "default_true")]
    pub auto_inject: bool,
    /// The custom column values (custom_glossary_fields other than description).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, String>,
}

fn default_true() -> bool {
    true
}

impl From<&GlossaryTerm> for SnapshotEntry {
    fn from(t: &GlossaryTerm) -> Self {
        Self {
            raw_name: t.source.clone(),
            translated_name: t.translation.clone(),
            entry_type: t.category.clone(),
            gender: t.gender.clone(),
            description: t.note.clone(),
            aliases: t.aliases.clone(),
            auto_inject: t.auto_inject,
            extra: t.extra.clone(),
        }
    }
}

impl SnapshotEntry {
    pub fn to_new_term(&self) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: self.raw_name.clone(),
            translation: self.translated_name.clone(),
            category: if self.entry_type.trim().is_empty() {
                "Character".into()
            } else {
                self.entry_type.clone()
            },
            gender: self.gender.clone(),
            aliases: self.aliases.clone(),
            note: self.description.clone(),
            auto_inject: self.auto_inject,
            extra: self.extra.clone(),
        }
    }

    fn fields_map(&self) -> Vec<(&'static str, String)> {
        let mut out = vec![
            ("type", self.entry_type.clone()),
            ("raw_name", self.raw_name.clone()),
            ("translated_name", self.translated_name.clone()),
        ];
        if !self.gender.is_empty() {
            out.push(("gender", self.gender.clone()));
        }
        if !self.description.is_empty() {
            out.push(("description", self.description.clone()));
        }
        if !self.aliases.is_empty() {
            out.push(("aliases", self.aliases.join(", ")));
        }
        if !self.auto_inject {
            out.push(("auto_inject", "false".into()));
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionSnapshot {
    pub text: String,
    pub entries: Vec<SnapshotEntry>,
    #[serde(default)]
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VersionRow {
    pub id: String,
    pub time: f64,
    pub operation: String,
    #[serde(default)]
    pub label: String,
    pub sha: String,
    pub size: usize,
    pub entries: usize,
    pub added: usize,
    pub removed: usize,
    pub modified: usize,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FieldDiff {
    pub field: String,
    pub old: String,
    pub new: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntryChange {
    pub kind: String, // "added" | "removed" | "modified"
    pub key: String,
    pub raw: String,
    #[serde(rename = "type")]
    pub entry_type: String,
    pub translated: String,
    pub old_translated: String,
    pub fields: Vec<FieldDiff>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LineDiffRow {
    pub kind: String, // "hunk" | "context" | "added" | "removed"
    pub old: Option<usize>,
    pub new: Option<usize>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompareResult {
    pub changes: Vec<EntryChange>,
    pub lines: Vec<LineDiffRow>,
    pub newer: String,
    pub older: Option<String>,
    pub counts: BTreeMap<String, usize>,
    pub entry_types: Vec<String>,
    pub changed_fields: Vec<String>,
}

fn csv_cell(s: &str) -> String {
    let clean = s.replace('\r', " ").replace('\n', " ");
    if clean.contains(',') || clean.contains('"') {
        format!("\"{}\"", clean.replace('"', "\"\""))
    } else {
        clean
    }
}

/// Deterministic CSV representation of glossary terms (used when file isn't on disk yet
/// or as fallback text for diffs).
pub fn serialize_entries_csv(entries: &[SnapshotEntry]) -> String {
    let mut out = String::from("type,raw_name,translated_name,gender,description\n");
    for e in entries {
        out.push_str(&format!(
            "{},{},{},{},{}\n",
            csv_cell(&e.entry_type),
            csv_cell(&e.raw_name),
            csv_cell(&e.translated_name),
            csv_cell(&e.gender),
            csv_cell(&e.description),
        ));
    }
    out
}

fn atomic_write_json<T: Serialize>(path: &Path, data: &T, pretty: bool) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let bytes = if pretty {
        serde_json::to_vec_pretty(data)?
    } else {
        serde_json::to_vec(data)?
    };
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmp".into());
    let tmp = path.with_file_name(format!(".{fname}.tmp.{}", std::process::id()));
    std::fs::write(&tmp, &bytes)?;
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, &bytes)?;
    }
    Ok(())
}

fn read_index(folder: &Path) -> Vec<VersionRow> {
    let path = folder.join(INDEX_FILE);
    let Ok(raw) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let mut rows: Vec<VersionRow> = serde_json::from_str(&raw).unwrap_or_default();
    rows.retain(|r| !r.id.is_empty());
    rows
}

pub fn load_version(glossary_path: &Path, version_id: &str) -> VersionSnapshot {
    let path = history_dir(glossary_path).join(format!("{version_id}.json"));
    if let Ok(raw) = std::fs::read_to_string(&path) {
        if let Ok(snap) = serde_json::from_str::<VersionSnapshot>(&raw) {
            return snap;
        }
    }
    VersionSnapshot {
        text: String::new(),
        entries: Vec::new(),
        path: String::new(),
    }
}

/// Return all recorded versions, newest first, with human-readable `label`.
pub fn versions(glossary_path: &Path) -> Vec<VersionRow> {
    let mut rows = read_index(&history_dir(glossary_path));
    for r in &mut rows {
        r.label = operation_label(&r.operation);
    }
    rows.reverse();
    rows
}

fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let digest = h.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn keyed_entries(entries: &[SnapshotEntry]) -> (Vec<String>, HashMap<String, SnapshotEntry>) {
    let mut order = Vec::with_capacity(entries.len());
    let mut map: HashMap<String, SnapshotEntry> = HashMap::with_capacity(entries.len());
    for (idx, e) in entries.iter().enumerate() {
        let base = if e.raw_name.trim().is_empty() {
            format!("(entry {})", idx + 1)
        } else {
            e.raw_name.clone()
        };
        let mut key = base.clone();
        let mut n = 1usize;
        while map.contains_key(&key) {
            n += 1;
            key = format!("{base} #{n}");
        }
        order.push(key.clone());
        map.insert(key, e.clone());
    }
    (order, map)
}

fn fields_equal(a: &SnapshotEntry, b: &SnapshotEntry) -> bool {
    a.entry_type == b.entry_type
        && a.raw_name == b.raw_name
        && a.translated_name == b.translated_name
        && a.gender == b.gender
        && a.description == b.description
        && a.aliases == b.aliases
        && a.auto_inject == b.auto_inject
}

fn build_entry_change(
    kind: &str,
    key: &str,
    entry: &SnapshotEntry,
    other: Option<&SnapshotEntry>,
) -> EntryChange {
    let a_map: HashMap<&'static str, String> = match kind {
        "added" => HashMap::new(),
        "removed" => entry.fields_map().into_iter().collect(),
        _ => other
            .map(|o| o.fields_map().into_iter().collect())
            .unwrap_or_default(),
    };
    let b_map: HashMap<&'static str, String> = match kind {
        "removed" => HashMap::new(),
        _ => entry.fields_map().into_iter().collect(),
    };

    let field_order = [
        "type",
        "raw_name",
        "translated_name",
        "gender",
        "description",
        "aliases",
        "auto_inject",
    ];
    let mut fields = Vec::new();
    for f in field_order {
        let av = a_map.get(f).cloned().unwrap_or_default();
        let bv = b_map.get(f).cloned().unwrap_or_default();
        if av != bv {
            fields.push(FieldDiff {
                field: f.into(),
                old: av,
                new: bv,
            });
        }
    }

    let entry_type = if !entry.entry_type.is_empty() {
        entry.entry_type.clone()
    } else {
        other.map(|o| o.entry_type.clone()).unwrap_or_default()
    };

    EntryChange {
        kind: kind.into(),
        key: key.into(),
        raw: if entry.raw_name.is_empty() {
            key.into()
        } else {
            entry.raw_name.clone()
        },
        entry_type,
        translated: entry.translated_name.clone(),
        old_translated: if kind == "added" {
            String::new()
        } else {
            other.unwrap_or(entry).translated_name.clone()
        },
        fields,
    }
}

/// Per-entry diff in O(N + M), preserving the new glossary's order with removed entries
/// interleaved near their original neighbor (matching Legacy `diff_entries`).
pub fn diff_entries(old: &[SnapshotEntry], new: &[SnapshotEntry]) -> Vec<EntryChange> {
    let (old_keys, before) = keyed_entries(old);
    let (new_keys, after) = keyed_entries(new);
    let after_set: HashSet<&str> = new_keys.iter().map(String::as_str).collect();
    let before_set: HashSet<&str> = old_keys.iter().map(String::as_str).collect();

    // Map each common key -> removed old keys that appeared immediately before it in `old_keys`
    let mut removed_before: HashMap<String, Vec<String>> = HashMap::new();
    let mut trailing_removed: Vec<String> = Vec::new();
    let mut pending_removed: Vec<String> = Vec::new();
    for ok in &old_keys {
        if !after_set.contains(ok.as_str()) {
            pending_removed.push(ok.clone());
        } else if !pending_removed.is_empty() {
            removed_before
                .entry(ok.clone())
                .or_default()
                .append(&mut pending_removed);
        }
    }
    trailing_removed.append(&mut pending_removed);

    let mut changes = Vec::new();
    for nk in &new_keys {
        if let Some(rems) = removed_before.remove(nk) {
            for rk in rems {
                if let Some(old_e) = before.get(&rk) {
                    changes.push(build_entry_change("removed", &rk, old_e, None));
                }
            }
        }
        if !before_set.contains(nk.as_str()) {
            if let Some(new_e) = after.get(nk) {
                changes.push(build_entry_change("added", nk, new_e, None));
            }
        } else if let (Some(old_e), Some(new_e)) = (before.get(nk), after.get(nk)) {
            if !fields_equal(old_e, new_e) {
                changes.push(build_entry_change("modified", nk, new_e, Some(old_e)));
            }
        }
    }
    for rk in trailing_removed {
        if let Some(old_e) = before.get(&rk) {
            changes.push(build_entry_change("removed", &rk, old_e, None));
        }
    }
    changes
}

/// Myers O(ND) shortest edit script over line slices, emitting grouped GitHub-style diff hunks.
pub fn diff_lines(old_text: &str, new_text: &str, context: usize) -> Vec<LineDiffRow> {
    let a: Vec<&str> = old_text.lines().collect();
    let b: Vec<&str> = new_text.lines().collect();
    if a == b {
        return Vec::new();
    }

    // Trim shared prefix & suffix first (huge speed win on large glossaries with small edits)
    let mut prefix = 0usize;
    let min_len = a.len().min(b.len());
    while prefix < min_len && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (a.len() - prefix).min(b.len() - prefix)
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let a_mid = &a[prefix..a.len() - suffix];
    let b_mid = &b[prefix..b.len() - suffix];

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Op {
        Equal(usize, usize),
        Delete(usize),
        Insert(usize),
    }

    let mut ops: Vec<Op> = Vec::with_capacity(a.len() + b.len());
    for i in 0..prefix {
        ops.push(Op::Equal(i, i));
    }

    let mid_ops = myers_diff_slice(a_mid, b_mid);
    for (kind, ai, bi) in mid_ops {
        match kind {
            0 => ops.push(Op::Equal(prefix + ai, prefix + bi)),
            1 => ops.push(Op::Delete(prefix + ai)),
            _ => ops.push(Op::Insert(prefix + bi)),
        }
    }

    let a_suf_start = a.len() - suffix;
    let b_suf_start = b.len() - suffix;
    for k in 0..suffix {
        ops.push(Op::Equal(a_suf_start + k, b_suf_start + k));
    }

    // Group non-equal ops into hunks with `context` lines around changes
    let mut change_indices: Vec<usize> = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        if !matches!(op, Op::Equal(_, _)) {
            change_indices.push(idx);
        }
    }
    if change_indices.is_empty() {
        return Vec::new();
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for ci in change_indices {
        let start = ci.saturating_sub(context);
        let end = (ci + context + 1).min(ops.len());
        if let Some(last) = ranges.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        ranges.push((start, end));
    }

    let mut rows = Vec::new();
    for (start, end) in ranges {
        let slice = &ops[start..end];
        let mut old_start: Option<usize> = None;
        let mut new_start: Option<usize> = None;
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for op in slice {
            match *op {
                Op::Equal(i, j) => {
                    old_start.get_or_insert(i + 1);
                    new_start.get_or_insert(j + 1);
                    old_count += 1;
                    new_count += 1;
                }
                Op::Delete(i) => {
                    old_start.get_or_insert(i + 1);
                    old_count += 1;
                }
                Op::Insert(j) => {
                    new_start.get_or_insert(j + 1);
                    new_count += 1;
                }
            }
        }
        rows.push(LineDiffRow {
            kind: "hunk".into(),
            old: None,
            new: None,
            text: format!(
                "@@ -{},{} +{},{} @@",
                old_start.unwrap_or(0),
                old_count,
                new_start.unwrap_or(0),
                new_count
            ),
        });
        for op in slice {
            match *op {
                Op::Equal(i, j) => rows.push(LineDiffRow {
                    kind: "context".into(),
                    old: Some(i + 1),
                    new: Some(j + 1),
                    text: a[i].to_string(),
                }),
                Op::Delete(i) => rows.push(LineDiffRow {
                    kind: "removed".into(),
                    old: Some(i + 1),
                    new: None,
                    text: a[i].to_string(),
                }),
                Op::Insert(j) => rows.push(LineDiffRow {
                    kind: "added".into(),
                    old: None,
                    new: Some(j + 1),
                    text: b[j].to_string(),
                }),
            }
        }
    }
    rows
}

/// Returns `(kind, a_idx, b_idx)` where `kind` is `0=Equal`, `1=Delete`, `2=Insert`.
/// Falls back cleanly to a full replace hunk when edit distance exceeds 4000 to guarantee bounded memory.
fn myers_diff_slice(a: &[&str], b: &[&str]) -> Vec<(u8, usize, usize)> {
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return (0..m).map(|j| (2, 0, j)).collect();
    }
    if m == 0 {
        return (0..n).map(|i| (1, i, 0)).collect();
    }
    let max_d = (n + m).min(4000);
    let offset = max_d as isize;
    let mut v = vec![0isize; 2 * max_d + 1];
    let mut trace: Vec<Vec<isize>> = Vec::new();

    let mut found_d = None;
    'outer: for d in 0..=max_d {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let idx = (k + offset) as usize;
            let mut x = if k == -d_i || (k != d_i && v[idx - 1] < v[idx + 1]) {
                v[idx + 1]
            } else {
                v[idx - 1] + 1
            };
            let mut y = x - k;
            while (x as usize) < n && (y as usize) < m && a[x as usize] == b[y as usize] {
                x += 1;
                y += 1;
            }
            v[idx] = x;
            if x as usize >= n && y as usize >= m {
                found_d = Some(d);
                break 'outer;
            }
            k += 2;
        }
    }

    let Some(final_d) = found_d else {
        // Huge rewrite: emit deletes then inserts
        let mut out = Vec::with_capacity(n + m);
        for i in 0..n {
            out.push((1, i, 0));
        }
        for j in 0..m {
            out.push((2, 0, j));
        }
        return out;
    };

    let mut out = Vec::new();
    let mut x = n as isize;
    let mut y = m as isize;
    for d in (0..=final_d).rev() {
        let v_prev = &trace[d];
        let d_i = d as isize;
        let k = x - y;
        let prev_k = if d == 0 {
            0
        } else if k == -d_i
            || (k != d_i && v_prev[(k - 1 + offset) as usize] < v_prev[(k + 1 + offset) as usize])
        {
            k + 1
        } else {
            k - 1
        };
        let prev_x = if d == 0 {
            0
        } else {
            v_prev[(prev_k + offset) as usize]
        };
        let prev_y = prev_x - prev_k;

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            out.push((0, x as usize, y as usize));
        }
        if d > 0 {
            if x == prev_x {
                y -= 1;
                out.push((2, x as usize, y as usize));
            } else {
                x -= 1;
                out.push((1, x as usize, y as usize));
            }
        }
    }
    out.reverse();
    out
}

fn current_snapshot(glossary_path: &Path, terms: &[GlossaryTerm]) -> VersionSnapshot {
    let entries: Vec<SnapshotEntry> = terms.iter().map(SnapshotEntry::from).collect();
    let text = std::fs::read_to_string(glossary_path)
        .ok()
        .filter(|s| !s.is_empty() || entries.is_empty())
        .unwrap_or_else(|| serialize_entries_csv(&entries));
    VersionSnapshot {
        text,
        entries,
        path: glossary_path.to_string_lossy().into_owned(),
    }
}

/// Record a new version when tracking is enabled (or `force`) and the content differs from the newest.
pub fn record(
    glossary_path: &Path,
    operation: &str,
    terms: &[GlossaryTerm],
    config: &ConfigStore,
    force: bool,
    note: &str,
) -> Option<VersionRow> {
    if !force && !is_enabled(config) {
        return None;
    }
    let _guard = history_lock().lock().ok()?;
    let snap = current_snapshot(glossary_path, terms);
    let folder = history_dir(glossary_path);
    let mut rows = read_index(&folder);

    // Hash both canonical text AND structured entries so metadata edits (aliases/auto_inject) are captured too
    let hash_input = format!(
        "{}\n---\n{}",
        snap.text,
        serde_json::to_string(&snap.entries).unwrap_or_default()
    );
    let digest = sha256_hex(&hash_input);
    if rows.last().map(|r| r.sha.as_str()) == Some(digest.as_str()) {
        return None;
    }

    let (added, removed, modified) = if let Some(prev_row) = rows.last() {
        let prev = load_version(glossary_path, &prev_row.id);
        let changes = diff_entries(&prev.entries, &snap.entries);
        let mut a = 0usize;
        let mut r = 0usize;
        let mut m = 0usize;
        for c in &changes {
            match c.kind.as_str() {
                "added" => a += 1,
                "removed" => r += 1,
                _ => m += 1,
            }
        }
        (a, r, m)
    } else {
        (snap.entries.len(), 0, 0)
    };

    let now_dt = Utc::now();
    let now_ts = now_dt.timestamp_millis() as f64 / 1000.0;
    let mut version_id = format!(
        "{}_{:03}",
        now_dt.format("%Y%m%d_%H%M%S"),
        now_dt.timestamp_subsec_millis()
    );
    while rows.iter().any(|r| r.id == version_id) {
        version_id.push('_');
    }

    let row = VersionRow {
        id: version_id.clone(),
        time: now_ts,
        operation: operation.into(),
        label: operation_label(operation),
        sha: digest,
        size: snap.text.len(),
        entries: snap.entries.len(),
        added,
        removed,
        modified,
        note: note.into(),
    };

    atomic_write_json(&folder.join(format!("{version_id}.json")), &snap, false).ok()?;
    rows.push(row.clone());

    let limit = max_versions(config);
    if limit > 0 && rows.len() > limit {
        let drop_count = rows.len() - limit;
        for old in &rows[..drop_count] {
            let _ = std::fs::remove_file(folder.join(format!("{}.json", old.id)));
        }
        rows = rows.split_off(drop_count);
    }

    atomic_write_json(&folder.join(INDEX_FILE), &rows, true).ok()?;
    Some(row)
}

/// Record the glossary if it changed since the newest version (`baseline` for the first version).
pub fn catch_up(
    glossary_path: &Path,
    terms: &[GlossaryTerm],
    config: &ConfigStore,
    operation: &str,
) -> Option<VersionRow> {
    if !is_enabled(config) {
        return None;
    }
    let has_history = !read_index(&history_dir(glossary_path)).is_empty();
    let op = if has_history { operation } else { "baseline" };
    record(glossary_path, op, terms, config, false, "")
}

pub fn clear(glossary_path: &Path) -> Result<()> {
    let _guard = history_lock()
        .lock()
        .map_err(|_| anyhow!("History lock poisoned"))?;
    let dir = history_dir(glossary_path);
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(())
}

/// Compare two versions (or `"current"` / `""` for empty glossary).
pub fn compare(
    glossary_path: &Path,
    newer_id: &str,
    older_id: Option<&str>,
    current_terms: &[GlossaryTerm],
    context: usize,
) -> CompareResult {
    let rows = read_index(&history_dir(glossary_path));
    let ids: Vec<String> = rows.iter().map(|r| r.id.clone()).collect();

    let resolved_older = match older_id {
        Some(o) => o.to_string(),
        None => {
            if let Some(pos) = ids.iter().position(|id| id == newer_id) {
                if pos > 0 {
                    ids[pos - 1].clone()
                } else {
                    String::new()
                }
            } else if newer_id == "current" {
                ids.last().cloned().unwrap_or_default()
            } else {
                String::new()
            }
        }
    };

    let load_side = |vid: &str| -> VersionSnapshot {
        if vid.is_empty() {
            VersionSnapshot {
                text: String::new(),
                entries: Vec::new(),
                path: String::new(),
            }
        } else if vid == "current" {
            current_snapshot(glossary_path, current_terms)
        } else {
            load_version(glossary_path, vid)
        }
    };

    let older_snap = load_side(&resolved_older);
    let newer_snap = load_side(newer_id);

    let changes = diff_entries(&older_snap.entries, &newer_snap.entries);
    let lines = diff_lines(&older_snap.text, &newer_snap.text, context);

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    counts.insert("added".into(), 0);
    counts.insert("removed".into(), 0);
    counts.insert("modified".into(), 0);

    let mut types_set: BTreeMap<String, String> = BTreeMap::new();
    let mut fields_seen: HashSet<String> = HashSet::new();
    let mut changed_fields = Vec::new();

    for c in &changes {
        *counts.entry(c.kind.clone()).or_insert(0) += 1;
        if !c.entry_type.is_empty() {
            types_set
                .entry(c.entry_type.to_lowercase())
                .or_insert_with(|| c.entry_type.clone());
        }
        for f in &c.fields {
            if fields_seen.insert(f.field.clone()) {
                changed_fields.push(f.field.clone());
            }
        }
    }

    CompareResult {
        changes,
        lines,
        newer: newer_id.to_string(),
        older: if resolved_older.is_empty() {
            None
        } else {
            Some(resolved_older)
        },
        counts,
        entry_types: types_set.into_values().collect(),
        changed_fields,
    }
}

/// Prepare a restore: snapshots current state first so nothing is lost, returns the target
/// version's entries (`Vec<NewGlossaryTerm>`) and raw text. Caller writes to DB/disk and then
/// calls `record(..., "restore_version", ..., force=true, note=version_id)`.
pub fn load_restore_target(
    glossary_path: &Path,
    version_id: &str,
    current_terms: &[GlossaryTerm],
    config: &ConfigStore,
) -> Result<(Vec<NewGlossaryTerm>, String)> {
    let snap = load_version(glossary_path, version_id);
    if snap.entries.is_empty() && snap.text.is_empty() {
        anyhow::bail!("Version '{version_id}' is no longer in the history.");
    }
    // Always preserve current state before restoring
    let _ = record(glossary_path, "outside", current_terms, config, true, "");
    let terms = snap.entries.iter().map(|e| e.to_new_term()).collect();
    Ok((terms, snap.text))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::Db;

    fn mk_term(src: &str, tr: &str, cat: &str, note: &str) -> GlossaryTerm {
        GlossaryTerm {
            id: 1,
            book_id: "b1".into(),
            source: src.into(),
            translation: tr.into(),
            category: cat.into(),
            gender: String::new(),
            aliases: vec![],
            note: note.into(),
            auto_inject: true,
            occurrences: 1,
            first_chapter: String::new(),
            extra: Default::default(),
        }
    }

    #[test]
    fn records_diffs_compares_and_restores_versions() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let cfg = ConfigStore::new(db);
        let mut updates = serde_json::Map::new();
        updates.insert(SETTING_TRACKING.into(), serde_json::json!(true));
        cfg.patch(&updates).unwrap();

        let gpath = tmp.path().join("glossary.csv");
        let v1_terms = vec![
            mk_term("陈淮生", "Chen Huaisheng", "Character", "MC"),
            mk_term("天青剑宗", "Azure Sword Sect", "Organization", ""),
        ];
        std::fs::write(
            &gpath,
            serialize_entries_csv(&v1_terms.iter().map(SnapshotEntry::from).collect::<Vec<_>>()),
        )
        .unwrap();

        let r1 = record(&gpath, "baseline", &v1_terms, &cfg, false, "").unwrap();
        assert_eq!(r1.entries, 2);
        assert_eq!(r1.added, 2);

        // Identical content must not record a duplicate version
        assert!(record(&gpath, "editor_save", &v1_terms, &cfg, false, "").is_none());

        // Modify one, remove one, add one
        let v2_terms = vec![
            mk_term("陈淮生", "Chen Huai-sheng", "Character", "Protagonist"),
            mk_term("灵石", "Spirit Stone", "Item", ""),
        ];
        std::fs::write(
            &gpath,
            serialize_entries_csv(&v2_terms.iter().map(SnapshotEntry::from).collect::<Vec<_>>()),
        )
        .unwrap();
        let r2 = record(&gpath, "editor_save", &v2_terms, &cfg, false, "").unwrap();
        assert_eq!(r2.added, 1);
        assert_eq!(r2.removed, 1);
        assert_eq!(r2.modified, 1);

        let cmp = compare(&gpath, &r2.id, None, &v2_terms, 3);
        assert_eq!(cmp.older.as_deref(), Some(r1.id.as_str()));
        assert_eq!(cmp.changes.len(), 3);
        assert!(cmp.lines.iter().any(|l| l.kind == "hunk"));
        assert!(cmp.lines.iter().any(|l| l.kind == "added"));
        assert!(cmp.lines.iter().any(|l| l.kind == "removed"));

        let (restored, _) = load_restore_target(&gpath, &r1.id, &v2_terms, &cfg).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].translation, "Chen Huaisheng");
    }
}
