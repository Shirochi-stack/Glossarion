//! Glossary change history: every saved version of a glossary, with GitHub-style per-entry and
//! per-line diffs between versions (PySide6's `glossary_history.py`).
//!
//! Opt-in via `glossary_diff_tracking` (off by default). When enabled, versions are stored under
//! `<glossary_folder>/Backups/History/<file_name>/`, in PySide6's format so a book's history is read
//! by both apps:
//! - `index.json`: the version rows, oldest first (returned newest first);
//! - `<id>.json.gz`: gzipped JSON `{ text, entries, path }` (older Rust histories: `<id>.json`).
//!
//! Besides the file versions there are pass versions, kept out of the file chain (the "same file
//! twice" check, `catch_up`'s baseline and the "version before it" comparison) and never restored:
//! - deduplication passes (`kind: "dedup"`): the entries before and after one in-memory dedup of a
//!   run (each extraction request, the refinement's final merge, the editor's Remove Duplicates,
//!   the unified glossary's merges), with the caller's `context`;
//! - stop versions (`kind: "stop"`): the glossary at the start of a run and when a stop ended it.
//!
//! "Versions to keep" applies to the file versions and to the passes separately.

use crate::config::ConfigStore;
use crate::glossary::{GlossaryTerm, NewGlossaryTerm};
use anyhow::{anyhow, Result};
use chrono::{DateTime, Local};
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub const SETTING_TRACKING: &str = "glossary_diff_tracking";
pub const SETTING_MAX_VERSIONS: &str = "glossary_diff_max_versions";
pub const DEFAULT_MAX_VERSIONS: usize = 500;
const INDEX_FILE: &str = "index.json";

/// A deduplication pass (before -> after of one in-memory dedup), not a file version.
pub const KIND_DEDUP: &str = "dedup";
/// A stop version (the glossary at the run's start -> when a stop ended it), not a file version.
pub const KIND_STOP: &str = "stop";

/// The runs that deduplicate entries or can be stopped: operation suffix -> short source name
/// (PySide6's `RUN_SOURCES`). `dedup_<suffix>` is a deduplication pass of that run, `stop_<suffix>`
/// (every run but the editor) a stop.
pub const RUN_SOURCES: &[(&str, &str)] = &[
    ("extraction", "Extraction"),
    ("refinement", "Refinement"),
    ("minimal", "Minimal pass"),
    ("auto_glossary", "Auto-glossary"),
    ("single_pass", "Single Pass"),
    ("image_glossary", "Image glossary"),
    ("vision_ocr", "Vision OCR"),
    ("manga", "Manga"),
    ("editor", "Editor"),
    ("unified", "Unified"),
];
/// Every deduplication operation (PySide6's `DEDUP_OPERATIONS`).
pub const DEDUP_OPERATIONS: &[&str] = &[
    "dedup_extraction",
    "dedup_refinement",
    "dedup_minimal",
    "dedup_auto_glossary",
    "dedup_single_pass",
    "dedup_image_glossary",
    "dedup_vision_ocr",
    "dedup_manga",
    "dedup_editor",
    "dedup_unified",
];
/// Every stop operation (PySide6's `STOP_OPERATIONS`).
pub const STOP_OPERATIONS: &[&str] = &[
    "stop_extraction",
    "stop_refinement",
    "stop_minimal",
    "stop_auto_glossary",
    "stop_single_pass",
    "stop_image_glossary",
    "stop_vision_ocr",
    "stop_manga",
    "stop_unified",
];
/// A unified glossary write: a file version whose context says which merge or rebuild.
pub const OPERATION_UNIFIED: &str = "unified";

fn history_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// The short source name of a run's operation suffix ("extraction" -> "Extraction").
pub fn run_source(suffix: &str) -> Option<&'static str> {
    RUN_SOURCES.iter().find(|(s, _)| *s == suffix).map(|(_, source)| *source)
}

pub fn operation_label(operation: &str) -> String {
    let fixed = match operation {
        "baseline" => "Tracking started",
        "editor_save" => "Saved in the Glossary Editor",
        "extraction" => "Glossary extraction",
        "refinement" => "Glossary refinement",
        "minimal_pass" => "Minimal glossary pass",
        "outside" => "Changed outside the editor",
        "restore_version" => "Restored an earlier version",
        "opened" => "Found when the history was opened",
        OPERATION_UNIFIED => "Unified",
        other => {
            if let Some(source) = other.strip_prefix("dedup_").and_then(run_source) {
                return format!("Dedup: {source}");
            }
            if let Some(source) = other.strip_prefix("stop_").filter(|s| *s != "editor").and_then(run_source) {
                return format!("Stop: {source}");
            }
            let clean = other.replace('_', " ");
            let mut chars = clean.chars();
            return match chars.next() {
                Some(first) => format!("{}{}", first.to_uppercase(), chars.as_str()),
                None => "Change".into(),
            };
        }
    };
    fixed.into()
}

/// A version's full description (tooltips, the comparison header): its operation and its whole
/// context (PySide6's `version_details`).
pub fn version_details(row: &VersionRow) -> String {
    let label = operation_label(&row.operation);
    let context = row.context.trim();
    if context.is_empty() {
        label
    } else {
        format!("{label} · {context}")
    }
}

/// The context words a short title drops: the tag says them already, or a shorter word says the
/// same (PySide6's `_SHORTER`, applied in order, any case).
fn shorter_rules() -> &'static [(Regex, &'static str)] {
    static RULES: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    RULES.get_or_init(|| {
        [
            (r"\s*\b(?:dedup|deduplication)\b", ""),
            (r"\bstopped(?: by (?:the )?user)?\s*", ""),
            (r"\bgraceful stop\b", "graceful"),
            (r"\s*\(stop\)", ""),
            (r"\bHTML files\b", "files"),
            (r"\b(parallel|sequential) requests?\b", "${1}"),
            (r"\bchunk\(s\)", "chunks"),
            (r"(\d+) pass entries into (\d+) existing", "${1} into ${2}"),
            (r"\bwith (\d+) of (\d+) entry types done\b", "${1}/${2} types done"),
            (r"\(\s*\)", ""),
            (r"\s{2,}", " "),
        ]
        .into_iter()
        .map(|(pattern, repl)| (Regex::new(&format!("(?i){pattern}")).expect("valid title rule"), repl))
        .collect()
    })
}

/// The version lists' one-line title, every fact once (PySide6's `version_title`): a deduplication
/// pass or a stop is its tag, the run and the phase ("Dedup · Extraction batch 3/12 (4 files,
/// parallel)", "Stop · Extraction after batch 3/10 (graceful)"); any other version is its
/// [`version_details`].
pub fn version_title(row: &VersionRow) -> String {
    let (tag, prefix) = match row.kind.as_str() {
        KIND_DEDUP => ("Dedup", "dedup_"),
        KIND_STOP => ("Stop", "stop_"),
        _ => return version_details(row),
    };
    let operation = row.operation.as_str();
    let suffix = operation.strip_prefix(prefix).unwrap_or(operation);
    let context = row.context.trim();
    let (head, phase) = match context.split_once(" – ") {
        Some((head, phase)) => (head, phase),
        None => ("", context),
    };
    let mut source = run_source(suffix).map(str::to_string).unwrap_or_else(|| operation_label(operation));
    static GROUP: OnceLock<Regex> = OnceLock::new();
    let group = GROUP.get_or_init(|| Regex::new(r"\[[^\]]*\]").expect("valid group pattern"));
    for part in group.find_iter(head) {
        source.push(' ');
        source.push_str(part.as_str());
    }
    let mut phase = phase.to_string();
    for (pattern, repl) in shorter_rules() {
        phase = pattern.replace_all(&phase, *repl).into_owned();
    }
    let phase = phase.trim_matches(|c: char| c == ' ' || c == '–' || c == '-');
    if phase.is_empty() {
        format!("{tag} · {source}")
    } else {
        format!("{tag} · {source} {phase}")
    }
}

/// The tooltip of a version list row: the full description, a chunk version's chunk, a pass's
/// entry counts and a restore's source version.
pub fn version_tooltip(row: &VersionRow) -> String {
    let mut out = version_details(row);
    if !row.chunk.is_empty() {
        out.push_str(&format!("\nChunk {} (numbered by its request)", row.chunk));
    }
    if is_pass(row) {
        let before = row.entries_before.map(|n| n.to_string()).unwrap_or_else(|| "?".into());
        let what = if row.kind == KIND_STOP {
            "entries from the run's start to the stop"
        } else {
            "entries in this pass; its diff is what the pass removed, merged or changed"
        };
        out.push_str(&format!("\n{before} → {} {what}", row.entries));
    }
    if !row.note.is_empty() {
        out.push_str(&format!("\n(from version {})", row.note));
    }
    out
}

pub fn is_enabled(config: &ConfigStore) -> bool {
    config.get_bool_any(&[SETTING_TRACKING], false)
}

pub fn max_versions(config: &ConfigStore) -> usize {
    config.get_u64_any(&[SETTING_MAX_VERSIONS], DEFAULT_MAX_VERSIONS as u64) as usize
}

/// `<glossary_folder>/Backups/History/<file_name>` (PySide6's `history_dir`, from the absolute path).
pub fn history_dir(glossary_path: &Path) -> PathBuf {
    let abs = std::path::absolute(glossary_path).unwrap_or_else(|_| glossary_path.to_path_buf());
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
            extra: t.extra.iter().filter(|(_, v)| !v.is_empty()).map(|(k, v)| (k.clone(), v.clone())).collect(),
        }
    }
}

impl From<&NewGlossaryTerm> for SnapshotEntry {
    fn from(t: &NewGlossaryTerm) -> Self {
        Self {
            raw_name: t.source.clone(),
            translated_name: t.translation.clone(),
            entry_type: t.category.clone(),
            gender: t.gender.clone(),
            description: t.note.clone(),
            aliases: t.aliases.clone(),
            auto_inject: t.auto_inject,
            extra: t.extra.iter().filter(|(_, v)| !v.is_empty()).map(|(k, v)| (k.clone(), v.clone())).collect(),
        }
    }
}

/// The name fields PySide6 reads an entry's raw name from (`_NAME_FIELDS`).
const NAME_FIELDS: [&str; 5] = ["raw_name", "original_name", "name", "raw", "key"];
const KNOWN_FIELDS: [&str; 6] = ["translated_name", "type", "gender", "description", "aliases", "auto_inject"];

fn value_text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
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

    /// An entry of PySide6's format (a dict per entry, as the Glossary Editor reads a glossary).
    fn from_map(map: &Map<String, Value>) -> Self {
        let raw_name = NAME_FIELDS
            .iter()
            .find_map(|f| map.get(*f).map(value_text).filter(|s| !s.is_empty()))
            .unwrap_or_default();
        let text = |f: &str| map.get(f).map(value_text).unwrap_or_default();
        let aliases = match map.get("aliases") {
            Some(Value::Array(items)) => items.iter().map(value_text).filter(|s| !s.trim().is_empty()).collect(),
            Some(Value::String(s)) => s
                .split([',', ';'])
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect(),
            _ => Vec::new(),
        };
        let auto_inject = match map.get("auto_inject") {
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) => !matches!(s.trim().to_ascii_lowercase().as_str(), "false" | "0" | "no"),
            Some(Value::Number(n)) => n.as_i64() != Some(0),
            _ => true,
        };
        let mut extra = BTreeMap::new();
        for (k, v) in map {
            if NAME_FIELDS.contains(&k.as_str())
                || KNOWN_FIELDS.contains(&k.as_str())
                || (k.starts_with('_') && k != "_section")
            {
                continue;
            }
            let value = value_text(v);
            if !value.is_empty() {
                extra.insert(k.clone(), value);
            }
        }
        Self {
            raw_name,
            translated_name: text("translated_name"),
            entry_type: text("type"),
            gender: text("gender"),
            description: text("description"),
            aliases,
            auto_inject,
            extra,
        }
    }

    /// The entry as PySide6 stores one (a flat dict).
    fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("type".into(), json!(self.entry_type));
        map.insert("raw_name".into(), json!(self.raw_name));
        map.insert("translated_name".into(), json!(self.translated_name));
        map.insert("gender".into(), json!(self.gender));
        if !self.description.is_empty() {
            map.insert("description".into(), json!(self.description));
        }
        for (k, v) in &self.extra {
            map.insert(k.clone(), json!(v));
        }
        if !self.aliases.is_empty() {
            map.insert("aliases".into(), json!(self.aliases));
        }
        if !self.auto_inject {
            map.insert("auto_inject".into(), json!(false));
        }
        Value::Object(map)
    }

    fn fields_map(&self) -> Vec<(String, String)> {
        let mut out = vec![
            ("type".to_string(), self.entry_type.clone()),
            ("raw_name".to_string(), self.raw_name.clone()),
            ("translated_name".to_string(), self.translated_name.clone()),
        ];
        if !self.gender.is_empty() {
            out.push(("gender".into(), self.gender.clone()));
        }
        if !self.description.is_empty() {
            out.push(("description".into(), self.description.clone()));
        }
        if !self.aliases.is_empty() {
            out.push(("aliases".into(), self.aliases.join(", ")));
        }
        if !self.auto_inject {
            out.push(("auto_inject".into(), "false".into()));
        }
        for (k, v) in &self.extra {
            out.push((k.clone(), v.clone()));
        }
        out
    }
}

/// The entries of a version file: PySide6's list of dicts, a dict glossary (`{raw: translated}` or
/// `{"entries": {...}}`), or an older Rust history's entries.
fn entries_from_value(v: Option<&Value>) -> Vec<SnapshotEntry> {
    match v {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| item.as_object().map(SnapshotEntry::from_map))
            .collect(),
        Some(Value::Object(map)) => {
            let source = match map.get("entries") {
                Some(Value::Object(inner)) => inner,
                _ => map,
            };
            source
                .iter()
                .map(|(raw, value)| match value {
                    Value::Object(fields) => {
                        let mut fields = fields.clone();
                        fields.insert("raw_name".into(), json!(raw));
                        SnapshotEntry::from_map(&fields)
                    }
                    other => {
                        let mut fields = Map::new();
                        fields.insert("raw_name".into(), json!(raw));
                        fields.insert("translated_name".into(), json!(value_text(other)));
                        SnapshotEntry::from_map(&fields)
                    }
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

fn entries_to_value(entries: &[SnapshotEntry]) -> Value {
    Value::Array(entries.iter().map(SnapshotEntry::to_value).collect())
}

/// One stored version (file version or pass).
#[derive(Debug, Clone, Default)]
pub struct VersionSnapshot {
    pub text: String,
    pub entries: Vec<SnapshotEntry>,
    pub path: String,
    pub kind: String,
    pub operation: String,
    pub context: String,
    /// A pass's entries (and text) before it.
    pub before_text: String,
    pub before_entries: Option<Vec<SnapshotEntry>>,
}

impl VersionSnapshot {
    fn from_value(v: &Value) -> Self {
        let s = |k: &str| v.get(k).map(value_text).unwrap_or_default();
        Self {
            text: s("text"),
            entries: entries_from_value(v.get("entries")),
            path: s("path"),
            kind: s("kind"),
            operation: s("operation"),
            context: s("context"),
            before_text: s("before_text"),
            before_entries: v.get("before_entries").filter(|b| !b.is_null()).map(|b| entries_from_value(Some(b))),
        }
    }
}

/// A count field that another app version may have written as text (or not at all).
fn lenient_usize<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<usize, D::Error> {
    Ok(lenient_usize_opt(d)?.unwrap_or(0))
}

fn lenient_usize_opt<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<usize>, D::Error> {
    let v = Value::deserialize(d)?;
    Ok(match v {
        Value::Number(n) => n.as_u64().map(|n| n as usize).or_else(|| n.as_f64().map(|f| f.max(0.0) as usize)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    })
}

fn lenient_string<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<String, D::Error> {
    Ok(value_text(&Value::deserialize(d)?))
}

fn lenient_f64<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<f64, D::Error> {
    let v = Value::deserialize(d)?;
    Ok(match v {
        Value::Number(n) => n.as_f64().unwrap_or(0.0),
        Value::String(s) => s.trim().parse().unwrap_or(0.0),
        _ => 0.0,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct VersionRow {
    #[serde(default, deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(default, deserialize_with = "lenient_f64")]
    pub time: f64,
    #[serde(default, deserialize_with = "lenient_string")]
    pub operation: String,
    /// `dedup` / `stop` for a pass version; empty for a file version.
    #[serde(default, skip_serializing_if = "String::is_empty", deserialize_with = "lenient_string")]
    pub kind: String,
    /// Which run, batch, chunk or phase (passes, stops and unified versions).
    #[serde(default, skip_serializing_if = "String::is_empty", deserialize_with = "lenient_string")]
    pub context: String,
    #[serde(default, skip_serializing_if = "String::is_empty", deserialize_with = "lenient_string")]
    pub sha: String,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "lenient_usize_opt")]
    pub size: Option<usize>,
    #[serde(default, deserialize_with = "lenient_usize")]
    pub entries: usize,
    /// A pass's entry count before it.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "lenient_usize_opt")]
    pub entries_before: Option<usize>,
    #[serde(default, deserialize_with = "lenient_usize")]
    pub added: usize,
    #[serde(default, deserialize_with = "lenient_usize")]
    pub removed: usize,
    #[serde(default, deserialize_with = "lenient_usize")]
    pub modified: usize,
    #[serde(default, skip_serializing_if = "String::is_empty", deserialize_with = "lenient_string")]
    pub note: String,
    /// One chunk's pass of a run: "2/3" (the request's own chunk number, so chunks finishing out of
    /// order keep theirs), or "batch/batches:part" for a batch split into requests.
    #[serde(default, skip_serializing_if = "String::is_empty", deserialize_with = "lenient_string")]
    pub chunk: String,
    /// Derived for the screens, never stored: the list title, the full description, the operation
    /// and the tooltip.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub full_label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub operation_label: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub tooltip: String,
    /// Fields another app version wrote, kept when the index is rewritten.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl VersionRow {
    fn with_labels(mut self) -> Self {
        self.label = version_title(&self);
        self.full_label = version_details(&self);
        self.operation_label = operation_label(&self.operation);
        self.tooltip = version_tooltip(&self);
        self
    }

    fn stored(&self) -> Self {
        let mut row = self.clone();
        row.label.clear();
        row.full_label.clear();
        row.operation_label.clear();
        row.tooltip.clear();
        row
    }
}

/// Whether a row is a pass version (deduplication pass or stop), not a file version.
pub fn is_pass(row: &VersionRow) -> bool {
    row.kind == KIND_DEDUP || row.kind == KIND_STOP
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
    /// The newer side is a pass compared with its own entries before it.
    #[serde(default)]
    pub dedup_before: bool,
    /// That pass's kind (`dedup` / `stop`), for the comparison header.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pass_kind: Option<String>,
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

/// `json.dumps(..., ensure_ascii=False)`'s separators (`", "` and `": "`), so a pass's text reads
/// the same in both apps.
struct PyFormatter;

impl serde_json::ser::Formatter for PyFormatter {
    fn begin_array_value<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }
    fn begin_object_key<W: ?Sized + Write>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
}

fn py_json(v: &Value) -> String {
    let mut out = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut out, PyFormatter);
    if v.serialize(&mut ser).is_err() {
        return v.to_string();
    }
    String::from_utf8(out).unwrap_or_default()
}

/// A pass's entries as text for the File diff tab: one JSON object per line (`_entries_text`).
pub fn entries_text(entries: &[SnapshotEntry]) -> String {
    entries.iter().map(|e| py_json(&e.to_value())).collect::<Vec<_>>().join("\n")
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "tmp".into());
    // unique per process and call, so parallel requests never share a temp file
    let tmp = path.with_file_name(format!(
        ".{fname}.{}.{}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::write(&tmp, bytes)?;
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, bytes)?;
    }
    Ok(())
}

fn gzip_json(v: &Value) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&serde_json::to_vec(v)?)?;
    Ok(enc.finish()?)
}

fn write_index(folder: &Path, rows: &[VersionRow]) -> Result<()> {
    let stored: Vec<VersionRow> = rows.iter().map(VersionRow::stored).collect();
    write_bytes_atomic(&folder.join(INDEX_FILE), &serde_json::to_vec_pretty(&stored)?)
}

fn read_index(folder: &Path) -> Vec<VersionRow> {
    let path = folder.join(INDEX_FILE);
    let Ok(raw) = std::fs::read(&path) else {
        return Vec::new();
    };
    let raw = raw.strip_prefix(b"\xEF\xBB\xBF".as_slice()).unwrap_or(&raw);
    let values: Vec<Value> = serde_json::from_slice(raw).unwrap_or_default();
    values
        .into_iter()
        .filter_map(|v| serde_json::from_value::<VersionRow>(v).ok())
        .filter(|r| !r.id.is_empty())
        .collect()
}

fn version_file(folder: &Path, version_id: &str) -> PathBuf {
    folder.join(format!("{version_id}.json.gz"))
}

fn load_snapshot(folder: &Path, version_id: &str) -> VersionSnapshot {
    if let Ok(bytes) = std::fs::read(version_file(folder, version_id)) {
        let mut raw = Vec::new();
        if GzDecoder::new(bytes.as_slice()).read_to_end(&mut raw).is_ok() {
            if let Ok(v) = serde_json::from_slice::<Value>(&raw) {
                return VersionSnapshot::from_value(&v);
            }
        }
    }
    // an older Rust history: plain `<id>.json`
    if let Ok(raw) = std::fs::read(folder.join(format!("{version_id}.json"))) {
        if let Ok(v) = serde_json::from_slice::<Value>(&raw) {
            return VersionSnapshot::from_value(&v);
        }
    }
    VersionSnapshot::default()
}

pub fn load_version(glossary_path: &Path, version_id: &str) -> VersionSnapshot {
    load_snapshot(&history_dir(glossary_path), version_id)
}

/// Return all recorded versions, newest first, with their `label`, `operation_label` and `tooltip`.
pub fn versions(glossary_path: &Path) -> Vec<VersionRow> {
    let mut rows: Vec<VersionRow> = read_index(&history_dir(glossary_path))
        .into_iter()
        .map(VersionRow::with_labels)
        .collect();
    rows.reverse();
    rows
}

fn sha256_hex(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    let digest = h.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// A version id unique in the index and on disk (PySide6's `_new_id`: local time with milliseconds,
/// `_2`, `_3`... for two versions in one millisecond).
fn new_id(rows: &[VersionRow], folder: &Path, now: DateTime<Local>) -> String {
    let base = format!("{}_{:03}", now.format("%Y%m%d_%H%M%S"), now.timestamp_subsec_millis() % 1000);
    let taken: HashSet<&str> = rows.iter().map(|r| r.id.as_str()).collect();
    let mut id = base.clone();
    let mut n = 1usize;
    while taken.contains(id.as_str())
        || version_file(folder, &id).exists()
        || folder.join(format!("{id}.json")).exists()
    {
        n += 1;
        id = format!("{base}_{n}");
    }
    id
}

fn timestamp(now: DateTime<Local>) -> f64 {
    now.timestamp_millis() as f64 / 1000.0
}

/// Keep the newest `max_versions` file versions, as many deduplication passes and as many stops (a
/// run's many passes must not push the file versions out).
fn prune(rows: Vec<VersionRow>, folder: &Path, config: &ConfigStore) -> Vec<VersionRow> {
    let limit = max_versions(config);
    if limit == 0 {
        return rows;
    }
    let mut drop: HashSet<String> = HashSet::new();
    for kind in ["", KIND_DEDUP, KIND_STOP] {
        let group: Vec<&VersionRow> =
            rows.iter().filter(|r| if is_pass(r) { r.kind == kind } else { kind.is_empty() }).collect();
        if group.len() > limit {
            drop.extend(group[..group.len() - limit].iter().map(|r| r.id.clone()));
        }
    }
    for id in &drop {
        let _ = std::fs::remove_file(version_file(folder, id));
        let _ = std::fs::remove_file(folder.join(format!("{id}.json")));
    }
    rows.into_iter().filter(|r| !drop.contains(&r.id)).collect()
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
    a == b
}

fn build_entry_change(
    kind: &str,
    key: &str,
    entry: &SnapshotEntry,
    other: Option<&SnapshotEntry>,
) -> EntryChange {
    let a_list: Vec<(String, String)> = match kind {
        "added" => Vec::new(),
        "removed" => entry.fields_map(),
        _ => other.map(|o| o.fields_map()).unwrap_or_default(),
    };
    let b_list: Vec<(String, String)> = match kind {
        "removed" => Vec::new(),
        _ => entry.fields_map(),
    };
    let a_map: HashMap<&str, &str> = a_list.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let b_map: HashMap<&str, &str> = b_list.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();

    // the fields in their entry order (the old entry's first, then any new ones)
    let mut names: Vec<&str> = Vec::new();
    for (k, _) in a_list.iter().chain(b_list.iter()) {
        if !names.contains(&k.as_str()) {
            names.push(k.as_str());
        }
    }
    let mut fields = Vec::new();
    for f in names {
        let av = a_map.get(f).copied().unwrap_or_default();
        let bv = b_map.get(f).copied().unwrap_or_default();
        if av != bv {
            fields.push(FieldDiff {
                field: f.into(),
                old: av.into(),
                new: bv.into(),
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

fn change_counts(changes: &[EntryChange]) -> (usize, usize, usize) {
    let mut a = 0usize;
    let mut r = 0usize;
    let mut m = 0usize;
    for c in changes {
        match c.kind.as_str() {
            "added" => a += 1,
            "removed" => r += 1,
            _ => m += 1,
        }
    }
    (a, r, m)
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

fn read_glossary_text(path: &Path) -> Option<String> {
    let raw = std::fs::read(path).ok()?;
    let raw = raw.strip_prefix(b"\xEF\xBB\xBF".as_slice()).unwrap_or(&raw);
    Some(String::from_utf8_lossy(raw).into_owned())
}

fn current_snapshot(glossary_path: &Path, terms: &[GlossaryTerm]) -> VersionSnapshot {
    let entries: Vec<SnapshotEntry> = terms.iter().map(SnapshotEntry::from).collect();
    let text = read_glossary_text(glossary_path)
        .filter(|s| !s.is_empty() || entries.is_empty())
        .unwrap_or_else(|| serialize_entries_csv(&entries));
    VersionSnapshot {
        text,
        entries,
        path: std::path::absolute(glossary_path)
            .unwrap_or_else(|_| glossary_path.to_path_buf())
            .to_string_lossy()
            .into_owned(),
        ..Default::default()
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
    record_with_context(glossary_path, operation, "", terms, config, force, note)
}

/// [`record`] with a `context` (a unified glossary version's book and phase).
pub fn record_with_context(
    glossary_path: &Path,
    operation: &str,
    context: &str,
    terms: &[GlossaryTerm],
    config: &ConfigStore,
    force: bool,
    note: &str,
) -> Option<VersionRow> {
    if !force && !is_enabled(config) {
        return None;
    }
    let snap = current_snapshot(glossary_path, terms);
    let folder = history_dir(glossary_path);
    let _guard = history_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut rows = read_index(&folder);

    // PySide6's digest (the file's text); the same text with the same entries is not stored twice.
    // Deduplication passes and stops are not file versions: only the newest file version counts.
    let digest = sha256_hex(&snap.text);
    let last_file = rows.iter().rev().find(|r| !is_pass(r)).cloned();
    let previous = last_file.as_ref().map(|r| load_snapshot(&folder, &r.id));
    if let (Some(row), Some(prev)) = (&last_file, &previous) {
        if (row.sha == digest || prev.text == snap.text) && prev.entries == snap.entries {
            return None;
        }
    }

    let (added, removed, modified) = match &previous {
        Some(prev) => change_counts(&diff_entries(&prev.entries, &snap.entries)),
        None => (snap.entries.len(), 0, 0),
    };

    let now = Local::now();
    let version_id = new_id(&rows, &folder, now);
    let row = VersionRow {
        id: version_id.clone(),
        time: timestamp(now),
        operation: operation.into(),
        context: context.trim().into(),
        sha: digest,
        size: Some(snap.text.len()),
        entries: snap.entries.len(),
        added,
        removed,
        modified,
        note: note.into(),
        ..Default::default()
    };

    let blob = gzip_json(&json!({
        "text": snap.text,
        "entries": entries_to_value(&snap.entries),
        "path": snap.path,
    }))
    .ok()?;
    write_bytes_atomic(&version_file(&folder, &version_id), &blob).ok()?;
    rows.push(row.clone());
    let rows = prune(rows, &folder, config);
    write_index(&folder, &rows).ok()?;
    Some(row.with_labels())
}

/// What a pass version is: its kind, operation, context and (per-chunk passes) chunk.
#[derive(Debug, Clone, Default)]
pub struct PassInfo {
    pub kind: String,
    pub operation: String,
    pub context: String,
    /// "2/3": the chunk, 1-based, from the request (not the completion order); empty for a whole run.
    pub chunk: String,
}

impl PassInfo {
    pub fn dedup(operation: &str, context: impl Into<String>) -> Self {
        Self { kind: KIND_DEDUP.into(), operation: operation.into(), context: context.into(), chunk: String::new() }
    }

    pub fn stop(operation: &str, context: impl Into<String>) -> Self {
        Self { kind: KIND_STOP.into(), operation: operation.into(), context: context.into(), chunk: String::new() }
    }

    /// The pass covers chunk `chunk` of `chunks` ("2/3", like PySide6's chunk passes).
    pub fn chunk(mut self, chunk: usize, chunks: usize) -> Self {
        self.chunk = format!("{chunk}/{chunks}");
        self
    }

    /// The pass covers request `part` of `parts` of batch `batch` of `batches` ("2/5:1"; a batch
    /// sent as one request is "2/5").
    pub fn batch_chunk(mut self, batch: usize, batches: usize, part: usize, parts: usize) -> Self {
        self.chunk = if parts > 1 { format!("{batch}/{batches}:{part}") } else { format!("{batch}/{batches}") };
        self
    }
}

/// A stop's context, PySide6's `stop_context`: "<source> – stopped <where> (graceful stop)", or
/// "(stop)" for an immediate stop.
pub fn stop_context(source: &str, where_: &str, graceful: bool) -> String {
    let where_ = where_.trim();
    let mut out = format!("{source} – stopped");
    if !where_.is_empty() {
        out.push(' ');
        out.push_str(where_);
    }
    out.push_str(if graceful { " (graceful stop)" } else { " (stop)" });
    out
}

/// Record one pass (deduplication pass or stop) on `glossary_path`'s entries as a version: its
/// entries before and after, so its diff is what the pass changed. Recorded even when it changed
/// nothing. Safe from parallel requests: the diff and the gzip are made outside the lock, which only
/// covers the id and the index. Tracking off: nothing is done. Never fails.
pub fn record_pass(
    glossary_path: &Path,
    info: &PassInfo,
    before: &[SnapshotEntry],
    after: &[SnapshotEntry],
    config: &ConfigStore,
) -> Option<VersionRow> {
    if !is_enabled(config) {
        return None;
    }
    let (added, removed, modified) = change_counts(&diff_entries(before, after));
    let context = info.context.trim().to_string();
    let abs_path = std::path::absolute(glossary_path)
        .unwrap_or_else(|_| glossary_path.to_path_buf())
        .to_string_lossy()
        .into_owned();
    let blob = json!({
        "kind": info.kind,
        "operation": info.operation,
        "context": context,
        "path": abs_path,
        "text": entries_text(after),
        "entries": entries_to_value(after),
        "before_text": entries_text(before),
        "before_entries": entries_to_value(before),
    });
    let blob = gzip_json(&blob).ok()?;
    let folder = history_dir(glossary_path);
    let _guard = history_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut rows = read_index(&folder);
    let now = Local::now();
    let version_id = new_id(&rows, &folder, now);
    let row = VersionRow {
        id: version_id.clone(),
        time: timestamp(now),
        operation: info.operation.clone(),
        kind: info.kind.clone(),
        context,
        entries: after.len(),
        entries_before: Some(before.len()),
        added,
        removed,
        modified,
        chunk: info.chunk.clone(),
        ..Default::default()
    };
    write_bytes_atomic(&version_file(&folder, &version_id), &blob).ok()?;
    rows.push(row.clone());
    let rows = prune(rows, &folder, config);
    write_index(&folder, &rows).ok()?;
    Some(row.with_labels())
}

/// [`record_pass`] of a deduplication pass over glossary terms.
pub fn record_dedup(
    glossary_path: &Path,
    info: &PassInfo,
    before: &[GlossaryTerm],
    after: &[GlossaryTerm],
    config: &ConfigStore,
) -> Option<VersionRow> {
    if !is_enabled(config) {
        return None;
    }
    let before: Vec<SnapshotEntry> = before.iter().map(SnapshotEntry::from).collect();
    let after: Vec<SnapshotEntry> = after.iter().map(SnapshotEntry::from).collect();
    record_pass(glossary_path, info, &before, &after, config)
}

/// The glossary when a run starts, kept for its stop version; None (nothing copied) when tracking is off.
pub fn run_start_snapshot(terms: impl FnOnce() -> Vec<GlossaryTerm>, config: &ConfigStore) -> Option<Vec<GlossaryTerm>> {
    is_enabled(config).then(terms)
}

/// Record the glossary if it changed since the newest file version (`baseline` for the first version).
pub fn catch_up(
    glossary_path: &Path,
    terms: &[GlossaryTerm],
    config: &ConfigStore,
    operation: &str,
) -> Option<VersionRow> {
    if !is_enabled(config) {
        return None;
    }
    let has_history = read_index(&history_dir(glossary_path)).iter().any(|r| !is_pass(r));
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

/// Compare two versions (or `"current"` / `""` for empty glossary). Without `older_id`: the file
/// version before `newer_id` (an empty glossary for the first one), or for a pass its entries
/// before the pass (`dedup_before`).
pub fn compare(
    glossary_path: &Path,
    newer_id: &str,
    older_id: Option<&str>,
    current_terms: &[GlossaryTerm],
    context: usize,
) -> CompareResult {
    let folder = history_dir(glossary_path);
    let rows = read_index(&folder);
    let newer_row = rows.iter().find(|r| r.id == newer_id);
    let file_ids: Vec<String> = rows.iter().filter(|r| !is_pass(r)).map(|r| r.id.clone()).collect();

    let load_side = |vid: &str| -> VersionSnapshot {
        if vid.is_empty() {
            VersionSnapshot::default()
        } else if vid == "current" {
            current_snapshot(glossary_path, current_terms)
        } else {
            load_snapshot(&folder, vid)
        }
    };

    let newer_snap = load_side(newer_id);
    let (older_snap, resolved_older, pass_kind) = if older_id.is_none() && newer_row.is_some_and(is_pass) {
        let before = VersionSnapshot {
            text: newer_snap.before_text.clone(),
            entries: newer_snap.before_entries.clone().unwrap_or_default(),
            ..Default::default()
        };
        (before, String::new(), Some(newer_row.map(|r| r.kind.clone()).unwrap_or_default()))
    } else {
        let resolved = match older_id {
            Some(o) => o.to_string(),
            None => {
                if let Some(pos) = file_ids.iter().position(|id| id == newer_id) {
                    if pos > 0 {
                        file_ids[pos - 1].clone()
                    } else {
                        String::new()
                    }
                } else if newer_id == "current" {
                    file_ids.last().cloned().unwrap_or_default()
                } else {
                    String::new()
                }
            }
        };
        (load_side(&resolved), resolved, None)
    };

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
        dedup_before: pass_kind.is_some(),
        pass_kind,
    }
}

/// Prepare a restore: snapshots current state first so nothing is lost, returns the target
/// version's entries (`Vec<NewGlossaryTerm>`) and raw text. Caller writes to DB/disk and then
/// calls `record(..., "restore_version", ..., force=true, note=version_id)`. A pass version is not
/// a saved file and cannot be restored.
pub fn load_restore_target(
    glossary_path: &Path,
    version_id: &str,
    current_terms: &[GlossaryTerm],
    config: &ConfigStore,
) -> Result<(Vec<NewGlossaryTerm>, String)> {
    let row = read_index(&history_dir(glossary_path)).into_iter().find(|r| r.id == version_id);
    let snap = load_version(glossary_path, version_id);
    if row.as_ref().is_some_and(is_pass) || snap.kind == KIND_DEDUP || snap.kind == KIND_STOP {
        anyhow::bail!(
            "A deduplication pass or stop version is not a saved file and cannot be restored; restore a file version instead."
        );
    }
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

    fn tracking_config(max_versions: Option<u64>) -> ConfigStore {
        let db = Db::open_in_memory().unwrap();
        let cfg = ConfigStore::new(db);
        let mut updates = serde_json::Map::new();
        updates.insert(SETTING_TRACKING.into(), serde_json::json!(true));
        if let Some(n) = max_versions {
            updates.insert(SETTING_MAX_VERSIONS.into(), serde_json::json!(n));
        }
        cfg.patch(&updates).unwrap();
        cfg
    }

    fn write_terms(path: &Path, terms: &[GlossaryTerm]) {
        std::fs::write(
            path,
            serialize_entries_csv(&terms.iter().map(SnapshotEntry::from).collect::<Vec<_>>()),
        )
        .unwrap();
    }

    #[test]
    fn records_diffs_compares_and_restores_versions() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tracking_config(None);

        let gpath = tmp.path().join("glossary.csv");
        let v1_terms = vec![
            mk_term("陈淮生", "Chen Huaisheng", "Character", "MC"),
            mk_term("天青剑宗", "Azure Sword Sect", "Organization", ""),
        ];
        write_terms(&gpath, &v1_terms);

        let r1 = record(&gpath, "baseline", &v1_terms, &cfg, false, "").unwrap();
        assert_eq!(r1.entries, 2);
        assert_eq!(r1.added, 2);
        // PySide6's layout: a gzipped version file beside index.json
        assert!(history_dir(&gpath).join(format!("{}.json.gz", r1.id)).is_file());

        // Identical content must not record a duplicate version
        assert!(record(&gpath, "editor_save", &v1_terms, &cfg, false, "").is_none());

        // Modify one, remove one, add one
        let v2_terms = vec![
            mk_term("陈淮生", "Chen Huai-sheng", "Character", "Protagonist"),
            mk_term("灵石", "Spirit Stone", "Item", ""),
        ];
        write_terms(&gpath, &v2_terms);
        let r2 = record(&gpath, "editor_save", &v2_terms, &cfg, false, "").unwrap();
        assert_eq!(r2.added, 1);
        assert_eq!(r2.removed, 1);
        assert_eq!(r2.modified, 1);

        let cmp = compare(&gpath, &r2.id, None, &v2_terms, 3);
        assert_eq!(cmp.older.as_deref(), Some(r1.id.as_str()));
        assert_eq!(cmp.changes.len(), 3);
        assert!(!cmp.dedup_before);
        assert!(cmp.lines.iter().any(|l| l.kind == "hunk"));
        assert!(cmp.lines.iter().any(|l| l.kind == "added"));
        assert!(cmp.lines.iter().any(|l| l.kind == "removed"));

        let (restored, _) = load_restore_target(&gpath, &r1.id, &v2_terms, &cfg).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].translation, "Chen Huaisheng");
    }

    #[test]
    fn dedup_and_stop_passes_stay_out_of_the_file_chain() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tracking_config(None);
        let gpath = tmp.path().join("glossary.csv");
        let v1 = vec![mk_term("A", "a", "Character", ""), mk_term("B", "b", "Term", "")];
        write_terms(&gpath, &v1);
        let r1 = catch_up(&gpath, &v1, &cfg, "outside").unwrap();
        assert_eq!(r1.operation, "baseline");

        // a dedup pass that removed one duplicate, chunk 2 of 3
        let before = vec![mk_term("A", "a", "Character", ""), mk_term("A ", "a", "Character", ""), mk_term("B", "b", "Term", "")];
        let info = PassInfo::dedup(
            "dedup_extraction",
            "Glossary extraction – batch 1/3 part 2/3 dedup (4 chapters, parallel requests)",
        )
        .batch_chunk(1, 3, 2, 3);
        let pass = record_dedup(&gpath, &info, &before, &v1, &cfg).unwrap();
        assert_eq!(pass.kind, KIND_DEDUP);
        assert_eq!(pass.entries_before, Some(3));
        assert_eq!(pass.entries, 2);
        assert_eq!(pass.chunk, "1/3:2");
        assert_eq!(pass.label, "Dedup · Extraction batch 1/3 part 2/3 (4 chapters, parallel)");
        assert_eq!(
            pass.full_label,
            "Dedup: Extraction · Glossary extraction – batch 1/3 part 2/3 dedup (4 chapters, parallel requests)"
        );
        assert!(pass.tooltip.contains("Chunk 1/3:2"));

        // the pass is diffed with its own entries before it
        let cmp = compare(&gpath, &pass.id, None, &v1, 3);
        assert!(cmp.dedup_before);
        assert_eq!(cmp.pass_kind.as_deref(), Some(KIND_DEDUP));
        assert_eq!(cmp.older, None);
        assert_eq!(cmp.counts["removed"], 1);
        // its File diff tab has the removed entry's line (the before -> after text of the pass)
        assert!(cmp.lines.iter().any(|l| l.kind == "removed"));

        // the same file again is still a duplicate of the newest *file* version
        assert!(record(&gpath, "editor_save", &v1, &cfg, false, "").is_none());
        // the baseline is not taken again (a pass is not a file version)
        let v2 = vec![mk_term("A", "a", "Character", "")];
        write_terms(&gpath, &v2);
        let r2 = catch_up(&gpath, &v2, &cfg, "outside").unwrap();
        assert_eq!(r2.operation, "outside");
        // "the version before it" skips the pass
        let cmp = compare(&gpath, &r2.id, None, &v2, 3);
        assert_eq!(cmp.older.as_deref(), Some(r1.id.as_str()));

        // a stop version: the run's start -> the stop
        let stop = record_pass(
            &gpath,
            &PassInfo::stop("stop_extraction", stop_context("Glossary extraction", "after batch 3/10", true)),
            &v1.iter().map(SnapshotEntry::from).collect::<Vec<_>>(),
            &v2.iter().map(SnapshotEntry::from).collect::<Vec<_>>(),
            &cfg,
        )
        .unwrap();
        assert_eq!(stop.label, "Stop · Extraction after batch 3/10 (graceful)");
        assert_eq!(compare(&gpath, &stop.id, None, &v2, 3).pass_kind.as_deref(), Some(KIND_STOP));

        // passes cannot be restored
        assert!(load_restore_target(&gpath, &pass.id, &v2, &cfg).is_err());
        assert!(load_restore_target(&gpath, &stop.id, &v2, &cfg).is_err());

        let all = versions(&gpath);
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].id, stop.id); // newest first
    }

    #[test]
    fn parallel_passes_get_unique_ids_and_one_index() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = std::sync::Arc::new(tracking_config(None));
        let gpath = std::sync::Arc::new(tmp.path().join("glossary.csv"));
        let handles: Vec<_> = (0..12)
            .map(|i| {
                let cfg = cfg.clone();
                let gpath = gpath.clone();
                std::thread::spawn(move || {
                    let before = vec![mk_term(&format!("N{i}"), "x", "Term", ""), mk_term(&format!("N{i}"), "x", "Term", "")];
                    let after = vec![mk_term(&format!("N{i}"), "x", "Term", "")];
                    let info = PassInfo::dedup("dedup_extraction", format!("Glossary extraction – batch {}/12 dedup", i + 1))
                        .chunk(i + 1, 12);
                    record_dedup(&gpath, &info, &before, &after, &cfg).unwrap()
                })
            })
            .collect();
        let rows: Vec<VersionRow> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let ids: HashSet<&str> = rows.iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids.len(), 12);
        let listed = versions(&gpath);
        assert_eq!(listed.len(), 12);
        for row in &listed {
            assert!(history_dir(&gpath).join(format!("{}.json.gz", row.id)).is_file());
        }
    }

    #[test]
    fn versions_to_keep_applies_to_files_passes_and_stops_separately() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tracking_config(Some(2));
        let gpath = tmp.path().join("glossary.csv");
        for i in 0..4 {
            let terms: Vec<GlossaryTerm> = (0..=i).map(|n| mk_term(&format!("T{n}"), "t", "Term", "")).collect();
            write_terms(&gpath, &terms);
            record(&gpath, "editor_save", &terms, &cfg, false, "").unwrap();
            record_dedup(&gpath, &PassInfo::dedup("dedup_editor", format!("pass {i}")), &terms, &terms, &cfg).unwrap();
            record_dedup(&gpath, &PassInfo::stop("stop_extraction", format!("stop {i}")), &terms, &terms, &cfg).unwrap();
        }
        let all = versions(&gpath);
        assert_eq!(all.iter().filter(|r| !is_pass(r)).count(), 2);
        assert_eq!(all.iter().filter(|r| r.kind == KIND_DEDUP).count(), 2);
        assert_eq!(all.iter().filter(|r| r.kind == KIND_STOP).count(), 2);
        let files: Vec<_> = std::fs::read_dir(history_dir(&gpath))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().ends_with(".json.gz"))
            .collect();
        assert_eq!(files.len(), 6);
    }

    /// The titles and full descriptions PySide6's `version_title` / `version_details` give the same
    /// rows (computed with `glossary_history.py` of PR 420).
    #[test]
    fn titles_match_pyside6() {
        let row = |kind: &str, operation: &str, context: &str| VersionRow {
            kind: kind.into(),
            operation: operation.into(),
            context: context.into(),
            ..Default::default()
        };
        let cases = [
            (
                row("dedup", "dedup_extraction", "Glossary extraction – batch 1/3 part 2/3 dedup (4 chapters, parallel requests)"),
                "Dedup · Extraction batch 1/3 part 2/3 (4 chapters, parallel)",
            ),
            (
                row("stop", "stop_extraction", "Glossary extraction – stopped after batch 3/10 (graceful stop)"),
                "Stop · Extraction after batch 3/10 (graceful)",
            ),
            (row("stop", "stop_refinement", "Glossary refinement – stopped after chunk 2/5 (stop)"), "Stop · Refinement after chunk 2/5"),
            (
                row("dedup", "dedup_unified", "Unified glossary [en] – merge dedup from Book A (12 entries)"),
                "Dedup · Unified [en] merge from Book A (12 entries)",
            ),
            (row("dedup", "dedup_editor", "Glossary Editor – Remove Duplicates (3 removed)"), "Dedup · Editor Remove Duplicates (3 removed)"),
            (row("dedup", "dedup_single_pass", "Single Pass – chapter 4 chunk 2/3 dedup"), "Dedup · Single Pass chapter 4 chunk 2/3"),
            (row("", "unified", "merge from Book A"), "Unified · merge from Book A"),
            (row("", "extraction", ""), "Glossary extraction"),
        ];
        for (r, title) in &cases {
            assert_eq!(version_title(r), *title);
        }
        assert_eq!(
            version_details(&cases[1].0),
            "Stop: Extraction · Glossary extraction – stopped after batch 3/10 (graceful stop)"
        );
        assert_eq!(operation_label("stop_minimal"), "Stop: Minimal pass");
        assert_eq!(operation_label("dedup_auto_glossary"), "Dedup: Auto-glossary");
        assert_eq!(stop_context("Glossary refinement", "after chunk 2/5", false), "Glossary refinement – stopped after chunk 2/5 (stop)");
    }

    /// A history written by PySide6 (`glossary_history.py`): its index rows, gzipped version files
    /// with dict entries, and a dedup pass with `before_entries`. Rust reads it, diffs it and adds
    /// its own versions without dropping PySide6's fields.
    #[test]
    fn reads_and_extends_a_pyside6_history() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tracking_config(None);
        let gpath = tmp.path().join("glossary.csv");
        let text = "type,raw_name,translated_name,gender,description\ncharacter,김철수,Kim Cheolsu,male,lead\n";
        std::fs::write(&gpath, text).unwrap();
        let folder = history_dir(&gpath);
        std::fs::create_dir_all(&folder).unwrap();
        let file_v = json!({"text": text, "path": gpath.to_string_lossy(),
            "entries": [{"type": "character", "raw_name": "김철수", "translated_name": "Kim Cheolsu", "gender": "male", "description": "lead"}]});
        let dedup_v = json!({"kind": "dedup", "operation": "dedup_extraction", "context": "Glossary extraction – batch 1/2 dedup",
            "path": gpath.to_string_lossy(), "text": "", "before_text": "",
            "entries": [{"type": "character", "raw_name": "김철수", "translated_name": "Kim Cheolsu", "gender": "male"}],
            "before_entries": [{"type": "character", "raw_name": "김철수", "translated_name": "Kim Cheolsu", "gender": "male"},
                               {"type": "character", "raw_name": "김철수님", "translated_name": "Kim Cheolsu", "gender": "male"}]});
        std::fs::write(folder.join("20261217_120000_000.json.gz"), gzip_json(&file_v).unwrap()).unwrap();
        std::fs::write(folder.join("20261217_120001_000.json.gz"), gzip_json(&dedup_v).unwrap()).unwrap();
        let index = json!([
            {"id": "20261217_120000_000", "time": 1.0, "operation": "baseline", "sha": sha256_hex(text), "size": text.len(),
             "entries": 1, "added": 1, "removed": 0, "modified": 0, "py_only": "kept"},
            {"id": "20261217_120001_000", "time": 2.0, "operation": "dedup_extraction", "kind": "dedup",
             "context": "Glossary extraction – batch 1/2 dedup", "entries": 1, "entries_before": 2, "added": 0, "removed": 1, "modified": 0}
        ]);
        std::fs::write(folder.join(INDEX_FILE), serde_json::to_vec_pretty(&index).unwrap()).unwrap();

        let rows = versions(&gpath);
        assert_eq!(rows.len(), 2);
        assert!(is_pass(&rows[0]));
        let cmp = compare(&gpath, "20261217_120001_000", None, &[], 3);
        assert!(cmp.dedup_before);
        assert_eq!(cmp.counts["removed"], 1);

        // same text as PySide6's newest file version: no new version
        let mut t = mk_term("김철수", "Kim Cheolsu", "character", "lead");
        t.gender = "male".into();
        assert!(record(&gpath, "editor_save", &[t.clone()], &cfg, false, "").is_none());
        // a change is recorded after PySide6's rows, which keep their fields
        let mut t2 = t.clone();
        t2.translation = "Kim Chul-soo".into();
        std::fs::write(&gpath, text.replace("Kim Cheolsu", "Kim Chul-soo")).unwrap();
        let row = record(&gpath, "editor_save", &[t2], &cfg, false, "").unwrap();
        assert_eq!(row.modified, 1);
        let raw: Vec<Value> = serde_json::from_slice(&std::fs::read(folder.join(INDEX_FILE)).unwrap()).unwrap();
        assert_eq!(raw.len(), 3);
        assert_eq!(raw[0]["py_only"], "kept");
        assert!(raw[2].get("label").is_none());
    }

    /// Fixture written by PySide6's own `glossary_history.py` (py -3.12, see `tests/fixtures`).
    #[test]
    fn reads_a_history_written_by_pyside6() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pyside6_history");
        if !fixture.is_dir() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path();
        copy_dir(&fixture, dest);
        let gpath = dest.join("glossary.csv");
        let rows = versions(&gpath);
        assert!(rows.len() >= 3, "fixture rows: {}", rows.len());
        assert!(rows.iter().any(is_pass));
        // every title and full description is PySide6's own (titles.json: what `versions()` gave)
        let titles: Value = serde_json::from_slice(&std::fs::read(dest.join("titles.json")).unwrap()).unwrap();
        for row in &rows {
            assert_eq!(titles[row.id.as_str()]["label"].as_str(), Some(row.label.as_str()), "{}", row.id);
            assert_eq!(titles[row.id.as_str()]["full_label"].as_str(), Some(row.full_label.as_str()), "{}", row.id);
        }
        assert!(rows.iter().any(|r| r.kind == KIND_STOP));
        assert!(rows.iter().any(|r| r.chunk == "2/3"));
        assert!(rows.iter().any(|r| r.operation == OPERATION_UNIFIED && !r.context.is_empty()));
        for row in &rows {
            let cmp = compare(&gpath, &row.id, None, &[], 3);
            if is_pass(row) {
                assert!(cmp.dedup_before);
                assert_eq!(cmp.pass_kind.as_deref(), Some(row.kind.as_str()));
                assert_eq!(cmp.counts["removed"], row.removed, "{}", row.id);
                assert_eq!(cmp.counts["added"], row.added, "{}", row.id);
                assert_eq!(cmp.counts["modified"], row.modified, "{}", row.id);
            } else {
                assert_eq!(cmp.counts["added"], row.added, "{}", row.id);
                assert_eq!(cmp.counts["removed"], row.removed, "{}", row.id);
                assert_eq!(cmp.counts["modified"], row.modified, "{}", row.id);
            }
        }
        // Rust adds its own version to PySide6's history
        let cfg = tracking_config(None);
        let terms = vec![mk_term("새이름", "New Name", "character", "")];
        std::fs::write(&gpath, "type,raw_name,translated_name\ncharacter,새이름,New Name\n").unwrap();
        assert!(record(&gpath, "editor_save", &terms, &cfg, false, "").is_some());
        assert_eq!(versions(&gpath).len(), rows.len() + 1);
    }

    fn copy_dir(from: &Path, to: &Path) {
        std::fs::create_dir_all(to).unwrap();
        for e in std::fs::read_dir(from).unwrap().flatten() {
            let p = e.path();
            let target = to.join(e.file_name());
            if p.is_dir() {
                copy_dir(&p, &target);
            } else {
                std::fs::copy(&p, &target).unwrap();
            }
        }
    }
}
