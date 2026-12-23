//! The tracker sidecars beside a glossary (gender and relations): reading, the lock around one
//! load, change and write, and writing them with PySide6's key order.
//!
//! PySide6 keeps the characters and their relations in the order they appear in the book. A
//! `serde_json` map sorts its keys instead, so the order is worked out again when a file is written
//! or a list is shown ([`ordered`]).

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use serde_json::{Map, Value};
use sha1::{Digest, Sha1};

use crate::py_text;

/// Holds a tracker for one load, change and write: this process's lock and the lock file PySide6
/// uses too, so the two apps (or two windows) cannot overwrite each other's update.
pub struct Guard {
    file: Option<std::fs::File>,
    _lock: MutexGuard<'static, ()>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(file) = &self.file {
            let _ = file.unlock();
        }
    }
}

/// `tracker_file_guard`. Not re-entrant.
pub fn guard(path: &Path, lock: &'static Mutex<()>) -> Guard {
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    Guard { file: lock_file(path), _lock: held }
}

/// `<temp>/glossarion_tracker_locks/<sha1 of the path>.lock`, locked; None when that is not possible.
fn lock_file(path: &Path) -> Option<std::fs::File> {
    let full = std::path::absolute(path).ok()?.to_string_lossy().to_string();
    let key = if cfg!(windows) { full.replace('/', "\\").to_lowercase() } else { full };
    let digest: String = Sha1::digest(key.as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    let dir = std::env::temp_dir().join("glossarion_tracker_locks");
    std::fs::create_dir_all(&dir).ok()?;
    let name = dir.join(format!("{digest}.lock"));
    let file = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(name).ok()?;
    file.lock().ok()?;
    Some(file)
}

/// `(modification time in ns, size)` of a file, None when it is missing: what a window compares to
/// see that a tracker changed.
pub fn file_stamp(path: &Path) -> Option<(u128, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    let modified = meta.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some((modified.as_nanos(), meta.len()))
}

/// `read_json_file`: `{}` when the file is missing, None when it cannot be read or parsed now.
pub fn read_json(path: &Path) -> Option<Value> {
    if !path.exists() {
        return Some(Value::Object(Map::new()));
    }
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()
}

/// `atomic_write_json`, with the keys in PySide6's order.
pub fn write(path: &Path, tracker: &Value) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let result = (|| {
        use std::io::Write;
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(to_text(tracker).as_bytes())?;
        file.sync_all()?;
        drop(file);
        replace(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// `atomic_replace_file`: three tries, for a file another program holds open for a moment.
fn replace(tmp: &Path, path: &Path) -> std::io::Result<()> {
    for _ in 0..2 {
        if std::fs::rename(tmp, path).is_ok() {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    std::fs::rename(tmp, path)
}

pub fn now() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

// ─── Values ─────────────────────────────────────────────────────────────────────────────────────

/// Python's `str(value or "")`.
pub fn text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(v) if truthy(Some(v)) => py_str(Some(v)),
        _ => String::new(),
    }
}

/// Python's `str(value)`; None for a missing one.
pub fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.into(),
        Some(other) => other.to_string(),
    }
}

pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `_num`: the value as a number, None for anything that is not one.
pub fn num(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => py_text::strip(s).parse().ok().filter(|f: &f64| !f.is_nan()),
        _ => None,
    }
}

pub fn basename(file: &str) -> String {
    file.rsplit(['/', '\\']).next().unwrap_or("").to_string()
}

/// The first number in a file name.
pub fn file_number(file: &str) -> Option<f64> {
    file.split(|c: char| !c.is_ascii_digit()).find(|s| !s.is_empty()).and_then(|s| s.parse().ok())
}

/// `" ".join(text.split())`.
pub fn one_line(text: &str) -> String {
    text.split(py_text::is_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

// ─── The order of the book ──────────────────────────────────────────────────────────────────────

/// Where a record belongs: chapter index, chapter number, the number in the file name, the file.
#[derive(Debug, Clone, PartialEq)]
pub struct ChapterKey(pub f64, pub f64, pub f64, pub String);

impl ChapterKey {
    /// Of a record without a chapter: after all the others.
    pub fn last() -> Self {
        Self(1e18, 1e18, 1e18, String::new())
    }

    /// `_chapter_sort_key`.
    pub fn of(record: &Value) -> Self {
        let file = text(record.get("chapter_file"));
        Self(
            num(record.get("chapter_index")).unwrap_or(1e18),
            num(record.get("chapter_num")).unwrap_or(1e18),
            file_number(&file).unwrap_or(1e18),
            file,
        )
    }
}

impl Eq for ChapterKey {}

impl Ord for ChapterKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then(self.1.total_cmp(&other.1))
            .then(self.2.total_cmp(&other.2))
            .then_with(|| self.3.cmp(&other.3))
    }
}

impl PartialOrd for ChapterKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn first_of<'a>(records: impl Iterator<Item = &'a Value>) -> ChapterKey {
    records.filter(|r| r.is_object()).map(ChapterKey::of).min().unwrap_or_else(ChapterKey::last)
}

fn items(v: Option<&Value>) -> &[Value] {
    v.and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

/// `_first_key_of`: the first chapter a relation, or any relation of a character, was seen in.
pub fn first_chapter_of(item: &Value) -> ChapterKey {
    match item.get("relations").and_then(Value::as_object) {
        Some(relations) => first_of(relations.values().flat_map(|r| items(r.get("occurrences")))),
        None => first_of(items(item.get("occurrences")).iter()),
    }
}

/// The place of a character or relation in its tracker. The gender tracker counts in whole numbers and
/// puts a chapter's female names first.
fn place(item: &Value) -> (ChapterKey, String) {
    if item.get("genders").is_none() {
        return (first_chapter_of(item), String::new());
    }
    let first = items(item.get("occurrences")).iter().filter(|o| o.is_object());
    match first.map(crate::gender_tracking::occurrence_sort_key).min() {
        Some((index, number, in_name, file, gender)) => {
            (ChapterKey(index as f64, number as f64, in_name as f64, file), gender)
        }
        None => (ChapterKey::last(), String::new()),
    }
}

/// The characters of a tracker, or the relations of a character, in the order of the book.
pub fn ordered(map: Option<&Value>) -> Vec<(&String, &Value)> {
    let mut out: Vec<((ChapterKey, String), &String, &Value)> = map
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(k, v)| (place(v), k, v))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1)));
    out.into_iter().map(|(_, k, v)| (k, v)).collect()
}

// ─── Writing ────────────────────────────────────────────────────────────────────────────────────

/// The keys of one kind of object, in the order PySide6 writes them.
fn keys_of(kind: &str) -> &'static [&'static str] {
    match kind {
        "" => &["version", "entries", "source_path", "glossary_path", "updated_at", "edits", "view"],
        "entries/*" => &[
            "raw_name", "translated_name", "decision", "aliases", "genders", "relations", "descriptions", "occurrences",
            "changes",
        ],
        "relations/*" => &["target_raw", "target_translated", "occurrences", "changes", "aliases", "same_character"],
        "genders" => &["male", "female"],
        "occurrences/*" => &[
            "raw_name", "gender", "label", "chapter_index", "chapter_num", "chapter_file", "source_path",
            "translated_name", "manual", "wording", "blip", "flip",
        ],
        "descriptions/*" => &["text", "chapter_index", "chapter_num", "chapter_file", "edited"],
        "changes/*" => &["from", "to", "chapter_index", "chapter_num", "chapter_file"],
        "edits" => &["corrections", "ignored", "ignored_pairs", "removed", "ignored_descriptions"],
        "corrections/*" | "ignored/*" | "ignored_descriptions/*" => {
            &["entry", "target", "label", "from", "to", "chapter_num", "chapter_file"]
        }
        "view" => &["hidden", "show_relations", "show_gender"],
        _ => &[],
    }
}

/// A tracker as text: indented by two, characters and relations in the order of the book.
pub fn to_text(tracker: &Value) -> String {
    let mut out = String::new();
    put(&mut out, tracker, "", 0);
    out
}

fn put(out: &mut String, value: &Value, kind: &str, depth: usize) {
    let newline = |out: &mut String, depth: usize| {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', depth * 2));
    };
    match value {
        Value::Array(list) if !list.is_empty() => {
            out.push('[');
            for (n, v) in list.iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                newline(out, depth + 1);
                put(out, v, &format!("{kind}/*"), depth + 1);
            }
            newline(out, depth);
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            let by_chapter = kind == "entries" || kind == "relations";
            let pairs = if by_chapter {
                ordered(Some(value))
            } else {
                let known = keys_of(kind);
                let mut pairs: Vec<(&String, &Value)> = map.iter().collect();
                pairs.sort_by_key(|(k, _)| known.iter().position(|x| x == k).unwrap_or(known.len()));
                pairs
            };
            out.push('{');
            for (n, (k, v)) in pairs.into_iter().enumerate() {
                if n > 0 {
                    out.push(',');
                }
                newline(out, depth + 1);
                out.push_str(&serde_json::to_string(k).unwrap_or_default());
                out.push_str(": ");
                let child = if by_chapter { format!("{kind}/*") } else { k.clone() };
                put(out, v, &child, depth + 1);
            }
            newline(out, depth);
            out.push('}');
        }
        other => out.push_str(&other.to_string()),
    }
}

/// The trackers of a glossary file that is loaded into another one (`_copy_relations_tracker_with_glossary`):
/// copied next to it unless it has its own. Returns the files written.
pub fn carry(source: &Path, target: &Path) -> Vec<PathBuf> {
    beside(source)
        .into_iter()
        .zip(beside(target))
        .filter(|(from, to)| from != to && from.is_file() && !to.exists() && std::fs::copy(from, to).is_ok())
        .map(|(_, to)| to)
        .collect()
}

/// Deletes the tracker files beside a glossary (Delete Glossary).
pub fn remove(glossary_path: &Path) {
    for path in beside(glossary_path) {
        let _ = std::fs::remove_file(path);
    }
}

/// The tracker files beside a glossary (`<glossary>` -> gender, relations and description tracker).
pub fn beside(glossary_path: &Path) -> [PathBuf; 3] {
    [
        crate::gender_tracking::tracker_path_for_glossary(glossary_path),
        crate::relations_tracking::tracker_path_for_glossary(glossary_path),
        crate::description_tracker::tracker_path_for_glossary(glossary_path),
    ]
}