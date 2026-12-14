//! AI image review: the QA Scanner step for the Interactive Images pictures (PySide6
//! `qa_image_review_core.py`).
//!
//! Per chapter with pictures, one request goes to the AI truncation checker's model and keys. It
//! carries the chapter's pictures and what led to them: the planner's scene prompt, the chapter
//! paragraphs around each picture, the glossary lines and profiles of the characters in it, and
//! their reference images. The model replies in JSON, one verdict per picture. A picture that fails
//! is marked `qa_failed` in the Interactive Images progress and, with `ai_image_review_redo`, is
//! redone once with `fix_image` and the redo prompt that names the issues.
//!
//! Every word sent to the model comes from the three editable prompts of the QA Scanner settings
//! and the book. This file holds the request, reply and progress work; the runner sends them.

use crate::interactive_images::{
    self as ii, character_profiles_text, chapter_title, fill_placeholders, fix_references, interactive_dir, locate_block,
    number_blocks, read_progress, reference_list_text, relevant_glossary_entries_text, strip_injections, Block, GEntry,
    References, Settings as IiSettings, LINE_DROP_PLACEHOLDERS, MAX_REFERENCES,
};
use anyhow::Result;
use glossarion_core::config::ConfigStore;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const ENABLED_KEY: &str = "qa_scanner_settings.check_ai_image_review";
pub const PROMPT_KEY: &str = "qa_scanner_settings.ai_image_review_prompt";
pub const PICTURE_PROMPT_KEY: &str = "qa_scanner_settings.ai_image_review_picture_prompt";
pub const REDO_KEY: &str = "qa_scanner_settings.ai_image_review_redo";
pub const REDO_PROMPT_KEY: &str = "qa_scanner_settings.ai_image_redo_prompt";

/// Paragraphs before and after the picture's paragraph that go with it.
pub const CONTEXT_PARAGRAPHS: usize = 2;
pub const STATUS: &str = "qa_failed";
pub const PASSED: &str = "passed";
pub const FAILED: &str = "failed";
pub const FIXED: &str = "fixed";
pub const REDO_FAILED: &str = "redo_failed";
const ERROR_LIMIT: usize = 500;

#[derive(Debug, Clone, PartialEq)]
pub struct ReviewSettings {
    pub enabled: bool,
    pub prompt: String,
    pub picture_prompt: String,
    pub redo: bool,
    pub redo_prompt: String,
}

fn default_text(key: &str) -> String {
    glossarion_qa::ai_checks::taxonomy_default(key)
        .and_then(|v| v.as_str().map(String::from))
        .unwrap_or_default()
}

/// `review_settings`: an empty saved prompt means the built-in one (never an empty request).
pub fn review_settings(cfg: &ConfigStore) -> ReviewSettings {
    let text = |key: &str| cfg.get_str(key).filter(|s| !s.trim().is_empty()).unwrap_or_else(|| default_text(key));
    let redo = match cfg.get(REDO_KEY).ok().flatten() {
        None | Some(Value::Null) => true,
        Some(_) => cfg.get_bool_any(&[REDO_KEY], true),
    };
    ReviewSettings {
        enabled: cfg.get_bool_any(&[ENABLED_KEY], false),
        prompt: text(PROMPT_KEY),
        picture_prompt: text(PICTURE_PROMPT_KEY),
        redo,
        redo_prompt: text(REDO_PROMPT_KEY),
    }
}

// ---------------------------------------------------------------------------------------------
// The reply: one verdict per picture
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub file: String,
    pub passed: bool,
    pub issues: Vec<String>,
}

const LIST_KEYS: [&str; 5] = ["results", "pictures", "verdicts", "images", "reviews"];

fn fenced_blocks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("```") {
        let after = &rest[start + 3..];
        // the language tag: letters, digits, _ and -
        let lang_len = after.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').map(|c| c.len_utf8()).sum::<usize>();
        let body_start = &after[lang_len..];
        let body_start = body_start.trim_start_matches(|c: char| c.is_whitespace() && c != '\n');
        let body_start = body_start.strip_prefix('\n').unwrap_or(body_start);
        match body_start.find("```") {
            Some(end) => {
                out.push(body_start[..end].to_string());
                rest = &body_start[end + 3..];
            }
            None => break,
        }
    }
    out
}

/// Every JSON object / array in `text`: the code blocks first, then bare JSON anywhere in it.
pub fn json_values(text: &str) -> Vec<Value> {
    let mut sources = fenced_blocks(text);
    sources.push(text.to_string());
    for source in sources {
        let mut found = Vec::new();
        let mut index = 0;
        let bytes = source.as_bytes();
        while index < bytes.len() {
            if bytes[index] == b'{' || bytes[index] == b'[' {
                let mut stream = serde_json::Deserializer::from_str(&source[index..]).into_iter::<Value>();
                match stream.next() {
                    Some(Ok(v)) => {
                        index += stream.byte_offset();
                        found.push(v);
                        continue;
                    }
                    _ => index += 1,
                }
            } else {
                index += 1;
            }
        }
        if !found.is_empty() {
            return found;
        }
    }
    Vec::new()
}

fn items(value: &Value) -> Vec<&Map<String, Value>> {
    match value {
        Value::Array(a) => a.iter().filter_map(|i| i.as_object()).collect(),
        Value::Object(o) => {
            for key in LIST_KEYS {
                if let Some(Value::Array(a)) = o.get(key) {
                    return a.iter().filter_map(|i| i.as_object()).collect();
                }
            }
            if ["file", "filename", "picture", "image", "passed"].iter().any(|k| o.contains_key(*k)) {
                return vec![o];
            }
            Vec::new()
        }
        _ => Vec::new(),
    }
}

fn passed_of(item: &Map<String, Value>) -> Option<bool> {
    let value = item.get("passed").or_else(|| item.get("pass")).or_else(|| item.get("ok"))?;
    match value {
        Value::Bool(b) => Some(*b),
        Value::Number(n) => Some(n.as_f64().map(|f| f != 0.0).unwrap_or(false)),
        Value::String(s) => {
            let low = s.trim().to_lowercase();
            if ["true", "yes", "pass", "passed", "ok", "1"].contains(&low.as_str()) {
                Some(true)
            } else if ["false", "no", "fail", "failed", "0"].contains(&low.as_str()) {
                Some(false)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn py_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}

fn issue_texts(value: Option<&Value>) -> Vec<String> {
    match value {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() { Vec::new() } else { vec![t.to_string()] }
        }
        Some(Value::Object(o)) => {
            let first = ["issue", "description", "problem"]
                .iter()
                .filter_map(|k| o.get(*k))
                .find(|v| !matches!(v, Value::Null) && !py_text(v).is_empty() && *v != &Value::Bool(false))
                .cloned()
                .unwrap_or_else(|| Value::String(Value::Object(o.clone()).to_string()));
            issue_texts(Some(&Value::Array(vec![first])))
        }
        Some(Value::Array(a)) => a
            .iter()
            .flat_map(|item| match item {
                Value::Object(_) | Value::Array(_) => issue_texts(Some(item)),
                other => issue_texts(Some(&Value::String(py_text(other)))),
            })
            .collect(),
        Some(other) => vec![py_text(other)],
    }
}

fn basename(s: &str) -> &str {
    s.rsplit(|c| c == '/' || c == '\\').next().unwrap_or(s)
}

/// `parse_verdicts`: `{file: Verdict}` for the pictures `files` (their names in request order) the
/// reply gives a verdict for. A picture is named by its file name (any case, with or without a
/// folder) or its number; a verdict without `passed` fails when it lists issues.
pub fn parse_verdicts(text: &str, files: &[String]) -> HashMap<String, Verdict> {
    let by_name: HashMap<String, &String> = files.iter().map(|f| (basename(f).to_lowercase(), f)).collect();
    let mut verdicts: HashMap<String, Verdict> = HashMap::new();
    for value in json_values(text) {
        for item in items(&value) {
            let raw = ["file", "filename", "picture", "image"]
                .iter()
                .filter_map(|k| item.get(*k))
                .find(|v| !matches!(v, Value::Null) && !py_text(v).is_empty())
                .map(py_text)
                .unwrap_or_default();
            let mut name = by_name.get(&basename(&raw.replace('\\', "/")).to_lowercase()).map(|s| s.to_string());
            if name.is_none() {
                let number = item
                    .get("n")
                    .or_else(|| item.get("number"))
                    .or_else(|| item.get("index"))
                    .map(py_text)
                    .unwrap_or_else(|| raw.clone());
                let number: i64 = number.trim().trim_end_matches('.').parse().unwrap_or(0);
                if number >= 1 && (number as usize) <= files.len() {
                    name = Some(files[number as usize - 1].clone());
                }
            }
            let Some(name) = name else { continue };
            if verdicts.contains_key(&name) {
                continue;
            }
            let issues = issue_texts(item.get("issues").or_else(|| item.get("problems")).or_else(|| item.get("issue")));
            let passed = passed_of(item).unwrap_or(issues.is_empty());
            verdicts.insert(name.clone(), Verdict { file: name, passed, issues: if passed { Vec::new() } else { issues } });
        }
    }
    verdicts
}

// ---------------------------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Picture {
    pub chapter_key: String,
    pub record: Value,
    pub path: PathBuf,
}

impl Picture {
    pub fn file(&self) -> String {
        self.record.get("file").map(py_text).filter(|s| s != "None").unwrap_or_default()
    }

    /// The characters in the picture (`scene`, else `characters`).
    pub fn scene(&self) -> Vec<String> {
        let list = |k: &str| self.record.get(k).and_then(|v| v.as_array()).filter(|a| !a.is_empty()).cloned();
        list("scene").or_else(|| list("characters")).unwrap_or_default().iter().map(py_text).collect()
    }

    pub fn prompt(&self) -> String {
        self.record.get("prompt").filter(|v| !v.is_null()).map(py_text).unwrap_or_default()
    }
}

pub fn mtime_ns(path: &Path) -> i64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

/// A picture that passed an earlier review and has not changed since: not asked again.
fn checked(record: &Value, path: &Path) -> bool {
    let qa = record.get("qa");
    qa.and_then(|q| q.get("status")).and_then(|s| s.as_str()) == Some(PASSED)
        && qa.and_then(|q| q.get("mtime")).and_then(|m| m.as_i64()) == Some(mtime_ns(path))
}

/// `pending_pictures`: `[(chapter key, pictures)]` the review still has to look at.
pub fn pending_pictures(output_dir: &Path, force: bool) -> Vec<(String, Vec<Picture>)> {
    let data = read_progress(output_dir);
    let folder = interactive_dir(output_dir);
    let mut chapters = Vec::new();
    for (key, entry) in data.get("chapters").and_then(|c| c.as_object()).into_iter().flatten() {
        let mut pictures = Vec::new();
        for record in entry.get("images").and_then(|i| i.as_array()).into_iter().flatten() {
            if record.get("status").and_then(|s| s.as_str()) != Some("completed") {
                continue;
            }
            let file = record.get("file").and_then(|f| f.as_str()).unwrap_or("");
            if file.is_empty() {
                continue;
            }
            let path = folder.join(basename(file));
            if path.is_file() && (force || !checked(record, &path)) {
                pictures.push(Picture { chapter_key: key.clone(), record: record.clone(), path });
            }
        }
        if !pictures.is_empty() {
            chapters.push((key.clone(), pictures));
        }
    }
    chapters
}

/// The chapter text around a picture: `window` paragraphs before its paragraph, that one, and
/// `window` after it (one per line).
pub fn paragraphs_around(blocks: &[Block], record: &Value, window: usize) -> String {
    let number = record.get("after_paragraph").and_then(|v| v.as_i64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))).unwrap_or(0);
    let quote = record.get("quote").and_then(|q| q.as_str()).unwrap_or("");
    let Some(block) = locate_block(blocks, number, quote) else {
        return String::new();
    };
    let lo = block.n.saturating_sub(window);
    let hi = block.n + window;
    blocks.iter().filter(|b| b.n >= lo && b.n <= hi).map(|b| b.text.as_str()).collect::<Vec<_>>().join("\n")
}

/// One chapter's review request: the filled text, the images (reference images, then the pictures).
#[derive(Debug, Clone)]
pub struct ChapterRequest {
    pub chapter_key: String,
    pub text: String,
    pub images: Vec<(String, Vec<u8>)>,
    pub references: usize,
}

fn mime_of(path: &Path) -> &'static str {
    match path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).as_deref() {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        _ => "image/png",
    }
}

/// `build_request`: the chapter prompt filled with the picture texts, glossary lines, profiles and
/// reference list, then the reference images and the pictures.
pub fn build_request(
    output_dir: &Path,
    ii_settings: &IiSettings,
    entries: &[GEntry],
    settings: &ReviewSettings,
    chapter_key: &str,
    pictures: &[Picture],
) -> Result<ChapterRequest> {
    let html = std::fs::read_to_string(output_dir.join(basename(chapter_key))).unwrap_or_default();
    let base = strip_injections(&html);
    let (title, blocks) = if html.is_empty() {
        (chapter_key.to_string(), Vec::new())
    } else {
        (chapter_title(&base, chapter_key), number_blocks(&base))
    };
    let refs = References::load(output_dir);
    let folder = interactive_dir(output_dir);

    let mut scene: Vec<String> = Vec::new();
    for picture in pictures {
        for name in picture.scene() {
            if !scene.iter().any(|s| s.to_lowercase() == name.to_lowercase()) {
                scene.push(name);
            }
        }
    }
    let prompts = pictures.iter().map(|p| p.prompt()).collect::<Vec<_>>().join(" ");

    let limit = ii_settings.max_references.min(MAX_REFERENCES as usize);
    let mut picked: Vec<(Option<String>, String)> = Vec::new();
    for picture in pictures {
        for (name, rel) in fix_references(output_dir, &picture.record, limit) {
            if !picked.iter().any(|(_, r)| r == &rel) && picked.len() < limit {
                picked.push((name, rel));
            }
        }
    }

    let texts: Vec<String> = pictures
        .iter()
        .enumerate()
        .map(|(i, picture)| {
            fill_placeholders(
                &settings.picture_prompt,
                &[
                    ("n", (i + 1).to_string()),
                    ("file", picture.file()),
                    ("scene_prompt", picture.prompt()),
                    ("characters", picture.scene().join(", ")),
                    ("context", paragraphs_around(&blocks, &picture.record, CONTEXT_PARAGRAPHS)),
                ],
                &["context", "characters", "scene_prompt"],
            )
        })
        .collect();
    let mut drop: Vec<&str> = LINE_DROP_PLACEHOLDERS.to_vec();
    drop.push("reference_list");
    let text = fill_placeholders(
        &settings.prompt,
        &[
            ("chapter_title", title),
            ("pictures", texts.join("\n")),
            ("glossary_entries", relevant_glossary_entries_text(entries, &scene, &prompts, ii_settings)),
            ("character_profiles", character_profiles_text(&refs, &scene, ii_settings)),
            (
                "reference_list",
                reference_list_text(&picked, &ii_settings.reference_line, &ii_settings.placeholder_text("style_reference")),
            ),
        ],
        &drop,
    );

    let mut images = Vec::new();
    let mut sent = 0;
    for (_, rel) in &picked {
        let full = folder.join(rel);
        if let Ok(data) = std::fs::read(&full) {
            images.push((mime_of(&full).to_string(), data));
            sent += 1;
        }
    }
    for picture in pictures {
        images.push((mime_of(&picture.path).to_string(), std::fs::read(&picture.path)?));
    }
    Ok(ChapterRequest { chapter_key: chapter_key.to_string(), text, images, references: sent })
}

/// `redo_text`: the redo prompt with the picture's issues (`{reference_list}` stays for `fix_image`).
pub fn redo_text(settings: &ReviewSettings, picture: &Picture, issues: &[String]) -> String {
    fill_placeholders(
        &settings.redo_prompt,
        &[
            ("issues", issues.join("; ")),
            ("scene_prompt", picture.prompt()),
            ("characters", picture.scene().join(", ")),
        ],
        &[],
    )
}

// ---------------------------------------------------------------------------------------------
// The progress
// ---------------------------------------------------------------------------------------------

/// `qa_error_text`: each picture that still fails and what is wrong with it.
pub fn qa_error_text(entry: &Value) -> String {
    let mut parts = Vec::new();
    for record in entry.get("images").and_then(|i| i.as_array()).into_iter().flatten() {
        let Some(qa) = record.get("qa").filter(|q| q.is_object()) else { continue };
        let status = qa.get("status").and_then(|s| s.as_str()).unwrap_or("");
        if status == FAILED || status == REDO_FAILED {
            let issues: Vec<String> = qa.get("issues").and_then(|i| i.as_array()).into_iter().flatten().map(py_text).collect();
            parts.push(format!("{}: {}", record.get("file").map(py_text).unwrap_or_default(), issues.join("; ")));
        }
    }
    parts.join(" | ").chars().take(ERROR_LIMIT).collect()
}

/// `_refresh_chapter`: a chapter with a picture that still fails is `qa_failed` (its earlier
/// status kept to come back to); when none fails any more it has that status again.
pub fn refresh_chapter(entry: &mut Value) {
    let error = qa_error_text(entry);
    let Some(obj) = entry.as_object_mut() else { return };
    let status = obj.get("status").and_then(|s| s.as_str()).unwrap_or("").to_string();
    if !error.is_empty() {
        if status != STATUS {
            let previous = if status.is_empty() { "completed".to_string() } else { status };
            obj.insert("qa_previous_status".into(), json!(previous));
        }
        obj.insert("status".into(), json!(STATUS));
        obj.insert("error".into(), json!(error));
    } else if status == STATUS {
        let previous = obj
            .remove("qa_previous_status")
            .and_then(|v| v.as_str().map(String::from))
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "completed".into());
        obj.insert("status".into(), json!(previous));
        obj.insert("error".into(), json!(""));
    }
}

/// `record_results`: the verdicts (`(picture, status, issues)`) into the progress, and each
/// touched chapter's status refreshed.
pub fn record_results(output_dir: &Path, results: &[(Picture, &str, Vec<String>)]) -> Result<()> {
    let path = ii::progress_path(output_dir);
    let mut data = read_progress(output_dir);
    let now = chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string();
    let mut touched: Vec<String> = Vec::new();
    if let Some(chapters) = data.get_mut("chapters").and_then(|c| c.as_object_mut()) {
        for (picture, status, issues) in results {
            let Some(entry) = chapters.get_mut(&picture.chapter_key) else { continue };
            let file = picture.file();
            for record in entry.get_mut("images").and_then(|i| i.as_array_mut()).into_iter().flatten() {
                let name = record.get("file").map(py_text).unwrap_or_default();
                if record.is_object() && basename(&name) == file {
                    record["qa"] = json!({ "status": status, "issues": issues, "at": now, "mtime": mtime_ns(&picture.path) });
                    if !touched.contains(&picture.chapter_key) {
                        touched.push(picture.chapter_key.clone());
                    }
                }
            }
        }
        for key in &touched {
            if let Some(entry) = chapters.get_mut(key) {
                refresh_chapter(entry);
            }
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&data)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> Vec<String> {
        vec!["Glossarion_ch001_1.png".into(), "Glossarion_ch001_2.png".into()]
    }

    #[test]
    fn verdicts_are_read_from_fenced_or_bare_json() {
        let reply = "Here:\n```json\n{\"results\": [{\"file\": \"Interactive_Images/GLOSSARION_ch001_1.png\", \"passed\": true},\
                     {\"n\": 2, \"issues\": [\"extra finger\", {\"description\": \"wrong hair\"}]}]}\n```";
        let v = parse_verdicts(reply, &files());
        assert!(v["Glossarion_ch001_1.png"].passed);
        let second = &v["Glossarion_ch001_2.png"];
        assert!(!second.passed);
        assert_eq!(second.issues, vec!["extra finger".to_string(), "wrong hair".to_string()]);

        let bare = r#"[{"picture": "2", "pass": "no", "problem": "x"}, {"image": "Glossarion_ch001_1.png", "ok": "yes", "issues": ["ignored"]}]"#;
        let v = parse_verdicts(bare, &files());
        assert!(!v["Glossarion_ch001_2.png"].passed);
        assert!(v["Glossarion_ch001_2.png"].issues.is_empty());
        assert!(v["Glossarion_ch001_1.png"].passed && v["Glossarion_ch001_1.png"].issues.is_empty());
        assert!(parse_verdicts("no json here", &files()).is_empty());
    }

    #[test]
    fn failing_pictures_mark_the_chapter_and_passing_restores_it() {
        let mut entry = json!({
            "status": "completed",
            "images": [{ "file": "a.png", "qa": { "status": "failed", "issues": ["blurry", "extra arm"] } }, { "file": "b.png" }]
        });
        refresh_chapter(&mut entry);
        assert_eq!(entry["status"], "qa_failed");
        assert_eq!(entry["qa_previous_status"], "completed");
        assert_eq!(entry["error"], "a.png: blurry; extra arm");
        entry["images"][0]["qa"] = json!({ "status": "fixed", "issues": ["blurry"] });
        refresh_chapter(&mut entry);
        assert_eq!(entry["status"], "completed");
        assert_eq!(entry["error"], "");
        assert!(entry.get("qa_previous_status").is_none());
    }

    #[test]
    fn pending_pictures_skip_unchanged_passed_ones_and_results_are_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path();
        let folder = interactive_dir(out);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("p1.png"), b"x").unwrap();
        std::fs::write(folder.join("p2.png"), b"y").unwrap();
        let mtime = mtime_ns(&folder.join("p2.png"));
        let progress = json!({ "chapters": { "ch1.html": { "status": "completed", "images": [
            { "file": "p1.png", "status": "completed", "prompt": "a hall", "scene": ["Ann"] },
            { "file": "p2.png", "status": "completed", "qa": { "status": "passed", "mtime": mtime } },
            { "file": "p3.png", "status": "failed" }
        ] } } });
        std::fs::write(ii::progress_path(out), progress.to_string()).unwrap();
        let pending = pending_pictures(out, false);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].1.len(), 1);
        assert_eq!(pending[0].1[0].file(), "p1.png");
        assert_eq!(pending_pictures(out, true)[0].1.len(), 2);

        let settings = ReviewSettings {
            enabled: true,
            prompt: String::new(),
            picture_prompt: String::new(),
            redo: true,
            redo_prompt: "Fix: {issues}\nScene: {scene_prompt}\nWho: {characters}\n{reference_list}".into(),
        };
        let picture = pending[0].1[0].clone();
        assert_eq!(
            redo_text(&settings, &picture, &["a".into(), "b".into()]),
            "Fix: a; b\nScene: a hall\nWho: Ann\n{reference_list}"
        );
        record_results(out, &[(picture, FAILED, vec!["a".into()])]).unwrap();
        let data = read_progress(out);
        let entry = &data["chapters"]["ch1.html"];
        assert_eq!(entry["status"], "qa_failed");
        assert_eq!(entry["images"][0]["qa"]["status"], "failed");
        assert_eq!(entry["images"][0]["qa"]["mtime"], json!(mtime_ns(&folder.join("p1.png"))));
    }
}
