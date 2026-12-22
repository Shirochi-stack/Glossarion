//! The Glossary Name Check's translator side: its settings and glossary layers, and the
//! named-entity model (NER) it finds the names in the output with, ported from `src/ner_names.py`
//! onto ONNX Runtime.
//! The checks themselves live in [`glossarion_qa::glossary_name_check`].
//!
//! The model is the one PySide6 downloads: dslim/bert-base-NER (CoNLL-2003, cased) as the int8 ONNX
//! export Xenova/bert-base-NER, pinned to one revision, under `<data>/models/ner/bert-base-NER/`.
//! ONNX Runtime is the build the local manga models load ([`crate::manga_deps`]); when it is not
//! downloaded yet it is downloaded first, like the model. Where neither can run (no official
//! ONNX Runtime build for the system, no network) no names are checked and the log says why, once
//! per process, as in PySide6. NER needs ONNX Runtime and the model files only, never PyTorch:
//! [`ner_status`] says what is missing and [`start_ner_install`] downloads it (the toggles' status
//! line and their Install).

use anyhow::{anyhow, Result};
use glossarion_core::config::ConfigStore;
use glossarion_core::glossary::{GlossaryStore, GlossaryTerm};
use glossarion_qa::glossary_name_check::{self as gnc, GlossaryRow, NameCheckSettings, NameTagger};
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------------------------------------
// Settings and glossary
// ---------------------------------------------------------------------------------------------

/// The name check's settings from the saved config.
pub fn settings(cfg: &ConfigStore) -> NameCheckSettings {
    NameCheckSettings::from_lookup(&|k| cfg.get(k).ok().flatten())
}

/// "Glossary Name Check After Translation" (`glossary_name_check`) for a translation run: never
/// with "No glossary" as the automatic glossary mode (PySide6 does not set GLOSSARY_NAME_CHECK then).
pub fn enabled_for_run(cfg: &ConfigStore) -> bool {
    let no_glossary = glossarion_core::glossary_rules::auto_glossary_mode(cfg)
        .map(|m| m.trim().eq_ignore_ascii_case("no_glossary"))
        .unwrap_or(false);
    settings(cfg).enabled && !no_glossary
}

fn rows_of(terms: Vec<GlossaryTerm>, origin: &str) -> Vec<GlossaryRow> {
    terms
        .into_iter()
        .map(|t| GlossaryRow { raw: t.source, translated: t.translation, entry_type: t.category, origin: origin.into() })
        .collect()
}

/// The glossaries a translation request sends, in the order a raw name is taken from: the book's
/// glossary, the glossary extension ("Add Additional Glossary"), the Global Glossary.
pub fn glossary_rows(glossary: &GlossaryStore, cfg: &ConfigStore, book_id: &str) -> Vec<GlossaryRow> {
    let mut layers = vec![rows_of(glossary.list(book_id).unwrap_or_default(), "")];
    if cfg.get_bool_any(&["add_additional_glossary"], false) {
        if let Some(path) = cfg.get_str("additional_glossary_path").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()) {
            layers.push(rows_of(glossarion_core::glossary::load_extension_terms(Path::new(&path)), gnc::LAYER_EXTENSION));
        }
    }
    if book_id != "global" {
        layers.push(rows_of(glossary.list("global").unwrap_or_default(), gnc::LAYER_GLOBAL));
    }
    layers.extend(unified_layer(glossary, cfg, book_id));
    gnc::layer_rows(layers)
}

/// "Enable Unified Glossary"'s shared file, the one a translation request of this book reads
/// (`unified_glossary::prompt_glossary_path`), every row as the file has it (PySide6
/// `glossary_name_check.glossary_layers` parses the file itself).
fn unified_layer(glossary: &GlossaryStore, cfg: &ConfigStore, book_id: &str) -> Option<Vec<GlossaryRow>> {
    let path = glossarion_core::unified_glossary::prompt_glossary_path(cfg, glossary, book_id)?;
    Some(rows_of(glossarion_core::unified_glossary::load_unified(&path), gnc::LAYER_UNIFIED))
}

/// "Maximum parallel workers" of the QA scanner for "Chapters checked at once" on Auto
/// ([`gnc::scan_max_workers`]).
pub fn scan_max_workers(cfg: &ConfigStore) -> usize {
    let env = std::env::var("AI_HUNTER_MAX_WORKERS").ok();
    gnc::scan_max_workers(env.as_deref(), &|k| cfg.get(k).ok().flatten(), cores())
}

/// Where the rows came from, for the QA scanner's log ("Book glossary + Glossary Extension").
pub fn layer_names(rows: &[GlossaryRow]) -> String {
    let mut names: Vec<&str> = Vec::new();
    for row in rows {
        let name = if row.origin.is_empty() { "Book glossary" } else { row.origin.as_str() };
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names.join(" + ")
}

/// Cores of this machine.
pub fn cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

// ---------------------------------------------------------------------------------------------
// The NER model files
// ---------------------------------------------------------------------------------------------

const NER_REPO: &str = "Xenova/bert-base-NER";
const NER_REVISION: &str = "8e892123e8b7c2c0c2bd1dcb598b7d244c4e53aa";
const NER_TITLE: &str = "English named-entity model (NER)";
/// `(file in the repo, local name, sha256, size)`.
const NER_FILES: [(&str, &str, &str, u64); 3] = [
    ("onnx/model_quantized.onnx", "model_quantized.onnx", "caaee70a5518ec7f9e46e5308fcc9263a8c227703a9ce46cf61c69a552349648", 108_952_255),
    ("vocab.txt", "vocab.txt", "eeaa9875b23b04b4c54ef759d03db9d1ba1554838f8fb26c5d96fa551df93d02", 213_450),
    ("config.json", "config.json", "a73a2eccc921bbdea95a94b49a157d3694b5c2abbae7a6f3000e14404a9c31a8", 999),
];

pub fn ner_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("models").join("ner").join("bert-base-NER")
}

fn file_ready(path: &Path, size: u64) -> bool {
    std::fs::metadata(path).map(|m| m.is_file() && m.len() == size).unwrap_or(false)
}

pub fn model_installed(data_dir: &Path) -> bool {
    let dir = ner_dir(data_dir);
    NER_FILES.iter().all(|(_, local, _, size)| file_ready(&dir.join(local), *size))
}

/// `manga_models.format_size`.
fn format_size(bytes: u64) -> String {
    let mut value = bytes as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if value < 1024.0 || unit == "GB" {
            return if unit == "B" { format!("{value:.0} {unit}") } else { format!("{value:.1} {unit}") };
        }
        value /= 1024.0;
    }
    format!("{value:.1} GB")
}

async fn ensure_model(data_dir: &Path, log: &(dyn Fn(String) + Sync), cancel: &CancellationToken) -> Result<PathBuf> {
    let dir = ner_dir(data_dir);
    if !model_installed(data_dir) {
        log(format!("📥 Downloading {NER_TITLE} ({}) for the glossary name check...", format_size(NER_FILES[0].3)));
        let client = crate::manga_deps::download_client();
        for (file, local, sha, size) in NER_FILES {
            let dest = dir.join(local);
            if file_ready(&dest, size) {
                continue;
            }
            let url = format!("https://huggingface.co/{NER_REPO}/resolve/{NER_REVISION}/{file}");
            crate::manga_deps::download_verified(&client, &url, &dest, Some(size), Some(sha), cancel, &mut |_| {}).await?;
        }
    }
    Ok(dir.join(NER_FILES[0].1))
}

/// Load ONNX Runtime, downloading it first when it is not installed (`purpose`: what needs it,
/// for the log line).
pub(crate) async fn ensure_runtime(
    data_dir: &Path,
    purpose: &str,
    log: &(dyn Fn(String) + Sync),
    cancel: &CancellationToken,
) -> Result<()> {
    if crate::manga_deps::ensure_ort(data_dir).is_ok() {
        return Ok(());
    }
    log(format!("📥 Downloading ONNX Runtime {} for {purpose}...", crate::manga_deps::ORT_VERSION));
    let client = crate::manga_deps::download_client();
    crate::manga_deps::install_ort(&client, data_dir, cancel, &mut |_| {}, &|_| {}).await?;
    crate::manga_deps::ensure_ort(data_dir)
}

// ---------------------------------------------------------------------------------------------
// What NER needs here, and its install (the toggles' status line, PySide6 / Flet alike)
// ---------------------------------------------------------------------------------------------

/// The log line when this system has no ONNX Runtime build (once per process).
pub const NER_UNSUPPORTED_LOG: &str =
    "ℹ️ Glossary name check: skipped, NER is not available in this build (no names are checked)";

pub const NER_READY: &str = "ready";
pub const NER_NO_MODEL: &str = "no_model";
pub const NER_NO_RUNTIME: &str = "no_runtime";
pub const NER_UNSUPPORTED: &str = "unsupported";

/// The status line under the Glossary Name Check toggles, per state (the same words in all 3 GUIs).
pub fn ner_status_text(state: &str) -> &'static str {
    match state {
        NER_READY => "NER installed",
        NER_NO_MODEL => "NER model not installed",
        NER_NO_RUNTIME => "NER not installed: ONNX Runtime missing",
        _ => "NER not available in this build",
    }
}

/// The state from what is here: an ONNX Runtime build for the system, the runtime, the model.
pub fn ner_state_of(supported: bool, runtime: bool, model: bool) -> &'static str {
    if !supported {
        NER_UNSUPPORTED
    } else if !runtime {
        NER_NO_RUNTIME
    } else if !model {
        NER_NO_MODEL
    } else {
        NER_READY
    }
}

/// What the glossary name check's NER needs here and what is missing: ONNX Runtime (the build the
/// CPU / GPU choice picks, shared with the manga models) and the NER model. Never PyTorch.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NerStatus {
    /// `ready` / `no_model` / `no_runtime` / `unsupported`.
    pub state: String,
    pub text: String,
    pub items: Vec<crate::manga_deps::DepItem>,
    /// Bytes still to download for everything missing.
    pub download_bytes: u64,
    pub progress: crate::manga_deps::InstallProgress,
}

fn model_download_bytes(data_dir: &Path) -> u64 {
    let dir = ner_dir(data_dir);
    NER_FILES
        .iter()
        .filter(|(_, local, _, size)| !file_ready(&dir.join(local), *size))
        .map(|(_, _, _, size)| *size)
        .sum()
}

pub fn ner_status(data_dir: &Path) -> NerStatus {
    let asset = crate::manga_deps::chosen_ort_asset(data_dir);
    let supported = crate::manga_deps::current_ort_asset().is_some() && asset.is_some();
    let runtime = crate::manga_deps::ort_library_path(data_dir).is_some();
    let model = model_installed(data_dir);
    let state = ner_state_of(supported, runtime, model);
    let mut items = Vec::new();
    if let Some(a) = asset {
        items.push(crate::manga_deps::DepItem {
            id: "onnxruntime".into(),
            name: if a.gpu {
                format!("ONNX Runtime {} (GPU)", crate::manga_deps::ORT_VERSION)
            } else {
                format!("ONNX Runtime {}", crate::manga_deps::ORT_VERSION)
            },
            description: "Runs the named-entity model (shared with the manga models).".into(),
            installed: runtime,
            download_bytes: if runtime { 0 } else { a.size },
        });
    }
    items.push(crate::manga_deps::DepItem {
        id: "ner_model".into(),
        name: NER_TITLE.into(),
        description: format!("{NER_REPO} (int8 ONNX), {}", format_size(NER_FILES[0].3)),
        installed: model,
        download_bytes: model_download_bytes(data_dir),
    });
    NerStatus {
        state: state.into(),
        text: ner_status_text(state).into(),
        download_bytes: if supported { items.iter().map(|i| i.download_bytes).sum() } else { 0 },
        items,
        progress: crate::manga_deps::installer_for(data_dir, "ner").progress(),
    }
}

/// Download what NER is missing in the background (ONNX Runtime, then the model files); resumable,
/// stopped with [`cancel_ner_install`]. `false` when an install was already going on.
pub fn start_ner_install(data_dir: &Path) -> bool {
    let data = data_dir.to_path_buf();
    crate::manga_deps::spawn_install(data_dir, "ner", move |inst, token| async move {
        let st = ner_status(&data);
        if st.state == NER_UNSUPPORTED {
            return Err(anyhow!(
                "ONNX Runtime has no official build for {} {}; NER cannot run here.",
                std::env::consts::OS,
                std::env::consts::ARCH
            ));
        }
        inst.update(|p| {
            p.total_bytes = st.download_bytes;
            p.done_bytes = 0;
        });
        let client = crate::manga_deps::download_client();
        let mut base = 0u64;
        for item in st.items.iter().filter(|i| !i.installed) {
            inst.update(|p| {
                p.item = item.name.clone();
                p.phase = "downloading".into();
            });
            if item.id == "onnxruntime" {
                let start = base;
                let mut on_bytes = |done: u64| inst.update(|p| p.done_bytes = start + done);
                crate::manga_deps::install_ort(&client, &data, &token, &mut on_bytes, &|phase: &str| {
                    inst.update(|p| p.phase = phase.into());
                })
                .await?;
                base += item.download_bytes;
            } else {
                let dir = ner_dir(&data);
                for (file, local, sha, size) in NER_FILES {
                    let dest = dir.join(local);
                    if file_ready(&dest, size) {
                        continue;
                    }
                    let start = base;
                    let mut on_bytes = |done: u64| inst.update(|p| p.done_bytes = start + done);
                    let url = format!("https://huggingface.co/{NER_REPO}/resolve/{NER_REVISION}/{file}");
                    crate::manga_deps::download_verified(&client, &url, &dest, Some(size), Some(sha), &token, &mut on_bytes)
                        .await?;
                    base += size;
                }
            }
            inst.update(|p| p.done_bytes = base);
        }
        // the next check loads the new files (a failed load is tried again)
        ner_state().lock().await.notes.remove("failed");
        Ok(())
    })
}

/// Stop the running NER install; finished files stay, the current one resumes next time.
pub fn cancel_ner_install(data_dir: &Path) {
    crate::manga_deps::cancel_install_of(data_dir, "ner");
}

// ---------------------------------------------------------------------------------------------
// "Check glossary names in existing output…" (PySide6 / Flet review_folder + fix_files)
// ---------------------------------------------------------------------------------------------

/// Where the last review of a book's output is kept for the dialog.
pub const REVIEW_FILE: &str = "review.json";

pub const NO_GLOSSARY: &str = "No glossary was found for this output folder.";
pub const NO_ENTRIES: &str =
    "No glossary entries match the Emergency Glossary Compliance entry types and the name check's minimum raw entry length.";

/// Why nothing was checked without NER (`glossary_name_check.NO_NER`), with the status line's text.
pub fn no_ner_text(status: &str) -> String {
    format!("No names were checked: the named-entity model (NER) cannot run here ({status}).")
}

pub fn review_path(folder: &Path) -> PathBuf {
    folder.join(gnc::REPORT_DIR).join(REVIEW_FILE)
}

/// The review of `chapters` (`(source text, output file path)`) and the folder's title files:
/// every chapter checked (`workers` at once) and the findings recorded in the book's report. Nothing
/// is changed in any mode (`mode` is only shown): fixes wait for the user's "Apply checked" (
/// [`apply_checked`]). Without a tagger nothing is checked. `progress(done, total)` after each chapter; `stop` ends it early.
#[allow(clippy::too_many_arguments)]
pub fn review_folder(
    folder: &Path,
    chapters: &[(String, PathBuf)],
    entries: &gnc::NameEntries,
    tagger: Option<&dyn NameTagger>,
    mode: &str,
    workers: usize,
    stop: &(dyn Fn() -> bool + Sync),
    progress: &(dyn Fn(usize, usize) + Sync),
) -> serde_json::Value {
    let mut out = serde_json::json!({
        "folder": folder.to_string_lossy(),
        "mode": mode,
        "problem": "",
        "files": [],
        "report": "",
        "stopped": false,
    });
    let Some(tagger) = tagger else { return out };
    let pairs: Vec<(String, String, String)> = chapters
        .iter()
        .map(|(source, path)| {
            let markup = std::fs::read(path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            (source.clone(), markup, name)
        })
        .collect();
    let total = pairs.len();
    let seen = AtomicUsize::new(0);
    let tick = || {
        if stop() {
            return true;
        }
        // check_pairs asks once per chapter, just before checking it
        let n = seen.fetch_add(1, Ordering::SeqCst);
        progress(n, total);
        false
    };
    let flagged = gnc::check_pairs(&pairs, entries, Some(tagger), workers, &tick);
    if let Some(e) = tagger.take_error() {
        // the model failed: nothing is listed or recorded (Python's dialog says the check failed)
        out["problem"] = serde_json::Value::String(format!("The glossary name check failed: the NER model failed: {e}"));
        return out;
    }
    let stopped = stop();
    let mut files: Vec<(String, Vec<gnc::Finding>)> = Vec::new();
    for (i, result) in &flagged {
        let (_, markup, name) = &pairs[*i];
        gnc::record_findings(folder, name, &result.reportable(), markup, false);
        files.push((name.clone(), result.reportable()));
    }
    if !stopped {
        // chapters that are clean now lose an older record
        for (_, _, name) in pairs.iter().filter(|(_, _, n)| !files.iter().any(|(f, _)| f == n)) {
            gnc::record_findings(folder, name, &[], "", false);
        }
        if let Ok(titles) = gnc::check_and_fix_titles(folder, entries, false, Some(tagger), &gnc::TITLE_FILES, true) {
            for (result, _) in titles {
                files.push((result.output_file.clone(), result.reportable()));
            }
        }
    }
    progress(total, total);
    let record = gnc::load_findings(folder);
    let rows: Vec<serde_json::Value> = files
        .iter()
        .map(|(name, findings)| {
            let recorded = record.get(name).and_then(|v| v.as_array()).cloned().unwrap_or_default();
            let items: Vec<serde_json::Value> = findings
                .iter()
                .map(|f| {
                    let row = recorded.iter().find(|r| {
                        r.get("raw").and_then(|v| v.as_str()) == Some(f.raw.as_str())
                            && r.get("variants") == Some(&serde_json::json!(f.variants))
                    });
                    let mut v = gnc::finding_json(f, "", gnc::STATUS_REVIEW);
                    if let Some(row) = row {
                        v["status"] = row.get("status").cloned().unwrap_or_default();
                        v["snippets"] = row.get("snippets").cloned().unwrap_or_default();
                    }
                    v
                })
                .collect();
            serde_json::json!({ "file": name, "findings": items })
        })
        .collect();
    out["files"] = serde_json::Value::Array(rows);
    out["stopped"] = serde_json::Value::Bool(stopped);
    out["report"] = serde_json::Value::String(
        gnc::write_report(folder, None).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
    );
    out
}

/// Save the review for the dialog (reopened later, updated by "Apply checked").
pub fn save_review(folder: &Path, review: &serde_json::Value) {
    let path = review_path(folder);
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(path, serde_json::to_string_pretty(review).unwrap_or_default());
}

pub fn load_review(folder: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(review_path(folder)).ok()?).ok()
}

/// A plain file name inside the output folder (never a path out of it).
pub fn plain_file_name(file: &str) -> bool {
    !file.is_empty() && Path::new(file).file_name().map(|n| n.to_string_lossy() == file).unwrap_or(false)
}

/// The dialog's per-finding Preview (Flet `_preview_snippets`): `{translation, source}`, where the
/// variants are in the output file and the raw name in `source_text` (the source chapter as text);
/// `source` is `null` for a title file.
pub fn preview(folder: &Path, item: &serde_json::Value, source_text: &str) -> Result<serde_json::Value> {
    let file = item.get("file").and_then(|v| v.as_str()).unwrap_or("");
    if !plain_file_name(file) {
        return Err(anyhow!("Not a file of this output folder: {file}"));
    }
    let finding = gnc::finding_from_json(item).ok_or_else(|| anyhow!("No name to preview"))?;
    let markup = String::from_utf8_lossy(&std::fs::read(folder.join(file))?).into_owned();
    let (translation, source) = gnc::preview_snippets(file, &markup, source_text, &finding);
    Ok(serde_json::json!({ "file": file, "translation": translation, "source": source }))
}

/// "Apply checked": `items` are `{file, raw, expected, variants, entry_type, kind}`; each file is
/// backed up once (glossary_name_check_backup/) and its rows count as fixed in the report and the
/// saved review. Returns `{changed: [{file, replaced}], report}`.
pub fn apply_checked(folder: &Path, items: &[serde_json::Value]) -> Result<serde_json::Value> {
    let mut plan: Vec<(String, Vec<gnc::Finding>)> = Vec::new();
    for item in items {
        let file = item.get("file").and_then(|v| v.as_str()).unwrap_or("").to_string();
        // only a plain file name inside the output folder
        if file.is_empty() || Path::new(&file).file_name().map(|n| n.to_string_lossy() != file).unwrap_or(true) {
            continue;
        }
        let Some(f) = gnc::finding_from_json(item) else { continue };
        match plan.iter_mut().find(|(n, _)| *n == file) {
            Some((_, list)) => list.push(f),
            None => plan.push((file, vec![f])),
        }
    }
    let changed = gnc::fix_files(folder, &plan, None)?;
    if let Some(mut review) = load_review(folder) {
        if let Some(files) = review.get_mut("files").and_then(|v| v.as_array_mut()) {
            for entry in files.iter_mut() {
                let name = entry.get("file").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let Some((_, done)) = plan.iter().find(|(n, _)| *n == name && changed.iter().any(|(c, _)| c == n)) else {
                    continue;
                };
                for row in entry.get_mut("findings").and_then(|v| v.as_array_mut()).into_iter().flatten() {
                    let hit = done.iter().any(|f| {
                        row.get("raw").and_then(|v| v.as_str()) == Some(f.raw.as_str())
                            && row.get("variants") == Some(&serde_json::json!(f.variants))
                    });
                    if hit {
                        row["status"] = serde_json::Value::String(gnc::STATUS_FIXED_REVIEWED.into());
                    }
                }
            }
        }
        save_review(folder, &review);
    }
    Ok(serde_json::json!({
        "changed": changed.iter().map(|(f, n)| serde_json::json!({ "file": f, "replaced": n })).collect::<Vec<_>>(),
        "report": gnc::report_path(folder).to_string_lossy(),
    }))
}

// ---------------------------------------------------------------------------------------------
// Tokenizer (BERT basic tokenizer, cased, and WordPiece)
// ---------------------------------------------------------------------------------------------

/// 512 positions minus [CLS] / [SEP].
const MAX_TOKENS: usize = 510;
const LABEL_TYPES: [&str; 4] = ["PER", "LOC", "ORG", "MISC"];
const CONTRACTIONS: [&str; 7] = ["s", "t", "d", "m", "ll", "re", "ve"];

fn punct_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    C.get_or_init(|| Regex::new(r"^\p{P}$").expect("valid pattern"))
}

fn control_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    C.get_or_init(|| Regex::new(r"^[\p{Cc}\p{Cf}]$").expect("valid pattern"))
}

/// The letters joined to a name by a hyphen / apostrophe ("So-jeong", "Zhi'an").
fn joined_part_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    C.get_or_init(|| Regex::new(&gnc::py_pattern(r"^[-'’]([^\W\d_]+)")).expect("valid pattern"))
}

fn char_str(ch: char, buf: &mut [u8; 4]) -> &str {
    ch.encode_utf8(buf)
}

fn is_punctuation(ch: char) -> bool {
    let code = ch as u32;
    if (33..=47).contains(&code) || (58..=64).contains(&code) || (91..=96).contains(&code) || (123..=126).contains(&code) {
        return true;
    }
    let mut buf = [0u8; 4];
    punct_re().is_match(char_str(ch, &mut buf))
}

fn is_cjk(ch: char) -> bool {
    let c = ch as u32;
    (0x4E00..=0x9FFF).contains(&c)
        || (0x3400..=0x4DBF).contains(&c)
        || (0x20000..=0x2A6DF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0x2F800..=0x2FA1F).contains(&c)
}

/// BERT BasicTokenizer (cased): whitespace / punctuation / CJK split, as byte spans of `text`.
pub fn basic_words(text: &str) -> Vec<(usize, usize)> {
    let mut words = Vec::new();
    let mut start: Option<usize> = None;
    let mut buf = [0u8; 4];
    for (i, ch) in text.char_indices() {
        let code = ch as u32;
        let control = !matches!(ch, '\t' | '\n' | '\r') && control_re().is_match(char_str(ch, &mut buf));
        if code == 0 || code == 0xFFFD || control {
            if let Some(s) = start.take() {
                words.push((s, i));
            }
            continue;
        }
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                words.push((s, i));
            }
        } else if is_punctuation(ch) || is_cjk(ch) {
            if let Some(s) = start.take() {
                words.push((s, i));
            }
            words.push((i, i + ch.len_utf8()));
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        words.push((s, text.len()));
    }
    words
}

pub struct WordPiece {
    vocab: HashMap<String, i64>,
    unk: i64,
    cls: i64,
    sep: i64,
}

impl WordPiece {
    pub fn from_vocab(text: &str) -> Result<Self> {
        let vocab: HashMap<String, i64> = text
            .split('\n')
            .enumerate()
            .map(|(i, line)| (line.trim_end_matches('\r').to_string(), i as i64))
            .collect();
        let id = |t: &str| vocab.get(t).copied().ok_or_else(|| anyhow!("vocab.txt has no {t}"));
        Ok(Self { unk: id("[UNK]")?, cls: id("[CLS]")?, sep: id("[SEP]")?, vocab })
    }

    /// The `[CLS]` and `[SEP]` ids a sequence starts and ends with.
    pub fn cls_sep(&self) -> (i64, i64) {
        (self.cls, self.sep)
    }

    pub fn pieces(&self, word: &str) -> Vec<i64> {
        let chars: Vec<char> = word.chars().collect();
        if chars.len() > 100 {
            return vec![self.unk];
        }
        let mut out = Vec::new();
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let body: String = chars[start..end].iter().collect();
                let piece = if start == 0 { body } else { format!("##{body}") };
                if let Some(id) = self.vocab.get(&piece) {
                    found = Some(*id);
                    break;
                }
                end -= 1;
            }
            let Some(id) = found else { return vec![self.unk] };
            out.push(id);
            start = end;
        }
        out
    }
}

type Window = Vec<(usize, usize, Vec<i64>)>;

/// Word spans with their WordPiece ids, grouped into windows of at most [`MAX_TOKENS`] pieces.
fn windows(wordpiece: &WordPiece, text: &str) -> Vec<Window> {
    let mut out = Vec::new();
    let mut window: Window = Vec::new();
    let mut size = 0;
    for (start, end) in basic_words(text) {
        let mut ids = wordpiece.pieces(&text[start..end]);
        if size + ids.len() > MAX_TOKENS && !window.is_empty() {
            out.push(std::mem::take(&mut window));
            size = 0;
        }
        ids.truncate(MAX_TOKENS);
        size += ids.len();
        window.push((start, end, ids));
        if size >= MAX_TOKENS {
            out.push(std::mem::take(&mut window));
            size = 0;
        }
    }
    if !window.is_empty() {
        out.push(window);
    }
    out
}

/// One label per word from its first piece's logits (HF aggregation "first"). The score is how
/// sure the model is that the word is part of a name at all (1 - P(O)); a word whose name labels
/// together outweigh "O" takes the best of them.
fn word_labels(logits: &[f32], n_labels: usize, first_piece: &[usize], outside: usize) -> Vec<(usize, f32)> {
    first_piece
        .iter()
        .map(|&i| {
            let row = &logits[i * n_labels..(i + 1) * n_labels];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f32 = exp.iter().sum();
            let probs: Vec<f32> = exp.iter().map(|v| v / sum).collect();
            let name = 1.0 - probs[outside];
            if name < 0.5 {
                return (outside, name);
            }
            let mut best = (outside, -1.0f32);
            for (j, p) in probs.iter().enumerate() {
                if j != outside && *p > best.1 {
                    best = (j, *p);
                }
            }
            (best.0, name)
        })
        .collect()
}

#[derive(Debug, Clone)]
struct Item {
    label: String,
    start: usize,
    end: usize,
    scores: Vec<f32>,
    begins: bool,
}

fn is_joining_mark(gap: &str) -> bool {
    matches!(gap, "-" | "'" | "’")
}

/// Merge labelled words into entities (`ner_names.NerTagger.entities` after the model run).
fn merge_entities(text: &str, labelled: Vec<Vec<(usize, usize, String, f32)>>, min_score: f32) -> Vec<String> {
    let mut found: Vec<Item> = Vec::new();
    for window in labelled {
        let mut current: Option<Item> = None;
        for (start, end, label, score) in window {
            if label == "O" {
                if let Some(c) = current.take() {
                    found.push(c);
                }
                continue;
            }
            let (prefix, kind) = label.split_once('-').unwrap_or(("B", label.as_str()));
            if let Some(c) = current.as_mut() {
                let gap = &text[c.end..start];
                // I- continues the open entity across spaces / joining marks, whatever its type;
                // B- of its type only across a mark
                if (prefix == "I" || (kind == c.label && is_joining_mark(gap)))
                    && gap.trim_matches(|ch| matches!(ch, ' ' | '-' | '\'' | '’')).is_empty()
                    && !gap.contains('\n')
                {
                    c.end = end;
                    c.scores.push(score);
                    continue;
                }
            }
            if let Some(c) = current.take() {
                found.push(c);
            }
            current = Some(Item { label: kind.to_string(), start, end, scores: vec![score], begins: prefix == "B" });
        }
        if let Some(c) = current {
            found.push(c);
        }
    }
    // the hyphen / apostrophe inside a name is its own "O" word ("So-jeong"): rejoin
    let mut merged: Vec<Item> = Vec::new();
    for item in found {
        if let Some(prev) = merged.last_mut() {
            if prev.label == item.label && item.start >= prev.end && is_joining_mark(&text[prev.end..item.start]) {
                prev.end = item.end;
                prev.scores.extend(item.scores);
                continue;
            }
        }
        merged.push(item);
    }
    // ...and a part after the joining mark labelled "O" or another type is the name's too, unless
    // it is a capitalized word the model starts another entity with
    let starts: HashMap<usize, bool> = merged.iter().map(|i| (i.start, i.begins)).collect();
    let mut out_items: Vec<Item> = Vec::new();
    for mut item in merged {
        if out_items.last().is_some_and(|last| item.start < last.end) {
            continue;
        }
        while let Some(c) = joined_part_re().captures(&text[item.end..]) {
            let whole = c.get(0).expect("match");
            let part = c.get(1).expect("group");
            let mark = whole.as_str().chars().next().unwrap_or('-');
            if mark != '-' && CONTRACTIONS.contains(&gnc::casefold(part.as_str()).as_str()) {
                break;
            }
            let part_start = item.end + part.start();
            let upper = part.as_str().chars().next().is_some_and(char::is_uppercase);
            if starts.get(&part_start).copied().unwrap_or(false) && upper {
                break;
            }
            item.end += whole.end();
        }
        out_items.push(item);
    }
    out_items
        .into_iter()
        .filter(|i| {
            let score = i.scores.iter().sum::<f32>() / i.scores.len().max(1) as f32;
            LABEL_TYPES.contains(&i.label.as_str()) && score >= min_score
        })
        .map(|i| text[i.start..i.end].to_string())
        .collect()
}

// ---------------------------------------------------------------------------------------------
// The tagger
// ---------------------------------------------------------------------------------------------

pub struct NerTagger {
    wordpiece: WordPiece,
    labels: Vec<String>,
    outside: usize,
    /// One session per chapter checked at once (`Session::run` needs it to itself).
    sessions: Vec<Mutex<Session>>,
    next: AtomicUsize,
    attention_mask: bool,
    token_type_ids: bool,
    /// The first failure since the last [`NameTagger::take_error`] (logged by the caller).
    error: Mutex<Option<String>>,
    cache: EntityCache,
}

/// `NerTagger._cache`: the entities found in a text, by the text (the chapter check and the titles
/// ask for the same text more than once); cleared once it holds more than 64.
#[derive(Default)]
pub struct EntityCache {
    found: Mutex<HashMap<String, Vec<String>>>,
}

impl EntityCache {
    const LIMIT: usize = 64;

    pub fn get(&self, text: &str) -> Option<Vec<String>> {
        self.found.lock().ok()?.get(text).cloned()
    }

    pub fn put(&self, text: &str, entities: Vec<String>) {
        if let Ok(mut found) = self.found.lock() {
            if found.len() > Self::LIMIT {
                found.clear();
            }
            found.insert(text.to_string(), entities);
        }
    }

    pub fn len(&self) -> usize {
        self.found.lock().map(|f| f.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl NerTagger {
    /// Load the model in `folder` with `pool` sessions of `threads` intra-op threads each, on the CPU
    /// (as PySide6). ONNX Runtime must be loaded ([`crate::manga_deps::ensure_ort`]).
    pub fn load(model: &Path, threads: usize, pool: usize) -> Result<Self> {
        let folder = model.parent().ok_or_else(|| anyhow!("no model folder"))?;
        let wordpiece = WordPiece::from_vocab(&std::fs::read_to_string(folder.join("vocab.txt"))?)?;
        let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(folder.join("config.json"))?)?;
        let id2label = config.get("id2label").and_then(|v| v.as_object()).ok_or_else(|| anyhow!("config.json has no id2label"))?;
        let labels: Vec<String> = (0..id2label.len())
            .map(|i| id2label.get(&i.to_string()).and_then(|v| v.as_str()).map(String::from).ok_or_else(|| anyhow!("config.json id2label has no {i}")))
            .collect::<Result<_>>()?;
        let outside = labels.iter().position(|l| l == "O").ok_or_else(|| anyhow!("config.json has no O label"))?;
        let mut sessions = Vec::new();
        for _ in 0..pool.max(1) {
            let session = Session::builder()
                .map_err(|e| anyhow!("ONNX Runtime unavailable: {e}"))?
                .with_intra_threads(threads.max(1))
                .map_err(|e| anyhow!("ONNX Runtime thread setup failed: {e}"))?
                .commit_from_file(model)
                .map_err(|e| anyhow!("cannot load model {}: {e}", model.display()))?;
            sessions.push(Mutex::new(session));
        }
        let names: HashSet<String> = sessions[0]
            .lock()
            .map_err(|_| anyhow!("NER session poisoned"))?
            .inputs
            .iter()
            .map(|i| i.name.clone())
            .collect();
        Ok(Self {
            wordpiece,
            labels,
            outside,
            sessions,
            next: AtomicUsize::new(0),
            attention_mask: names.contains("attention_mask"),
            token_type_ids: names.contains("token_type_ids"),
            error: Mutex::new(None),
            cache: EntityCache::default(),
        })
    }

    fn run(&self, window: &Window) -> Result<Vec<(usize, f32)>> {
        let mut ids = vec![self.wordpiece.cls];
        let mut first_piece = Vec::with_capacity(window.len());
        for (_, _, pieces) in window {
            first_piece.push(ids.len());
            ids.extend_from_slice(pieces);
        }
        ids.push(self.wordpiece.sep);
        let n = ids.len();
        let shape = vec![1i64, n as i64];
        let tensor = |data: Vec<i64>| Tensor::from_array((shape.clone(), data)).map_err(|e| anyhow!("NER input: {e}"));
        let input_ids = tensor(ids)?;
        let slot = self.next.fetch_add(1, Ordering::Relaxed) % self.sessions.len();
        let mut session = self.sessions[slot].lock().map_err(|_| anyhow!("NER session poisoned"))?;
        let outputs = match (self.attention_mask, self.token_type_ids) {
            (true, true) => session.run(ort::inputs![
                "input_ids" => input_ids,
                "attention_mask" => tensor(vec![1; n])?,
                "token_type_ids" => tensor(vec![0; n])?
            ]),
            (true, false) => session.run(ort::inputs!["input_ids" => input_ids, "attention_mask" => tensor(vec![1; n])?]),
            (false, true) => session.run(ort::inputs!["input_ids" => input_ids, "token_type_ids" => tensor(vec![0; n])?]),
            (false, false) => session.run(ort::inputs!["input_ids" => input_ids]),
        }
        .map_err(|e| anyhow!("NER model failed: {e}"))?;
        let (out_shape, logits) = outputs[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("NER output: {e}"))?;
        let dims: Vec<i64> = out_shape.iter().copied().collect();
        let n_labels = dims.last().copied().unwrap_or(0).max(0) as usize;
        if n_labels != self.labels.len() || logits.len() < n * n_labels {
            return Err(anyhow!("unexpected NER output shape {dims:?}"));
        }
        Ok(word_labels(logits, n_labels, &first_piece, self.outside))
    }

    /// Named entities in `text`, adjacent B-/I- words of one name merged; only those whose words
    /// are part of a name with a mean probability of at least `min_score`.
    pub fn entities(&self, text: &str, min_score: f32) -> Result<Vec<String>> {
        if let Some(found) = self.cache.get(text) {
            return Ok(found);
        }
        let mut labelled = Vec::new();
        for window in windows(&self.wordpiece, text) {
            let labels = self.run(&window)?;
            labelled.push(
                window
                    .iter()
                    .zip(labels)
                    .map(|((s, e, _), (id, score))| (*s, *e, self.labels[id].clone(), score))
                    .collect(),
            );
        }
        let found = merge_entities(text, labelled, min_score);
        self.cache.put(text, found.clone());
        Ok(found)
    }
}

impl NameTagger for NerTagger {
    fn entity_texts(&self, text: &str) -> Vec<String> {
        self.try_entity_texts(text).unwrap_or_default()
    }

    fn try_entity_texts(&self, text: &str) -> Result<Vec<String>, String> {
        self.entities(text, 0.5).map_err(|e| {
            let message = e.to_string();
            tracing::warn!("Glossary name check: NER failed on a text: {message}");
            let mut slot = self.error.lock().unwrap_or_else(|p| p.into_inner());
            slot.get_or_insert_with(|| message.clone());
            message
        })
    }

    fn take_error(&self) -> Option<String> {
        self.error.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

// ---------------------------------------------------------------------------------------------
// resolve_ner
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct NerState {
    notes: HashSet<&'static str>,
    /// (threads, sessions) -> tagger
    taggers: HashMap<(usize, usize), Arc<NerTagger>>,
}

fn ner_state() -> &'static tokio::sync::Mutex<NerState> {
    static C: OnceLock<tokio::sync::Mutex<NerState>> = OnceLock::new();
    C.get_or_init(|| tokio::sync::Mutex::new(NerState::default()))
}

/// The NER tagger for `workers` chapters at once when it can run here (downloading ONNX Runtime and
/// the model on first use); `None` means no names are checked. Each reason is logged once per
/// process; a failed load is not tried again until a `retry` call.
pub async fn resolve_ner(
    data_dir: &Path,
    workers: usize,
    log: &(dyn Fn(String) + Sync),
    cancel: &CancellationToken,
    retry: bool,
) -> Option<Arc<NerTagger>> {
    // parallel chapters wait here for the first load instead of each starting the download
    let mut state = ner_state().lock().await;
    if crate::manga_deps::current_ort_asset().is_none() || data_dir.as_os_str().is_empty() {
        if state.notes.insert("unsupported") {
            log(NER_UNSUPPORTED_LOG.into());
        }
        return None;
    }
    if state.notes.contains("failed") && !retry {
        return None;
    }
    let workers = workers.max(1);
    let threads = gnc::ner_threads(workers, cores());
    if let Some(t) = state.taggers.get(&(threads, workers)) {
        return Some(t.clone());
    }
    let first = state.taggers.is_empty();
    let loaded: Result<Arc<NerTagger>> = async {
        ensure_runtime(data_dir, "the glossary name check", log, cancel).await?;
        let model = ensure_model(data_dir, log, cancel).await?;
        let tagger = tokio::task::spawn_blocking(move || NerTagger::load(&model, threads, workers))
            .await
            .map_err(|e| anyhow!("loading stopped: {e}"))??;
        Ok(Arc::new(tagger))
    }
    .await;
    match loaded {
        Ok(tagger) => {
            state.notes.remove("failed");
            state.taggers.insert((threads, workers), tagger.clone());
            if first {
                log("🧠 Glossary name check: named-entity model (NER) loaded".into());
            }
            Some(tagger)
        }
        Err(e) => {
            if cancel.is_cancelled() {
                return None; // the user stopped the download; a later run may download it
            }
            if !state.notes.contains("failed") {
                log(format!("⚠️ Glossary name check: skipped, the NER model could not be loaded ({e})"));
            }
            state.notes.insert("failed");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_words_split_like_bert() {
        let text = "Yoo So-jeong's 검, 你好\u{200b}x";
        let words: Vec<&str> = basic_words(text).into_iter().map(|(s, e)| &text[s..e]).collect();
        assert_eq!(words, vec!["Yoo", "So", "-", "jeong", "'", "s", "검", ",", "你", "好", "x"]);
    }

    #[test]
    fn wordpiece_takes_the_longest_pieces() {
        let wp = WordPiece::from_vocab("[PAD]\n[UNK]\n[CLS]\n[SEP]\nSo\n##je\n##ong\njeong\n").unwrap();
        assert_eq!(wp.pieces("Sojeong"), vec![4, 5, 6]);
        assert_eq!(wp.pieces("jeong"), vec![7]);
        assert_eq!(wp.pieces("Xyz"), vec![1]);
        assert_eq!(wp.pieces(&"a".repeat(101)), vec![1]);
    }

    #[test]
    fn labels_use_one_minus_outside() {
        // labels: O, B-PER; one word with logits favouring B-PER, one favouring O
        let logits = [0.0, 0.0, /* word 1 */ 0.0, 3.0, /* word 2 */ 3.0, 0.0];
        let labels = word_labels(&logits, 2, &[1, 2], 0);
        assert_eq!(labels[0].0, 1);
        assert!(labels[0].1 > 0.9);
        assert_eq!(labels[1].0, 0);
    }

    #[test]
    fn entities_merge_across_joining_marks() {
        let text = "Yoo So-jeong met Walter's friend.";
        let w = |s: &str, label: &str, score: f32| {
            let start = text.find(s).unwrap();
            (start, start + s.len(), label.to_string(), score)
        };
        // the model split "So-jeong": "jeong" labelled O; "Walter" B-PER
        let labelled = vec![vec![
            w("Yoo", "B-PER", 0.99),
            w("So", "I-PER", 0.9),
            (text.find('-').unwrap(), text.find('-').unwrap() + 1, "O".into(), 0.1),
            w("jeong", "O", 0.2),
            w("met", "O", 0.0),
            w("Walter", "B-PER", 0.95),
        ]];
        assert_eq!(merge_entities(text, labelled, 0.5), vec!["Yoo So-jeong".to_string(), "Walter".to_string()]);
    }

    #[test]
    fn layer_names_list_each_glossary_once() {
        let rows = vec![
            GlossaryRow { origin: String::new(), ..Default::default() },
            GlossaryRow { origin: gnc::LAYER_GLOBAL.into(), ..Default::default() },
            GlossaryRow { origin: String::new(), ..Default::default() },
        ];
        assert_eq!(layer_names(&rows), "Book glossary + Global Glossary");
    }

    #[test]
    fn ner_status_states_and_texts() {
        assert_eq!(ner_state_of(false, true, true), NER_UNSUPPORTED);
        assert_eq!(ner_state_of(true, false, false), NER_NO_RUNTIME);
        assert_eq!(ner_state_of(true, true, false), NER_NO_MODEL);
        assert_eq!(ner_state_of(true, true, true), NER_READY);
        assert_eq!(ner_status_text(NER_READY), "NER installed");
        assert_eq!(ner_status_text(NER_NO_MODEL), "NER model not installed");
        assert_eq!(ner_status_text(NER_NO_RUNTIME), "NER not installed: ONNX Runtime missing");
        assert_eq!(ner_status_text(NER_UNSUPPORTED), "NER not available in this build");
        assert_eq!(
            no_ner_text(ner_status_text(NER_UNSUPPORTED)),
            "No names were checked: the named-entity model (NER) cannot run here (NER not available in this build)."
        );
    }

    #[test]
    fn ner_status_lists_runtime_and_model_never_pytorch() {
        let dir = tempfile::tempdir().unwrap();
        let st = ner_status(dir.path());
        assert!(st.items.iter().all(|i| !i.name.to_lowercase().contains("torch")), "{:?}", st.items);
        let model = st.items.iter().find(|i| i.id == "ner_model").unwrap();
        assert!(!model.installed);
        assert_eq!(model.download_bytes, NER_FILES.iter().map(|f| f.3).sum::<u64>());
        if crate::manga_deps::current_ort_asset().is_some() {
            assert_eq!(st.state, NER_NO_RUNTIME);
            assert_eq!(st.text, "NER not installed: ONNX Runtime missing");
            assert!(st.items.iter().any(|i| i.id == "onnxruntime" && !i.installed && i.download_bytes > 0));
            assert_eq!(st.download_bytes, st.items.iter().map(|i| i.download_bytes).sum::<u64>());
        } else {
            assert_eq!(st.state, NER_UNSUPPORTED);
        }
        // the model files in place: nothing left to download for it
        for (_, local, _, size) in NER_FILES {
            let path = ner_dir(dir.path()).join(local);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::File::create(&path).unwrap().set_len(size).unwrap();
        }
        let st = ner_status(dir.path());
        let model = st.items.iter().find(|i| i.id == "ner_model").unwrap();
        assert!(model.installed && model.download_bytes == 0);
    }

    struct FakeTagger(Vec<&'static str>);
    impl NameTagger for FakeTagger {
        fn entity_texts(&self, text: &str) -> Vec<String> {
            self.0.iter().filter(|n| text.contains(**n)).map(|n| n.to_string()).collect()
        }
    }

    fn walter_book() -> (tempfile::TempDir, Vec<(String, PathBuf)>, gnc::NameEntries) {
        let dir = tempfile::tempdir().unwrap();
        let ch = dir.path().join("response_001.html");
        std::fs::write(&ch, "<p>Walter Argent drew the blade.</p>").unwrap();
        let clean = dir.path().join("response_002.html");
        std::fs::write(&clean, "<p>Valter Argent slept.</p>").unwrap();
        let rows = vec![GlossaryRow {
            raw: "발터 아르겐트".into(),
            translated: "Valter Argent".into(),
            entry_type: "character".into(),
            origin: String::new(),
        }];
        let entries = gnc::build_entries(&rows, &gnc::NameCheckScope::default());
        let chapters = vec![("발터 아르겐트".to_string(), ch), ("발터 아르겐트".to_string(), clean)];
        (dir, chapters, entries)
    }

    #[test]
    fn folder_review_reports_only_in_review_mode() {
        let (dir, chapters, entries) = walter_book();
        let tagger = FakeTagger(vec!["Walter Argent", "Valter Argent"]);
        let ticks = Mutex::new(Vec::new());
        let review = review_folder(dir.path(), &chapters, &entries, Some(&tagger), "review", 2, &|| false, &|d, t| {
            ticks.lock().unwrap().push((d, t))
        });
        assert_eq!(review["mode"], "review");
        let files = review["files"].as_array().unwrap();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0]["file"], "response_001.html");
        let f = &files[0]["findings"][0];
        assert_eq!((f["expected"].as_str(), f["status"].as_str()), (Some("Valter Argent"), Some(gnc::STATUS_REVIEW)));
        assert_eq!(f["variants"], serde_json::json!(["Walter Argent"]));
        assert_eq!(f["fixable"], true);
        assert!(f["snippets"][0][1] == "Walter Argent");
        assert!(std::fs::read_to_string(&chapters[0].1).unwrap().contains("Walter"));
        assert!(Path::new(review["report"].as_str().unwrap()).is_file());
        assert_eq!(ticks.lock().unwrap().last(), Some(&(2, 2)));
        assert_eq!(review["stopped"], false);

        // "Apply checked" on the saved review: backup, fix, marked fixed
        save_review(dir.path(), &review);
        let mut item = f.clone();
        item["file"] = "response_001.html".into();
        let done = apply_checked(dir.path(), &[item]).unwrap();
        assert_eq!(done["changed"][0]["replaced"], 1);
        assert_eq!(std::fs::read_to_string(&chapters[0].1).unwrap(), "<p>Valter Argent drew the blade.</p>");
        let backup = dir.path().join(gnc::BACKUP_DIR).join("response_001.html");
        assert_eq!(std::fs::read_to_string(backup).unwrap(), "<p>Walter Argent drew the blade.</p>");
        let saved = load_review(dir.path()).unwrap();
        assert_eq!(saved["files"][0]["findings"][0]["status"], gnc::STATUS_FIXED_REVIEWED);
        // a path outside the folder is never touched
        let outside = serde_json::json!({ "file": "../x.html", "raw": "a", "expected": "B", "variants": ["C"] });
        assert!(apply_checked(dir.path(), &[outside]).unwrap()["changed"].as_array().unwrap().is_empty());
    }

    #[test]
    fn folder_review_never_fixes_on_its_own_and_checks_nothing_without_ner() {
        let (dir, chapters, entries) = walter_book();
        let none = review_folder(dir.path(), &chapters, &entries, None, "auto", 1, &|| false, &|_, _| {});
        assert!(none["files"].as_array().unwrap().is_empty());
        assert!(std::fs::read_to_string(&chapters[0].1).unwrap().contains("Walter"));

        // Auto-fix mode too: only listed, the file waits for "Apply checked"
        let tagger = FakeTagger(vec!["Walter Argent"]);
        let review = review_folder(dir.path(), &chapters, &entries, Some(&tagger), "auto", 1, &|| false, &|_, _| {});
        assert_eq!(review["mode"], "auto");
        assert_eq!(review["files"][0]["findings"][0]["status"], gnc::STATUS_REVIEW);
        assert_eq!(std::fs::read_to_string(&chapters[0].1).unwrap(), "<p>Walter Argent drew the blade.</p>");
        assert!(!dir.path().join(gnc::BACKUP_DIR).exists());
    }

    #[test]
    fn a_stopped_folder_review_keeps_what_it_found_and_says_so() {
        let (dir, mut chapters, entries) = walter_book();
        let third = dir.path().join("response_003.html");
        std::fs::write(&third, "<p>Walter Argent left.</p>").unwrap();
        chapters.push(("발터 아르겐트".to_string(), third));
        std::fs::write(
            dir.path().join(gnc::HEADERS_FILE),
            "Chapter 1:\n  Original: 발터 아르겐트\n  Translated: Walter Argent\n",
        )
        .unwrap();
        let tagger = FakeTagger(vec!["Walter Argent", "Valter Argent"]);
        // Stop is clicked while the first chapter is checked
        let clicked = std::sync::atomic::AtomicBool::new(false);
        let review = review_folder(
            dir.path(),
            &chapters,
            &entries,
            Some(&tagger),
            "review",
            1,
            &|| clicked.load(Ordering::SeqCst),
            &|_, _| clicked.store(true, Ordering::SeqCst),
        );
        assert_eq!(review["stopped"], true);
        let files: Vec<&str> = review["files"].as_array().unwrap().iter().filter_map(|f| f["file"].as_str()).collect();
        assert_eq!(files, vec!["response_001.html"]);
        // the dialog reads the saved review
        save_review(dir.path(), &review);
        assert_eq!(load_review(dir.path()).unwrap()["stopped"], true);
    }

    #[test]
    fn preview_shows_the_translation_and_the_source_chapter() {
        let (dir, _, _) = walter_book();
        let item = serde_json::json!({
            "file": "response_001.html", "raw": "발터 아르겐트", "expected": "Valter Argent", "variants": ["Walter Argent"],
        });
        let p = preview(dir.path(), &item, "그때 발터 아르겐트가 검을 뽑았다.").unwrap();
        assert_eq!(p["translation"], serde_json::json!([["", "Walter Argent", " drew the blade."]]));
        assert_eq!(p["source"], serde_json::json!([["그때 ", "발터 아르겐트", "가 검을 뽑았다."]]));
        // a title file has no source section
        std::fs::write(dir.path().join(gnc::HEADERS_FILE), "Chapter 1:\n  Translated: Walter Argent's Oath\n").unwrap();
        let mut title = item.clone();
        title["file"] = gnc::HEADERS_FILE.into();
        let p = preview(dir.path(), &title, "").unwrap();
        assert!(p["source"].is_null());
        assert_eq!(p["translation"][0][1], "Walter Argent");
        // never a file outside the folder
        let mut outside = item.clone();
        outside["file"] = "../x.html".into();
        assert!(preview(dir.path(), &outside, "").is_err());
    }

    #[tokio::test]
    async fn resolve_ner_logs_one_line_when_it_cannot_load() {
        let dir = tempfile::tempdir().unwrap();
        let lines = std::sync::Mutex::new(Vec::<String>::new());
        let log = |l: String| lines.lock().unwrap().push(l);
        let cancel = CancellationToken::new();
        cancel.cancel(); // no download: the load fails at once
        assert!(resolve_ner(dir.path(), 1, &log, &cancel, false).await.is_none());
        let got = lines.lock().unwrap().clone();
        assert!(got.iter().all(|l| !l.contains("heuristic")), "{got:?}");
    }

    #[test]
    fn size_format_matches_pyside() {
        assert_eq!(format_size(108_952_255), "103.9 MB");
        assert_eq!(format_size(999), "999 B");
    }
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use glossarion_core::db::Db;
    use glossarion_core::glossary::NewGlossaryTerm;
    use glossarion_core::unified_glossary as ug;
    use serde_json::json;

    #[test]
    fn rows_include_the_unified_glossary_when_it_is_enabled() {
        let tmp = tempfile::tempdir().unwrap();
        let db = Db::open_in_memory().unwrap();
        let store = GlossaryStore::new(db.clone());
        let cfg = ConfigStore::new(db);
        let set = |v: serde_json::Value| cfg.patch(v.as_object().unwrap()).unwrap();
        set(json!({
            "output_directory": tmp.path().to_string_lossy(),
            "enable_unified_glossary": true,
            "unified_glossary_source_language": "korean",
            "output_language": "English",
        }));
        store
            .add(
                "gnc_book",
                &NewGlossaryTerm {
                    source: "발터".into(),
                    translation: "Valter".into(),
                    category: "character".into(),
                    gender: String::new(),
                    aliases: vec![],
                    note: String::new(),
                    auto_inject: true,
                    extra: Default::default(),
                },
            )
            .unwrap();
        let shared = glossarion_core::glossary_files::shared_glossary_dir(&cfg).unwrap();
        let csv = ug::unified_paths(&shared, &ug::describe_folder_key(&cfg)).2;
        std::fs::create_dir_all(csv.parent().unwrap()).unwrap();
        std::fs::write(&csv, "type,raw_name,translated_name\ncharacter,발터,Walter\ncharacter,린,Rin\n").unwrap();

        let rows = glossary_rows(&store, &cfg, "gnc_book");
        let got: Vec<(&str, &str, &str)> =
            rows.iter().map(|r| (r.raw.as_str(), r.translated.as_str(), r.origin.as_str())).collect();
        // the book's raw name wins; the unified file adds what the book does not have
        assert_eq!(got, vec![("발터", "Valter", ""), ("린", "Rin", gnc::LAYER_UNIFIED)]);
        assert_eq!(layer_names(&rows), "Book glossary + Unified Glossary");

        set(json!({"enable_unified_glossary": false}));
        assert_eq!(glossary_rows(&store, &cfg, "gnc_book").len(), 1);
    }

    #[test]
    fn auto_workers_read_the_qa_scanner_budget() {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        cfg.patch(json!({"qa_scanner_config": {"max_workers": 3}}).as_object().unwrap()).unwrap();
        if std::env::var("AI_HUNTER_MAX_WORKERS").is_err() {
            assert_eq!(scan_max_workers(&cfg), 3);
        }
    }

    #[test]
    fn entity_cache_keeps_texts_until_it_holds_more_than_64() {
        let cache = EntityCache::default();
        assert!(cache.get("a").is_none());
        for i in 0..65 {
            cache.put(&format!("text {i}"), vec![format!("Name{i}")]);
        }
        assert_eq!(cache.len(), 65);
        assert_eq!(cache.get("text 3"), Some(vec!["Name3".to_string()]));
        cache.put("one more", vec![]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get("one more"), Some(vec![]));
    }
}
