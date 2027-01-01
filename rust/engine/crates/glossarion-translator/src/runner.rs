use crate::chunker::count_tokens;
use crate::dispatch::{
    build_context_rotators, dispatch_completion, is_fatal_auth_error, is_truncated_finish_reason,
    resolve_api_key_for_provider, resolve_thinking_params, DispatchContext,
};
use crate::eta::EtaEstimator;
use crate::events::EventBus;
use crate::glossary_engine::{
    build_single_pass_system_prompt, harvest_and_sync_glossary, run_auto_glossary_extraction,
    run_glossary_extraction, run_glossary_refinement, split_single_pass_response,
};
use crate::refinement::run_multipass_refinement;
use anyhow::{anyhow, Result};
use chrono::Utc;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::{BookRecord, Db};
use glossarion_core::epub::{compute_content_hash, read_epub_chapter_html};
use glossarion_core::relations_view::RequestChapter;
use glossarion_core::glossary::GlossaryStore;
use glossarion_core::glossary_request::GlossaryRequest;
use glossarion_core::progress::{compute_budget_fingerprint, wrap_chunk_html, ProgressStore};
use glossarion_providers::{
    ChatMessage, CompletionRequest, KeyContext, ProviderRegistry,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::{oneshot, Semaphore};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Crash-safe atomic file write: writes to a sibling `.tmp.<pid>` file then renames into place.
pub(crate) fn atomic_write(path: &Path, content: impl AsRef<[u8]>) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".into());
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    std::fs::write(&tmp, content.as_ref())?;
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        std::fs::write(path, content.as_ref())?;
    }
    Ok(())
}

/// Parse a 1-based chapter range filter like `"1-20"`, `"5, 8-12, 25"`, `"15-"`, or `"-10"`.
pub fn parse_chapter_range(spec: &str) -> Option<Vec<(usize, usize)>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut ranges = Vec::new();
    for part in trimmed.split([',', ';']) {
        let token = part.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((a, b)) = token.split_once('-') {
            let start = a.trim().parse::<usize>().ok().unwrap_or(1).max(1);
            let end = b.trim().parse::<usize>().ok().unwrap_or(usize::MAX);
            if start <= end {
                ranges.push((start, end));
            }
        } else if let Ok(n) = token.parse::<usize>() {
            if n >= 1 {
                ranges.push((n, n));
            }
        }
    }
    if ranges.is_empty() {
        None
    } else {
        Some(ranges)
    }
}

pub fn chapter_in_ranges(one_based_index: usize, ranges: &[(usize, usize)]) -> bool {
    ranges
        .iter()
        .any(|&(s, e)| one_based_index >= s && one_based_index <= e)
}

/// The chapter numbers of a book's run (`chapter_numbers.rs`): file-name numbering with the offset
/// and 0-based detection, and the number each chapter range is matched against.
pub(crate) fn book_chapter_numbers(
    cfg: &ConfigStore,
    book: &BookRecord,
    chapters: &[glossarion_core::progress::ChapterProgress],
) -> crate::chapter_numbers::BookChapterNumbers {
    let source = PathBuf::from(&book.source_path);
    crate::chapter_numbers::number_book_chapters(cfg, chapters, book_is_epub(&book.source_path), |c| {
        read_chapter_source(&source, &c.source_href).unwrap_or_default()
    })
}

/// The chapter a request is for, as the Relations & Gender Tracker is asked about it.
fn request_chapter(number: i64, source_href: &str) -> RequestChapter {
    RequestChapter { num: Some(number as f64), file: crate::chapter_numbers::base_name(source_href), ..Default::default() }
}

/// `_single_pass_chapter_refs`: where Single Pass files a chapter's answer. In an EPUB that is its
/// place in the spine; elsewhere its chapter number.
fn single_pass_place(
    book: &BookRecord,
    ch: &glossarion_core::progress::ChapterProgress,
    number: i64,
) -> crate::glossary_engine::ChapterPlace {
    let num = if book_is_epub(&book.source_path) { ch.spine_index.max(0) + 1 } else { number };
    crate::glossary_engine::ChapterPlace { index: num - 1, num, file: crate::chapter_numbers::base_name(&ch.source_href) }
}

fn book_is_epub(source_path: &str) -> bool {
    Path::new(source_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("epub"))
        .unwrap_or(false)
}

fn format_eta_brief(secs: f64) -> String {
    let s = secs.round() as u64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {}s", s / 60, s % 60)
    } else {
        format!("{}h {}m", s / 3600, (s % 3600) / 60)
    }
}

fn extract_live_heading(html: &str) -> Option<String> {
    let lc = html.to_ascii_lowercase();
    for tag in ["h1", "h2", "h3", "title"] {
        let open = format!("<{tag}");
        if let Some(start) = lc.find(&open) {
            if let Some(gt) = lc[start..].find('>') {
                let inner_start = start + gt + 1;
                let close = format!("</{tag}>");
                if let Some(end) = lc[inner_start..].find(&close) {
                    let raw = &html[inner_start..inner_start + end];
                    let mut out = String::with_capacity(raw.len());
                    let mut in_tag = false;
                    for c in raw.chars() {
                        match c {
                            '<' => in_tag = true,
                            '>' => in_tag = false,
                            _ if !in_tag => out.push(c),
                            _ => {}
                        }
                    }
                    let cleaned = out.split_whitespace().collect::<Vec<_>>().join(" ");
                    if !cleaned.is_empty() && cleaned.chars().count() <= 140 {
                        return Some(cleaned);
                    }
                }
            }
        }
    }
    None
}

/// MD / TXT sidecars of one saved chapter ("Output MD" / "Output TXT": `output_md`, `output_txt`).
fn write_chapter_sidecars(cfg: &ConfigStore, output_folder: &str, output_file: &str, html: &str) {
    let do_md = cfg.get_bool_any(&["output_md"], false);
    let do_txt = cfg.get_bool_any(&["output_txt"], false);
    if do_md || do_txt {
        if let Err(e) = glossarion_core::sidecar::write_sidecars(Path::new(output_folder), output_file, html, do_md, do_txt) {
            tracing::warn!("MD/TXT sidecars of {output_file} failed: {e}");
        }
    }
}

/// A page PySide6 copies instead of translating: `image_only` (cover / picture pages) or `empty`
/// (blank and, with smart filtering while merging, near-empty pages).
fn non_text_kind(raw_html: &str, extraction: &crate::extraction::ExtractionSettings) -> Option<&'static str> {
    glossarion_qa::classify_non_text_html(raw_html).or_else(|| extraction.skips_as_empty(raw_html).then_some("empty"))
}

/// The progress status and model of a copied page, as PySide6 records them: an empty page is
/// `completed_empty` with no model; an image-only page is `completed` with `COPIED`, or with the
/// model that translated its <title> / pictures.
fn copied_chapter_status<'a>(kind: &str, worked_model: Option<&'a str>) -> (&'static str, &'a str) {
    if kind == "empty" {
        ("completed_empty", "")
    } else {
        ("completed", worked_model.unwrap_or(glossarion_core::progress::COPIED_MODEL))
    }
}

fn read_chapter_source(source_path: &Path, source_href: &str) -> Result<String> {
    let direct = Path::new(source_href);
    if direct.is_file() {
        return Ok(std::fs::read_to_string(direct)?);
    }
    read_epub_chapter_html(source_path, source_href)
}

fn build_qa_options(
    cfg: &ConfigStore,
    mode: glossarion_qa::QaScanMode,
) -> glossarion_qa::QaScanOptions {
    let min_dup = cfg
        .get_u64_any(
            &[
                "qa_scanner_settings.min_duplicate_word_count",
                "qa_min_duplicate_words",
            ],
            500,
        )
        .max(50) as usize;
    let dup_thresh = cfg.get_f64_any(
        &[
            "qa_scanner_settings.duplicate_overlap_threshold",
            "qa_duplicate_threshold",
        ],
        0.78,
    );
    let max_foreign = cfg
        .get_u64_any(
            &[
                "qa_scanner_settings.foreign_char_threshold",
                "qa_max_foreign_chars",
            ],
            0,
        ) as usize;
    let strict_terms = cfg.get_bool_any(
        &["qa_scanner_settings.strict_terms", "qa_strict_terms"],
        false,
    );
    let lookup = |k: &str| cfg.get(k).ok().flatten();
    glossarion_qa::QaScanOptions {
        mode,
        min_duplicate_words: min_dup,
        duplicate_overlap_threshold: dup_thresh,
        max_foreign_chars: max_foreign,
        strict_terms,
        quick_sample_size: cfg
            .get("qa_scanner_settings.quick_scan_sample_size")
            .ok()
            .flatten()
            .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)))
            .unwrap_or(1000),
        ai_hunter: glossarion_qa::hunter::AiHunterConfig::from_lookup(&lookup),
        custom: glossarion_qa::hunter::CustomModeSettings::from_lookup(&lookup),
        checks: Some(qa_check_settings(cfg)),
        cache: glossarion_qa::cache::CacheConfig::from_lookup(&lookup),
        file_checks: glossarion_qa::file_checks::QaCheckSettings::from_lookup(&lookup),
        // detect_ai_artifacts runs the thinking-preamble check only inside the AI artifacts check
        thinking_preamble: (cfg.get_bool_any(&["qa_scanner_settings.check_ai_artifacts"], false)
            && cfg.get_bool_any(&["qa_scanner_settings.check_ai_thinking_preamble"], false))
            .then(|| glossarion_qa::ThinkingPreambleCheck {
                // A list, or one phrase per line, as the QA Scanner accepts.
                patterns: match cfg
                    .get("qa_scanner_settings.ai_thinking_preamble_patterns")
                    .ok()
                    .flatten()
                {
                    Some(serde_json::Value::Array(items)) => items
                        .iter()
                        .filter_map(|v| v.as_str().map(str::to_string))
                        .collect(),
                    Some(serde_json::Value::String(s)) => s.lines().map(str::to_string).collect(),
                    _ => glossarion_qa::DEFAULT_THINKING_PREAMBLE_PATTERNS
                        .iter()
                        .map(|s| s.to_string())
                        .collect(),
                },
                are_regex: cfg.get_bool_any(
                    &["qa_scanner_settings.ai_thinking_preamble_patterns_are_regex"],
                    false,
                ),
                sample_size: cfg
                    .get_u64_any(&["qa_scanner_settings.ai_thinking_preamble_sample_size"], 500)
                    .max(1) as usize,
            }),
    }
}

/// The QA scanner's toggled checks from the settings, with the refusal patterns the AI artifact
/// check uses (`refusal_patterns`, else the built-in list; `refusal_pattern_length_limit`).
pub fn qa_check_settings(cfg: &ConfigStore) -> glossarion_qa::checks::QaCheckSettings {
    let lookup = |k: &str| cfg.get(k).ok().flatten();
    let mut s = glossarion_qa::checks::QaCheckSettings::from_lookup(&lookup);
    let custom: Vec<String> = cfg
        .get("refusal_patterns")
        .ok()
        .flatten()
        .and_then(|v| v.as_array().cloned())
        .map(|a| a.into_iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    s.refusal_patterns = if custom.is_empty() {
        glossarion_providers::stream_guards::DEFAULT_REFUSAL_PATTERNS
            .iter()
            .map(|p| p.to_string())
            .collect()
    } else {
        custom
    };
    s.refusal_length_limit = cfg.get_u64_any(&["refusal_pattern_length_limit"], 900) as usize;
    s
}

/// The AI truncation detector's own API Key and Endpoint URL (`ai_truncation_api_key`,
/// `ai_truncation_endpoint_url`). Like Python, they replace the main key and the OpenAI-compatible
/// base URL; a key pool (AI truncation, QA scan or multi-key) keeps its own keys.
fn apply_ai_truncation_api_overrides(cfg: &ConfigStore, rotators: &mut crate::dispatch::ContextRotators) {
    if rotators.primary_pool_name != "main" {
        return;
    }
    let key = cfg
        .get_str("qa_scanner_settings.ai_truncation_api_key")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let url = cfg
        .get_str("qa_scanner_settings.ai_truncation_endpoint_url")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if key.is_empty() && url.is_empty() {
        return;
    }
    if let Some(mut entry) = rotators.primary.next_available() {
        if !key.is_empty() {
            entry.api_key = key;
            entry.keyless = false;
        }
        if !url.is_empty() {
            entry.custom_endpoint = url;
        }
        rotators.primary = glossarion_providers::keys::KeyRotator::new(vec![entry]);
    }
}

/// `qa_scanner_settings.auto_save_report`: write qa_report.json / qa_report.html after a scan.
fn qa_auto_save_report(cfg: &ConfigStore) -> bool {
    cfg.get_bool_any(&["qa_scanner_settings.auto_save_report"], true)
}

/// The QA Scanner's name check (`warn_name_mismatch`): with the word-count check on, warn when the
/// source file name and the output folder name do not look like the same book (output suffixes,
/// including `custom_output_suffixes`, are ignored).
fn warn_qa_name_mismatch(
    eng: &JobEngine,
    job_id: &str,
    book: &BookRecord,
    checks: &glossarion_qa::file_checks::QaCheckSettings,
) {
    let source_name = Path::new(&book.source_path)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let folder_name = Path::new(&book.output_folder)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if source_name.is_empty() || folder_name.is_empty() {
        return;
    }
    if !glossarion_qa::file_checks::source_folder_names_match(&source_name, &folder_name, &checks.custom_output_suffixes) {
        eng.bus.log_stage(
            job_id,
            &book.id,
            "qa",
            "warn",
            "qa_name_mismatch",
            format!(
                "⚠️ The source file '{source_name}' and the output folder '{folder_name}' may not be the same book; word counts are compared against this source."
            ),
            None,
        );
    }
}

/// `scan_summary.txt` of the "summary" report format.
fn qa_summary_text(report: &glossarion_qa::QaScanReport) -> String {
    let mut types: Vec<(&String, &usize)> = report.issue_counts.iter().collect();
    types.sort_by(|a, b| b.1.cmp(a.1));
    let mut out = String::from("QA Scan Summary\n===============\n\n");
    out.push_str(&format!("Total files scanned: {}\n", report.total_chapters));
    out.push_str(&format!("Files with issues: {}\n\n", report.flagged_count));
    out.push_str("Issues by type:\n");
    for (kind, count) in types {
        out.push_str(&format!("  - {kind}: {count}\n"));
    }
    out
}

/// The extra reports of the "verbose" format: JSON with a 1000-character text sample per
/// chapter, and `detailed_report.txt`.
fn qa_verbose_reports(
    report: &glossarion_qa::QaScanReport,
    inputs: &[glossarion_qa::ChapterScanInput],
) -> (String, String) {
    let mut rows = Vec::new();
    let mut text = format!("DETAILED QA SCAN REPORT\n{}\n\n", "=".repeat(80));
    for rep in &report.chapters {
        let raw = inputs
            .iter()
            .find(|c| c.id == rep.id)
            .map(|c| glossarion_qa::file_checks::raw_text(&c.translated_html))
            .unwrap_or_default();
        let sample: String = raw.chars().take(1000).collect();
        let preview: String = raw.chars().take(200).collect();
        rows.push(serde_json::json!({
            "id": rep.id,
            "title": rep.title,
            "output_file": rep.output_file,
            "qa_failed": rep.qa_failed,
            "issues": rep.issues,
            "issue_classes": rep.issue_classes,
            "text_sample": sample,
        }));
        text.push_str(&format!("File: {}\n", rep.output_file));
        text.push_str(&format!("Chapter: {}\n", rep.title));
        text.push_str(&format!("Issues: {}\n", rep.issues.len()));
        for issue in &rep.issues {
            text.push_str(&format!("  - {issue}\n"));
        }
        text.push_str(&format!("Preview: {preview}...\n"));
        text.push_str(&format!("{}\n\n", "-".repeat(80)));
    }
    (serde_json::to_string_pretty(&rows).unwrap_or_default(), text)
}

#[derive(Default)]
struct ContextState {
    history: VecDeque<(String, String)>,
    rolling_summary: String,
    chapters_since_summary: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PipelineOptions {
    /// `"auto"` (follows settings), `"translate_only"`, `"retranslate"`
    #[serde(default)]
    pub mode: String,
    #[serde(default)]
    pub chapter_keys: Option<Vec<String>>,
    #[serde(default)]
    pub multipass_mode: Option<String>,
    #[serde(default)]
    pub skip_glossary_extract: bool,
    #[serde(default)]
    pub skip_multipass: bool,
    #[serde(default)]
    pub auto_compile: Option<bool>,
    #[serde(default)]
    pub force_refine: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct JobProgress {
    pub completed: usize,
    pub total: usize,
    pub failed: usize,
    pub percent: f64,
    pub eta_seconds: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobInfo {
    pub id: String,
    pub kind: String,
    pub state: String,
    pub phase: String,
    pub inputs: Vec<String>,
    pub progress: JobProgress,
    pub started: f64,
    pub finished: Option<f64>,
    pub error: Option<String>,
    pub outputs: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSnapshot {
    pub current: Option<JobInfo>,
    pub queue: Vec<JobInfo>,
    pub history: Vec<JobInfo>,
}

/// The AI truncation checker's model, keys and request values (the AI image review uses them too).
struct AiCheckerSetup {
    model_spec: String,
    rotators: crate::dispatch::ContextRotators,
    temperature: f64,
    max_tokens: u64,
    reasoning_effort: Option<String>,
    thinking_budget: Option<u32>,
}

/// What a character card's own job does (Interactive Images).
enum CardWork {
    /// Add additional art (`sheet` None) or Regenerate sheet (from...) of one card.
    Sheets { name: String, sheet: Option<(String, Option<String>)> },
    /// Generate profile / Generate art / Add additional art of one or several (the selected) cards.
    /// `versions` above 1 with Generate art: that many new versions of each card's art (Regenerate art ▾).
    /// `names` None: Generate references, what the characters still lack.
    References { names: Option<Vec<String>>, step: crate::interactive_images::CardStep, versions: usize },
    /// ✨ Expand Art style reference: `count` new pictures in the selected art style.
    ExpandStyle { count: usize },
    /// 📋 Create Reference sheet of the character in your own picture.
    CreateSheet { picture: PathBuf },
    /// 📋 Create reference sheet… of one card's own pictures (each with the part to send): the sheets replace them.
    CardSheets { name: String, pictures: Vec<(String, Option<crate::interactive_images::CropBox>)> },
    /// 🔄 Regenerate image of one chapter picture (the gallery's viewer).
    Picture { file: String },
    /// 🛠 Fix this image… of one chapter picture with the Fix window's text.
    Fix { file: String, prompt: String },
    /// 🛠 Fix selected (`prompt`) / 🔄 Regenerate selected of several chapter pictures, in parallel.
    Redraw { files: Vec<String>, prompt: Option<String> },
}

/// Where the answer to the question of a waiting run goes ([`JobEngine::ask_question`]).
pub(crate) type AnswerSlot = Arc<Mutex<Option<oneshot::Sender<Value>>>>;

struct ActiveRun {
    info: JobInfo,
    cancel: CancellationToken,
    soft_stop: Arc<AtomicBool>,
    answer_tx: AnswerSlot,
}

#[derive(Clone)]
pub struct JobEngine {
    pub(crate) db: Db,
    pub(crate) config: ConfigStore,
    pub(crate) glossary: GlossaryStore,
    pub(crate) progress: ProgressStore,
    pub(crate) providers: Arc<Mutex<ProviderRegistry>>,
    pub(crate) bus: EventBus,
    state: Arc<Mutex<(Option<ActiveRun>, Vec<JobInfo>)>>,
    /// App data folder; the local manga models and fonts live under it. Empty when not set.
    pub(crate) data_dir: Arc<PathBuf>,
    /// The chapter last sent for translation, with its job and book (PySide6 `CURRENT_CHAPTER_FILE`).
    last_translated: Arc<Mutex<Option<(String, String, RequestChapter)>>>,
}

impl JobEngine {
    pub fn new(
        db: Db,
        config: ConfigStore,
        glossary: GlossaryStore,
        progress: ProgressStore,
        providers: Arc<Mutex<ProviderRegistry>>,
        bus: EventBus,
    ) -> Self {
        Self {
            db,
            config,
            glossary,
            progress,
            providers,
            bus,
            state: Arc::new(Mutex::new((None, Vec::new()))),
            data_dir: Arc::new(PathBuf::new()),
            last_translated: Default::default(),
        }
    }

    /// Tell the engine where the app data folder is (local manga models, fonts).
    pub fn with_data_dir(mut self, data_dir: PathBuf) -> Self {
        self.data_dir = Arc::new(data_dir);
        self
    }

    pub fn snapshot(&self) -> JobSnapshot {
        let guard = self.state.lock().unwrap();
        JobSnapshot {
            current: guard.0.as_ref().map(|r| r.info.clone()),
            queue: Vec::new(),
            history: guard.1.clone(),
        }
    }

    /// Answer an interactive job prompt: true / false for the Glossary Review Gate, an object for the questions about
    /// videos (null: closed).
    pub fn answer_question(&self, job_id: &str, answer: Value) -> Result<bool> {
        let goes_on = !matches!(answer, Value::Null | Value::Bool(false));
        let tx_opt = {
            let mut guard = self.state.lock().unwrap();
            let Some(run) = guard.0.as_mut() else {
                return Ok(false);
            };
            if !job_id.is_empty() && run.info.id != job_id {
                return Ok(false);
            }
            run.info.question = None;
            run.info.state = if goes_on { "running" } else { "stopping" }.into();
            let info = run.info.clone();
            let tx = run.answer_tx.lock().ok().and_then(|mut g| g.take());
            self.bus.publish(
                "state",
                &info.id,
                json!({ "state": info.state, "job": info }),
            );
            tx
        };
        if let Some(tx) = tx_opt {
            let _ = tx.send(answer);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub fn stop_current(&self, force: bool) -> Option<JobInfo> {
        let mut guard = self.state.lock().unwrap();
        if let Some(run) = guard.0.as_mut() {
            let already_stopping = run.soft_stop.swap(true, Ordering::SeqCst);
            run.info.state = "stopping".into();
            // Unblock any pending review gate immediately on stop
            if let Ok(mut ans) = run.answer_tx.lock() {
                if let Some(tx) = ans.take() {
                    let _ = tx.send(Value::Null);
                }
            }
            if force || already_stopping {
                run.cancel.cancel();
                self.bus.log_stage(
                    &run.info.id,
                    "",
                    "control",
                    "warn",
                    "force_stop",
                    "🛑 Force stop — cancelling in-flight requests and restoring interrupted chapter snapshots…",
                    None,
                );
            } else {
                self.bus.log_stage(
                    &run.info.id,
                    "",
                    "control",
                    "warn",
                    "graceful_stop",
                    "🛑 Graceful stop requested — letting active work finish cleanly (click Stop again to force)…",
                    None,
                );
            }
            let info = run.info.clone();
            self.bus.publish(
                "state",
                &info.id,
                json!({ "state": "stopping", "job": info }),
            );
            return Some(info);
        }
        None
    }

    /// Before translation, glossary extraction and compile: has the source EPUB been replaced since
    /// the book was imported (`source_check`, PySide6's source fingerprint)? When it has, the chapter
    /// rows follow the new spine and the pictures translated pages link to are kept. Logged; a
    /// failure is logged and never stops the run.
    async fn check_source_inline(&self, job_id: &str, book: &BookRecord) -> Option<crate::source_check::SourceCheck> {
        let (db, progress, config, b) = (self.db.clone(), self.progress.clone(), self.config.clone(), book.clone());
        let res = tokio::task::spawn_blocking(move || {
            // every byte, as PySide6 hashes the source on every run
            crate::source_check::check_book_source_with(&db, &progress, &config, &b, true, crate::source_check::Hashing::Fresh)
        })
        .await;
        match res {
            Ok(Ok(check)) => {
                for (level, line) in check.log_lines() {
                    self.bus.log_stage(job_id, &book.id, "source", level, "source_check", line, None);
                }
                Some(check)
            }
            Ok(Err(e)) => {
                self.bus.log_stage(job_id, &book.id, "source", "warn", "source_check",
                    format!("⚠️ Could not check the source EPUB for changes: {e}"), None);
                None
            }
            Err(_) => None,
        }
    }

    /// The EPUB preview's check (no job of its own): the same as [`Self::check_source_inline`], but
    /// while a job runs a changed source is only reported, never refreshed under it.
    pub fn check_book_source_for_preview(&self, book: &BookRecord) -> Option<crate::source_check::SourceCheck> {
        self.check_book_source_idle(book, crate::source_check::Hashing::Cached)
    }

    /// No job runs (none current).
    pub fn is_idle(&self) -> bool {
        self.state.lock().map(|g| g.0.is_none()).unwrap_or(false)
    }

    /// "🔄 Update EPUB…" (`source_update`): the confirmation summary, after the chapter rows were
    /// brought to the current source.
    pub fn plan_source_update(&self, book: &BookRecord, new_path: &str) -> Result<crate::source_update::UpdatePlan, crate::source_update::UpdateRefused> {
        self.check_book_source_idle(book, crate::source_check::Hashing::Cached);
        crate::source_update::plan_update(&self.progress, book, new_path, !self.is_idle())
    }

    /// The "+ Update EPUB" tab's panels: the Current panel alone (`new_path` None) or both panels
    /// and the plan for a picked file. Nothing changes.
    pub fn compare_source_update(&self, book: &BookRecord, new_path: Option<&str>) -> Result<crate::source_update::Comparison, crate::source_update::UpdateRefused> {
        self.check_book_source_idle(book, crate::source_check::Hashing::Cached);
        match new_path {
            None => crate::source_update::current_files(&self.progress, book),
            Some(p) => crate::source_update::compare_update(&self.progress, book, p, !self.is_idle()),
        }
    }

    /// "🔄 Update EPUB…": the old source kept as `.bak`, the new file copied in under its name, the
    /// chapter rows following its spine. Logged.
    pub fn apply_source_update(&self, book: &BookRecord, new_path: &str) -> Result<crate::source_update::UpdateResult, crate::source_update::UpdateRefused> {
        let res = crate::source_update::apply_update(&self.db, &self.progress, &self.config, book, new_path, !self.is_idle())?;
        let r = &res.rows;
        self.bus.log_stage("", &book.id, "source", "info", "source_update",
            format!("🔄 Updated {} from {} (the old file is kept as {})", res.plan.old_name, res.plan.new_name, res.plan.backup_name), None);
        self.bus.log_stage("", &book.id, "source", "info", "source_update",
            format!("📚 Chapters matched to the new source: {} kept with their progress, {} new, {} no longer in the book", r.kept, r.added, r.removed), None);
        Ok(res)
    }

    /// The source check outside a run (the library list, the chapter list, the EPUB preview,
    /// re-adding the file): a changed source's chapters are read again only while no job runs.
    pub fn check_book_source_idle(&self, book: &BookRecord, hashing: crate::source_check::Hashing) -> Option<crate::source_check::SourceCheck> {
        let idle = self.is_idle();
        let check = crate::source_check::check_book_source_with(&self.db, &self.progress, &self.config, book, idle, hashing).ok()?;
        // (the preview asks on every page: only a refresh is worth a line)
        if check.rows.is_some() {
            for (level, line) in check.log_lines() {
                self.bus.log_stage("", &book.id, "source", level, "source_check", line, None);
            }
        }
        Some(check)
    }

    /// The saved glossary extraction status of each chapter (None: never extracted).
    fn glossary_chapter_statuses(
        &self,
        book_id: &str,
        chapters: &[glossarion_core::progress::ChapterProgress],
    ) -> Vec<Option<String>> {
        let progress = self
            .glossary
            .list_extraction_progress(book_id)
            .unwrap_or_default();
        chapters
            .iter()
            .map(|c| progress.get(&c.key).map(|(status, _, _)| status.clone()))
            .collect()
    }

    pub(crate) fn update_job_phase(&self, job_id: &str, phase: &str) {
        if let Ok(mut guard) = self.state.lock() {
            if let Some(run) = guard.0.as_mut() {
                if run.info.id == job_id {
                    run.info.phase = phase.to_string();
                }
            }
        }
        self.bus.publish("phase", job_id, json!({ "phase": phase }));
    }

    fn update_job_progress(&self, job_id: &str, prog: JobProgress) {
        if let Ok(mut guard) = self.state.lock() {
            if let Some(run) = guard.0.as_mut() {
                if run.info.id == job_id {
                    run.info.progress = prog.clone();
                }
            }
        }
        self.bus.publish(
            "progress",
            job_id,
            serde_json::to_value(&prog).unwrap_or(Value::Null),
        );
    }

    pub(crate) fn push_job_output(&self, job_id: &str, output_path: String) {
        if let Ok(mut guard) = self.state.lock() {
            if let Some(run) = guard.0.as_mut() {
                if run.info.id == job_id && !run.info.outputs.contains(&output_path) {
                    run.info.outputs.push(output_path);
                }
            }
        }
    }

    pub(crate) fn register_run(&self, info: JobInfo) -> Result<(CancellationToken, Arc<AtomicBool>, AnswerSlot)> {
        let cancel = CancellationToken::new();
        let soft_stop = Arc::new(AtomicBool::new(false));
        let answer_tx = Arc::new(Mutex::new(None));
        {
            let mut guard = self.state.lock().unwrap();
            if guard.0.is_some() {
                return Err(anyhow!("A job is already running"));
            }
            guard.0 = Some(ActiveRun {
                info: info.clone(),
                cancel: cancel.clone(),
                soft_stop: soft_stop.clone(),
                answer_tx: answer_tx.clone(),
            });
        }
        glossarion_providers::forget_sign_in_failures();
        self.bus.publish(
            "state",
            &info.id,
            json!({ "state": "running", "job": info }),
        );
        Ok((cancel, soft_stop, answer_tx))
    }

    /// Show a question of the run and wait for its answer; null when the run is stopped.
    pub(crate) async fn ask_question(
        &self,
        job_id: &str,
        book_id: &str,
        phase: &str,
        question: Value,
        slot: &AnswerSlot,
        cancel: &CancellationToken,
    ) -> Value {
        let (tx, rx) = oneshot::channel::<Value>();
        if let Ok(mut g) = slot.lock() {
            *g = Some(tx);
        }
        if let Ok(mut guard) = self.state.lock() {
            if let Some(run) = guard.0.as_mut() {
                run.info.state = "waiting".into();
                run.info.phase = phase.into();
                run.info.question = Some(question.clone());
                let info = run.info.clone();
                self.bus.publish("state", job_id, json!({ "state": "waiting", "job": info }));
            }
        }
        let mut frame = question;
        frame["book_id"] = json!(book_id);
        self.bus.publish("question", job_id, frame);
        tokio::select! {
            _ = cancel.cancelled() => Value::Null,
            answer = rx => answer.unwrap_or_default(),
        }
    }

    /// Submit a translation pipeline job (supporting single or multi-file queues & full PipelineOptions).
    pub fn submit_translation(&self, book_id_or_path: String) -> Result<JobInfo> {
        self.submit_translation_with_options(vec![book_id_or_path], PipelineOptions::default())
    }

    pub fn submit_translation_with_options(
        &self,
        book_refs: Vec<String>,
        options: PipelineOptions,
    ) -> Result<JobInfo> {
        let mut books = Vec::new();
        for bref in &book_refs {
            if bref.trim().is_empty() {
                continue;
            }
            let b = self
                .db
                .get_book(bref)?
                .ok_or_else(|| anyhow!("Book not found: {bref}"))?;
            books.push(b);
        }
        if books.is_empty() {
            return Err(anyhow!("No valid book specified for translation"));
        }

        // the script ban leaves subtitle inputs alone
        crate::script_ban::note_inputs(books.iter().map(|b| (b.id.as_str(), b.source_path.as_str())));

        let job_id = Uuid::new_v4().to_string();
        let (summary, _) = self.progress.list_chapters(&books[0].id)?;
        let info = JobInfo {
            id: job_id.clone(),
            kind: "translate".into(),
            state: "running".into(),
            phase: "Preflight".into(),
            inputs: books.iter().map(|b| b.source_path.clone()).collect(),
            progress: JobProgress {
                completed: summary.completed,
                total: summary.total,
                failed: summary.failed,
                percent: if summary.total > 0 {
                    (summary.completed as f64 / summary.total as f64) * 100.0
                } else {
                    0.0
                },
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };

        let (cancel, soft_stop, answer_tx) = self.register_run(info.clone())?;

        self.bus.log_stage(
            &job_id,
            &books[0].id,
            "translate",
            "info",
            "job_start",
            format!(
                "🚀 Starting Glossarion pipeline for {} book(s): '{}' ({} chapters, mode={})",
                books.len(),
                books[0].title,
                summary.total,
                if options.mode.is_empty() {
                    "auto"
                } else {
                    &options.mode
                }
            ),
            None,
        );

        let engine = self.clone();
        tokio::spawn(async move {
            let mut overall: Result<()> = Ok(());
            // Videos and audio files: their subtitles (or their speech) are what is translated (`video_job.rs`)
            let (videos, mut video_errors) =
                match engine.prepare_videos(&job_id, &books, &cancel, &soft_stop, &answer_tx).await {
                    Ok(Some(prepared)) => prepared,
                    Ok(None) => return engine.finish_job(&job_id, Ok(())),
                    Err(e) => return engine.finish_job(&job_id, Err(e)),
                };
            for (idx, book) in books.iter().enumerate() {
                if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                    break;
                }
                if books.len() > 1 {
                    engine.bus.log_stage(
                        &job_id,
                        &book.id,
                        "translate",
                        "info",
                        "queue_book",
                        format!(
                            "📚 [Queue {}/{}] Processing '{}'",
                            idx + 1,
                            books.len(),
                            book.title
                        ),
                        None,
                    );
                }
                let result = if let Some(video) = videos.get(&book.id) {
                    let whole = PipelineOptions { chapter_keys: None, ..options.clone() };
                    engine.run_video_book(&job_id, book, video, &whole, &cancel, &soft_stop, &answer_tx).await
                } else if glossarion_core::db::language_book_parts(&book.id).is_some() {
                    engine.run_language_book(&job_id, book, &options, &cancel, &soft_stop, &answer_tx).await
                } else if crate::video_job::is_media(Path::new(&book.source_path)) && book.total_chapters <= 1 {
                    continue; // a video that could not be prepared: its reason is in `video_errors`
                } else {
                    engine
                        .run_pipeline_for_book(&job_id, &book.id, &options, &cancel, &soft_stop, &answer_tx)
                        .await
                        .map(|_| true)
                };
                if matches!(result, Ok(false)) && !cancel.is_cancelled() && !soft_stop.load(Ordering::SeqCst) {
                    video_errors.push(format!("{}: not every language is finished", book.title));
                }
                match result {
                    Err(e) if videos.contains_key(&book.id) => video_errors.push(e.to_string()), // the others go on
                    Err(e) => {
                        overall = Err(e);
                        break;
                    }
                    Ok(_) => {}
                }
            }
            if cancel.is_cancelled() {
                for b in &books {
                    let _ = engine.progress.restore_in_progress_to_previous(&b.id);
                }
            }
            if let (Ok(()), Some(error)) = (&overall, video_errors.first()) {
                overall = Err(anyhow!(error.clone()));
            }
            engine.finish_job(&job_id, overall);
        });

        Ok(info)
    }

    pub(crate) async fn run_pipeline_for_book(
        &self,
        job_id: &str,
        book_id: &str,
        options: &PipelineOptions,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
        answer_tx: &AnswerSlot,
    ) -> Result<()> {
        let book = self
            .db
            .get_book(book_id)?
            .ok_or_else(|| anyhow!("Book disappeared: {book_id}"))?;
        std::fs::create_dir_all(&book.output_folder)?;
        // a replaced source EPUB: its chapters are read again before anything uses them
        self.check_source_inline(job_id, &book).await;

        // Picture and video files (single image / .mp4 input): PySide6's image job, not the chapter pipeline
        let (_, media_rows) = self.progress.list_chapters(book_id)?;
        if crate::image_job::is_media_book(&media_rows) {
            return self.run_media_book(job_id, &book, media_rows, options, cancel, soft_stop).await;
        }

        // Phase 0: Reconcile missing output files on disk so deleted files are re-translated
        if let Ok(missing) = self
            .progress
            .reconcile_missing_outputs(book_id, Path::new(&book.output_folder))
        {
            if !missing.is_empty() {
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "translate",
                    "warn",
                    "reconcile",
                    format!(
                        "🔄 Reconciled {} chapter(s) whose output files were missing on disk — marked pending.",
                        missing.len()
                    ),
                    None,
                );
            }
        }

        let translate_only = options.mode.eq_ignore_ascii_case("translate_only");
        let auto_glossary_mode = glossarion_core::glossary_rules::auto_glossary_mode(&self.config)
            .unwrap_or_else(|| "off".into())
            .trim()
            .to_ascii_lowercase();
        let no_glossary = auto_glossary_mode == "no_glossary";
        let is_single_pass = auto_glossary_mode == "single_pass";

        // The glossary the user loaded for this file, or the one Auto-Mapping finds in a Glossary
        // folder (manual_glossary_map / append_glossary_auto_load / manual_glossary_path).
        // One language of a video has the video's, which `video_job.rs` put in.
        if glossarion_core::db::language_book_parts(book_id).is_none() {
            crate::glossary_files::apply_run_glossary(
                &self.config,
                &self.glossary,
                &self.bus,
                job_id,
                &book,
                &auto_glossary_mode,
            );
        }
        // Non-extracting modes fold the book into the unified glossary at the start of the run
        // (Balanced / Full / Minimal do it inside the extraction).
        let extraction_merges = !translate_only
            && !options.skip_glossary_extract
            && matches!(auto_glossary_mode.as_str(), "minimal" | "balanced" | "full");
        if !no_glossary && !extraction_merges {
            crate::glossary_engine::sync_unified_glossary(&self.config, &self.glossary, &self.bus, job_id, &book, "start");
        }
        // the Multipass toggle (PySide6 `MULTIPASS_MODE`)
        let multipass_toggle = self
            .config
            .get_bool_any(&["multipass_mode", "enable_multipass"], false)
            || self
                .config
                .get_str("multipass_mode")
                .map(|s| !s.trim().is_empty() && !s.eq_ignore_ascii_case("off") && !s.eq_ignore_ascii_case("false"))
                .unwrap_or(false);
        let multipass_enabled = !translate_only && !options.skip_multipass && multipass_toggle;

        let (_, all_chapters) = self.progress.list_chapters(book_id)?;
        let chapter_range_raw = self.config.get_str("chapter_range").unwrap_or_default();
        let chapter_range_filter = parse_chapter_range(&chapter_range_raw);

        // Phase 0.5: Vision OCR source prepass (Vision OCR output mode): the chapters' images are read
        // once into the OCR source that glossary extraction, translation and QA use
        if crate::vision_prepass::should_run_prepass(&self.config, Path::new(&book.source_path)) && !cancel.is_cancelled() && !soft_stop.load(Ordering::SeqCst) {
            let mut prepass_chapters = all_chapters.clone();
            if let Some(ref ranges) = chapter_range_filter {
                let numbers = book_chapter_numbers(&self.config, &book, &all_chapters);
                prepass_chapters.retain(|c| numbers.in_ranges(c, ranges));
            }
            if let Some(ref keys) = options.chapter_keys {
                if !keys.is_empty() {
                    prepass_chapters.retain(|c| keys.iter().any(|k| k == &c.key));
                }
            }
            self.update_job_phase(job_id, "Vision OCR source prepass");
            self.run_vision_ocr_source_prepass(job_id, &book, &prepass_chapters, cancel).await;
            // "OCR only (skip translation)": the prepass is the whole run
            if crate::vision_prepass::skip_translation(&self.config) {
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "translate",
                    "info",
                    "vision_ocr_only",
                    "\u{1F4D6} Vision OCR only: the OCR source is ready; translation is skipped.".to_string(),
                    None,
                );
                return Ok(());
            }
        }

        // Phase 1: Pre-Translation Auto-Glossary Extraction (minimal / balanced / full)
        let should_pre_extract = !translate_only
            && !options.skip_glossary_extract
            && matches!(auto_glossary_mode.as_str(), "minimal" | "balanced" | "full");

        if should_pre_extract && !cancel.is_cancelled() && !soft_stop.load(Ordering::SeqCst) {
            self.update_job_phase(
                job_id,
                &format!("Extracting Glossary ({auto_glossary_mode})"),
            );
            let mut extract_chapters = all_chapters.clone();
            if let Some(ref ranges) = chapter_range_filter {
                let numbers = book_chapter_numbers(&self.config, &book, &all_chapters);
                extract_chapters.retain(|c| numbers.in_ranges(c, ranges));
            }
            if let Some(ref keys) = options.chapter_keys {
                if !keys.is_empty() {
                    extract_chapters.retain(|c| keys.iter().any(|k| k == &c.key));
                }
            }
            let mut on_glossary_progress = |done: usize, total: usize| {
                let pct = if total > 0 {
                    ((done as f64 / total as f64) * 1000.0).round() / 10.0
                } else {
                    0.0
                };
                self.update_job_progress(
                    job_id,
                    JobProgress {
                        completed: done,
                        total,
                        failed: 0,
                        percent: pct,
                        eta_seconds: None,
                    },
                );
            };
            let mut summary_g = run_auto_glossary_extraction(
                &self.config,
                &self.glossary,
                &self.providers,
                &self.bus,
                job_id,
                &book,
                &extract_chapters,
                &auto_glossary_mode,
                cancel,
                soft_stop,
                &mut on_glossary_progress,
            )
            .await?;

            // Balanced / Full: failed glossary chapters are retried before translation (up to the
            // retry count); "Skip glossary retries for API_ERROR" leaves failed requests alone.
            if matches!(auto_glossary_mode.as_str(), "balanced" | "full") {
                let skip_api_errors =
                    crate::glossary_settings::skip_api_error_retries(&self.config);
                let max_attempts = self.config.get_u64_any(&["max_retries"], 7).max(1);
                for attempt in 2..=max_attempts {
                    if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let failed = self
                        .glossary_chapter_statuses(&book.id, &extract_chapters)
                        .iter()
                        .filter(|s| s.as_deref() == Some("failed"))
                        .count();
                    let retryable =
                        crate::glossary_settings::retryable_failed_chapters(failed, skip_api_errors);
                    if retryable == 0 {
                        break;
                    }
                    self.bus.log_stage(
                        job_id,
                        book_id,
                        "glossary",
                        "info",
                        "glossary_retry",
                        format!(
                            "🔄 Retrying {retryable} failed glossary chapter(s) (attempt {attempt}/{max_attempts})..."
                        ),
                        None,
                    );
                    summary_g = run_auto_glossary_extraction(
                        &self.config,
                        &self.glossary,
                        &self.providers,
                        &self.bus,
                        job_id,
                        &book,
                        &extract_chapters,
                        &auto_glossary_mode,
                        cancel,
                        soft_stop,
                        &mut on_glossary_progress,
                    )
                    .await?;
                }
            }
            let mut refinement_pending = false;

            // Optional post-extraction LLM Glossary Refinement
            let wait_for_100 = self
                .config
                .get_bool_any(&["glossary_refinement_wait_for_completion"], false);
            let extraction_complete = summary_g.chapters_total == 0
                || summary_g.chapters_processed >= summary_g.chapters_total;
            if self
                .config
                .get_bool_any(&["glossary_refinement_enabled"], false)
                && summary_g.total_terms > 0
                && !cancel.is_cancelled()
                && !soft_stop.load(Ordering::SeqCst)
            {
                if wait_for_100 && !extraction_complete {
                    refinement_pending = true;
                    self.bus.log_stage(
                        job_id,
                        book_id,
                        "glossary",
                        "info",
                        "glossary_refine_deferred",
                        format!(
                            "⏸️ Deferring automatic glossary refinement until extraction is 100% complete ({}/{} chapters).",
                            summary_g.chapters_processed, summary_g.chapters_total
                        ),
                        None,
                    );
                } else {
                    self.update_job_phase(job_id, "Refining Glossary (LLM)");
                    let _ = run_glossary_refinement(
                        &self.config,
                        &self.glossary,
                        &self.providers,
                        &self.bus,
                        job_id,
                        &book,
                        cancel,
                        false,
                        |done, total| {
                            let pct = if total > 0 {
                                ((done as f64 / total as f64) * 1000.0).round() / 10.0
                            } else {
                                100.0
                            };
                            self.update_job_progress(
                                job_id,
                                JobProgress {
                                    completed: done,
                                    total,
                                    failed: 0,
                                    percent: pct,
                                    eta_seconds: None,
                                },
                            );
                        },
                    )
                    .await?;
                    refinement_pending = cancel.is_cancelled();
                }
            }

            // "Require 100% glossary progress before translation": every selected chapter extracted
            // (and the refinement done when it is on), else translation does not start.
            if crate::glossary_settings::require_complete_before_translation(&self.config)
                && !cancel.is_cancelled()
                && !soft_stop.load(Ordering::SeqCst)
            {
                let statuses = self.glossary_chapter_statuses(&book.id, &extract_chapters);
                if let Some(reason) =
                    crate::glossary_settings::glossary_gate_reason(&statuses, refinement_pending)
                {
                    self.bus.log_stage(
                        job_id,
                        book_id,
                        "glossary",
                        "error",
                        "glossary_gate_blocked",
                        format!(
                            "⏸️ Translation blocked for {}: glossary is below 100% ({reason}).",
                            book.title
                        ),
                        None,
                    );
                    soft_stop.store(true, Ordering::SeqCst);
                    return Ok(());
                }
            }

            // Optional Interactive Glossary Review Gate
            if self.config.get_bool_any(
                &["glossary_review_gate", "glossary_require_approval"],
                false,
            ) && !cancel.is_cancelled()
                && !soft_stop.load(Ordering::SeqCst)
            {
                let question = json!({
                    "kind": "glossary_review",
                    "book_id": book.id,
                    "terms": summary_g.total_terms,
                    "path": Path::new(&book.output_folder).join("glossary.csv").to_string_lossy(),
                    "message": format!("Extracted {} glossary terms. Review them in the Glossary tab and approve to begin translation.", summary_g.total_terms),
                });
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "glossary",
                    "info",
                    "review_gate",
                    format!(
                        "⏸️ Glossary Review Gate active ({} terms) — waiting for user approval…",
                        summary_g.total_terms
                    ),
                    None,
                );

                let answer =
                    self.ask_question(job_id, book_id, "Awaiting Glossary Approval", question, answer_tx, cancel).await;
                if answer != json!(true) {
                    self.bus.log_stage(
                        job_id,
                        book_id,
                        "glossary",
                        "warn",
                        "review_gate_rejected",
                        "🛑 Glossary review gate cancelled — stopping run before translation.",
                        None,
                    );
                    soft_stop.store(true, Ordering::SeqCst);
                    return Ok(());
                }
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "glossary",
                    "info",
                    "review_gate_approved",
                    "▶️ Glossary approved — proceeding to Chapter Translation!",
                    None,
                );
            }
        }

        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            return Ok(());
        }

        // Output mode Refinement / Audio: the run works on the translated output instead of
        // translating it again (PySide6 `_process_refinement_or_tts_mode`).
        match glossarion_core::output_mode::current_output_mode(&self.config).as_str() {
            "refinement" => {
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "refine",
                    "info",
                    "refinement_output_mode",
                    "✨ REFINEMENT MODE: using the existing translated HTML files as input.",
                    None,
                );
                self.update_job_phase(job_id, "Refinement");
                // the configured multipass mode only while the Multipass toggle is on, else Full
                let mode = crate::refinement::refinement_output_mode(&self.config, multipass_toggle);
                self.run_refinement(
                    job_id,
                    &book,
                    &mode,
                    options.chapter_keys.as_deref(),
                    true,
                    multipass_toggle,
                    options.force_refine,
                    false,
                    cancel,
                    soft_stop,
                )
                .await?;
                return Ok(());
            }
            "audio" => {
                self.update_job_phase(job_id, "Text to Speech");
                self.run_audio_output_mode(job_id, &book, options, cancel, soft_stop).await;
                return Ok(());
            }
            _ => {}
        }

        // Phase 2 & 3: Metadata + Chapter Translation
        self.update_job_phase(job_id, "Translating");
        self.run_translation_phase(
            job_id,
            &book,
            options,
            no_glossary,
            is_single_pass,
            cancel,
            soft_stop,
        )
        .await?;

        // Single Pass builds its glossary while translating: it joins the unified glossary at the
        // end of translation.
        if is_single_pass {
            crate::glossary_engine::sync_unified_glossary(&self.config, &self.glossary, &self.bus, job_id, &book, "end");
        }

        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            return Ok(());
        }

        // Phase 4: Complete-Phase Multipass Refinement (AFTER all chapters finish!)
        if multipass_enabled {
            let mp_mode = options
                .multipass_mode
                .as_deref()
                .map(String::from)
                .or_else(|| self.config.get_str("multipass_refinement_mode"))
                .unwrap_or_else(|| "full".into());
            self.update_job_phase(job_id, &format!("Multipass Refinement ({mp_mode})"));
            self.run_refinement(
                job_id,
                &book,
                &mp_mode,
                options.chapter_keys.as_deref(),
                true,
                true,
                options.force_refine,
                true,
                cancel,
                soft_stop,
            )
            .await?;
        }

        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            return Ok(());
        }

        // Phase 5: Optional Post-Translation QA Scan
        let post_qa = self.config.get_bool_any(
            &["post_qa_scan", "enable_post_qa_scan", "scan_phase_enabled"],
            true,
        );
        if post_qa {
            self.update_job_phase(job_id, "Post-Translation QA Scan");
            let mode_str = self
                .config
                .get_str("scan_phase_mode")
                .unwrap_or_else(|| "quick-scan".into());
            self.run_qa_scan_inline(job_id, &book, &mode_str, None).await?;
        }

        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            return Ok(());
        }

        // Phase 6: Automatic Output Compilation (EPUB 3 / TXT / SRT)
        let auto_compile = options.auto_compile.unwrap_or_else(|| {
            self.config
                .get_bool_any(&["auto_compile_output", "auto_compile_epub"], true)
        });
        if auto_compile {
            let (sum, _) = self.progress.list_chapters(book_id)?;
            if sum.completed > 0 {
                self.update_job_phase(job_id, "Compiling Output");
                if let Ok(compiled_path) = self.compile_book_output_inline(job_id, &book, cancel, false).await {
                    self.push_job_output(job_id, compiled_path.to_string_lossy().into_owned());
                }
            }
        }

        // Phase 7: Interactive Images after a translation that finished normally
        // (`interactive_images_auto_after_translation`, PySide6 `run_after_translation`)
        if !(cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst))
            && crate::interactive_images::auto_after_translation(&self.config)
        {
            self.update_job_phase(job_id, "Interactive Images");
            if let Err(e) = self.run_interactive_images_inline(job_id, &book, cancel, soft_stop).await {
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "interactive_images",
                    "error",
                    "interactive_images",
                    format!("❌ Interactive Images: {e}"),
                    None,
                );
            }
        }

        Ok(())
    }

    /// The Audio output mode (PySide6 `_process_refinement_or_tts_mode`, `audio`): each translated
    /// chapter becomes `text_to_speech/<output name>.<ext>`; one already made is kept.
    async fn run_audio_output_mode(
        &self,
        job_id: &str,
        book: &BookRecord,
        options: &PipelineOptions,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
    ) {
        use glossarion_extras::tts;
        let log = |level: &str, msg: String| {
            self.bus.log_stage(job_id, &book.id, "tts", level, "audio_output_mode", msg, None);
        };
        log("info", "🔊 AUDIO / TTS MODE: generating audio from the existing translated HTML files.".into());
        let out_dir = PathBuf::from(&book.output_folder);
        let _ = std::fs::create_dir_all(out_dir.join("text_to_speech"));
        let Ok((_, mut chapters)) = self.progress.list_chapters(&book.id) else {
            return;
        };
        chapters.sort_by_key(|c| c.spine_index);
        if let Some(keys) = options.chapter_keys.as_ref().filter(|k| !k.is_empty()) {
            chapters.retain(|c| keys.iter().any(|k| k == &c.key));
        }
        let all = self.config.get_all().unwrap_or_default();
        let retries = self.config.get_u64_any(&["max_retries"], 7).clamp(1, 10) as u32;
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(600))
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let total = chapters.len();
        let (mut processed, mut skipped, mut failed) = (0usize, 0usize, 0usize);
        for (i, ch) in chapters.iter().enumerate() {
            if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                log("info", format!("⏹️ Post-processing stopped before item {}", i + 1));
                break;
            }
            let number = ch.spine_index + 1;
            let output_file = ch.output_file.trim();
            let out_path = if output_file.is_empty() { None } else { Some(out_dir.join(output_file)) };
            match out_path.filter(|p| p.is_file()) {
                None => {
                    skipped += 1;
                    log("info", format!("⬜ Chapter {number}: translated output not found ({output_file})"));
                }
                Some(path) => {
                    let setup = match tts::resolve_setup(&all, i) {
                        Ok(s) => tts::TtsSetup { data_dir: (*self.data_dir).clone(), ..s },
                        Err(e) => {
                            log("error", format!("❌ TTS failed for Chapter {number}: {e}"));
                            return;
                        }
                    };
                    let target = crate::audio_output::audio_path(&out_dir, output_file, tts::preferred_extension(&setup));
                    if let Some(existing) = crate::audio_output::existing_audio(&out_dir, output_file, &target) {
                        skipped += 1;
                        let rel = existing.strip_prefix(&out_dir).unwrap_or(&existing).to_string_lossy().replace('\\', "/");
                        log("info", format!("🔊 Chapter {number}: TTS already exists ({rel})"));
                    } else {
                        let html = std::fs::read_to_string(&path).unwrap_or_default();
                        let text = crate::audio_output::html_to_tts_text(&html);
                        if text.is_empty() {
                            skipped += 1;
                            log("info", format!("🔊 Chapter {number}: no readable text found; left as No TTS"));
                        } else {
                            match tts::synthesize(&http, &setup, &text, None, None, retries).await {
                                Ok(audio) => {
                                    let file = target.with_extension(audio.ext);
                                    match std::fs::write(&file, &audio.bytes) {
                                        Ok(()) => {
                                            processed += 1;
                                            let rel = file
                                                .strip_prefix(&out_dir)
                                                .unwrap_or(&file)
                                                .to_string_lossy()
                                                .replace('\\', "/");
                                            log("info", format!("🔊 TTS Chapter {number}: {rel}"));
                                        }
                                        Err(e) => {
                                            failed += 1;
                                            log("error", format!("❌ TTS failed for Chapter {number}: {e}"));
                                        }
                                    }
                                }
                                Err(e) => {
                                    failed += 1;
                                    log("error", format!("❌ TTS failed for Chapter {number}: {e}"));
                                }
                            }
                        }
                    }
                }
            }
            let done = i + 1;
            self.update_job_progress(
                job_id,
                JobProgress {
                    completed: done,
                    total,
                    failed,
                    percent: ((done as f64 / total.max(1) as f64) * 1000.0).round() / 10.0,
                    eta_seconds: None,
                },
            );
        }
        log("info", format!("🔊 Audio done: {processed} made, {skipped} skipped, {failed} failed"));
    }

    /// A book of picture / video files: each file through the image job (`image_job.rs`).
    async fn run_media_book(
        &self,
        job_id: &str,
        book: &BookRecord,
        rows: Vec<glossarion_core::progress::ChapterProgress>,
        options: &PipelineOptions,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
    ) -> Result<()> {
        self.update_job_phase(job_id, "Translating Images");
        let combined = rows.len() > 1;
        let mut rows = rows;
        // a book made when pictures and videos were still translated together
        for row in rows.extract_if(.., |r| crate::video_job::is_media(Path::new(&r.source_href))) {
            let line = format!("⚠️ {}: add this file on its own to translate its subtitles or audio.", row.subtitle);
            self.bus.log_stage(job_id, &book.id, "translate", "warn", "image_job", line, None);
        }
        let picked = options.chapter_keys.as_ref().filter(|k| !k.is_empty());
        if let Some(keys) = picked {
            rows.retain(|r| keys.iter().any(|k| k == &r.key));
        }
        let env = crate::image_job::MediaEnv {
            config: &self.config,
            providers: &self.providers,
            bus: &self.bus,
            glossary: &self.glossary,
            progress: &self.progress,
            book,
            job_id,
            cancel,
            soft_stop: soft_stop.as_ref(),
            data_dir: &self.data_dir,
        };
        let result = crate::image_job::run_book(&env, rows, combined, picked.is_some(), |done, total, failed| {
            let percent = if total == 0 { 100.0 } else { done as f64 * 100.0 / total as f64 };
            self.update_job_progress(job_id, JobProgress { completed: done, total, failed, percent, eta_seconds: None });
        })
        .await?;
        self.bus.log_stage(
            job_id,
            &book.id,
            "translate",
            "info",
            "image_job",
            format!(
                "🖼️ Images done: {} translated, {} skipped, {} failed{}",
                result.completed,
                result.skipped,
                result.failed,
                if result.stopped { " (stopped)" } else { "" }
            ),
            None,
        );
        Ok(())
    }
    /// Interactive Images on a book's output folder, then the recompile when
    /// `interactive_images_recompile_after` asks for it.
    async fn run_interactive_images_inline(
        &self,
        job_id: &str,
        book: &BookRecord,
        cancel: &CancellationToken,
        soft_stop: &AtomicBool,
    ) -> Result<crate::interactive_images::RunResult> {
        let env = crate::interactive_images::RunEnv {
            config: &self.config,
            providers: &self.providers,
            bus: &self.bus,
            glossary: &self.glossary,
            progress: &self.progress,
            book,
            job_id,
            cancel,
            soft_stop,
            data_dir: &self.data_dir,
        };
        let result = crate::interactive_images::run_book(&env, |done, total, failed| {
            let percent = if total == 0 { 100.0 } else { done as f64 * 100.0 / total as f64 };
            self.update_job_progress(
                job_id,
                JobProgress { completed: done, total, failed, percent, eta_seconds: None },
            );
        })
        .await?;
        if result.recompile {
            self.recompile_interactive_images(job_id, book, cancel).await?;
        }
        if !result.no_image_model.is_empty() {
            return Err(anyhow!(result.no_image_model.clone()));
        }
        if result.errors.iter().any(|e| e == "no text model") {
            return Err(anyhow!("Interactive Images: no text model (set one, or the main translation model)"));
        }
        if let Some(e) = result.errors.iter().find(|e| e.starts_with("GIF mode")) {
            return Err(anyhow!("Interactive Images: {e}"));
        }
        Ok(result)
    }

    /// Compile the book again after its pictures changed (`interactive_images_recompile_after`); not when stopped.
    async fn recompile_interactive_images(&self, job_id: &str, book: &BookRecord, cancel: &CancellationToken) -> Result<()> {
        if cancel.is_cancelled() {
            return Ok(());
        }
        self.update_job_phase(job_id, "Compiling Output");
        self.bus.log_stage(
            job_id,
            &book.id,
            "interactive_images",
            "info",
            "interactive_images",
            "📦 Interactive Images: recompiling the book",
            None,
        );
        let path = self.compile_book_output_inline(job_id, book, cancel, false).await?;
        self.push_job_output(job_id, path.to_string_lossy().into_owned());
        Ok(())
    }

    /// Run Interactive Images on one book as its own job (Tools > Interactive Images > Run).
    pub fn submit_interactive_images_job(&self, book_id_or_path: String) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "interactive_images".into(),
            state: "running".into(),
            phase: "Interactive Images".into(),
            inputs: vec![book.output_folder.clone()],
            progress: JobProgress { completed: 0, total: 0, failed: 0, percent: 0.0, eta_seconds: None },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res = engine.run_interactive_images_inline(&jid, &book, &cancel, &soft_stop).await.map(|_| ());
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// **Add additional art** of one character card as its own job (progress: sheets; Stop cancels
    /// it like any job).
    pub fn submit_additional_art_job(&self, book_id_or_path: String, name: String) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::Sheets { name, sheet: None })
    }

    /// **Generate profile / Generate art / Add additional art** of one or several character cards (the selected
    /// ones) as one job: one request per entry, in parallel (batch mode decides how many at a time), each result
    /// saved as it arrives; Stop ends it, what is finished is kept. `names` None: Generate references (what is missing).
    pub fn submit_card_references_job(
        &self,
        book_id_or_path: String,
        names: Option<Vec<String>>,
        step: crate::interactive_images::CardStep,
        versions: usize,
    ) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::References { names, step, versions })
    }

    /// **✨ Expand Art style reference** as its own job; each of the `count` new pictures joins the Expanded references,
    /// which become the art style, once it is drawn (the job's outputs are their paths).
    pub fn submit_expand_style_job(&self, book_id_or_path: String, count: usize) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::ExpandStyle { count })
    }

    /// **📋 Create Reference sheet** of the character in `picture` as its own job; the sheet joins the Expanded
    /// references (the job's output is its path). A failure or a Stop changes nothing.
    pub fn submit_create_sheet_job(&self, book_id_or_path: String, picture: PathBuf) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::CreateSheet { picture })
    }

    /// **📋 Create reference sheet…** of `name`'s own `pictures` (relative path, the part to send) as the card's job: each
    /// sheet takes the place of its picture, as one new art version.
    pub fn submit_card_sheets_job(
        &self,
        book_id_or_path: String,
        name: String,
        pictures: Vec<(String, Option<crate::interactive_images::CropBox>)>,
    ) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::CardSheets { name, pictures })
    }

    /// **Regenerate sheet** (from…) of one card picture as its own job: the drawn sheet `rel` of
    /// `name` drawn again (from `parent_rel`, stored as its parent, when given).
    pub fn submit_regenerate_sheet_job(
        &self,
        book_id_or_path: String,
        name: String,
        rel: String,
        parent_rel: Option<String>,
    ) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::Sheets { name, sheet: Some((rel, parent_rel)) })
    }

    /// **🔄 Regenerate image** of one chapter picture (`file` in `Interactive_Images/`) as its own job: drawn again from
    /// its own record, the old picture kept as a version; Stop cancels it like any job (the picture stays unchanged).
    pub fn submit_regenerate_image_job(&self, book_id_or_path: String, file: String) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::Picture { file })
    }

    /// **🛠 Fix this image…** of one chapter picture (`file` in `Interactive_Images/`) as its own job: sent back to the
    /// image model with `prompt` and replaced by the result; Stop cancels it like any job (the picture stays unchanged).
    pub fn submit_fix_image_job(&self, book_id_or_path: String, file: String, prompt: String) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::Fix { file, prompt })
    }

    /// The gallery's **🛠 Fix selected** (`prompt`: the text used for every picture) / **🔄 Regenerate selected**: several
    /// chapter pictures as one job, in parallel (progress: pictures; a failed one does not end the rest).
    pub fn submit_redraw_images_job(&self, book_id_or_path: String, files: Vec<String>, prompt: Option<String>) -> Result<JobInfo> {
        self.submit_card_art_job(book_id_or_path, CardWork::Redraw { files, prompt })
    }

    /// A card's art job: Add additional art, Regenerate sheet, or Generate profile / art of the selected cards.
    fn submit_card_art_job(&self, book_id_or_path: String, work: CardWork) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        if book.output_folder.trim().is_empty() {
            return Err(anyhow!("This book has no output folder yet"));
        }
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: match &work {
                CardWork::Sheets { sheet: Some(_), .. } => "interactive_images_regenerate_sheet",
                CardWork::Sheets { sheet: None, .. } => "interactive_images_additional_art",
                CardWork::References { .. } => "interactive_images_references",
                CardWork::ExpandStyle { .. } => "interactive_images_expand_style",
                CardWork::CreateSheet { .. } => "interactive_images_create_sheet",
                CardWork::CardSheets { .. } => "interactive_images_card_sheet",
                CardWork::Picture { .. } => "interactive_images_regenerate_image",
                CardWork::Fix { .. } => "interactive_images_fix_image",
                CardWork::Redraw { prompt: Some(_), .. } => "interactive_images_fix_images",
                CardWork::Redraw { prompt: None, .. } => "interactive_images_regenerate_images",
            }
            .into(),
            state: "running".into(),
            phase: match &work {
                CardWork::Sheets { name, sheet: Some(_) } => {
                    format!("{}: {name}", crate::interactive_images_art::REGENERATE_SHEET_LABEL)
                }
                CardWork::Sheets { name, sheet: None } => {
                    format!("{}: {name}", crate::interactive_images::ADDITIONAL_ART_LABEL)
                }
                CardWork::References { names: None, .. } => "Generate references".into(),
                CardWork::References { names: Some(names), step, .. } if names.len() == 1 => format!("{}: {}", step.label(), names[0]),
                CardWork::References { names: Some(names), step, .. } => format!("{}: {} entries", step.label(), names.len()),
                CardWork::ExpandStyle { .. } => "Expand Art style reference".into(),
                CardWork::CreateSheet { .. } => "Create Reference sheet".into(),
                CardWork::CardSheets { name, .. } => format!("{}: {name}", crate::interactive_images_art::ART_STEP_CREATE_SHEET),
                CardWork::Picture { file } => format!("{}: {file}", crate::interactive_images_art::REGENERATE_IMAGE_TITLE),
                CardWork::Fix { file, .. } => format!("Fix this image: {file}"),
                CardWork::Redraw { files, prompt: Some(_) } => format!("Fix selected: {} pictures", files.len()),
                CardWork::Redraw { files, prompt: None } => format!("Regenerate selected: {} pictures", files.len()),
            },
            inputs: vec![book.output_folder.clone()],
            progress: JobProgress { completed: 0, total: 0, failed: 0, percent: 0.0, eta_seconds: None },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let env = crate::interactive_images::RunEnv {
                config: &engine.config,
                providers: &engine.providers,
                bus: &engine.bus,
                glossary: &engine.glossary,
                progress: &engine.progress,
                book: &book,
                job_id: &jid,
                cancel: &cancel,
                soft_stop: &soft_stop,
                data_dir: &engine.data_dir,
            };
            let progress = |done: usize, total: usize, failed: usize| {
                let percent = if total == 0 { 100.0 } else { done as f64 * 100.0 / total as f64 };
                engine.update_job_progress(&jid, JobProgress { completed: done, total, failed, percent, eta_seconds: None });
            };
            let res = match work {
                CardWork::Sheets { name, sheet: Some((rel, parent)) } => {
                    crate::interactive_images::regenerate_sheet(&env, &name, &rel, parent, progress).await
                }
                CardWork::Sheets { name, sheet: None } => {
                    crate::interactive_images::build_additional_art(&env, &name, progress).await
                }
                CardWork::References { names, step, versions } => {
                    crate::interactive_images::build_card_references(&env, names.as_deref(), step, versions, progress).await
                }
                CardWork::ExpandStyle { count } => {
                    let drawn = |path: &str| {
                        crate::interactive_images::add_expanded_picture(&engine.config, path)?;
                        engine.push_job_output(&jid, path.to_string());
                        Ok(())
                    };
                    // several pictures: the ended job's phase says how it went
                    crate::interactive_images::expand_style_reference(&env, count, drawn, progress).await.inspect(|r| {
                        if !r.note.is_empty() {
                            engine.update_job_phase(&jid, &r.note);
                        }
                    })
                }
                CardWork::CreateSheet { picture } => {
                    let drawn = |path: &str| {
                        crate::interactive_images::add_reference_sheet(&engine.config, path)?;
                        engine.push_job_output(&jid, path.to_string());
                        Ok(())
                    };
                    crate::interactive_images::create_reference_sheet(&env, &picture, drawn, progress).await
                }
                CardWork::CardSheets { name, pictures } => {
                    // the ended job's phase is the card's status line
                    crate::interactive_images::create_card_sheets(&env, &name, &pictures, progress)
                        .await
                        .inspect(|r| engine.update_job_phase(&jid, &r.note))
                }
                CardWork::Picture { file } => crate::interactive_images::regenerate_picture(&env, &file, progress).await,
                CardWork::Fix { file, prompt } => crate::interactive_images::fix_picture(&env, &file, &prompt, progress).await,
                CardWork::Redraw { files, prompt } => {
                    crate::interactive_images::redraw_pictures(&env, &files, prompt.as_deref(), progress).await
                }
            };
            // several pictures: the book is compiled again once, at the end
            let recompiled = match &res {
                Ok(r) if r.recompile => engine.recompile_interactive_images(&jid, &book, &cancel).await,
                _ => Ok(()),
            };
            let res = res.and_then(|r| {
                if !r.no_image_model.is_empty() {
                    return Err(anyhow!(r.no_image_model));
                }
                if !r.redraw_failed.is_empty() {
                    return Err(anyhow!(r.redraw_failed));
                }
                recompiled
            });
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_translation_phase(
        &self,
        job_id: &str,
        book: &BookRecord,
        options: &PipelineOptions,
        no_glossary: bool,
        is_single_pass: bool,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
    ) -> Result<()> {
        let book_id = book.id.as_str();
        // Exact token counts need the o200k_base table: it downloads the first time (logged); until then
        // chunking uses the character estimate.
        crate::runtime_data::prepare(&crate::runtime_data::O200K_BASE, cancel).await;
        let (_, chapters) = self.progress.list_chapters(book_id)?;
        // Completed chapters and ignored QA failures are done (an ignored chapter whose output went
        // missing was reset to pending by `reconcile_missing_outputs`).
        let mut pending: Vec<_> = chapters
            .iter()
            .filter(|c| !c.is_done())
            .cloned()
            .collect();
        pending.sort_by_key(|c| c.spine_index);

        if let Some(ref filter_keys) = options.chapter_keys {
            if !filter_keys.is_empty() {
                pending.retain(|c| filter_keys.iter().any(|k| k == &c.key));
            }
        }

        // File-name chapter numbers (offset, 0-based detection) for the range, the log and the summaries
        let chapter_numbers = book_chapter_numbers(&self.config, book, &chapters);
        let chapter_range_raw = self.config.get_str("chapter_range").unwrap_or_default();
        if let Some(ref ranges) = parse_chapter_range(&chapter_range_raw) {
            let before = pending.len();
            // `use_spine_order`: spine positions; otherwise the chapter numbers in the file names
            pending.retain(|c| chapter_numbers.in_ranges(c, ranges));
            self.bus.log_stage(
                job_id,
                book_id,
                "translate",
                "info",
                "chapter_range",
                format!(
                    "🎯 Chapter range filter '{chapter_range_raw}' active: {} of {before} pending chapters selected",
                    pending.len()
                ),
                None,
            );
        }

        // Special files (cover, copyright, toc...) of an EPUB are left out unless "Translate Special
        // Files" is on; they stay pending and are never sent (Glossarion's
        // `should_skip_configured_special_file_for_translation`).
        let is_epub_source = book.source_path.to_ascii_lowercase().ends_with(".epub");
        if is_epub_source {
            let rule = crate::chapter_rules::SpecialFileRule::load(&self.config);
            let before = pending.len();
            pending.retain(|c| !rule.skip_for_translation(&c.source_href));
            let skipped = before - pending.len();
            if skipped > 0 {
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "translate",
                    "info",
                    "special_files",
                    format!("⏭️ Skipped {skipped} special file(s) (enable 'Translate Special Files' to include them)"),
                    None,
                );
            }
        }

        // Section/Chapter merging (on when "Disable Section Merging" is off): a `…Section` file and the
        // `…Chapter` file with the same number become one chapter; the section file is not sent.
        let mut merged_sections: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        if is_epub_source && !crate::tsettings::Settings::new(&self.config).boolean("disable_chapter_merging", true) {
            let hrefs: Vec<String> = chapters.iter().map(|c| c.source_href.clone()).collect();
            let pairs = crate::chapter_rules::section_merge_candidates(&hrefs);
            if !pairs.is_empty() {
                let sections: std::collections::HashSet<&String> = pairs.values().collect();
                pending.retain(|c| !sections.contains(&c.source_href));
                self.bus.log_stage(
                    job_id,
                    book_id,
                    "translate",
                    "info",
                    "section_merge",
                    format!("🔗 Merging {} Section/Chapter file pair(s)", pairs.len()),
                    None,
                );
                merged_sections = pairs;
            }
        }
        let merged_sections = Arc::new(merged_sections);

        if pending.is_empty() {
            self.bus.log_stage(
                job_id,
                book_id,
                "translate",
                "info",
                "all_done",
                "✅ All selected chapters are already completed.",
                None,
            );
            return Ok(());
        }

        let model_spec = self
            .config
            .get_str("model")
            .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let (manifest, model_id) = {
            let reg = self.providers.lock().unwrap();
            let (m, id) = reg.resolve_model(&model_spec);
            (m.clone(), id)
        };
        let target_lang = self
            .config
            .get_str("output_language")
            .unwrap_or_else(|| "English".into());
        // The active profile's prompt (Universal when nothing is saved), filled as PySide6 fills it.
        let base_system_prompt = glossarion_core::profiles::fill_translation_system_prompt(
            &glossarion_core::profiles::active_system_prompt(&self.config),
            &target_lang,
        );
        let system_prompt = if is_single_pass {
            build_single_pass_system_prompt(&self.config, &base_system_prompt, &target_lang)
        } else {
            base_system_prompt
        };

        // PySide6 sends its 0.3 default when no temperature is saved.
        let temperature = self
            .config
            .get("translation_temperature")
            .ok()
            .flatten()
            .and_then(|v| v.as_f64())
            .or(Some(0.3))
            .map(|f| f as f32);
        // Output Token Limit (PySide6 default 128000); a provider that rejects it is retried with its own.
        let max_tokens = Some(crate::tsettings::max_output_tokens(&self.config));
        let ts = Arc::new(crate::tsettings::TranslateSettings::load(&self.config));
        let batch_enabled = ts.batch_enabled;
        let concurrency = if batch_enabled && !is_single_pass {
            ts.batch_size.clamp(1, 16)
        } else {
            1
        };
        let base_override = if self
            .config
            .get_bool_any(&["use_custom_openai_endpoint"], false)
        {
            self.config
                .get_str_any(&["openai_base_url", "custom_endpoint"])
        } else {
            None
        };
        let top_p = self
            .config
            .get("top_p")
            .ok()
            .flatten()
            .and_then(|v| v.as_f64())
            .filter(|&f| f > 0.0 && f <= 1.0)
            .map(|f| f as f32);
        let logit_bias = self
            .config
            .get("logit_bias")
            .ok()
            .flatten()
            .and_then(|v| v.as_object().cloned())
            .filter(|m| !m.is_empty());
        let assistant_prefill = crate::request_settings::assistant_prefill(&self.config);
        // Remove AI Artifacts, the missing tag bracket repair and the number spacing fix.
        let response_fixes = crate::output_cleanup::ResponseFixes::load(&self.config);
        // Chunk checkpoints (enable_chunk_progress), Retry Duplicate Bodies and the failure
        // save switches (Save Partial / Prohibited Results, Preserve Original Text).
        let enable_chunk_progress = self.config.get_bool_any(&["enable_chunk_progress"], true);
        let duplicate_check = crate::duplicate_retry::DuplicateCheck::load(&self.config).map(Arc::new);
        let failure_save = crate::duplicate_retry::FailureSave::load(&self.config);
        let max_retries = self.config.get_u64_any(&["max_retries"], 7).clamp(1, 8) as usize;
        let retry_truncated = self.config.get_bool_any(&["retry_truncated"], true);
        let wait_for_chunks = self.config.get_bool_any(&["wait_for_chunks"], true);
        let history_limit = ts.history_limit;
        let rolling_max_entries = ts.summary_max_entries;
        let write_sdlxliff = self
            .config
            .get_bool_any(&["output_sdlxliff", "write_sdlxliff"], true);
        // what the chapter body gets before it is sent (`ignore_header`, `remove_duplicate_h1_p`) and
        // whether its `<title>` goes with it (`skip_title_tag_translation` / `use_title`)
        let chapter_filters = crate::chapter_prep::ChapterFilters::from_config(&self.config);
        let translate_title_tags = crate::chapter_prep::should_translate_title_tags(&self.config);
        let image_only_title_prompt = crate::tsettings::Settings::new(&self.config).prompt(
            "image_only_title_tag_system_prompt",
            "",
        );
        let chunk_budget = crate::tsettings::chunk_budget_tokens(&self.config);
        // Settings > Engine & Filtering: what the model gets for a chapter and how its answer comes back
        let extraction = Arc::new(crate::extraction::ExtractionSettings::load(&self.config, &model_spec));
        // Batch translation: empty and image-only pages that need no request are copied now, as
        // PySide6's batch queue pass copies them before the first chapter goes out; one at a time
        // (PySide6's sequential path) they are copied when the run reaches them.
        let copied_up_front = if concurrency > 1 {
            self.copy_non_text_chapters_up_front(
                job_id,
                book,
                &pending,
                &merged_sections,
                &extraction,
                translate_title_tags,
                cancel,
            )
        } else {
            Default::default()
        };
        if !copied_up_front.is_empty() {
            pending.retain(|c| !copied_up_front.contains(&c.key));
            self.bus.log_stage(
                job_id,
                book_id,
                "translate",
                "info",
                "copied_up_front",
                format!("📸 Preserved {} image-only / empty page(s) without a request", copied_up_front.len()),
                None,
            );
        }
        let budget_fingerprint = {
            let fp = compute_budget_fingerprint(chunk_budget, max_tokens);
            // chunks cached under another extraction method are not reused
            match extraction.cache_tag() {
                Some(tag) => format!("{fp}-{tag}"),
                None => fp,
            }
        };
        let context_mode = ts.context_mode.clone();
        let (reasoning_effort, thinking_budget) =
            resolve_thinking_params(&self.config, &manifest.id, &model_spec);

        let rotators = Arc::new(build_context_rotators(
            &self.config,
            &self.providers,
            KeyContext::Translation,
            &model_spec,
        ));
        let summary_rotators = Arc::new(build_context_rotators(
            &self.config,
            &self.providers,
            KeyContext::RollingSummary,
            &model_spec,
        ));

        let (saved_summary, saved_hist) = self.db.load_book_context(book_id).unwrap_or_default();
        let context_state = Arc::new(Mutex::new(ContextState {
            history: saved_hist.into_iter().collect(),
            rolling_summary: saved_summary,
            chapters_since_summary: 0,
        }));

        // Thorough preflight configuration banner
        let sys_base_tokens = count_tokens(&system_prompt);
        let temp_str = temperature
            .map(|t| format!("{t:.2}"))
            .unwrap_or_else(|| "default".into());
        let max_out_str = max_tokens
            .map(|m| m.to_string())
            .unwrap_or_else(|| "auto".into());
        // "Input Token Limit" (`token_limit`, off with `token_limit_disabled`): Glossarion's MAX_INPUT_TOKENS.
        let input_limit = {
            let s = crate::tsettings::Settings::new(&self.config);
            if s.boolean("token_limit_disabled", true) {
                "unlimited".to_string()
            } else {
                format!("{} tok", s.int("token_limit", 200_000))
            }
        };
        let mode_label = if concurrency > 1 {
            format!("Batch({concurrency})")
        } else {
            "Linear(1)".into()
        };
        let gloss_label = if no_glossary {
            "No Glossary".into()
        } else if is_single_pass {
            "Single Pass (live extract)".into()
        } else {
            let n = self.glossary.list(book_id).map(|v| v.len()).unwrap_or(0);
            format!("{n} book terms")
        };

        self.bus.log_stage(
            job_id,
            book_id,
            "translate",
            "info",
            "preflight",
            format!(
                "🔌 Provider: {} · Model: {model_id} · Key Pool: {} ({} keys, {} fallback) · Mode: {mode_label} · Target: {target_lang}",
                manifest.name,
                rotators.primary_pool_name,
                rotators.primary.len(),
                rotators.fallback.len(),
            ),
            None,
        );
        self.bus.log_stage(
            job_id,
            book_id,
            "translate",
            "info",
            "preflight",
            format!(
                "⚙️ Chunk Budget: {chunk_budget} tok · Input limit: {input_limit} · Temp: {temp_str} · Max Out: {max_out_str} · Retries: {max_retries} · Context: {context_mode} · Glossary: {gloss_label} · Streaming: {} · Pending: {}/{}",
                if self.config.get_bool_any(&["enable_streaming"], true) { "On" } else { "Off" },
                pending.len(),
                chapters.len()
            ),
            Some(json!({
                "system_prompt_tokens": sys_base_tokens,
                "system_prompt_full": system_prompt,
                "budget_fingerprint": budget_fingerprint,
                "reasoning_effort": reasoning_effort,
                "thinking_budget": thinking_budget,
                "write_sdlxliff": write_sdlxliff,
                "retry_truncated": retry_truncated,
            })),
        );

        let initial_done = chapters.iter().filter(|c| c.is_done() || copied_up_front.contains(&c.key)).count();
        let initial_failed = chapters.iter().filter(|c| c.status == "failed").count();
        let total = chapters.len();
        self.update_job_progress(
            job_id,
            JobProgress {
                completed: initial_done,
                total,
                failed: initial_failed,
                percent: if total > 0 {
                    ((initial_done as f64 / total as f64) * 1000.0).round() / 10.0
                } else {
                    0.0
                },
                eta_seconds: None,
            },
        );

        // Phase 2: Translate book metadata once if missing (skip on selective chapter re-runs)
        let meta_path = Path::new(&book.output_folder).join("metadata.json");
        if meta_path.is_file() {
            if book
                .translated_title
                .as_deref()
                .unwrap_or("")
                .trim()
                .is_empty()
            {
                if let Ok(raw) = std::fs::read_to_string(&meta_path) {
                    if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                        if let Some(t) = v
                            .get("translated_title")
                            .or_else(|| v.get("title"))
                            .and_then(|x| x.as_str())
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                        {
                            let _ = self.db.set_book_translated_title(book_id, t);
                        }
                    }
                }
            }
        } else if options.chapter_keys.is_none()
            && !cancel.is_cancelled()
            && !soft_stop.load(Ordering::SeqCst)
        {
            let _ = self
                .translate_metadata_inline(job_id, book, cancel, false)
                .await;
        }

        // `auto_inject_book_title` (with `include_book_title_glossary`): a glossary that was loaded rather
        // than generated gets the book title row it lacks
        {
            let s = crate::tsettings::Settings::new(&self.config);
            let mode = s.string("auto_glossary_mode", "off").trim().to_ascii_lowercase();
            if s.boolean("include_book_title_glossary", false)
                && s.boolean("auto_inject_book_title", false)
                && !matches!(mode.as_str(), "balanced" | "full" | "single_pass")
                && !self.glossary.list(&book.id).unwrap_or_default().is_empty()
            {
                let fresh = self.db.get_book(&book.id).ok().flatten().unwrap_or_else(|| book.clone());
                if let Ok(true) = crate::glossary_engine::ensure_book_title_term(&self.glossary, &fresh) {
                    let _ = self.glossary.insert_title_in_file(&book.id, Path::new(&book.output_folder));
                    self.bus.log_stage(job_id, &book.id, "glossary", "info", "glossary_book_title",
                        "📑 Added the missing book title entry to the loaded glossary", None);
                }
            }
        }
        // Aggressive batching: API Preflight lets the next chapters prepare while the API slots
        // are busy; their first calls then go out in reading order (Dispatch Order Timeout).
        let parallel = concurrency > 1;
        let preflight = if parallel && ts.dispatch_group_size(concurrency).is_none() {
            crate::request_settings::api_preflight(&self.config, concurrency)
        } else {
            0
        };
        let api_sem = (preflight > 0).then(|| Arc::new(Semaphore::new(concurrency)));
        let order_gate = parallel.then(|| Arc::new(crate::request_settings::OrderedDispatch::load(&self.config)));
        let sem = Arc::new(Semaphore::new(concurrency + preflight));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let consecutive_failures = Arc::new(AtomicUsize::new(0));
        let eta = Arc::new(Mutex::new(EtaEstimator::with_start(12, initial_done)));
        let pending_total = pending.len();

        let mut handles = Vec::new();
        for (dispatch_idx, ch) in pending.into_iter().enumerate() {
            if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                break;
            }
            // Batching Mode: `direct` and `conservative` wait for the whole group before submitting the
            // next one (group = Batch Size, or Batch Size x Batch Group Size); `aggressive` never waits.
            if concurrency > 1 {
                if let Some(group) = ts.dispatch_group_size(concurrency) {
                    if dispatch_idx > 0 && dispatch_idx % group == 0 {
                        for h in handles.drain(..) {
                            let _ = h.await;
                        }
                    }
                }
            }
            let permit = sem.clone().acquire_owned().await?;
            if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                drop(permit);
                break;
            }

            // `actual_chapter_num`: the log's and the rolling summary's chapter number
            let chapter_number = chapter_numbers.actual(&ch);
            let engine = self.clone();
            let cancel = cancel.clone();
            let soft_stop = soft_stop.clone();
            let book_clone = book.clone();
            let job_id = job_id.to_string();
            let model_spec = model_spec.clone();
            let model_id = model_id.clone();
            let base_override = base_override.clone();
            let system_prompt = system_prompt.clone();
            let reasoning_effort = reasoning_effort.clone();
            let logit_bias = logit_bias.clone();
            let assistant_prefill = assistant_prefill.clone();
            let response_fixes = response_fixes.clone();
            let duplicate_check = duplicate_check.clone();
            let context_mode = context_mode.clone();
            let ts = ts.clone();
            let image_only_title_prompt = image_only_title_prompt.clone();
            let target_lang = target_lang.clone();
            let budget_fingerprint = budget_fingerprint.clone();
            let extraction = extraction.clone();
            let rotators = rotators.clone();
            let summary_rotators = summary_rotators.clone();
            let context_state = context_state.clone();
            let in_flight = in_flight.clone();
            let consecutive_failures = consecutive_failures.clone();
            let eta = eta.clone();
            let api_sem = api_sem.clone();
            let order_gate = order_gate.clone();
            let merged_sections = merged_sections.clone();

            handles.push(tokio::spawn(async move {
                let _permit = permit;
                // A chapter that ends without an API call still releases its dispatch turn.
                struct TurnGuard(Option<Arc<crate::request_settings::OrderedDispatch>>, usize);
                impl Drop for TurnGuard {
                    fn drop(&mut self) {
                        if let Some(g) = self.0.as_ref() {
                            g.release(self.1);
                        }
                    }
                }
                let _turn_guard = TurnGuard(order_gate.clone(), dispatch_idx);
                if cancel.is_cancelled() {
                    return;
                }
                let ch_t0 = std::time::Instant::now();
                let book_id = book_clone.id.clone();
                let _ = engine
                    .progress
                    .mark_status(&book_id, &ch.key, "in_progress", &model_spec);
                engine.bus.emit_chapter_updated(
                    &job_id,
                    &book_id,
                    &ch.key,
                    "in_progress",
                    &ch.refinement_status,
                    ch.qa_failed,
                    &model_spec,
                    ch.chunks.max(1) as usize,
                );
                engine.update_job_phase(&job_id, &format!("Translating {}", ch.title));

                let cur_flight = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                engine.bus.publish(
                    "api_state",
                    &job_id,
                    json!({ "in_flight": cur_flight, "backlog": 0, "waiting": 0, "last_model": model_spec }),
                );

                let request_chapter = request_chapter(chapter_number, &ch.source_href);
                let raw_html = match read_chapter_source(Path::new(&book_clone.source_path), &ch.source_href) {
                    Ok(h) => h,
                    Err(err) => {
                        let _ = engine.progress.mark_status(&book_id, &ch.key, "failed", &model_spec);
                        engine.bus.log_stage(
                            &job_id,
                            &book_id,
                            "translate",
                            "error",
                            "read_error",
                            format!("❌ {} read failed: {err}", ch.title),
                            None,
                        );
                        let after = in_flight.fetch_sub(1, Ordering::SeqCst).saturating_sub(1);
                        engine.bus.publish("api_state", &job_id, json!({ "in_flight": after, "backlog": 0, "waiting": 0 }));
                        return;
                    }
                };

                // A small Section file merged in front of its Chapter file (Section/Chapter merging).
                let raw_html = match merged_sections.get(&ch.source_href) {
                    Some(section_href) => match read_chapter_source(Path::new(&book_clone.source_path), section_href)
                        .ok()
                        .and_then(|section| crate::chapter_rules::merge_section_into_chapter(&section, &raw_html))
                    {
                        Some(merged) => {
                            engine.bus.log_stage(
                                &job_id,
                                &book_id,
                                "translate",
                                "info",
                                "section_merged",
                                format!("🔗 [{}] Merged section file {section_href} in front of the chapter", ch.title),
                                None,
                            );
                            merged
                        }
                        None => raw_html,
                    },
                    None => raw_html,
                };

                // Passthrough pure image-only / cover / empty non-text pages as COPIED (matches Legacy)
                // (Smart filtering also skips near-empty documents while chapter merging is on.)
                if let Some(non_text_kind) = non_text_kind(&raw_html, &extraction) {
                    let (passthrough_html, images_translated) = if non_text_kind == "image_only" {
                        engine
                            .translate_html_images(&job_id, &book_clone, &ch.source_href, &ch.title, &raw_html, ch.spine_index.max(0) as usize + 1, &request_chapter, &cancel)
                            .await
                    } else {
                        (raw_html.clone(), 0)
                    };
                    let mut title_applied = false;
                    // Image-only page with title tag translation on: its <title> alone goes out with the
                    // image-only title prompt and comes back into the untouched page (title_tag_translation.py)
                    let mut passthrough_html = passthrough_html;
                    let title_markup = if translate_title_tags && non_text_kind == "image_only" {
                        crate::chapter_prep::title_tag_payload(&passthrough_html)
                    } else {
                        String::new()
                    };
                    if !title_markup.is_empty() && !cancel.is_cancelled() {
                        let req = CompletionRequest {
                            model: model_id.clone(),
                            base_url_override: base_override.clone(),
                            system_prompt: image_only_title_prompt.replace("{target_lang}", &target_lang),
                            messages: vec![ChatMessage { role: "user".into(), content: title_markup.clone() }],
                            temperature,
                            top_p,
                            max_tokens,
                            ..Default::default()
                        };
                        let tag = format!("{} title", ch.title);
                        if let Ok(res) = dispatch_completion(DispatchContext {
                            config: &engine.config,
                            providers: &engine.providers,
                            rotators: &rotators,
                            default_model_spec: &model_spec,
                            base_req: &req,
                            max_retries,
                            cancel: &cancel,
                            soft_stop: None,
                            bus: Some(&engine.bus),
                            job_id: &job_id,
                            book_id: &book_id,
                            stage: "translate",
                            tag: &tag,
                            chapter_key: &ch.key,
                            allow_streaming: false,
                            check_refusals: false,
                            retry_truncated: false,
                        })
                        .await
                        {
                            match crate::chapter_prep::restore_translated_title_tags(&passthrough_html, &res.response.text) {
                                Some(restored) => {
                                    passthrough_html = restored;
                                    title_applied = true;
                                }
                                None => {
                                    engine.bus.log_stage(
                                        &job_id,
                                        &book_id,
                                        "translate",
                                        "warn",
                                        "title_tag_unusable",
                                        format!("⚠️ {}: the translated <title> could not be used; keeping the original", ch.title),
                                        None,
                                    );
                                }
                            }
                        }
                    }
                    // PySide6 records the model that worked on the page when its <title> or its images
                    // went out, and COPIED only for an untouched copy.
                    let worked = (title_applied || images_translated > 0).then_some(model_spec.as_str());
                    engine.record_copied_chapter(&job_id, &book_clone, &ch, &passthrough_html, non_text_kind, worked);
                    if let Ok((sum, _)) = engine.progress.list_chapters(&book_id) {
                        let eta_sec = eta.lock().ok().and_then(|mut e| e.update(sum.completed, total));
                        let pct = if total > 0 {
                            (sum.completed as f64 / total as f64) * 100.0
                        } else {
                            0.0
                        };
                        engine.update_job_progress(
                            &job_id,
                            JobProgress {
                                completed: sum.completed,
                                total,
                                failed: sum.failed + sum.qa_failed,
                                percent: (pct * 10.0).round() / 10.0,
                                eta_seconds: eta_sec,
                            },
                        );
                    }
                    let after = in_flight.fetch_sub(1, Ordering::SeqCst).saturating_sub(1);
                    engine.bus.publish("api_state", &job_id, json!({ "in_flight": after, "backlog": 0, "waiting": 0 }));
                    return;
                }

                // With the Vision OCR source prepass the glossary is matched against the chapter's OCR text.
                let ocr_source = crate::vision_prepass::read_ocr_chapter(
                    &engine.config,
                    Path::new(&book_clone.output_folder),
                    ch.spine_index,
                )
                .map(|html| glossarion_core::glossary::strip_html_to_text(&html));
                if no_glossary {
                    engine.bus.log_stage(
                        &job_id,
                        &book_id,
                        "glossary",
                        "info",
                        "glossary_bypass",
                        format!("🔍 [{}] Glossary bypassed (mode=no_glossary)", ch.title),
                        None,
                    );
                }

                // Rolling summary: an assistant message in front of the chapter (as Glossarion sends it)
                let mut prior_turns: Vec<ChatMessage> = Vec::new();
                if context_mode.starts_with("rolling_summary") {
                    if let Ok(cs) = context_state.lock() {
                        if let Some(m) = crate::tsettings::rolling_summary_message(cs.rolling_summary.trim()) {
                            prior_turns.push(m);
                        }
                    }
                }

                // Contextual History: earlier chapters as one memory message
                if context_mode == "contextual_history" && history_limit > 0 {
                    if let Ok(cs) = context_state.lock() {
                        let recent: Vec<(String, String)> = cs
                            .history
                            .iter()
                            .rev()
                            .take(history_limit)
                            .rev()
                            .cloned()
                            .collect();
                        if let Some(m) =
                            crate::tsettings::history_memory_message(&recent, ts.include_source_in_history)
                        {
                            prior_turns.push(m);
                        }
                    }
                }

                // Emergency Glossary Compliance: glossary names written into the source before sending.
                let compliance = if no_glossary {
                    None
                } else {
                    let entries: Vec<(String, String, String)> = engine
                        .glossary
                        .list(&book_id)
                        .unwrap_or_default()
                        .into_iter()
                        .map(|t| (t.category, t.source, t.translation))
                        .collect();
                    crate::chapter_rules::GlossaryCompliance::prepare(&engine.config, no_glossary, &entries)
                };
                let char_ratio = crate::chapter_rules::CharRatioCheck::load(&engine.config);
                let paragraph_restore = crate::tsettings::Settings::new(&engine.config)
                    .boolean("emergency_paragraph_restore", false);

                let live_heading = extract_live_heading(&raw_html).unwrap_or_else(|| ch.title.clone());
                let content_hash = compute_content_hash(&raw_html);
                let src_tokens = count_tokens(&raw_html);
                let send_html = chapter_filters.apply(&raw_html);
                let (model_source, heading_origins) = extraction.source_for_model_with_headings(&send_html);
                let mut chunks = extraction.split_chunks(&model_source, chunk_budget, ts.break_split_count);
                // which `#` lines of each chunk were HTML headings (Allow AI Markdown Headers off)
                let chunk_headings: Option<Vec<Vec<bool>>> = heading_origins
                    .as_ref()
                    .map(|origins| crate::extraction::chunk_heading_origins(&chunks, origins));
                // Title tag translation on: the chapter's `<title>` is sent with it (first request)
                let title_payload = if translate_title_tags {
                    crate::chapter_prep::title_tag_payload(&raw_html)
                } else {
                    String::new()
                };
                if !title_payload.is_empty() {
                    if let Some(first) = chunks.first_mut() {
                        *first = format!("{title_payload}\n{first}");
                    }
                }
                let total_chunks = chunks.len();
                let _ = engine
                    .progress
                    .update_chapter_chunk_count(&book_id, &ch.key, total_chunks, &content_hash);

                engine.bus.log_stage(
                    &job_id,
                    &book_id,
                    "translate",
                    "info",
                    "chapter_start",
                    format!(
                        "🔄 Processing Chapter {chapter_number} (#{}/{}, {}/{} pending): {} — {} tok across {total_chunks} chunk(s) [File: {}]",
                        ch.spine_index + 1,
                        total,
                        dispatch_idx + 1,
                        pending_total,
                        live_heading,
                        src_tokens,
                        ch.subtitle
                    ),
                    None,
                );

                let cached_chunks = if enable_chunk_progress {
                    engine
                        .progress
                        .load_completed_chunks_with_budget(&book_id, &ch.key, total_chunks, &budget_fingerprint)
                        .unwrap_or_default()
                } else {
                    Default::default()
                };
                // Earlier chapters' outputs, nearest first, for Retry Duplicate Bodies.
                let previous_outputs: Vec<String> = match duplicate_check.as_deref() {
                    Some(dc) => engine
                        .progress
                        .list_chapters(&book_id)
                        .map(|(_, rows)| {
                            let mut rows: Vec<_> = rows
                                .into_iter()
                                .filter(|r| {
                                    r.spine_index < ch.spine_index
                                        && r.spine_index >= ch.spine_index - dc.lookback as i64
                                        && !r.output_file.is_empty()
                                })
                                .collect();
                            rows.sort_by_key(|r| std::cmp::Reverse(r.spine_index));
                            rows.iter()
                                .filter_map(|r| {
                                    std::fs::read_to_string(
                                        Path::new(&book_clone.output_folder).join(&r.output_file),
                                    )
                                    .ok()
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    None => Vec::new(),
                };
                let mut blocked_text: Option<String> = None;
                let mut out_parts: Vec<String> = Vec::with_capacity(total_chunks);
                let mut failed_err: Option<String> = None;
                let mut truncated_reason: Option<String> = None;
                let mut total_in_tok = 0u64;
                let mut total_out_tok = 0u64;
                let mut last_key_used = String::new();
                let mut last_model_used = model_spec.clone();
                let mut prev_chunk_src = String::new();

                if let Some(gate) = order_gate.as_ref() {
                    gate.wait_turn(dispatch_idx, || cancel.is_cancelled()).await;
                }
                let _api_permit = match api_sem.as_ref() {
                    Some(s) => s.clone().acquire_owned().await.ok(),
                    None => None,
                };

                for (c_idx, chunk) in chunks.into_iter().enumerate() {
                    if cancel.is_cancelled() || (!wait_for_chunks && soft_stop.load(Ordering::SeqCst)) {
                        failed_err = Some("Cancelled".into());
                        break;
                    }
                    if let Some(cached) = cached_chunks.get(&c_idx) {
                        engine.bus.log_stage(
                            &job_id,
                            &book_id,
                            "translate",
                            "info",
                            "chunk_cache",
                            format!(
                                "♻️ [{} {}/{total_chunks}] Reusing cached chunk ({} chars)",
                                ch.title,
                                c_idx + 1,
                                cached.chars().count()
                            ),
                            None,
                        );
                        prev_chunk_src = chunk;
                        out_parts.push(cached.clone());
                        continue;
                    }

                    let tag = format!("{} {}/{total_chunks}", ch.title, c_idx + 1);
                    let chunk = match compliance.as_ref() {
                        Some(gc) => {
                            let (edited, hits) = gc.apply(&chunk);
                            if hits > 0 {
                                engine.bus.log_stage(
                                    &job_id,
                                    &book_id,
                                    "glossary",
                                    "info",
                                    "glossary_compliance",
                                    format!(
                                        "🚨 [{tag}] Emergency Glossary Compliance ({}): replaced {hits} name(s) in the source",
                                        gc.mode
                                    ),
                                    None,
                                );
                            }
                            edited
                        }
                        None => chunk,
                    };
                    let chunk_tok = count_tokens(&chunk);
                    // The glossary this chunk needs, matched against the text that is sent. It is read
                    // again each time, so the entries of the chapters before (Single Pass) are in it.
                    let prompt = if no_glossary {
                        system_prompt.clone()
                    } else {
                        let request = GlossaryRequest {
                            book_id: &book_id,
                            source_text: Some(ocr_source.as_deref().unwrap_or(&chunk)),
                            chapter: Some(&request_chapter),
                            ..Default::default()
                        };
                        *engine.last_translated.lock().unwrap() =
                            Some((job_id.clone(), book_id.clone(), request_chapter.clone()));
                        let (prompt, inj) = crate::tsettings::system_with_glossary(
                            &engine.config,
                            &engine.glossary,
                            &system_prompt,
                            &request,
                        );
                        if ts.append_glossary {
                            let relax_hint = if inj.relaxed { " (relaxed fallback)" } else { "" };
                            engine.bus.log_stage(
                                &job_id,
                                &book_id,
                                "glossary",
                                "info",
                                "glossary_match",
                                format!(
                                    "🔍 [{tag}] Glossary: {} entries, {} injected ({} tok){relax_hint}",
                                    inj.total_in_glossary,
                                    inj.injected_count,
                                    count_tokens(&inj.prompt_block)
                                ),
                                None,
                            );
                        }
                        if let Some(line) = inj.relations_log {
                            engine.bus.log_stage(&job_id, &book_id, "glossary", "info", "relations", line, None);
                        }
                        prompt
                    };
                    let sys_tokens = count_tokens(&prompt);
                    let mut messages = prior_turns.clone();
                    let parts = crate::tsettings::build_chunk_prompt_parts(
                        &ts,
                        c_idx + 1,
                        total_chunks,
                        &prev_chunk_src,
                    );
                    if !parts.assistant_message.is_empty() {
                        messages.push(ChatMessage {
                            role: "assistant".into(),
                            content: parts.assistant_message.clone(),
                        });
                    }
                    let user_content = if parts.user_prefix.is_empty() {
                        chunk.clone()
                    } else {
                        format!("{}\n{chunk}", parts.user_prefix)
                    };
                    prev_chunk_src = chunk;
                    messages.push(ChatMessage {
                        role: "user".into(),
                        content: user_content,
                    });
                    let chunk = prev_chunk_src.clone();

                    let base_req = CompletionRequest {
                        model: model_id.clone(),
                        base_url_override: base_override.clone(),
                        system_prompt: if parts.system_addition.is_empty() {
                            prompt.clone()
                        } else {
                            format!("{prompt}\n\n{}", parts.system_addition)
                        },
                        messages,
                        temperature,
                        top_p,
                        max_tokens,
                        reasoning_effort: reasoning_effort.clone(),
                        thinking_budget,
                        logit_bias: logit_bias.clone(),
                        assistant_prefill: assistant_prefill.clone(),
                        // generated pictures / videos (Image / Video output mode) go to the output folder
                        provider_settings: [("media_output_dir".to_string(), book_clone.output_folder.clone())]
                            .into_iter()
                            .collect(),
                        ..Default::default()
                    };

                    // Retry Duplicate Bodies: an answer too similar to an earlier chapter is
                    // requested again (temperature schedule and history purge of Glossarion).
                    let mut dup_attempt = 0usize;
                    let mut dispatched = loop {
                        let mut attempt_req = base_req.clone();
                        if dup_attempt > 0 {
                            if let Some(dc) = duplicate_check.as_deref() {
                                attempt_req.temperature = dc.retry_temperature(base_req.temperature, dup_attempt);
                                // PySide6 replaces the chunk's user message on each duplicate retry
                                if let Some(last) = attempt_req.messages.last_mut() {
                                    last.content = dc.retry_user_prompt(dup_attempt, &chapter_number.to_string(), &chunk);
                                }
                            }
                            if dup_attempt >= 3 && !prior_turns.is_empty() {
                                attempt_req.messages = attempt_req.messages.split_off(prior_turns.len());
                            }
                        }
                        let res = dispatch_completion(DispatchContext {
                            config: &engine.config,
                            providers: &engine.providers,
                            rotators: &rotators,
                            default_model_spec: &model_spec,
                            base_req: &attempt_req,
                            max_retries,
                            cancel: &cancel,
                            soft_stop: Some(&*soft_stop),
                            bus: Some(&engine.bus),
                            job_id: &job_id,
                            book_id: &book_id,
                            stage: "translate",
                            tag: &tag,
                            chapter_key: &ch.key,
                            allow_streaming: true,
                            check_refusals: true,
                            retry_truncated,
                        })
                        .await;
                        if let (Ok(r), Some(dc)) = (res.as_ref(), duplicate_check.as_deref()) {
                            if dup_attempt < dc.max_retries && !cancel.is_cancelled() {
                                if let Some(sim) = dc.duplicate_of(&r.response.text, &previous_outputs) {
                                    dup_attempt += 1;
                                    engine.bus.log_stage(
                                        &job_id,
                                        &book_id,
                                        "translate",
                                        "warn",
                                        "duplicate_retry",
                                        format!(
                                            "🔄 [{tag}] Duplicate content (similarity: {sim}%) — duplicate retry {dup_attempt}/{}",
                                            dc.max_retries
                                        ),
                                        None,
                                    );
                                    continue;
                                }
                            }
                        }
                        break res;
                    };
                    let chunk_ctx = || DispatchContext {
                        config: &engine.config,
                        providers: &engine.providers,
                        rotators: &rotators,
                        default_model_spec: &model_spec,
                        base_req: &base_req,
                        max_retries,
                        cancel: &cancel,
                        soft_stop: Some(&*soft_stop),
                        bus: Some(&engine.bus),
                        job_id: &job_id,
                        book_id: &book_id,
                        stage: "translate",
                        tag: &tag,
                        chapter_key: &ch.key,
                        allow_streaming: true,
                        check_refusals: true,
                        retry_truncated,
                    };
                    // Silent truncation: an answer much shorter than the chunk is retried, keeping the
                    // longest; still short after the attempts -> the chapter fails QA as TRUNCATED.
                    // A cut-off or still-short chunk is never cached as completed, so a later run
                    // sends it again (PySide6 records its QA issue on the chunk the same way).
                    let mut chunk_cut_off = false;
                    let first_check = dispatched.as_ref().ok().and_then(|first| {
                        char_ratio.truncated(&chunk, &first.response.text).map(|counts| {
                            (
                                counts,
                                first.response.forced_truncated
                                    || is_truncated_finish_reason(first.response.finish_reason.as_deref()),
                            )
                        })
                    });
                    {
                        if let Some(((in_chars, out_chars), already_truncated)) = first_check {
                            engine.bus.log_stage(
                                &job_id,
                                &book_id,
                                "translate",
                                "warn",
                                "char_ratio",
                                format!(
                                    "⚠️ [{tag}] Output is {out_chars} chars for {in_chars} input chars (below {:.0}%) — possible silent truncation",
                                    char_ratio.threshold * 100.0
                                ),
                                None,
                            );
                            let mut best_len = out_chars;
                            let mut still_short = true;
                            if retry_truncated && !already_truncated {
                                for attempt in 1..=char_ratio.attempts {
                                    if cancel.is_cancelled() {
                                        break;
                                    }
                                    engine.bus.log_stage(
                                        &job_id,
                                        &book_id,
                                        "translate",
                                        "info",
                                        "char_ratio_retry",
                                        format!("🔁 [{tag}] Char-ratio retry {attempt}/{}", char_ratio.attempts),
                                        None,
                                    );
                                    match dispatch_completion(chunk_ctx()).await {
                                        Ok(retry) => {
                                            let len = retry.response.text.chars().count();
                                            let short = char_ratio.truncated(&chunk, &retry.response.text).is_some();
                                            if len > best_len || !short {
                                                best_len = len;
                                                dispatched = Ok(retry);
                                            }
                                            if !short {
                                                still_short = false;
                                                break;
                                            }
                                        }
                                        Err(_) => break,
                                    }
                                }
                            }
                            if still_short {
                                chunk_cut_off = true;
                                if truncated_reason.is_none() {
                                    truncated_reason = Some("TRUNCATED".into());
                                }
                            }
                        }
                    }
                    match dispatched {
                        Ok(res) => {
                            let resp = res.response;
                            last_key_used = res.key_label.clone();
                            last_model_used = crate::dispatch::served_model_spec(
                                &resp.model,
                                format!("{}/{}", res.provider_id, res.model_id),
                            );
                            if resp.forced_truncated || is_truncated_finish_reason(resp.finish_reason.as_deref()) {
                                chunk_cut_off = true;
                                truncated_reason = Some(format!(
                                    "Output truncated (finish_reason={})",
                                    resp.finish_reason.as_deref().unwrap_or("length")
                                ));
                                engine.bus.log_stage(
                                    &job_id,
                                    &book_id,
                                    "translate",
                                    "warn",
                                    "truncated",
                                    format!("⚠️ [{tag}] Output hit token limit — flagging QA"),
                                    None,
                                );
                            }
                            let in_t = resp.input_tokens.unwrap_or((sys_tokens + chunk_tok) as u64);
                            let out_t = resp.output_tokens.unwrap_or_else(|| count_tokens(&resp.text) as u64);
                            total_in_tok += in_t;
                            total_out_tok += out_t;
                            let tps = if res.elapsed_secs > 0.01 { out_t as f64 / res.elapsed_secs } else { 0.0 };

                            // Single Pass inline `<glossary>...</glossary>` harvesting!
                            let chunk_html = if is_single_pass {
                                let (g_block, body) = split_single_pass_response(&resp.text);
                                if let Some(gb) = g_block {
                                    // the merge of this chunk's entries is a dedup pass of the diff history
                                    let history = glossarion_core::glossary_history::PassInfo::dedup(
                                        "dedup_single_pass",
                                        format!("Single Pass glossary – {tag} dedup"),
                                    )
                                    .chunk(c_idx + 1, total_chunks);
                                    harvest_and_sync_glossary(
                                        &engine.glossary,
                                        &engine.bus,
                                        &job_id,
                                        &book_clone,
                                        &tag,
                                        &gb,
                                        &history,
                                        &single_pass_place(&book_clone, &ch, chapter_number),
                                    );
                                }
                                body
                            } else {
                                resp.text
                            };
                            // Emergency Paragraph Restoration: a wall of text gets its <p> paragraphs back.
                            let chunk_html = if paragraph_restore {
                                crate::chapter_rules::emergency_restore_paragraphs(&chunk_html)
                            } else {
                                chunk_html
                            };

                            engine.bus.log_stage(
                                &job_id,
                                &book_id,
                                "translate",
                                "info",
                                "chunk_received",
                                format!(
                                    "📥 Received [{tag}] ({} chars · {in_t} in / {out_t} out tok · {tps:.1} tok/s · key={})",
                                    chunk_html.chars().count(),
                                    res.key_label
                                ),
                                None,
                            );

                            if enable_chunk_progress && !chunk_cut_off {
                                let _ = engine.progress.save_chunk_v2(
                                    &book_id,
                                    &ch.key,
                                    c_idx,
                                    total_chunks,
                                    &chunk_html,
                                    &budget_fingerprint,
                                    &last_model_used,
                                    &last_key_used,
                                );
                                let _ = engine.progress.save_chunk_source(&book_id, &ch.key, c_idx, &chunk);
                            }
                            out_parts.push(chunk_html);
                        }
                        Err(e) => {
                            if let Some(b) = e.downcast_ref::<crate::dispatch::BlockedResponse>() {
                                blocked_text = Some(b.text.clone());
                            }
                            failed_err = Some(e.to_string());
                            break;
                        }
                    }
                }

                let after = in_flight.fetch_sub(1, Ordering::SeqCst).saturating_sub(1);
                engine.bus.publish(
                    "api_state",
                    &job_id,
                    json!({ "in_flight": after, "backlog": 0, "waiting": 0, "last_model": last_model_used }),
                );

                if let Some(err) = failed_err {
                    let fatal_auth = !cancel.is_cancelled() && is_fatal_auth_error(&err);
                    if cancel.is_cancelled() || (!wait_for_chunks && soft_stop.load(Ordering::SeqCst)) {
                        let _ = engine.progress.restore_in_progress_to_previous(&book_id);
                    } else {
                        // Save Prohibited Results / Preserve Original Text on Failure.
                        use crate::duplicate_retry::{FailureKind, FailureOutput};
                        let kind = if blocked_text.is_some() {
                            FailureKind::Prohibited
                        } else {
                            FailureKind::ApiError
                        };
                        let failure_output = if fatal_auth {
                            FailureOutput::Nothing
                        } else {
                            failure_save.output_for(kind)
                        };
                        let failure_text = match failure_output {
                            FailureOutput::Provider => {
                                let mut parts = out_parts.clone();
                                if let Some(t) = blocked_text.clone() {
                                    parts.push(t);
                                }
                                let joined = parts.join("\n");
                                (!joined.trim().is_empty()).then(|| response_fixes.clean(&joined))
                            }
                            FailureOutput::Source => Some(raw_html.clone()),
                            FailureOutput::Nothing => None,
                        };
                        let saved_failure = if let Some(text) = failure_text.as_ref() {
                            let out_path = Path::new(&book_clone.output_folder).join(&ch.output_file);
                            atomic_write(&out_path, text).is_ok()
                        } else {
                            false
                        };
                        let next_status = if fatal_auth {
                            "pending"
                        } else if saved_failure {
                            "qa_failed"
                        } else {
                            "failed"
                        };
                        let _ = engine.progress.mark_status_with_key(
                            &book_id,
                            &ch.key,
                            next_status,
                            &last_model_used,
                            &last_key_used,
                        );
                        if saved_failure {
                            let _ = engine.progress.set_chapter_qa(
                                &book_id,
                                &ch.key,
                                true,
                                &[kind.qa_issue().to_string()],
                            );
                        }
                        engine.bus.emit_chapter_updated(&job_id, &book_id, &ch.key, next_status, &ch.refinement_status, ch.qa_failed || saved_failure, &last_model_used, total_chunks);
                        engine.bus.log_stage(
                            &job_id,
                            &book_id,
                            "translate",
                            "error",
                            "chapter_failed",
                            format!("❌ {} failed: {err}", ch.title),
                            None,
                        );
                        if fatal_auth {
                            engine.bus.log_stage(
                                &job_id,
                                &book_id,
                                "translate",
                                "error",
                                "fatal_auth",
                                format!("🛑 Stopping immediately due to authentication error ({err})"),
                                None,
                            );
                            cancel.cancel();
                        } else {
                            let fails = consecutive_failures.fetch_add(1, Ordering::SeqCst) + 1;
                            if fails >= 5 {
                                engine.bus.log_stage(
                                    &job_id,
                                    &book_id,
                                    "translate",
                                    "error",
                                    "circuit_breaker",
                                    format!("🛑 Stopping after {fails} consecutive failures (last error: {err})"),
                                    None,
                                );
                                cancel.cancel();
                            }
                        }
                    }
                } else {
                    consecutive_failures.store(0, Ordering::SeqCst);
                    // the translated `<title>` goes into the document head, not the body
                    let mut translated_title_tag: Option<String> = None;
                    if !title_payload.is_empty() {
                        for part in out_parts.iter_mut() {
                            let (t, rest) = crate::chapter_prep::take_translated_title(part);
                            if translated_title_tag.is_none() {
                                translated_title_tag = t;
                            }
                            *part = rest;
                        }
                    }
                    // Wrap multi-chunk outputs with Legacy `GLOSSARION_CHUNK_START/END` markers so
                    // chunk-scoped Multipass Refinement & single-chunk retranslation work cleanly!
                    let combined_pre_regex = if total_chunks > 1 {
                        out_parts
                            .iter()
                            .enumerate()
                            .map(|(i, p)| {
                                let clean_p = extraction.finish_chunk_with_headings(&response_fixes.clean(p), chunk_headings.as_ref().and_then(|c| c.get(i)).map(|v| v.as_slice()));
                                wrap_chunk_html(&content_hash, i, total_chunks, &clean_p)
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else {
                        let raw_joined = out_parts.join("\n");
                        let deart = extraction.finish_chunk_with_headings(&response_fixes.clean(&raw_joined), heading_origins.as_deref());
                        let sanitized = crate::postprocess::sanitize_translated_html_opts(
                            &raw_html,
                            &deart,
                            crate::tsettings::Settings::new(&engine.config).boolean("emergency_image_restore", false),
                        );
                        extraction.restore_full_document(&deart, &sanitized)
                    };
                    let combined_pre_regex = response_fixes.space_numbers(&combined_pre_regex);
                    // QA failure markers: an answer that is an error/refusal marker fails QA.
                    {
                        let s = crate::tsettings::Settings::new(&engine.config);
                        let disabled = s.boolean("disable_qa_marker_checks", true);
                        let limit = s.int("qa_marker_length_limit", 500);
                        let answer = out_parts.join("\n");
                        if truncated_reason.is_none()
                            && crate::chapter_rules::is_qa_failed_response(&answer, disabled, limit)
                        {
                            let reason = crate::chapter_rules::qa_failure_reason(&answer, disabled, limit);
                            engine.bus.log_stage(
                                &job_id,
                                &book_id,
                                "translate",
                                "warn",
                                "qa_marker",
                                format!("⚠️ [{}] Answer looks like a failure marker ({reason}) — flagging QA", ch.title),
                                None,
                            );
                            truncated_reason = Some(reason);
                        }
                    }
                    let combined = crate::postprocess::apply_custom_replacements(
                        &engine.config,
                        &combined_pre_regex,
                        "post",
                    );
                    let combined = match &translated_title_tag {
                        Some(t) => crate::chapter_prep::set_document_title(&combined, t),
                        None => combined,
                    };

                    // Images inside the chapter (enable_image_translation). Each translation goes to its
                    // <img>, so an image the model dropped is put back at its place first.
                    let combined = if crate::image_translate::ImageSettings::load(&engine.config).enabled {
                        crate::postprocess::restore_missing_images(&raw_html, &combined)
                    } else {
                        combined
                    };
                    let combined = engine
                        .translate_html_images(&job_id, &book_clone, &ch.source_href, &ch.title, &combined, ch.spine_index.max(0) as usize + 1, &request_chapter, &cancel)
                        .await
                        .0;
                    let out_path = Path::new(&book_clone.output_folder).join(&ch.output_file);
                    // A truncated answer is saved with Save Partial Results, else the source with
                    // Preserve Original Text on Failure, else nothing (QA failed either way).
                    let trunc_output = if truncated_reason.is_some() {
                        failure_save.output_for(crate::duplicate_retry::FailureKind::Truncated)
                    } else {
                        crate::duplicate_retry::FailureOutput::Provider
                    };
                    let combined = match trunc_output {
                        crate::duplicate_retry::FailureOutput::Source => raw_html.clone(),
                        _ => combined,
                    };
                    if trunc_output != crate::duplicate_retry::FailureOutput::Nothing {
                        if atomic_write(&out_path, &combined).is_ok() {
                            // `record_translated_page`: the page's image references bound to the
                            // source images (only when the folder has an image reference map)
                            if let Some(page) = out_path.file_name().map(|f| f.to_string_lossy().into_owned()) {
                                glossarion_qa::image_repair::record_translated_page(
                                    Path::new(&book_clone.output_folder),
                                    &page,
                                    &combined,
                                    Path::new(&book_clone.source_path),
                                );
                            }
                            // the pictures the page links to are kept while the source has them,
                            // so a replaced source EPUB that drops one cannot take it from the book
                            if book_is_epub(&book_clone.source_path) {
                                let _ = glossarion_qa::kept_images::snapshot_page(
                                    Path::new(&book_clone.output_folder),
                                    Path::new(&book_clone.source_path),
                                    &combined,
                                );
                            }
                            // MD / TXT sidecars of every saved chapter, not of a truncated one
                            // (`_write_html_md_txt_sidecars` after each successful save)
                            if truncated_reason.is_none() {
                                write_chapter_sidecars(&engine.config, &book_clone.output_folder, &ch.output_file, &combined);
                            }
                        }
                    }
                    // Glossary Name Check After Translation: the saved chapter (not a failed one)
                    if truncated_reason.is_none() {
                        engine.glossary_name_check_chapter(&job_id, &book_id, &out_path, &raw_html, &cancel).await;
                    }

                    if write_sdlxliff {
                        let src_p = glossarion_qa::split_paragraphs(&raw_html);
                        let tr_p = glossarion_qa::split_paragraphs(&combined);
                        let n = src_p.len().max(tr_p.len());
                        let segs: Vec<glossarion_core::sdlxliff::SdlxliffSegment> = (0..n)
                            .map(|i| glossarion_core::sdlxliff::SdlxliffSegment {
                                id: (i + 1).to_string(),
                                source: src_p.get(i).cloned().unwrap_or_default(),
                                target: tr_p.get(i).cloned().unwrap_or_default(),
                            })
                            .collect();
                        let _ = glossarion_core::sdlxliff::write_sdlxliff(
                            &out_path.with_extension("sdlxliff"),
                            &segs,
                        );
                    }

                    // Context history / rolling summary (respecting configured limits & cadence!)
                    if context_mode == "contextual_history" && history_limit > 0 {
                        if let Ok(mut cs) = context_state.lock() {
                            crate::tsettings::push_history(
                                &mut cs.history,
                                (raw_html.clone(), combined.clone()),
                                history_limit,
                                ts.history_rolling,
                            );
                            let hist_vec: Vec<_> = cs.history.iter().cloned().collect();
                            let _ = engine.db.save_book_context(&book_id, &cs.rolling_summary, &hist_vec);
                        }
                    } else if context_mode.starts_with("rolling_summary") && !cancel.is_cancelled() {
                        // Glossarion summarises after every chapter (no cadence).
                        {
                            let append = ts.is_summary_append();
                            let plain_tr: String = glossarion_qa::split_paragraphs(&combined).join("\n");
                            let (prev_sum, window) = {
                                let mut cs = context_state.lock().unwrap();
                                crate::tsettings::push_history(
                                    &mut cs.history,
                                    (ch.title.clone(), plain_tr.clone()),
                                    ts.summary_exchanges,
                                    true,
                                );
                                (
                                    cs.rolling_summary.clone(),
                                    cs.history.iter().cloned().collect::<Vec<_>>(),
                                )
                            };
                            let block = |label: &str, txt: &str| {
                                format!("=== Previous Translated Text: Chapter {label} ===\n{txt}\n=== End Previous Translated Text ===")
                            };
                            let translations_text = if append {
                                block(&ch.title, &plain_tr)
                            } else {
                                window
                                    .iter()
                                    .map(|(label, txt)| block(label, txt))
                                    .collect::<Vec<_>>()
                                    .join("\n\n")
                            };
                            let chapter_label = chapter_number.to_string();
                            let parts = crate::tsettings::build_summary_request(
                                &ts,
                                &target_lang,
                                &chapter_label,
                                &translations_text,
                                if append { None } else { Some(prev_sum.as_str()) },
                                false,
                            );
                            let sum_req = CompletionRequest {
                                model: model_id.clone(),
                                system_prompt: parts.system_prompt,
                                messages: parts.messages,
                                temperature,
                                max_tokens: crate::tsettings::summary_max_tokens(ts.summary_max_tokens, max_tokens),
                                ..Default::default()
                            };
                            if let Ok(s_res) = dispatch_completion(DispatchContext {
                                config: &engine.config,
                                providers: &engine.providers,
                                rotators: &summary_rotators,
                                default_model_spec: &model_spec,
                                base_req: &sum_req,
                                max_retries: 2,
                                cancel: &cancel,
                                soft_stop: None,
                                bus: Some(&engine.bus),
                                job_id: &job_id,
                                book_id: &book_id,
                                stage: "translate",
                                tag: &format!("{} summary", ch.title),
                                chapter_key: &ch.key,
                                allow_streaming: false,
                                check_refusals: false,
                                retry_truncated: false,
                            })
                            .await
                            {
                                if let Ok(mut cs) = context_state.lock() {
                                    let merged = crate::tsettings::merge_summary(
                                        &cs.rolling_summary,
                                        &s_res.response.text,
                                        append,
                                        &chapter_label,
                                        rolling_max_entries,
                                    );
                                    cs.rolling_summary = merged;
                                    let hist_vec: Vec<_> = cs.history.iter().cloned().collect();
                                    let _ = engine.db.save_book_context(&book_id, &cs.rolling_summary, &hist_vec);
                                }
                            }
                        }
                    }

                    // Nothing saved for a truncated answer: the chapter stays QA failed (retried
                    // by the next run) instead of completed.
                    let saved_status = if trunc_output == crate::duplicate_retry::FailureOutput::Nothing {
                        "qa_failed"
                    } else {
                        "completed"
                    };
                    let _ = engine.progress.mark_status_with_key(
                        &book_id,
                        &ch.key,
                        saved_status,
                        &last_model_used,
                        &last_key_used,
                    );
                    if let Some(ref treasons) = truncated_reason {
                        let _ = engine.progress.set_chapter_qa(&book_id, &ch.key, true, &[treasons.clone()]);
                    }
                    let final_status = if truncated_reason.is_some() { "qa_failed" } else { "completed" };
                    engine.bus.emit_chapter_updated(
                        &job_id,
                        &book_id,
                        &ch.key,
                        final_status,
                        &ch.refinement_status,
                        truncated_reason.is_some(),
                        &last_model_used,
                        total_chunks,
                    );

                    let ch_elapsed = ch_t0.elapsed().as_secs_f64();
                    let eta_label = engine
                        .progress
                        .list_chapters(&book_id)
                        .ok()
                        .and_then(|(s, _)| {
                            eta.lock()
                                .ok()
                                .and_then(|mut e| e.update(s.completed, total))
                                .map(|sec| format!(" · ETA {}", format_eta_brief(sec)))
                        })
                        .unwrap_or_default();
                    engine.bus.log_stage(
                        &job_id,
                        &book_id,
                        "translate",
                        "info",
                        "chapter_done",
                        format!(
                            "✅ {} done in {ch_elapsed:.2}s — {} chars · {total_in_tok} in / {total_out_tok} out tok · saved {}{eta_label}",
                            ch.title,
                            combined.chars().count(),
                            ch.output_file
                        ),
                        None,
                    );
                }

                if let Ok((sum, _)) = engine.progress.list_chapters(&book_id) {
                    let eta_sec = eta.lock().ok().and_then(|mut e| e.update(sum.completed, total));
                    let pct = if total > 0 {
                        (sum.completed as f64 / total as f64) * 100.0
                    } else {
                        0.0
                    };
                    engine.update_job_progress(
                        &job_id,
                        JobProgress {
                            completed: sum.completed,
                            total,
                            failed: sum.failed + sum.qa_failed,
                            percent: (pct * 10.0).round() / 10.0,
                            eta_seconds: eta_sec,
                        },
                    );
                }
            }));
        }

        for h in handles {
            let _ = h.await;
        }
        self.glossary_name_check_summary(job_id, book);
        Ok(())
    }

    /// A log for the Glossary Name Check's lines in `stage`.
    fn name_check_log(&self, job_id: &str, book_id: &str, stage: &'static str) -> impl Fn(String) + Send + Sync + 'static {
        let (bus, jid, bid) = (self.bus.clone(), job_id.to_string(), book_id.to_string());
        move |line: String| {
            let level = if line.starts_with('⚠') { "warn" } else { "info" };
            bus.log_stage(&jid, &bid, stage, level, "glossary_name_check", line, None);
        }
    }

    /// The entries the Glossary Name Check compares a run's output with; `None` when the check is
    /// off for the run or no glossary entry is in scope.
    fn name_check_entries(
        &self,
        book_id: &str,
    ) -> Option<(glossarion_qa::glossary_name_check::NameCheckSettings, glossarion_qa::glossary_name_check::NameEntries)> {
        if !crate::name_check::enabled_for_run(&self.config) {
            return None;
        }
        let settings = crate::name_check::settings(&self.config);
        let rows = crate::name_check::glossary_rows(&self.glossary, &self.config, book_id);
        let entries = glossarion_qa::glossary_name_check::build_entries(&rows, &settings.scope);
        (!entries.is_empty()).then_some((settings, entries))
    }

    /// Glossary Name Check After Translation (`glossary_name_check`) on one saved chapter: Auto-fix
    /// rewrites the file when a fixable close spelling replaced the glossary name, Review first only
    /// logs; the findings go into glossary_name_check/report.html.
    async fn glossary_name_check_chapter(
        &self,
        job_id: &str,
        book_id: &str,
        out_path: &Path,
        source_html: &str,
        cancel: &CancellationToken,
    ) {
        if source_html.trim().is_empty() || !out_path.is_file() {
            return;
        }
        let Some((settings, entries)) = self.name_check_entries(book_id) else { return };
        let log = self.name_check_log(job_id, book_id, "translate");
        // without NER no names are checked (resolve_ner logged why once); the record stays as it was
        let Some(ner) = crate::name_check::resolve_ner(&self.data_dir, 1, &log, cancel, false).await else { return };
        let path = out_path.to_path_buf();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let source = glossarion_qa::glossary_name_check::html_to_text(source_html);
        let auto_fix = settings.auto_fix;
        let checked = tokio::task::spawn_blocking(move || {
            let tagger: Option<&dyn glossarion_qa::glossary_name_check::NameTagger> = Some(ner.as_ref());
            glossarion_qa::glossary_name_check::check_and_fix_file(&path, &source, &entries, auto_fix, tagger, true)
                .map_err(|e| e.to_string())
        })
        .await
        .unwrap_or_else(|e| Err(e.to_string()));
        match checked {
            Ok((result, replaced)) => {
                for line in glossarion_qa::glossary_name_check::chapter_log_lines(&result, auto_fix, replaced) {
                    log(line);
                }
            }
            Err(e) => log(format!("⚠️ Glossary name check failed for {name}: {e}")),
        }
    }

    /// The Glossary Name Check on the translated chapter titles (translated_headers.txt and the
    /// chapter files they were written into), the TOC labels (TOC.txt) and the book metadata
    /// (metadata.json) before the book is built.
    async fn glossary_name_check_titles(&self, job_id: &str, book: &BookRecord, cancel: &CancellationToken) {
        let Some((settings, entries)) = self.name_check_entries(&book.id) else { return };
        let log = self.name_check_log(job_id, &book.id, "compile");
        let Some(ner) = crate::name_check::resolve_ner(&self.data_dir, 1, &log, cancel, false).await else { return };
        let folder = PathBuf::from(&book.output_folder);
        let auto_fix = settings.auto_fix;
        let checked = tokio::task::spawn_blocking(move || {
            let tagger: Option<&dyn glossarion_qa::glossary_name_check::NameTagger> = Some(ner.as_ref());
            glossarion_qa::glossary_name_check::check_and_fix_titles(
                &folder,
                &entries,
                auto_fix,
                tagger,
                &glossarion_qa::glossary_name_check::TITLE_FILES,
                true,
            )
            .map_err(|e| e.to_string())
        })
        .await
        .unwrap_or_else(|e| Err(e.to_string()));
        match checked {
            Ok(results) => {
                for line in glossarion_qa::glossary_name_check::title_log_lines(&results, auto_fix) {
                    log(line);
                }
            }
            Err(e) => log(format!(
                "⚠️ Glossary name check failed for {}: {e}",
                glossarion_qa::glossary_name_check::TITLE_FILES.join(", ")
            )),
        }
    }

    /// End of a run: one line with the name check's counts and its report.
    fn glossary_name_check_summary(&self, job_id: &str, book: &BookRecord) {
        if !crate::name_check::enabled_for_run(&self.config) {
            return;
        }
        if let Some(line) = glossarion_qa::glossary_name_check::summary_line(Path::new(&book.output_folder)) {
            self.name_check_log(job_id, &book.id, "translate")(line);
        }
    }

    /// "Auto Link / Image Tag Repair" (`qa_scanner_settings.auto_repair_image_links`) before a QA
    /// scan (`_auto_repair_flagged_pages`): the output folder's image reference map is brought up
    /// to the source EPUB's images; then the pages with a missing, extra or changed image reference
    /// (or, with the link target check on, a lost or changed link target) get their references
    /// repaired by image identity (`repair_image_references`) and their pictures back inside the
    /// source's links (`repair_picture_links`).
    fn auto_repair_image_links(&self, job_id: &str, book: &BookRecord, inputs: &mut [glossarion_qa::ChapterScanInput]) {
        use glossarion_qa::image_repair::{self, ReferenceMap};
        let log = |line: String| {
            let level = if line.starts_with('⚠') { "warn" } else { "info" };
            self.bus.log_stage(job_id, &book.id, "qa", level, "qa_image_repair", line, None);
        };
        let page_name =
            |i: &glossarion_qa::ChapterScanInput| Path::new(&i.output_file).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_default();
        let out_dir = Path::new(&book.output_folder);
        let _guard = image_repair::map_lock();
        let prepared = (|| -> Result<(ReferenceMap, std::collections::HashMap<String, String>)> {
            // the source's images, then the kept pictures a replaced source dropped (PySide6's
            // images/ keeps them the same way)
            let images = glossarion_qa::kept_images::current_images(out_dir, Path::new(&book.source_path))?;
            let mut map = ReferenceMap::load(out_dir)?;
            map.recover(out_dir)?;
            let renames = image_repair::renames(out_dir, Path::new(&book.source_path));
            let pages: Vec<(String, String)> = inputs.iter().map(|i| (page_name(i), i.translated_html.clone())).collect();
            map.sync(&images, &pages, &renames);
            map.save(out_dir)?;
            Ok((map, renames))
        })();
        let (mut map, renames) = match prepared {
            Ok(v) => v,
            Err(e) => {
                log(format!("⚠️ Auto Link / Image Tag Repair skipped: {e}"));
                return;
            }
        };
        let links = self.config.get_bool_any(&["qa_scanner_settings.check_link_targets"], false);
        let flagged: Vec<usize> = inputs
            .iter()
            .enumerate()
            .filter(|(_, i)| !i.source_html.is_empty() && image_repair::page_needs_repair(&i.source_html, &i.translated_html, links))
            .map(|(n, _)| n)
            .collect();
        if flagged.is_empty() {
            return;
        }
        log(format!("🛠️ Auto Link / Image Tag Repair: {} file(s) with image or link issues", flagged.len()));
        // image references first: journalled, written together, then their bindings saved
        let mut pending = Vec::new();
        for &n in &flagged {
            let input = &inputs[n];
            let name = page_name(input);
            let r = map.repair_page(&name, &input.translated_html, &renames);
            for unresolved in &r.unresolved {
                log(format!("Unresolved image reference in {name}: {unresolved}"));
            }
            if r.modified {
                map.begin_repair(&name, input.translated_html.as_bytes(), &r);
                pending.push((n, name, r));
            }
        }
        let mut repaired = 0;
        if !pending.is_empty() {
            if let Err(e) = map.save(out_dir) {
                log(format!("⚠️ Auto Link / Image Tag Repair skipped: {e}"));
                return;
            }
            for (n, name, r) in pending {
                let input = &mut inputs[n];
                if let Err(e) = atomic_write(Path::new(&input.output_file), &r.html) {
                    map.abandon_repair(&name);
                    log(format!("⚠️ Auto Link / Image Tag Repair skipped {name}: {e}"));
                    continue;
                }
                for (old, new) in &r.changes {
                    log(format!("Repaired image reference in {name}: {old} → {new}"));
                }
                map.finish_repair(&name, &r);
                input.translated_html = r.html;
                repaired += 1;
            }
            if let Err(e) = map.save(out_dir) {
                log(format!("⚠️ Image reference map not saved: {e}"));
            }
        }
        let mut relinked = 0;
        for &n in &flagged {
            let input = &mut inputs[n];
            let (html, pictures) = image_repair::relink_source_pictures(&input.translated_html, &input.source_html);
            if pictures == 0 {
                continue;
            }
            let name = page_name(input);
            if let Err(e) = atomic_write(Path::new(&input.output_file), &html) {
                log(format!("Picture link repair skipped: {e}"));
                continue;
            }
            log(format!("Put {pictures} picture(s) back inside their links in {name}"));
            input.translated_html = html;
            relinked += 1;
        }
        log(format!("🛠️ Repaired image links in {repaired} file(s), pictures back in their links in {relinked} file(s)"));
    }
    /// The Stop flags of the run `job_id` (fresh ones when it is not the active run): a graceful
    /// stop sets the flag, a force stop cancels.
    fn run_stop_flags(&self, job_id: &str) -> (CancellationToken, Arc<AtomicBool>) {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match guard.0.as_ref().filter(|run| run.info.id == job_id) {
            Some(run) => (run.cancel.clone(), run.soft_stop.clone()),
            None => (CancellationToken::new(), Arc::new(AtomicBool::new(false))),
        }
    }

    /// The QA scanner's "Check glossary names" (`qa_scanner_settings.check_glossary_names`): names in
    /// the output that drifted from the glossary become `glossary_name_variant (...)` (the
    /// automatic-fix cases) or `glossary_name_mismatch (...)` issues. Runs on a blocking thread.
    fn qa_glossary_name_check(
        &self,
        job_id: &str,
        book: &BookRecord,
        inputs: &[glossarion_qa::ChapterScanInput],
        report: &mut glossarion_qa::QaScanReport,
    ) {
        use glossarion_qa::glossary_name_check as gnc;
        let log = self.name_check_log(job_id, &book.id, "qa");
        let settings = crate::name_check::settings(&self.config);
        let rows = crate::name_check::glossary_rows(&self.glossary, &self.config, &book.id);
        if rows.is_empty() {
            log("   ⏭️ Glossary name check: no glossary found for this folder".into());
            return;
        }
        let entries = gnc::build_entries(&rows, &settings.scope);
        if entries.is_empty() {
            log("   ⏭️ Glossary name check: no glossary entries match the Emergency Glossary Compliance entry types".into());
            return;
        }
        log(format!(
            "\n📖 Glossary name check (experimental): {} entries from {}",
            entries.entries.len(),
            crate::name_check::layer_names(&rows)
        ));
        let cores = crate::name_check::cores();
        let budget = crate::name_check::scan_max_workers(&self.config);
        let ner_workers = gnc::chapter_workers(true, settings.workers, budget, cores);
        let (cancel, soft_stop) = self.run_stop_flags(job_id);
        let ner = tokio::runtime::Handle::current().block_on(crate::name_check::resolve_ner(
            &self.data_dir,
            ner_workers,
            &log,
            &cancel,
            false,
        ));
        let Some(ner) = ner else { return }; // no NER: no names are checked (resolve_ner logged why)
        let workers = gnc::chapter_workers(true, settings.workers, budget, cores);
        log(format!("   🔎 Names found with the named-entity model (NER), {workers} chapter(s) at once"));
        let pairs: Vec<(String, String, String)> = inputs
            .iter()
            .map(|i| (gnc::html_to_text(&i.source_html), i.translated_html.clone(), i.id.clone()))
            .collect();
        let tagger: Option<&dyn gnc::NameTagger> = Some(ner.as_ref());
        let mut flagged = 0;
        let shown = gnc::ScanProgress::new();
        let stop = || cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst);
        let progress = |index: usize, total: usize| {
            if let Some(line) = shown.line(index, total) {
                log(line);
            }
        };
        let results = gnc::check_pairs_progress(&pairs, &entries, tagger, workers, &stop, &progress);
        if let Some(e) = tagger.and_then(|t| t.take_error()) {
            // the model failed: no chapter is flagged for it (Python's scan reports the error)
            log(format!("   ⚠️ Glossary name check failed: the NER model failed: {e}"));
            return;
        }
        for (_, result) in results {
            let known: Vec<String> = report
                .chapters
                .iter()
                .find(|c| c.id == result.output_file)
                .map(|c| c.issues.clone())
                .unwrap_or_default();
            for finding in result.reportable() {
                let issue = finding.qa_issue();
                if !known.contains(&issue) {
                    glossarion_qa::add_chapter_issue(report, &result.output_file, "glossary_name", issue);
                }
            }
            flagged += 1;
        }
        log(format!("   ✅ Glossary name check: {flagged} file(s) with names that differ from the glossary"));
    }
    async fn translate_metadata_inline(
        &self,
        job_id: &str,
        book: &BookRecord,
        cancel: &CancellationToken,
        force: bool,
    ) -> Result<()> {
        let meta_path = Path::new(&book.output_folder).join("metadata.json");
        if !force && meta_path.is_file() {
            return Ok(());
        }

        let epub_meta = glossarion_core::epub::inspect_epub(Path::new(&book.source_path)).ok();
        let orig_desc = epub_meta
            .as_ref()
            .map(|m| m.description.clone())
            .unwrap_or_default();
        let orig_subjects = epub_meta
            .as_ref()
            .map(|m| m.subjects.clone())
            .unwrap_or_default();
        let orig_publisher = epub_meta
            .as_ref()
            .map(|m| m.publisher.clone())
            .unwrap_or_default();

        let fresh_book = self.db.get_book(&book.id).ok().flatten();
        let db_translated_title = fresh_book
            .as_ref()
            .and_then(|b| b.translated_title.clone())
            .or_else(|| book.translated_title.clone())
            .filter(|s| !s.trim().is_empty());

        let mut translated_title = db_translated_title
            .clone()
            .unwrap_or_else(|| book.title.clone());
        let mut translated_desc = orig_desc.clone();
        let mut translated_subjects = orig_subjects.clone();
        let target_lang = self
            .config
            .get_str("output_language")
            .unwrap_or_else(|| "English".into());
        let model_spec = self
            .config
            .get_str("model")
            .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());

        // Honor `translate_metadata_fields` config dict (`title`, `description`, `subject`; default true)
        let (want_title, want_desc, want_subjects) = match self.config.get("translate_metadata_fields").ok().flatten() {
            Some(Value::Object(map)) => (
                map.get("title").and_then(|v| v.as_bool()).unwrap_or(true),
                map.get("description").and_then(|v| v.as_bool()).unwrap_or(true),
                map.get("subject")
                    .or_else(|| map.get("subjects"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
            ),
            _ => (true, true, true),
        };
        // `translate_book_title` (the whole phase), `skip_txt_title_translation`, `metadata_translation_mode`
        let plan = crate::metadata::MetadataPlan::from_config(&self.config, Path::new(&book.source_path));
        if !plan.enabled {
            self.bus.log_stage(job_id, &book.id, "metadata", "info", "metadata_disabled",
                "⏭️ Skipping title/metadata translation (disabled)", None);
        } else if want_title && !plan.title_allowed {
            self.bus.log_stage(job_id, &book.id, "metadata", "info", "metadata_title_skipped",
                "📚 Skipping title translation for .txt file", None);
        }
        let want_title = want_title && plan.enabled && plan.title_allowed;
        let want_desc = want_desc && plan.enabled;
        let want_subjects = want_subjects && plan.enabled;
        // "Skip PDF Title Translation": a PDF's title is kept as it is.
        let want_title = want_title
            && !(book.source_path.to_ascii_lowercase().ends_with(".pdf")
                && crate::tsettings::Settings::new(&self.config).boolean("skip_pdf_title_translation", true));

        let title_needs_llm = want_title && !book.title.is_ascii() && (force || translated_title == book.title);
        let desc_needs_llm = want_desc && !orig_desc.is_empty() && !orig_desc.is_ascii();
        let subjects_need_llm = want_subjects && orig_subjects.iter().any(|s| !s.is_ascii());
        let needs_llm = title_needs_llm || desc_needs_llm || subjects_need_llm;

        if needs_llm {
            if cancel.is_cancelled() {
                return Ok(());
            }
            let rotators = build_context_rotators(
                &self.config,
                &self.providers,
                KeyContext::Metadata,
                &model_spec,
            );
            let meta_provider_id = {
                let reg = self.providers.lock().unwrap();
                reg.resolve_model(&model_spec).0.id.clone()
            };
            let (meta_reasoning_effort, meta_thinking_budget) = if self
                .config
                .get_bool_any(&["skip_metadata_thinking"], true)
            {
                (None, None)
            } else {
                resolve_thinking_params(&self.config, &meta_provider_id, &model_spec)
            };
            self.bus.log_stage(
                job_id,
                &book.id,
                "metadata",
                "info",
                "metadata_start",
                format!(
                    "📖 Translating book metadata (title, synopsis & {} tags) into {target_lang}: \"{}\"",
                    orig_subjects.len(),
                    book.title
                ),
                None,
            );
            let base_req = CompletionRequest {
                model: model_spec.clone(),
                temperature: Some(
                    crate::tsettings::Settings::new(&self.config).float("translation_temperature", 0.3) as f32,
                ),
                max_tokens: Some(crate::tsettings::max_output_tokens(&self.config)),
                reasoning_effort: meta_reasoning_effort,
                thinking_budget: meta_thinking_budget,
                ..Default::default()
            };
            // The glossary, matched against the original text; no chapter, so the gender seen most often
            let whole_book = RequestChapter { whole_book: true, ..Default::default() };
            let send = |system: String, user: String, source: String, tag: &'static str| {
                let mut req = base_req.clone();
                let request = GlossaryRequest {
                    book_id: &book.id,
                    source_text: Some(&source),
                    chapter: Some(&whole_book),
                    ..Default::default()
                };
                req.system_prompt =
                    crate::tsettings::system_with_glossary(&self.config, &self.glossary, &system, &request).0;
                req.messages = vec![ChatMessage { role: "user".into(), content: user }];
                let rotators = &rotators;
                let model_spec = &model_spec;
                async move {
                    dispatch_completion(DispatchContext {
                        config: &self.config,
                        providers: &self.providers,
                        rotators,
                        default_model_spec: model_spec,
                        base_req: &req,
                        max_retries: 2,
                        cancel,
                        soft_stop: None,
                        bus: Some(&self.bus),
                        job_id,
                        book_id: &book.id,
                        stage: "metadata",
                        tag,
                        chapter_key: "metadata.json",
                        allow_streaming: false,
                        check_refusals: false,
                        retry_truncated: false,
                    })
                    .await
                    .map(|res| (res.response.text, res.elapsed_secs))
                }
            };
            let together = plan.mode == crate::metadata::MetadataMode::Together;
            let mut failures: Vec<String> = Vec::new();
            let mut elapsed = 0.0f64;

            // 1. metadata_separate / parallel: the title on its own, with the book title prompts
            if title_needs_llm && !together {
                let (system, user) = crate::metadata::title_request(&self.config, &target_lang, &book.title);
                match send(system, user, book.title.clone(), "book_title").await {
                    Ok((text, secs)) => {
                        elapsed += secs;
                        match crate::metadata::clean_title_response(&text) {
                            Some(t) => translated_title = t,
                            None => failures.push("title (unusable answer)".into()),
                        }
                    }
                    Err(e) => failures.push(format!("title ({e})")),
                }
            }

            if plan.mode == crate::metadata::MetadataMode::Parallel {
                // 2a. parallel: one request per field, with its metadata_field_prompts entry
                let desc_fut = async {
                    if !desc_needs_llm {
                        return None;
                    }
                    let (system, user) =
                        crate::metadata::field_request(&self.config, &target_lang, "description", &json!(orig_desc));
                    Some(send(system, user, orig_desc.clone(), "metadata description").await)
                };
                let subj_fut = async {
                    if !subjects_need_llm {
                        return None;
                    }
                    let (system, user) =
                        crate::metadata::field_request(&self.config, &target_lang, "subject", &json!(orig_subjects));
                    Some(send(system, user, serde_json::to_string_pretty(&orig_subjects).unwrap_or_default(), "metadata subject").await)
                };
                let (desc_res, subj_res) = tokio::join!(desc_fut, subj_fut);
                match desc_res {
                    Some(Ok((text, secs))) => {
                        elapsed += secs;
                        let t = text.trim();
                        if t.is_empty() {
                            failures.push("description (empty answer)".into());
                        } else {
                            translated_desc = t.to_string();
                        }
                    }
                    Some(Err(e)) => failures.push(format!("description ({e})")),
                    None => {}
                }
                match subj_res {
                    Some(Ok((text, secs))) => {
                        elapsed += secs;
                        match crate::metadata::parse_list_response(&text, orig_subjects.len()) {
                            Some(list) => translated_subjects = list,
                            None => failures.push("subject (unusable answer)".into()),
                        }
                    }
                    Some(Err(e)) => failures.push(format!("subject ({e})")),
                    None => {}
                }
            } else {
                // 2b. together / metadata_separate: one batch request (the title only in together mode)
                let mut fields = serde_json::Map::new();
                if title_needs_llm && together {
                    fields.insert("title".into(), json!(book.title));
                }
                if desc_needs_llm {
                    fields.insert("description".into(), json!(orig_desc));
                }
                if subjects_need_llm {
                    fields.insert("subjects".into(), json!(orig_subjects));
                }
                if !fields.is_empty() {
                    let (system_prompt, user_message) =
                        glossarion_core::profiles::metadata_batch_request(&self.config, &target_lang, &fields);
                    let title_in_batch = fields.contains_key("title");
                    match send(system_prompt, user_message, serde_json::to_string_pretty(&fields).unwrap_or_default(), "metadata").await {
                        Ok((text, secs)) => {
                            elapsed += secs;
                            let raw = text.trim();
                            if let Some(v) = parse_metadata_json_response(raw) {
                                if title_in_batch {
                                    if let Some(t) = v
                                        .get("title")
                                        .and_then(|x| x.as_str())
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                    {
                                        translated_title = t.to_string();
                                    }
                                }
                                if want_desc {
                                    if let Some(d) = v
                                        .get("description")
                                        .and_then(|x| x.as_str())
                                        .map(str::trim)
                                        .filter(|s| !s.is_empty())
                                    {
                                        translated_desc = d.to_string();
                                    }
                                }
                                if want_subjects {
                                    if let Some(arr) = v.get("subjects").and_then(|x| x.as_array()) {
                                        let parsed: Vec<String> = arr
                                            .iter()
                                            .filter_map(|x| {
                                                x.as_str()
                                                    .map(str::trim)
                                                    .filter(|s| !s.is_empty())
                                                    .map(String::from)
                                            })
                                            .collect();
                                        if !parsed.is_empty() {
                                            translated_subjects = parsed;
                                        }
                                    }
                                }
                            } else if title_in_batch && !raw.is_empty() && raw.chars().count() <= 140 && !raw.contains('{') {
                                translated_title = raw.trim_matches('"').to_string();
                            }
                        }
                        Err(e) => failures.push(format!("metadata ({e})")),
                    }
                }
            }

            if translated_title != book.title {
                let _ = self.db.set_book_translated_title(&book.id, &translated_title);
            }
            if !failures.is_empty() {
                // Do NOT write metadata.json on failure/cancellation: the next run retries
                self.bus.log_stage(
                    job_id,
                    &book.id,
                    "metadata",
                    "warn",
                    "metadata_error",
                    format!(
                        "⚠️ Book metadata translation failed ({}) — will retry on next run.",
                        failures.join("; ")
                    ),
                    None,
                );
                return Ok(());
            }
            self.bus.log_stage(
                job_id,
                &book.id,
                "metadata",
                "info",
                "metadata_done",
                format!(
                    "💾 Translated metadata in {:.1}s: \"{}\" → \"{}\" ({} tags)",
                    elapsed,
                    book.title,
                    translated_title,
                    translated_subjects.len()
                ),
                None,
            );
        }
        let meta_json = json!({
            "original_title": book.title,
            "translated_title": translated_title,
            "title": translated_title,
            "author": book.author,
            "original_description": orig_desc,
            "description": translated_desc,
            "original_subjects": orig_subjects,
            "subjects": translated_subjects,
            "publisher": orig_publisher,
            "language": target_lang,
            "model": model_spec,
            "updated_at": Utc::now().to_rfc3339(),
        });
        let _ = atomic_write(
            &meta_path,
            serde_json::to_string_pretty(&meta_json).unwrap_or_default(),
        );
        self.bus.emit_chapter_updated(
            job_id,
            &book.id,
            "metadata.json",
            "completed",
            "",
            false,
            &model_spec,
            1,
        );
        Ok(())
    }

    /// The AI truncation checker's model, keys and request values (`ai_truncation_send_params`):
    /// its dedicated temperature / token limit or -1 = the global ones, its thinking switch. The
    /// AI image review uses the same checker.
    fn ai_truncation_checker_setup(&self) -> AiCheckerSetup {
        let cfg = &self.config;
        let model_spec = cfg
            .get_str_any(&["qa_scanner_settings.ai_truncation_model"])
            .or_else(|| cfg.get_str("model"))
            .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let dedicated_temp = cfg.get_f64_any(&["qa_scanner_settings.ai_truncation_temperature"], 0.0);
        let temperature = if dedicated_temp < 0.0 {
            cfg.get_f64_any(&["translation_temperature"], 0.3)
        } else {
            dedicated_temp
        };
        let dedicated_tokens = cfg
            .get("qa_scanner_settings.ai_truncation_max_tokens")
            .ok()
            .flatten()
            .and_then(|v| v.as_i64())
            .unwrap_or(2000);
        let max_tokens: u64 = if dedicated_tokens < 0 {
            cfg.get_u64_any(&["max_output_tokens"], 128000)
        } else if dedicated_tokens == 0 {
            2000
        } else {
            dedicated_tokens as u64
        };
        let disable_thinking =
            cfg.get_bool_any(&["qa_scanner_settings.ai_truncation_disable_thinking"], true);
        let mut rotators = build_context_rotators(
            &self.config,
            &self.providers,
            KeyContext::AiTruncation,
            &model_spec,
        );
        apply_ai_truncation_api_overrides(cfg, &mut rotators);
        let provider_id = {
            let reg = self.providers.lock().unwrap();
            reg.resolve_model(&model_spec).0.id.clone()
        };
        let (reasoning_effort, thinking_budget) = if disable_thinking {
            (None, None)
        } else {
            resolve_thinking_params(&self.config, &provider_id, &model_spec)
        };
        AiCheckerSetup { model_spec, rotators, temperature, max_tokens, reasoning_effort, thinking_budget }
    }

    /// AI image review of the QA Scanner (`check_ai_image_review`, PySide6
    /// `qa_image_review_core.run_scan_step`): the Interactive Images pictures of the book, one
    /// request per chapter to the AI truncation checker; a failed picture is redone once.
    async fn run_ai_image_review(&self, job_id: &str, book: &BookRecord) {
        use crate::image_review as review;
        let log = |level: &str, msg: String| {
            self.bus.log_stage(job_id, &book.id, "qa", level, "qa_ai_image_review", msg, None);
        };
        let settings = review::review_settings(&self.config);
        if !settings.enabled {
            return;
        }
        let out_dir = PathBuf::from(&book.output_folder);
        if !crate::interactive_images::progress_path(&out_dir).is_file() {
            log("info", "   ℹ️ AI image review: this folder has no Interactive Images; nothing to review".into());
            return;
        }
        log("info", "🖼 Running AI image review of the Interactive Images pictures...".into());
        let chapters = review::pending_pictures(&out_dir, false);
        if chapters.is_empty() {
            log("info", "   ℹ️ AI image review: no pictures to review in this folder".into());
            log("info", "   ✅ AI image review complete: 0 checked, 0 QA failed, 0 redone, 0 redo failed".into());
            return;
        }
        let AiCheckerSetup { model_spec, rotators, temperature, max_tokens, reasoning_effort, thinking_budget } =
            self.ai_truncation_checker_setup();
        // the token limit stays at 1000 or more for the several-picture reply
        let max_tokens = max_tokens.max(1000);
        let cfg_map = self.config.get_all().unwrap_or_default();
        let ii_settings = crate::interactive_images::Settings::from_map(&cfg_map);
        let entries: Vec<crate::interactive_images::GEntry> = crate::glossary_files::interactive_images_glossary(&self.config, &self.glossary, book)
            .0
            .iter()
            .map(crate::interactive_images::GEntry::from_term)
            .collect();
        // same-character links: a linked character's other names come with its glossary line
        let entries = crate::interactive_images::merge_linked_entries(
            entries,
            crate::interactive_images::load_relations_tracker(&cfg_map, &out_dir).as_ref(),
        );
        let cancel =self.state.lock().ok().and_then(|g| g.0.as_ref().map(|r| r.cancel.clone())).unwrap_or_default();
        let (mut checked, mut failed_n, mut redone, mut redo_failed) = (0usize, 0usize, 0usize, 0usize);
        let mut stopped = false;
        let fix_log = |level: &str, msg: String| log(level, format!("   {msg}"));
        for (key, pictures) in chapters {
            if cancel.is_cancelled() {
                stopped = true;
                break;
            }
            let request = match review::build_request(&out_dir, &ii_settings, &entries, &settings, &key, &pictures) {
                Ok(r) => r,
                Err(e) => {
                    log("warn", format!("   ⚠️ AI image review of {key} failed: {e}"));
                    continue;
                }
            };
            log(
                "info",
                format!("   🖼 AI image review: {key} ({} picture(s), {} reference image(s))", pictures.len(), request.references),
            );
            let req = CompletionRequest {
                model: model_spec.clone(),
                messages: vec![ChatMessage { role: "user".into(), content: request.text.clone() }],
                images: request
                    .images
                    .iter()
                    .map(|(mime, data)| glossarion_providers::ImageAttachment {
                        mime: mime.clone(),
                        data_b64: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, data),
                    })
                    .collect(),
                temperature: Some(temperature as f32),
                max_tokens: Some(max_tokens.min(u32::MAX as u64) as u32),
                reasoning_effort: reasoning_effort.clone(),
                thinking_budget,
                ..Default::default()
            };
            let reply = match dispatch_completion(DispatchContext {
                config: &self.config,
                providers: &self.providers,
                rotators: &rotators,
                default_model_spec: &model_spec,
                base_req: &req,
                max_retries: 3,
                cancel: &cancel,
                soft_stop: None,
                bus: Some(&self.bus),
                job_id,
                book_id: &book.id,
                stage: "qa",
                tag: "qa_ai_image_review",
                chapter_key: &key,
                allow_streaming: false,
                check_refusals: false,
                retry_truncated: false,
            })
            .await
            {
                Ok(res) => res.response.text,
                Err(e) => {
                    if cancel.is_cancelled() {
                        stopped = true;
                        break;
                    }
                    log("warn", format!("   ⚠️ AI image review of {key} failed: {e}"));
                    continue;
                }
            };
            let files: Vec<String> = pictures.iter().map(|p| p.file()).collect();
            let verdicts = review::parse_verdicts(&reply, &files);
            let mut recorded = Vec::new();
            let mut failed = Vec::new();
            for picture in &pictures {
                let Some(verdict) = verdicts.get(&picture.file()) else {
                    log("warn", format!("   ⚠️ AI image review: no verdict for {}", picture.file()));
                    continue;
                };
                checked += 1;
                if verdict.passed {
                    recorded.push((picture.clone(), review::PASSED, Vec::new()));
                } else {
                    failed_n += 1;
                    log("warn", format!("   ❌ {}: QA failed — {}", picture.file(), verdict.issues.join("; ")));
                    failed.push((picture.clone(), verdict.issues.clone()));
                    recorded.push((picture.clone(), review::FAILED, verdict.issues.clone()));
                }
            }
            if !recorded.is_empty() {
                if let Err(e) = review::record_results(&out_dir, &recorded) {
                    log("warn", format!("   ⚠️ AI image review: the progress could not be saved: {e}"));
                }
            }
            if failed.is_empty() || !settings.redo {
                continue;
            }
            let mut outcomes = Vec::new();
            for (picture, issues) in failed {
                if cancel.is_cancelled() {
                    stopped = true;
                    break;
                }
                let fixed = crate::interactive_images::fix_image(
                    &self.config,
                    &self.providers,
                    &out_dir,
                    &picture.file(),
                    &review::redo_text(&settings, &picture, &issues),
                    &cancel,
                    &fix_log,
                )
                .await;
                if fixed.stopped {
                    // the picture is unchanged and keeps its QA failed verdict
                    stopped = true;
                    break;
                }
                if fixed.ok {
                    redone += 1;
                    log("info", format!("   ✅ {}: redone", picture.file()));
                    outcomes.push((picture, review::FIXED, issues));
                } else {
                    redo_failed += 1;
                    let note = if fixed.error.is_empty() { "the redo was stopped".to_string() } else { fixed.error };
                    let mut all = issues;
                    all.push(format!("redo failed: {note}"));
                    outcomes.push((picture, review::REDO_FAILED, all));
                }
            }
            if !outcomes.is_empty() {
                if let Err(e) = review::record_results(&out_dir, &outcomes) {
                    log("warn", format!("   ⚠️ AI image review: the progress could not be saved: {e}"));
                }
            }
            if stopped {
                break;
            }
        }
        log(
            "info",
            format!(
                "   {}: {checked} checked, {failed_n} QA failed, {redone} redone, {redo_failed} redo failed",
                if stopped { "⛔ AI image review stopped" } else { "✅ AI image review complete" }
            ),
        );
    }

    /// AI truncation detection of the QA Scanner (`check_ai_truncation_detection`): asks the model
    /// whether each translated chapter ends prematurely. Requests go through the AI truncation
    /// key pool, then the QA scan pool, then the primary pool. The prompt is the user's
    /// `ai_truncation_prompt` setting (default: the Python text from the settings taxonomy).
    async fn run_ai_truncation_check(
        &self,
        job_id: &str,
        book: &BookRecord,
        inputs: &[glossarion_qa::ChapterScanInput],
        report: &mut glossarion_qa::QaScanReport,
    ) {
        let cfg = &self.config;
        let AiCheckerSetup { model_spec, rotators, temperature, max_tokens, reasoning_effort, thinking_budget } =
            self.ai_truncation_checker_setup();
        let prompt = cfg
            .get_str_any(&["qa_scanner_settings.ai_truncation_prompt"])
            .or_else(|| {
                glossarion_qa::ai_checks::taxonomy_default("qa_scanner_settings.ai_truncation_prompt")
                    .and_then(|v| v.as_str().map(String::from))
            })
            .unwrap_or_default();
        let role_user = cfg
            .get_str("qa_scanner_settings.ai_truncation_prompt_role")
            .map(|r| r.trim().eq_ignore_ascii_case("user"))
            .unwrap_or(false);
        let tail_chars = cfg
            .get_u64_any(&["qa_scanner_settings.ai_truncation_tail_chars"], 400)
            .max(1) as usize;
        let delay = cfg.get_f64_any(&["qa_scanner_settings.ai_truncation_api_call_delay"], -1.0);
        let delay_max = cfg
            .get("qa_scanner_settings.ai_truncation_api_call_delay_max")
            .ok()
            .flatten()
            .and_then(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
            .unwrap_or(0.0);

        let cancel = CancellationToken::new();
        self.bus.log_stage(
            job_id,
            &book.id,
            "qa",
            "info",
            "qa_ai_truncation_start",
            format!(
                "?? AI truncation detection: checking {} chapter(s) with {model_spec} (pool: {})",
                inputs.len(),
                rotators.primary_pool_name
            ),
            None,
        );
        let mut flagged = 0usize;
        for (n, ch) in inputs.iter().enumerate() {
            let prep = glossarion_qa::ai_checks::prepare_truncation(
                &ch.source_html,
                &ch.translated_html,
                &prompt,
                tail_chars,
                role_user,
            );
            let verdict: Option<String> = match prep {
                glossarion_qa::ai_checks::TruncationPrep::Skip => continue,
                glossarion_qa::ai_checks::TruncationPrep::FlaggedEmpty => {
                    glossarion_qa::add_chapter_issue(
                        report,
                        &ch.id,
                        "truncation",
                        "AI truncation check: the translated chapter ends with no text".to_string(),
                    );
                    flagged += 1;
                    continue;
                }
                glossarion_qa::ai_checks::TruncationPrep::Ask { system, user } => {
                    if delay >= 0.0 && n > 0 {
                        let wait = if delay_max > delay {
                            delay + rand::random::<f64>() * (delay_max - delay)
                        } else {
                            delay
                        };
                        tokio::time::sleep(std::time::Duration::from_secs_f64(wait)).await;
                    }
                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: system,
                        messages: vec![ChatMessage { role: "user".into(), content: user }],
                        temperature: Some(temperature as f32),
                        max_tokens: Some(max_tokens.min(u32::MAX as u64) as u32),
                        reasoning_effort: reasoning_effort.clone(),
                        thinking_budget,
                        ..Default::default()
                    };
                    match dispatch_completion(DispatchContext {
                        config: &self.config,
                        providers: &self.providers,
                        rotators: &rotators,
                        default_model_spec: &model_spec,
                        base_req: &req,
                        max_retries: 3,
                        cancel: &cancel,
                        soft_stop: None,
                        bus: Some(&self.bus),
                        job_id,
                        book_id: &book.id,
                        stage: "qa",
                        tag: "qa_ai_truncation",
                        chapter_key: &ch.id,
                        allow_streaming: false,
                        check_refusals: false,
                        retry_truncated: false,
                    })
                    .await
                    {
                        Ok(res) => Some(res.response.text),
                        Err(e) => {
                            self.bus.log_stage(
                                job_id,
                                &book.id,
                                "qa",
                                "warn",
                                "qa_ai_truncation_error",
                                format!("?? AI truncation check failed for {}: {e}", ch.title),
                                None,
                            );
                            None
                        }
                    }
                }
            };
            if let Some(answer) = verdict {
                if glossarion_qa::ai_checks::is_truncation_yes(&answer) {
                    glossarion_qa::add_chapter_issue(
                        report,
                        &ch.id,
                        "truncation",
                        "AI truncation check: the model says the translation ends prematurely"
                            .to_string(),
                    );
                    flagged += 1;
                }
            }
        }
        self.bus.log_stage(
            job_id,
            &book.id,
            "qa",
            "info",
            "qa_ai_truncation_done",
            format!("?? AI truncation detection done: {flagged} chapter(s) flagged"),
            None,
        );
    }
    /// Silent truncation detection of the QA Scanner (`run_silent_truncation_check`): the ending of
    /// each source chapter is back-translated with Google Translate and compared with the ending
    /// of the translation (text similarity, keyword overlap, length ratio). Up to 4 requests run
    /// at once, each followed by a 2 s pause, as in the Python scanner.
    async fn run_silent_truncation_check(
        &self,
        job_id: &str,
        book: &BookRecord,
        inputs: &[glossarion_qa::ChapterScanInput],
        checks: &glossarion_qa::file_checks::QaCheckSettings,
        report: &mut glossarion_qa::QaScanReport,
    ) {
        use futures::StreamExt;
        let tail_chars = self
            .config
            .get_u64_any(&["qa_scanner_settings.ai_truncation_tail_chars"], 400)
            .max(1) as usize;
        let jobs: Vec<(usize, String, String)> = inputs
            .iter()
            .enumerate()
            .filter(|(_, ch)| !ch.source_html.trim().is_empty() && !ch.translated_html.trim().is_empty())
            .filter_map(|(i, ch)| {
                glossarion_qa::file_checks::silent_truncation_tails(&ch.source_html, &ch.translated_html, tail_chars)
                    .map(|(raw, tr)| (i, raw, tr))
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        let workers = jobs.len().min(4);
        self.bus.log_stage(
            job_id,
            &book.id,
            "qa",
            "info",
            "qa_silent_truncation_start",
            format!("🔍 Running silent truncation detection ({workers} threads)..."),
            None,
        );
        let client = reqwest::Client::new();
        let results: Vec<(usize, String, anyhow::Result<String>)> = futures::stream::iter(jobs.into_iter().map(
            |(i, raw, tr)| {
                let client = client.clone();
                let source = checks.source_language.clone();
                let target = checks.target_language.clone();
                async move {
                    let head: String = raw.chars().take(4500).collect();
                    let back = glossarion_providers::adapter_google_translate_free::translate_text(
                        &client, &head, &source, &target,
                    )
                    .await;
                    if back.is_ok() {
                        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
                    }
                    (i, tr, back)
                }
            },
        ))
        .buffer_unordered(workers)
        .collect()
        .await;
        // Borderline endings are compared by sentence embeddings (all-MiniLM-L6-v2) when the model
        // was downloaded; otherwise by the cheap score alone, as PySide6 without sentence-transformers.
        let embed_log = |line: String| {
            self.bus.log_stage(job_id, &book.id, "qa", "info", "qa_silent_truncation", line, None);
        };
        let embedder = crate::embed::prepare(&self.data_dir, &embed_log, &CancellationToken::new()).await;
        let mut unavailable_noted = false;
        for (i, tr, back) in results {
            let ch = &inputs[i];
            match back {
                Ok(back) => {
                    let mut embed = |a: &str, b: &str| -> glossarion_qa::file_checks::TailEmbedding {
                        use glossarion_qa::file_checks::TailEmbedding;
                        match &embedder {
                            crate::embed::Embedder::Ready(e) => match e.similarity(a, b) {
                                Ok(sim) => TailEmbedding::Similarity(sim),
                                Err(err) => {
                                    embed_log(format!("      ⚠️ Embedding comparison failed: {err}"));
                                    TailEmbedding::Failed(err.to_string())
                                }
                            },
                            crate::embed::Embedder::Unavailable(why) => {
                                if !unavailable_noted {
                                    unavailable_noted = true;
                                    embed_log(format!("      ⚠️ Embedding libraries not available: {why}"));
                                }
                                TailEmbedding::Unavailable
                            }
                            crate::embed::Embedder::Failed(err) => {
                                embed_log(format!("      ⚠️ Embedding comparison failed: {err}"));
                                TailEmbedding::Failed(err.clone())
                            }
                        }
                    };
                    let (flagged, score, details) =
                        glossarion_qa::file_checks::silent_truncation_verdict(&back, &tr, checks, &mut embed);
                    if flagged {
                        glossarion_qa::add_chapter_issue(
                            report,
                            &ch.id,
                            "truncation",
                            format!("silent_truncation_suspected (score={score:.2}, {details})"),
                        );
                        self.bus.log_stage(
                            job_id,
                            &book.id,
                            "qa",
                            "warn",
                            "qa_silent_truncation",
                            format!("   ⚠️ {}: Silent truncation suspected - {details}", ch.title),
                            None,
                        );
                    }
                }
                Err(e) => {
                    self.bus.log_stage(
                        job_id,
                        &book.id,
                        "qa",
                        "warn",
                        "qa_silent_truncation_error",
                        format!("      ⚠️ Back-translation failed: {e}"),
                        None,
                    );
                }
            }
        }
    }

    async fn run_qa_scan_inline(
        &self,
        job_id: &str,
        book: &BookRecord,
        mode_str: &str,
        only: Option<&[String]>,
    ) -> Result<glossarion_qa::QaScanReport> {
        let mode = glossarion_qa::QaScanMode::from_str_loose(mode_str);
        let mut opts = build_qa_options(&self.config, mode);
        // a .txt / .pdf source is checked in text file mode (the QA Scanner's auto-detection)
        let source_lc = book.source_path.to_ascii_lowercase();
        if source_lc.ends_with(".txt") || source_lc.ends_with(".pdf") {
            opts.file_checks.text_file_mode = true;
        }
        let epub_source = source_lc.ends_with(".epub");
        let eng = self.clone();
        let b = book.clone();
        let jid = job_id.to_string();
        let only: Option<Vec<String>> = only.map(|k| k.to_vec());
        let report = tokio::task::spawn_blocking(move || -> Result<glossarion_qa::QaScanReport> {
            let (_, mut chs) = eng.progress.list_chapters(&b.id)?;
            if let Some(keys) = &only {
                chs.retain(|c| keys.iter().any(|k| k == &c.key));
            }
            let source_epub = Path::new(&b.source_path);
            let out_dir = Path::new(&b.output_folder);
            if opts.file_checks.warn_name_mismatch && opts.file_checks.check_word_count_ratio {
                warn_qa_name_mismatch(&eng, &jid, &b, &opts.file_checks);
            }
            let mut scan_inputs = Vec::new();
            for ch in &chs {
                let out_path = if ch.output_file.is_empty() {
                    out_dir.join(format!("chapter_{:04}.html", ch.spine_index + 1))
                } else {
                    let p = PathBuf::from(&ch.output_file);
                    if p.is_absolute() { p } else { out_dir.join(p) }
                };
                if !out_path.is_file() {
                    continue;
                }
                let translated_html = std::fs::read_to_string(&out_path).unwrap_or_default();
                // Vision OCR output mode: the OCR source of the chapter (`_qa_vision_ocr_source_path`)
                let source_html = crate::vision_prepass::read_ocr_chapter(&eng.config, out_dir, ch.spine_index)
                    .unwrap_or_else(|| read_chapter_source(source_epub, &ch.source_href).unwrap_or_default());
                scan_inputs.push(glossarion_qa::ChapterScanInput {
                    id: ch.key.clone(),
                    title: ch.title.clone(),
                    output_file: out_path.to_string_lossy().into_owned(),
                    source_html,
                    translated_html,
                });
            }
            // Auto Link / Image Tag Repair: the pages this scan would flag for images / link targets
            if eng.config.get_bool_any(&["qa_scanner_settings.auto_repair_image_links"], false)
                && opts.file_checks.check_missing_images
                && !opts.file_checks.text_file_mode
                && epub_source
            {
                eng.auto_repair_image_links(&jid, &b, &mut scan_inputs);
            }
            let mut terms = eng.glossary.list(&b.id).unwrap_or_default();
            if terms.is_empty() {
                terms = eng.glossary.list("global").unwrap_or_default();
            }
            let mut report = glossarion_qa::scan_chapters(&scan_inputs, &terms, &opts);
            if opts.file_checks.check_silent_truncation && opts.mode != glossarion_qa::QaScanMode::GlossaryOnly {
                tokio::runtime::Handle::current().block_on(eng.run_silent_truncation_check(
                    &jid,
                    &b,
                    &scan_inputs,
                    &opts.file_checks,
                    &mut report,
                ));
            }
            if eng
                .config
                .get_bool_any(&["qa_scanner_settings.check_ai_truncation_detection"], false)
                && opts.mode != glossarion_qa::QaScanMode::GlossaryOnly
            {
                tokio::runtime::Handle::current().block_on(eng.run_ai_truncation_check(
                    &jid,
                    &b,
                    &scan_inputs,
                    &mut report,
                ));
            }
            if eng.config.get_bool_any(&["qa_scanner_settings.check_glossary_names"], false) {
                eng.qa_glossary_name_check(&jid, &b, &scan_inputs, &mut report);
            }
            // AI image review of the Interactive Images pictures (the AI truncation checker's keys)
            if eng.config.get_bool_any(&[crate::image_review::ENABLED_KEY], false) {
                tokio::runtime::Handle::current().block_on(eng.run_ai_image_review(&jid, &b));
            }
            if opts.cache.show_stats {
                // `cache_show_stats`: the caches' hit / miss counts after the scan.
                eng.bus.log_stage(
                    &jid,
                    &b.id,
                    "qa",
                    "info",
                    "qa_cache_stats",
                    format!(
                        "\u{1F4CA} Cache Performance Statistics:\n{}",
                        glossarion_qa::cache::stats_lines().join("\n")
                    ),
                    None,
                );
            }
            for rep in &report.chapters {
                let _ = eng.progress.set_chapter_qa(&b.id, &rep.id, rep.qa_failed, &rep.issues);
                eng.bus.emit_chapter_updated(
                    &jid,
                    &b.id,
                    &rep.id,
                    if rep.qa_failed { "qa_failed" } else { "completed" },
                    "",
                    rep.qa_failed,
                    "",
                    1,
                );
            }
            let report_path = out_dir.join("qa_report.json");
            let html_report_path = out_dir.join("qa_report.html");
            // report_format: "summary" logs the totals and saves scan_summary.txt, "verbose" adds
            // text samples and a detailed text report; qa_report.json is always written for the UI.
            if opts.file_checks.report_format == "summary" {
                for line in qa_summary_text(&report).lines().filter(|l| !l.trim().is_empty() && !l.starts_with('=')) {
                    eng.bus.log_stage(&jid, &b.id, "qa", "info", "qa_summary", format!("   {line}"), None);
                }
            }
            let saved = if qa_auto_save_report(&eng.config) {
                std::fs::create_dir_all(out_dir)?;
                atomic_write(&report_path, serde_json::to_string_pretty(&report)?)?;
                match opts.file_checks.report_format.as_str() {
                    "summary" => {
                        atomic_write(&out_dir.join("scan_summary.txt"), qa_summary_text(&report))?;
                        "saved scan_summary.txt & qa_report.json"
                    }
                    format => {
                        atomic_write(&html_report_path, glossarion_qa::render_qa_report_html(&b.title, &report))?;
                        if format == "verbose" {
                            let (verbose_json, detailed) = qa_verbose_reports(&report, &scan_inputs);
                            atomic_write(&out_dir.join("qa_report_verbose.json"), verbose_json)?;
                            atomic_write(&out_dir.join("detailed_report.txt"), detailed)?;
                            "saved qa_report.html, qa_report.json, qa_report_verbose.json & detailed_report.txt"
                        } else {
                            "saved qa_report.html & qa_report.json"
                        }
                    }
                }
            } else {
                // Automatically Save Report After Scan is off: no report files. An older report
                // would show stale results in the QA tab, so it is removed; the chapters' QA
                // results stay in the progress file.
                let _ = std::fs::remove_file(&report_path);
                let _ = std::fs::remove_file(&html_report_path);
                "reports not saved (auto-save disabled)"
            };
            eng.bus.log_stage(
                &jid,
                &b.id,
                "qa",
                "info",
                "qa_done",
                format!(
                    "✅ QA scan ({mode:?}) complete: {} / {} chapters flagged ({saved})",
                    report.flagged_count, report.total_chapters
                ),
                None,
            );
            Ok(report)
        })
        .await??;
        Ok(report)
    }

    fn build_spine_header_infos(
        book: &BookRecord,
        chapters: &[glossarion_core::progress::ChapterProgress],
        only_existing_outputs: bool,
    ) -> Vec<crate::headers::SpineHeaderInfo> {
        crate::headers::spine_header_infos(
            Path::new(&book.source_path),
            Path::new(&book.output_folder),
            chapters,
            only_existing_outputs,
        )
    }

    /// The chapter this job translated last of the book: its later requests (refinement, headers) have
    /// that chapter's genders, as in PySide6.
    fn last_translated(&self, job_id: &str, book_id: &str) -> Option<RequestChapter> {
        let last = self.last_translated.lock().unwrap();
        last.as_ref().filter(|(job, book, _)| job == job_id && book == book_id).map(|(_, _, chapter)| chapter.clone())
    }

    async fn translate_headers_inline(
        &self,
        job_id: &str,
        book: &BookRecord,
        force_retranslate: bool,
        only_existing_outputs: bool,
        update_html_files: bool,
        toc_per_batch: Option<i64>,
        cancel: &CancellationToken,
    ) -> Result<crate::headers::BatchHeaderOutcome> {
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let book_clone = book.clone();
        let spine = tokio::task::spawn_blocking(move || {
            Self::build_spine_header_infos(&book_clone, &chapters, only_existing_outputs)
        })
        .await?;

        let model_spec = self
            .config
            .get_str("model")
            .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let rotators = build_context_rotators(
            &self.config,
            &self.providers,
            KeyContext::Metadata,
            &model_spec,
        );

        let last_file = self.last_translated(job_id, &book.id).map(|c| c.file).unwrap_or_default();
        crate::headers::translate_book_headers(
            &self.config,
            &self.providers,
            &self.bus,
            &rotators,
            job_id,
            &book.id,
            Path::new(&book.output_folder),
            &spine,
            &self.glossary,
            &model_spec,
            force_retranslate,
            // `update_html_headers`: off keeps the translated headers in translated_headers.txt only
            update_html_files
                && crate::tsettings::Settings::new(&self.config).boolean("update_html_headers", true),
            toc_per_batch,
            &last_file,
            cancel,
        )
        .await
    }

    /// Downloads the remote images the translated chapter files refer to and points the files at the
    /// local copies (`_localize_remote_images`).
    async fn localize_remote_images_inline(
        &self,
        job_id: &str,
        book: &BookRecord,
        settings: crate::remote_images::RemoteImageSettings,
    ) {
        let out_dir = PathBuf::from(&book.output_folder);
        let files: Vec<PathBuf> = match self.progress.list_chapters(&book.id) {
            Ok((_, chapters)) => chapters
                .iter()
                .filter(|c| !c.output_file.is_empty())
                .map(|c| out_dir.join(&c.output_file))
                .filter(|p| p.is_file())
                .collect(),
            Err(_) => return,
        };
        let docs: Vec<(PathBuf, String)> = files
            .into_iter()
            .filter_map(|p| std::fs::read_to_string(&p).ok().map(|h| (p, h)))
            .collect();
        let urls = crate::remote_images::collect_remote_urls(docs.iter().map(|(_, h)| h.as_str()));
        if urls.is_empty() {
            self.bus.log_stage(job_id, &book.id, "compile", "info", "remote_images_none",
                "Remote image download enabled: no HTTP/HTTPS image URLs found", None);
            return;
        }
        self.bus.log_stage(job_id, &book.id, "compile", "info", "remote_images_start",
            format!(
                "⏱️ Remote image download pacing: {} thread(s), {}s between request starts ({} image(s))",
                settings.workers.min(urls.len()),
                settings.interval_secs,
                urls.len()
            ),
            None,
        );
        let outcome = crate::remote_images::localize(&out_dir, &urls, settings).await;
        for (path, html) in &docs {
            let updated = crate::remote_images::replace_remote_refs(html, &outcome.replacements);
            if &updated != html {
                let _ = atomic_write(path, updated);
            }
        }
        for err in &outcome.failed {
            self.bus.log_stage(job_id, &book.id, "compile", "warn", "remote_image_failed",
                format!("⚠️ Remote image download failed: {err}"), None);
        }
        self.bus.log_stage(job_id, &book.id, "compile", "info", "remote_images_done",
            format!(
                "🖼️ Remote images: {} downloaded, {} reused, {} failed",
                outcome.downloaded,
                outcome.reused,
                outcome.failed.len()
            ),
            None,
        );
    }

    pub(crate) async fn compile_book_output_inline(
        &self,
        job_id: &str,
        book: &BookRecord,
        cancel: &CancellationToken,
        pdf_after_epub: bool,
    ) -> Result<PathBuf> {
        self.check_source_inline(job_id, book).await;
        let src_ext = Path::new(&book.source_path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "epub".into());

        // Table of contents (Glossarion's "Use & Translate TOC / PDF Bookmarks"): `use_toc_ncx` builds
        // the output TOC from the book's own TOC labels (off: from each translated chapter's heading),
        // `translate_toc_ncx` translates those labels, `toc_ncx_per_batch` labels per request.
        let (use_toc, translate_toc, toc_per_batch) = {
            let s = crate::tsettings::Settings::new(&self.config);
            let use_toc = s.boolean("use_toc_ncx", true);
            (use_toc, use_toc && s.boolean("translate_toc_ncx", true), s.int("toc_ncx_per_batch", -1))
        };
        let batch_headers = self.config.get_bool_any(&["batch_translate_headers"], true);
        // Legacy-parity: before compiling EPUB, run batch header translation (or reuse
        // `translated_headers.txt` / `TOC.txt`) for translated chapters when enabled; with only TOC
        // translation on, the labels are translated for the TOC and the chapter files are left alone.
        if !glossarion_core::book_formats::is_cue_book_ext(&src_ext)
            && !matches!(src_ext.as_str(), "txt" | "md")
            && (batch_headers || translate_toc)
        {
            self.update_job_phase(job_id, "Translating Chapter Headers");
            let toc_only = (!batch_headers).then_some(toc_per_batch);
            if let Err(e) = self
                .translate_headers_inline(job_id, book, false, true, batch_headers, toc_only, cancel)
                .await
            {
                self.bus.log_stage(
                    job_id,
                    &book.id,
                    "compile",
                    "warn",
                    "compile_headers_warn",
                    format!(
                        "⚠️ Batch header translation skipped during compile ({e}); continuing with existing chapter headings"
                    ),
                    None,
                );
            }
            self.update_job_phase(job_id, "Compiling Output");
        }

        // Glossary name check: the translated titles, TOC labels and metadata before they go into the book
        if !glossarion_core::book_formats::is_cue_book_ext(&src_ext) && !matches!(src_ext.as_str(), "txt" | "md") && !cancel.is_cancelled() {
            self.glossary_name_check_titles(job_id, book, cancel).await;
        }

        // "Download Remote Image URLs": HTTP/HTTPS images of the translated chapters become local PNGs
        let remote_settings = crate::remote_images::RemoteImageSettings::from_config(&self.config);
        if remote_settings.enabled && src_ext == "epub" && !cancel.is_cancelled() {
            self.localize_remote_images_inline(job_id, book, remote_settings).await;
        }

        let eng = self.clone();
        let b = book.clone();
        let jid = job_id.to_string();
        tokio::task::spawn_blocking(move || -> Result<PathBuf> {
            let out_dir = Path::new(&b.output_folder);
            let (_, chapters) = eng.progress.list_chapters(&b.id)?;
            let src_path = Path::new(&b.source_path);
            let ext = src_path
                .extension()
                .map(|e| e.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_else(|| "epub".into());

            // 1. SRT / VTT Subtitle Rebuild via `glossarion_core::srt`!
            if glossarion_core::book_formats::is_cue_book_ext(&ext) && src_path.is_file() {
                let mut translated_cues = Vec::new();
                for ch in &chapters {
                    let out_path = out_dir.join(&ch.output_file);
                    if out_path.is_file() {
                        let html = std::fs::read_to_string(&out_path)?;
                        translated_cues.extend(
                            glossarion_core::srt::extract_translated_cues_from_html(&html),
                        );
                    }
                }
                let (out_sub, replaced) = glossarion_core::book_formats::rebuild_cue_output(
                    src_path,
                    &translated_cues,
                    out_dir,
                )?;
                eng.bus.log_stage(
                    &jid,
                    &b.id,
                    "compile",
                    "info",
                    "compile_done",
                    format!(
                        "📦 Rebuilt {replaced} subtitle cues to {}",
                        out_sub.display()
                    ),
                    None,
                );
                return Ok(out_sub);
            }

            // 2. TXT / MD Combined Output
            if matches!(ext.as_str(), "txt" | "md") {
                let mut combined_txt = String::new();
                let mut count = 0usize;
                for ch in &chapters {
                    let out_path = out_dir.join(&ch.output_file);
                    if out_path.is_file() {
                        let html = std::fs::read_to_string(&out_path)?;
                        let paras = glossarion_qa::split_paragraphs(&html);
                        if !combined_txt.is_empty() {
                            combined_txt.push_str("\n\n");
                        }
                        combined_txt.push_str(&paras.join("\n\n"));
                        count += 1;
                    }
                }
                if count == 0 {
                    anyhow::bail!("No translated chapters found in {}", out_dir.display());
                }
                let stem = src_path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "book".into());
                let out_txt = out_dir.join(format!("{stem}_translated.{ext}"));
                atomic_write(&out_txt, combined_txt)?;
                eng.bus.log_stage(
                    &jid,
                    &b.id,
                    "compile",
                    "info",
                    "compile_done",
                    format!("📦 Compiled {count} chapters to {}", out_txt.display()),
                    None,
                );
                return Ok(out_txt);
            }

            // 3. EPUB 3 Compilation (applies `translated_headers.txt` / `TOC.txt` + optional prepend pattern
            // consistently to chapter `<title>`, `<h1>`–`<h3>`, `nav.xhtml`, and `toc.ncx`)
            // the cached titles moved to this book's chapter numbers first (PySide6's compile
            // renumbers translated_headers.txt the same way), never taken by position alone
            let header_spine = Self::build_spine_header_infos(&b, &chapters, false);
            if ext == "epub" {
                if let Ok(true) = crate::headers::rekey_header_file(out_dir, &header_spine) {
                    eng.bus.log_stage(&jid, &b.id, "compile", "info", "compile_headers_rekeyed",
                        "🔗 Renumbered translated_headers.txt to the source EPUB's chapters", None);
                }
            }
            let cached_headers = crate::headers::load_compile_headers(out_dir, &header_spine);
            let prepend_pattern = eng
                .config
                .get_str("batch_header_prepend_number_pattern")
                .unwrap_or_default();
            let header_settings = crate::tsettings::Settings::new(&eng.config);
            let update_html_headers = header_settings.boolean("update_html_headers", true);
            let allow_p_fallback = header_settings.boolean("use_p_tag_toc_fallback", false);
            // the source TOC labels, for TOC deduplication on source titles
            let source_spine_titles: Vec<String> = if ext == "epub" {
                glossarion_core::epub::inspect_epub(src_path)
                    .map(|m| m.spine.into_iter().map(|s| s.title).collect())
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let mut compile_chapters = Vec::new();
            for ch in chapters.iter() {
                let out_path = if ch.output_file.is_empty() {
                    out_dir.join(format!("chapter_{:04}.html", ch.spine_index + 1))
                } else {
                    let p = PathBuf::from(&ch.output_file);
                    if p.is_absolute() {
                        p
                    } else {
                        out_dir.join(p)
                    }
                };
                if out_path.is_file() {
                    let raw_html = std::fs::read_to_string(&out_path)?;
                    let toc_offset = compile_chapters.len();
                    let cached_header = cached_headers.get(&ch.key).map(String::as_str);
                    let final_heading = crate::headers::resolve_compile_chapter_title(
                        cached_header,
                        &raw_html,
                        &ch.title,
                        &prepend_pattern,
                        toc_offset,
                        allow_p_fallback,
                    );
                    let has_cached_header = cached_header.is_some();
                    // the chapter's own heading is only rewritten while `update_html_headers` is on
                    let html = if update_html_headers
                        && ((has_cached_header && (batch_headers || !translate_toc))
                            || !prepend_pattern.trim().is_empty())
                    {
                        crate::headers::rewrite_html_header(&raw_html, &final_heading).0
                    } else {
                        raw_html
                    };
                    let toc_title = crate::chapter_rules::toc_entry_title(use_toc, translate_toc, &final_heading, &ch.title, &html);
                    compile_chapters.push(glossarion_core::epub_compiler::CompileChapter {
                        id: ch.key.clone(),
                        title: toc_title,
                        html,
                        source_title: source_spine_titles
                            .get(ch.spine_index.max(0) as usize)
                            .filter(|t| !t.trim().is_empty())
                            .cloned()
                            .unwrap_or_else(|| ch.title.clone()),
                    });
                }
            }
            if compile_chapters.is_empty() {
                anyhow::bail!(
                    "No translated chapters found to compile in {}",
                    out_dir.display()
                );
            }
            let meta_json: Option<Value> = std::fs::read_to_string(out_dir.join("metadata.json"))
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok());
            let final_title = meta_json
                .as_ref()
                .and_then(|v| {
                    v.get("translated_title")
                        .or_else(|| v.get("title"))
                        .and_then(|x| x.as_str())
                })
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(String::from)
                .or_else(|| b.translated_title.clone().filter(|s| !s.trim().is_empty()))
                .unwrap_or_else(|| b.title.clone());
            let safe_name: String = final_title
                .chars()
                .map(|c| {
                    if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let epub_out = out_dir.join(format!("{}_translated.epub", safe_name.trim()));
            let custom_css = eng
                .config
                .get_str("epub_css_override_path")
                .filter(|s| !s.trim().is_empty())
                .map(PathBuf::from);
            let source_epub_opt =
                (src_path.is_file() && ext == "epub").then(|| src_path.to_path_buf());
            let lang_code = eng
                .config
                .get_str("output_language")
                .map(|l| l.chars().take(2).collect::<String>().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "en".into());

            let compiled = glossarion_core::epub_compiler::compile_epub(
                &glossarion_core::epub_compiler::CompileEpubRequest {
                    title: final_title,
                    author: b.author.clone(),
                    language: lang_code,
                    description: meta_json
                        .as_ref()
                        .and_then(|v| v.get("description").and_then(|x| x.as_str()))
                        .unwrap_or("")
                        .to_string(),
                    subjects: meta_json
                        .as_ref()
                        .and_then(|v| v.get("subjects").and_then(|x| x.as_array()))
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_str().map(String::from))
                                .collect()
                        })
                        .unwrap_or_default(),
                    publisher: meta_json
                        .as_ref()
                        .and_then(|v| v.get("publisher").and_then(|x| x.as_str()))
                        .unwrap_or("")
                        .to_string(),
                    cover_path: None,
                    source_epub: source_epub_opt,
                    custom_css_path: custom_css,
                    extra_assets: {
                        let mut assets = crate::remote_images::referenced_remote_pngs(
                            out_dir,
                            compile_chapters.iter().map(|c| c.html.as_str()),
                        );
                        // pictures translated pages link to that a replaced source EPUB dropped
                        // (kept_images/; the build takes the source's images first)
                        if ext == "epub" {
                            for p in glossarion_qa::kept_images::kept_assets(
                                out_dir,
                                compile_chapters.iter().map(|c| c.html.as_str()),
                            ) {
                                if !assets.contains(&p) {
                                    assets.push(p);
                                }
                            }
                        }
                        // a PDF's page images (saved to <output>/images by the import)
                        if ext == "pdf" {
                            for p in crate::remote_images::referenced_output_images(
                                out_dir,
                                compile_chapters.iter().map(|c| c.html.as_str()),
                            ) {
                                if !assets.contains(&p) {
                                    assets.push(p);
                                }
                            }
                        }
                        assets
                    },
                    chapters: compile_chapters.clone(),
                    output_path: epub_out,
                    options: glossarion_core::epub_compiler::EpubBuildOptions::from_config(
                        &eng.config,
                        out_dir,
                    ),
                },
            )?;
            // Markdown / plain text sidecars of the translated chapters (MD/ and TXT/)
            let do_md = eng.config.get_bool_any(&["output_md"], false);
            let do_txt = eng.config.get_bool_any(&["output_txt"], false);
            if do_md || do_txt {
                let (ok, failed, total) =
                    glossarion_core::sidecar::generate_for_output_dir(out_dir, do_md, do_txt);
                eng.bus.log_stage(
                    &jid,
                    &b.id,
                    "compile",
                    "info",
                    "compile_sidecars",
                    format!("📝 MD/TXT sidecars: {ok} of {total} chapters written ({failed} failed)"),
                    None,
                );
            }
            // PDF output: the Export PDF action, "Enable PDF Output", or a PDF book set to PDF output
            let want_pdf = pdf_after_epub
                || eng.config.get_bool_any(&["enable_pdf_output"], false)
                || (ext == "pdf"
                    && eng
                        .config
                        .get_str("pdf_output_format")
                        .map(|s| !s.trim().eq_ignore_ascii_case("epub"))
                        .unwrap_or(true));
            if want_pdf {
                let pdf_out = compiled.with_extension("pdf");
                let opts =
                    glossarion_core::pdf_writer::PdfOptions::from_config(&eng.config, &b.author);
                let _ = match glossarion_core::pdf_writer::epub_to_pdf(&compiled, &pdf_out, &opts) {
                    Ok(pages) => eng.bus.log_stage(
                        &jid,
                        &b.id,
                        "compile",
                        "info",
                        "compile_pdf",
                        format!("📄 Wrote {pages} PDF pages to {}", pdf_out.display()),
                        None,
                    ),
                    Err(e) => eng.bus.log_stage(
                        &jid,
                        &b.id,
                        "compile",
                        "warn",
                        "compile_pdf_failed",
                        format!("⚠️ PDF output failed: {e}"),
                        None,
                    ),
                };
            }
            eng.bus.log_stage(
                &jid,
                &b.id,
                "compile",
                "info",
                "compile_done",
                format!(
                    "📦 Compiled {} chapters to {}",
                    compile_chapters.len(),
                    compiled.display()
                ),
                None,
            );
            Ok(compiled)
        })
        .await?
    }

    /// Standalone Multipass Refinement job (`kind = "refine"` — Refine Only without re-translating!).
    /// Multipass Refinement / the Refinement output mode on a book: the run's chapter selection and
    /// (`apply_range`) chapter range, then (`prescan`) a QA scan of those chapters with the
    /// configured scan mode and QA settings (PySide6 scans before it picks QA-failed targets).
    #[allow(clippy::too_many_arguments)]
    async fn run_refinement(
        &self,
        job_id: &str,
        book: &BookRecord,
        mode: &str,
        chapter_keys: Option<&[String]>,
        apply_range: bool,
        multipass_active: bool,
        force: bool,
        prescan: bool,
        cancel: &CancellationToken,
        soft_stop: &AtomicBool,
    ) -> Result<crate::refinement::RefinementSummary> {
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let mut selected: Vec<&glossarion_core::progress::ChapterProgress> = chapters.iter().collect();
        if let Some(keys) = chapter_keys.filter(|k| !k.is_empty()) {
            selected.retain(|c| keys.iter().any(|k| k == &c.key));
        }
        let mut range_active = false;
        if apply_range {
            let raw = self.config.get_str("chapter_range").unwrap_or_default();
            if let Some(ranges) = parse_chapter_range(&raw) {
                range_active = true;
                let numbers = book_chapter_numbers(&self.config, book, &chapters);
                let before = selected.len();
                selected.retain(|c| numbers.in_ranges(c, &ranges));
                self.bus.log_stage(
                    job_id,
                    &book.id,
                    "refine",
                    "info",
                    "chapter_range",
                    format!("🎯 Chapter range filter '{raw}' active: {} of {before} chapters selected for refinement", selected.len()),
                    None,
                );
            }
        }
        let keys: Vec<String> = selected.iter().map(|c| c.key.clone()).collect();
        if prescan && !keys.is_empty() && !(cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst)) {
            let scan_mode = self.config.get_str("scan_phase_mode").unwrap_or_else(|| "quick-scan".into());
            self.bus.log_stage(
                job_id,
                &book.id,
                "refine",
                "info",
                "refine_prescan",
                format!("🔍 QA scan ({scan_mode}) of {} chapter(s) before refinement", keys.len()),
                None,
            );
            self.run_qa_scan_inline(job_id, book, &scan_mode, Some(&keys)).await?;
        }
        let last_translated = self.last_translated(job_id, &book.id);
        run_multipass_refinement(
            &self.config,
            &self.glossary,
            &self.progress,
            &self.providers,
            &self.bus,
            job_id,
            book,
            crate::refinement::RefinementOptions {
                mode_override: Some(mode),
                chapter_keys: Some(&keys),
                force,
                multipass_active,
                last_translated: last_translated.as_ref(),
                range_active,
            },
            cancel,
            soft_stop,
            |done, total, failed| {
                let pct = if total > 0 { ((done as f64 / total as f64) * 1000.0).round() / 10.0 } else { 100.0 };
                self.update_job_progress(job_id, JobProgress { completed: done, total, failed, percent: pct, eta_seconds: None });
            },
        )
        .await
    }

    pub fn submit_refinement_job(
        &self,
        book_id_or_path: String,
        mode_override: Option<String>,
        chapter_keys: Option<Vec<String>>,
        force: bool,
    ) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let (_, mut chapters) = self.progress.list_chapters(&book.id)?;
        let mode_label = mode_override
            .clone()
            .or_else(|| self.config.get_str("multipass_refinement_mode"))
            .unwrap_or_else(|| "full".into());
        let norm_mode = match mode_label.to_ascii_lowercase().as_str() {
            "full" | "full_with_raw" | "failed" | "partial" | "partial.b" | "partial.b2" => {
                mode_label.to_ascii_lowercase()
            }
            "partial.a" => "partial".into(),
            "partial.c" => "full".into(),
            _ => "full".into(),
        };
        if let Some(ref filter) = chapter_keys {
            if !filter.is_empty() {
                chapters.retain(|c| filter.iter().any(|k| k == &c.key));
            }
        }
        let out_dir = Path::new(&book.output_folder);
        let initial_eligible = chapters
            .iter()
            .filter(|ch| {
                out_dir.join(&ch.output_file).is_file()
                    && (force || ch.refinement_status != "refined")
                    && (norm_mode != "failed" || ch.needs_qa_retry())
            })
            .count();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "refine".into(),
            state: "running".into(),
            phase: format!("Multipass Refinement ({mode_label})"),
            inputs: vec![book.source_path.clone()],
            progress: JobProgress {
                completed: 0,
                total: initial_eligible,
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;

        let engine = self.clone();
        let jid = job_id.clone();
        let (books, chapter_keys) = match self.video_language_books(&book)? {
            Some(languages) => (languages, None),
            None => (vec![book], chapter_keys),
        };
        tokio::spawn(async move {
            let mut res = Ok(());
            for book in &books {
                let engine = engine.for_book(book);
                res = engine
                    .run_refinement(&jid, book, &norm_mode, chapter_keys.as_deref(), false, true, force, true, &cancel, &soft_stop)
                    .await
                    .map(|_| ());
                if res.is_err() || cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                    break;
                }
            }
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// Standalone Glossary job (`action = "extract"` or `action = "refine"` for real LLM refinement).
    pub fn submit_glossary_job(
        &self,
        book_id_or_path: String,
        action: String,
        force_refine: bool,
    ) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let is_refine = action.eq_ignore_ascii_case("refine");
        let (init_completed, init_total) = if is_refine {
            (0, 0)
        } else {
            let max_ch = self
                .config
                .get_u64_any(&["glossary_max_chapters", "max_chapters_for_glossary"], 0)
                as usize;
            let total_sel = if max_ch > 0 && chapters.len() > max_ch {
                max_ch
            } else {
                chapters.len()
            };
            let already_done = self
                .glossary
                .completed_extraction_keys(&book.id)
                .unwrap_or_default();
            let done_cnt = chapters
                .iter()
                .take(total_sel)
                .filter(|ch| already_done.contains(&ch.key))
                .count();
            (done_cnt, total_sel)
        };
        let init_pct = if init_total > 0 {
            ((init_completed as f64 / init_total as f64) * 1000.0).round() / 10.0
        } else {
            0.0
        };
        let info = JobInfo {
            id: job_id.clone(),
            kind: "glossary".into(),
            state: "running".into(),
            phase: if is_refine {
                "Refining Glossary (LLM)".into()
            } else {
                "Extracting Glossary".into()
            },
            inputs: vec![book.source_path.clone()],
            progress: JobProgress {
                completed: init_completed,
                total: init_total,
                failed: 0,
                percent: init_pct,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;

        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res: Result<()> = if is_refine {
                run_glossary_refinement(
                    &engine.config,
                    &engine.glossary,
                    &engine.providers,
                    &engine.bus,
                    &jid,
                    &book,
                    &cancel,
                    force_refine,
                    |done, total| {
                        let pct = if total > 0 {
                            ((done as f64 / total as f64) * 1000.0).round() / 10.0
                        } else {
                            100.0
                        };
                        engine.update_job_progress(
                            &jid,
                            JobProgress {
                                completed: done,
                                total,
                                failed: 0,
                                percent: pct,
                                eta_seconds: None,
                            },
                        );
                    },
                )
                .await
                .map(|_| ())
            } else {
                // the same source fingerprint as translation: a replaced EPUB's chapters are read again
                let chapters = match engine.check_source_inline(&jid, &book).await {
                    Some(check) if check.rows.is_some() => {
                        // the chapters asked for that are still in the book, at their new places
                        let asked: std::collections::HashSet<String> =chapters.iter().map(|c| c.key.clone()).collect();
                        match engine.progress.list_chapters(&book.id) {
                            Ok((_, rows)) => rows.into_iter().filter(|c| asked.contains(&c.key)).collect(),
                            Err(_) => chapters,
                        }
                    }
                    _ => chapters,
                };
                let mode = glossarion_core::glossary_rules::auto_glossary_mode(&engine.config)
                    .filter(|m| matches!(m.as_str(), "minimal" | "balanced" | "full"))
                    .unwrap_or_else(|| "balanced".into());
                let summary_g = run_glossary_extraction(
                    &engine.config,
                    &engine.glossary,
                    &engine.providers,
                    &engine.bus,
                    &jid,
                    &book,
                    &chapters,
                    &mode,
                    &cancel,
                    &soft_stop,
                    |done, total| {
                        let pct = if total > 0 {
                            ((done as f64 / total as f64) * 1000.0).round() / 10.0
                        } else {
                            100.0
                        };
                        engine.update_job_progress(
                            &jid,
                            JobProgress {
                                completed: done,
                                total,
                                failed: 0,
                                percent: pct,
                                eta_seconds: None,
                            },
                        );
                    },
                )
                .await;
                match summary_g {
                    Ok(s) => {
                        let wait_for_100 = engine
                            .config
                            .get_bool_any(&["glossary_refinement_wait_for_completion"], false);
                        let extraction_complete =
                            s.chapters_total == 0 || s.chapters_processed >= s.chapters_total;
                        if engine
                            .config
                            .get_bool_any(&["glossary_refinement_enabled"], false)
                            && s.total_terms > 0
                            && !cancel.is_cancelled()
                            && !soft_stop.load(Ordering::SeqCst)
                        {
                            if wait_for_100 && !extraction_complete {
                                engine.bus.log_stage(
                                    &jid,
                                    &book.id,
                                    "glossary",
                                    "info",
                                    "glossary_refine_deferred",
                                    format!(
                                        "⏸️ Deferring automatic glossary refinement until extraction is 100% complete ({}/{} chapters).",
                                        s.chapters_processed, s.chapters_total
                                    ),
                                    None,
                                );
                                Ok(())
                            } else {
                                engine.update_job_phase(&jid, "Refining Glossary (LLM)");
                                run_glossary_refinement(
                                    &engine.config,
                                    &engine.glossary,
                                    &engine.providers,
                                    &engine.bus,
                                    &jid,
                                    &book,
                                    &cancel,
                                    false,
                                    |done, total| {
                                        let pct = if total > 0 {
                                            ((done as f64 / total as f64) * 1000.0).round() / 10.0
                                        } else {
                                            100.0
                                        };
                                        engine.update_job_progress(
                                            &jid,
                                            JobProgress {
                                                completed: done,
                                                total,
                                                failed: 0,
                                                percent: pct,
                                                eta_seconds: None,
                                            },
                                        );
                                    },
                                )
                                .await
                                .map(|_| ())
                            }
                        } else {
                            Ok(())
                        }
                    }
                    Err(e) => Err(e),
                }
            };
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// Parallel EPUB Glossary: extract the glossary of `book_id` (the raw EPUB's book) from the
    /// wrapped raw / translated pairs (`chapters`, see `parallel_epub::write_pair_documents`) with the
    /// pair's system prompt.
    pub fn submit_parallel_epub_glossary_job(
        &self,
        book_id_or_path: String,
        chapters: Vec<glossarion_core::progress::ChapterProgress>,
        system_prompt: String,
    ) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "glossary".into(),
            state: "running".into(),
            phase: "Extracting Glossary (Parallel EPUB)".into(),
            inputs: vec![book.source_path.clone()],
            progress: JobProgress {
                completed: 0,
                total: chapters.len(),
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            // The pair prompt always goes through the Balanced/Full builder (PySide6 puts it in
            // GLOSSARY_SYSTEM_PROMPT for extract_glossary_from_epub.build_prompt), so Minimal runs
            // as Balanced: no Minimal builder, no smart filter cutting up the wrapped pair files.
            let mode = crate::parallel_epub::extraction_mode(
                glossarion_core::glossary_rules::auto_glossary_mode(&engine.config).as_deref(),
            );
            let res = crate::glossary_engine::run_glossary_extraction_with_prompt(
                &engine.config,
                &engine.glossary,
                &engine.providers,
                &engine.bus,
                &jid,
                &book,
                &chapters,
                &mode,
                Some(system_prompt.as_str()),
                &cancel,
                &soft_stop,
                |done, total| {
                    let pct = if total > 0 {
                        ((done as f64 / total as f64) * 1000.0).round() / 10.0
                    } else {
                        100.0
                    };
                    engine.update_job_progress(
                        &jid,
                        JobProgress {
                            completed: done,
                            total,
                            failed: 0,
                            percent: pct,
                            eta_seconds: None,
                        },
                    );
                },
            )
            .await
            .map(|_| ());
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    pub fn submit_qa_scan(&self, book_id_or_path: String, mode_str: String) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let books = self.video_language_books(&book)?.unwrap_or_else(|| vec![book.clone()]);
        let mut scannable_count = 0;
        for book in &books {
            let (_, chapters) = self.progress.list_chapters(&book.id)?;
            let out_dir = Path::new(&book.output_folder);
            scannable_count += chapters
                .iter()
                .filter(|c| !c.output_file.is_empty() && out_dir.join(&c.output_file).is_file())
                .count();
        }
        let info = JobInfo {
            id: job_id.clone(),
            kind: "qa".into(),
            state: "running".into(),
            phase: "QA Scanning".into(),
            inputs: vec![book.output_folder.clone()],
            progress: JobProgress {
                completed: 0,
                total: scannable_count,
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (_cancel, _soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let mut res = Ok(());
            let (mut scanned, mut flagged) = (0, 0);
            for book in &books {
                match engine.for_book(book).run_qa_scan_inline(&jid, book, &mode_str, None).await {
                    Ok(report) => {
                        scanned += report.total_chapters;
                        flagged += report.flagged_count;
                        engine.update_job_progress(
                            &jid,
                            JobProgress {
                                completed: scanned,
                                total: scanned.max(scannable_count),
                                failed: flagged,
                                percent: 100.0,
                                eta_seconds: None,
                            },
                        );
                        let out_dir = Path::new(&book.output_folder);
                        for name in ["qa_report.html", "qa_report.json"] {
                            let p = out_dir.join(name);
                            if p.is_file() {
                                engine.push_job_output(&jid, p.to_string_lossy().into_owned());
                            }
                        }
                    }
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            }
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// "Check glossary names in existing output…": a job that checks the book's saved chapters and
    /// its title files with NER (progress + Stop), records the findings in the book's report and,
    /// in any mode, changes nothing (fixes wait for the dialog's "Apply checked"). The result is
    /// saved for the review dialog (`glossary_name_check/review.json`, [`Self::glossary_name_review`]).
    pub fn submit_glossary_name_review(&self, book_id_or_path: String) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "glossary_names".into(),
            state: "running".into(),
            phase: "Checking glossary names".into(),
            inputs: vec![book.output_folder.clone()],
            progress: JobProgress { completed: 0, total: 0, failed: 0, percent: 0.0, eta_seconds: None },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, _soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res = engine.glossary_name_review_inline(&jid, &book, &cancel).await;
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    async fn glossary_name_review_inline(&self, job_id: &str, book: &BookRecord, cancel: &CancellationToken) -> Result<()> {
        use glossarion_qa::glossary_name_check as gnc;
        let folder = PathBuf::from(&book.output_folder);
        let log = self.name_check_log(job_id, &book.id, "qa");
        let settings = crate::name_check::settings(&self.config);
        let mut empty = serde_json::json!({
            "folder": book.output_folder, "mode": if settings.auto_fix { "auto" } else { "review" },
            "problem": "", "files": [], "report": "", "stopped": false,
        });
        let save = |review: &mut serde_json::Value| {
            review["book_id"] = serde_json::Value::String(book.id.clone());
            crate::name_check::save_review(&folder, review);
        };
        let rows = crate::name_check::glossary_rows(&self.glossary, &self.config, &book.id);
        let entries = gnc::build_entries(&rows, &settings.scope);
        if rows.is_empty() || entries.is_empty() {
            let problem = if rows.is_empty() { crate::name_check::NO_GLOSSARY } else { crate::name_check::NO_ENTRIES };
            log(format!("   ⏭️ Glossary name check: {problem}"));
            empty["problem"] = problem.into();
            save(&mut empty);
            return Ok(());
        }
        log(format!(
            "📖 Glossary name check (experimental): {} entries from {}",
            entries.entries.len(),
            crate::name_check::layer_names(&rows)
        ));
        let budget = crate::name_check::scan_max_workers(&self.config);
        let workers = gnc::chapter_workers(true, settings.workers, budget, crate::name_check::cores());
        // the dialog asked for this check: a load that failed before is tried again
        let Some(ner) = crate::name_check::resolve_ner(&self.data_dir, workers, &log, cancel, true).await else {
            if cancel.is_cancelled() {
                // stopped while the model was downloading: nothing failed
                empty["stopped"] = true.into();
                save(&mut empty);
                return Ok(());
            }
            empty["problem"] = crate::name_check::no_ner_text(&crate::name_check::ner_status(&self.data_dir).text).into();
            save(&mut empty);
            return Ok(());
        };
        let (_, chs) = self.progress.list_chapters(&book.id)?;
        let source_epub = PathBuf::from(&book.source_path);
        let mut chapters = Vec::new();
        for ch in &chs {
            let out_path = if ch.output_file.is_empty() {
                folder.join(format!("chapter_{:04}.html", ch.spine_index + 1))
            } else {
                let p = PathBuf::from(&ch.output_file);
                if p.is_absolute() { p } else { folder.join(p) }
            };
            if !out_path.is_file() {
                continue;
            }
            let source_html = crate::vision_prepass::read_ocr_chapter(&self.config, &folder, ch.spine_index)
                .unwrap_or_else(|| read_chapter_source(&source_epub, &ch.source_href).unwrap_or_default());
            if source_html.trim().is_empty() {
                continue;
            }
            chapters.push((gnc::html_to_text(&source_html), out_path));
        }
        log(format!("   🔎 Checking {} chapter(s) with the named-entity model (NER), {workers} at once", chapters.len()));
        let engine = self.clone();
        let jid = job_id.to_string();
        let stop = cancel.clone();
        let mode = if settings.auto_fix { "auto" } else { "review" };
        let dir = folder.clone();
        let mut review = tokio::task::spawn_blocking(move || {
            let tagger: Option<&dyn gnc::NameTagger> = Some(ner.as_ref());
            let progress = |done: usize, total: usize| {
                let percent = if total > 0 { ((done as f64 / total as f64) * 1000.0).round() / 10.0 } else { 100.0 };
                engine.update_job_progress(&jid, JobProgress { completed: done, total, failed: 0, percent, eta_seconds: None });
            };
            crate::name_check::review_folder(&dir, &chapters, &entries, tagger, mode, workers, &|| stop.is_cancelled(), &progress)
        })
        .await
        .map_err(|e| anyhow!("glossary name check failed: {e}"))?;
        let files = review["files"].as_array().map(Vec::len).unwrap_or(0);
        log(format!("   ✅ Glossary name check: {files} file(s) with names that differ from the glossary"));
        save(&mut review);
        if let Some(report) = review["report"].as_str().filter(|r| !r.is_empty()) {
            self.push_job_output(job_id, report.to_string());
        }
        Ok(())
    }

    /// The last "Check glossary names in existing output…" result of a book, if any.
    pub fn glossary_name_review(&self, book_id_or_path: &str) -> Result<Option<serde_json::Value>> {
        let book = self.db.get_book(book_id_or_path)?.ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        Ok(crate::name_check::load_review(Path::new(&book.output_folder)))
    }

    /// "Apply checked" in the review dialog (see [`crate::name_check::apply_checked`]).
    pub fn apply_glossary_name_fixes(&self, book_id_or_path: &str, items: &[serde_json::Value]) -> Result<serde_json::Value> {
        let book = self.db.get_book(book_id_or_path)?.ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        crate::name_check::apply_checked(Path::new(&book.output_folder), items)
    }

    /// The dialog's Preview of one finding (`item`: `{file, raw, variants, ...}`): the translation's
    /// snippets and, for a chapter, the source chapter's (see [`crate::name_check::preview`]).
    pub fn glossary_name_preview(&self, book_id_or_path: &str, item: &serde_json::Value) -> Result<serde_json::Value> {
        let book = self.db.get_book(book_id_or_path)?.ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let folder = PathBuf::from(&book.output_folder);
        let file = item.get("file").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let mut source_text = String::new();
        if !glossarion_qa::glossary_name_check::TITLE_FILES.contains(&file.as_str()) {
            let (_, chs) = self.progress.list_chapters(&book.id)?;
            let chapter = chs.iter().find(|ch| {
                let out = if ch.output_file.is_empty() {
                    format!("chapter_{:04}.html", ch.spine_index + 1)
                } else {
                    ch.output_file.clone()
                };
                Path::new(&out).file_name().map(|n| n.to_string_lossy() == file).unwrap_or(false)
            });
            if let Some(ch) = chapter {
                let source_html = crate::vision_prepass::read_ocr_chapter(&self.config, &folder, ch.spine_index)
                    .unwrap_or_else(|| read_chapter_source(Path::new(&book.source_path), &ch.source_href).unwrap_or_default());
                source_text = glossarion_qa::glossary_name_check::html_to_text(&source_html);
            }
        }
        crate::name_check::preview(&folder, item, &source_text)
    }

    /// The book's glossary_name_check/report.html, if it was written.
    pub fn glossary_name_report(&self, book_id_or_path: &str) -> Result<Option<String>> {
        let book = self.db.get_book(book_id_or_path)?.ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let path = glossarion_qa::glossary_name_check::report_path(Path::new(&book.output_folder));
        Ok(std::fs::read_to_string(path).ok())
    }

    pub fn submit_compile_epub(
        &self,
        book_id_or_path: String,
        pdf_after_epub: bool,
    ) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        if self.video_language_books(&book)?.is_some() || glossarion_core::db::language_book_parts(&book.id).is_some() {
            return self.submit_video_output(&book.id);
        }
        let job_id = Uuid::new_v4().to_string();
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let info = JobInfo {
            id: job_id.clone(),
            kind: "compile".into(),
            state: "running".into(),
            phase: "Compiling Output".into(),
            inputs: vec![book.output_folder.clone()],
            progress: JobProgress {
                completed: 0,
                total: chapters.len(),
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, _soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        let total = chapters.len();
        tokio::spawn(async move {
            let res = match engine
                .compile_book_output_inline(&jid, &book, &cancel, pdf_after_epub)
                .await
            {
                Ok(path) => {
                    engine.update_job_progress(
                        &jid,
                        JobProgress {
                            completed: total,
                            total,
                            failed: 0,
                            percent: 100.0,
                            eta_seconds: None,
                        },
                    );
                    engine.push_job_output(&jid, path.to_string_lossy().into_owned());
                    Ok(())
                }
                Err(e) => Err(e),
            };
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    pub fn submit_metadata_job(&self, book_id_or_path: String) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "metadata".into(),
            state: "running".into(),
            phase: "Translating Metadata".into(),
            inputs: vec![book.source_path.clone()],
            progress: JobProgress {
                completed: 0,
                total: 1,
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, _, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res = engine
                .translate_metadata_inline(&jid, &book, &cancel, true)
                .await;
            engine.update_job_progress(
                &jid,
                JobProgress {
                    completed: 1,
                    total: 1,
                    failed: 0,
                    percent: 100.0,
                    eta_seconds: None,
                },
            );
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// The book review generator (`review_generator.py`, `review_dialog.py`). `inputs` are the selected
    /// books in their order. Volume Mode (`review_volume_mode`) reviews them as one book; otherwise
    /// `all` reviews each one ("Review all Files"), else only the first ("Start Review").
    pub fn submit_review_job(&self, inputs: Vec<String>, all: bool) -> Result<JobInfo> {
        let mut books: Vec<BookRecord> = Vec::new();
        for input in &inputs {
            let book = self
                .db
                .get_book(input)?
                .ok_or_else(|| anyhow!("Book not found: {input}"))?;
            if !books.iter().any(|b| b.id == book.id) {
                books.push(book);
            }
        }
        if books.is_empty() {
            return Err(anyhow!("No file selected to review"));
        }
        let settings = crate::review::ReviewSettings::from_config(&self.config);
        let rules = crate::review::SpecialFileRules::from_config(&self.config);
        // _on_generate_all: Volume Mode (or a single input) runs the one review of Start Review
        let each = !settings.volume_mode && all && books.len() > 1;
        if !settings.volume_mode && !each {
            books.truncate(1);
        }
        let total = if each { books.len() } else { 1 };
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "review".into(),
            state: "running".into(),
            phase: if settings.volume_mode { "Generating Volume Review" } else { "Generating Review" }.into(),
            inputs: books.iter().map(|b| b.source_path.clone()).collect(),
            progress: JobProgress {
                completed: 0,
                total,
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res = engine
                .run_review_inline(&jid, books, settings, rules, each, cancel, soft_stop)
                .await;
            engine.finish_job(&jid, res);
        });
        Ok(info)
    }

    /// One review request through the Translation key pool (PySide6's review client:
    /// `create_client_with_multi_key_support(..., context='review')`).
    fn review_sender(
        &self,
        rotators: crate::dispatch::ContextRotators,
        model_spec: String,
        base_req: CompletionRequest,
        cancel: CancellationToken,
        job_id: String,
        book_id: String,
    ) -> impl Fn(String, String) -> futures::future::BoxFuture<'static, Result<crate::review::ReviewReply>>
           + Send
           + Sync
           + 'static {
        let engine = self.clone();
        move |system: String, user: String| {
            let engine = engine.clone();
            let rotators = rotators.clone();
            let model_spec = model_spec.clone();
            let cancel = cancel.clone();
            let job_id = job_id.clone();
            let book_id = book_id.clone();
            let mut req = base_req.clone();
            req.system_prompt = system;
            req.messages = vec![ChatMessage { role: "user".into(), content: user }];
            let fut: futures::future::BoxFuture<'static, Result<crate::review::ReviewReply>> = Box::pin(async move {
                let res = dispatch_completion(DispatchContext {
                    config: &engine.config,
                    providers: &engine.providers,
                    rotators: &rotators,
                    default_model_spec: &model_spec,
                    base_req: &req,
                    max_retries: 2,
                    cancel: &cancel,
                    soft_stop: None,
                    bus: Some(&engine.bus),
                    job_id: &job_id,
                    book_id: &book_id,
                    stage: "review",
                    tag: "review",
                    chapter_key: "review",
                    allow_streaming: true,
                    check_refusals: false,
                    retry_truncated: false,
                })
                .await?;
                Ok(crate::review::ReviewReply {
                    text: res.response.text,
                    finish_reason: res.response.finish_reason.unwrap_or_else(|| "stop".into()),
                    elapsed_secs: res.elapsed_secs,
                })
            });
            fut
        }
    }

    fn review_log(&self, job_id: &str, book_id: &str, text: String) {
        let level = if text.contains('❌') {
            "error"
        } else if text.contains('⚠') {
            "warn"
        } else {
            "info"
        };
        self.bus.log_stage(job_id, book_id, "review", level, "review", text, None);
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_review_inline(
        &self,
        job_id: &str,
        books: Vec<BookRecord>,
        settings: crate::review::ReviewSettings,
        rules: crate::review::SpecialFileRules,
        each: bool,
        cancel: CancellationToken,
        soft_stop: Arc<AtomicBool>,
    ) -> Result<()> {
        use crate::review::{review_log_prefix, review_paths_for, run_review, ReviewIo};
        use futures::StreamExt;

        let model_spec = self
            .config
            .get_str("model")
            .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let rotators = build_context_rotators(&self.config, &self.providers, KeyContext::Translation, &model_spec);
        let provider_id = {
            let reg = self.providers.lock().unwrap();
            reg.resolve_model(&model_spec).0.id.clone()
        };
        let (reasoning_effort, thinking_budget) = resolve_thinking_params(&self.config, &provider_id, &model_spec);
        let base_req = CompletionRequest {
            model: model_spec.clone(),
            temperature: Some(settings.temperature as f32),
            max_tokens: {
                let v = crate::tsettings::Settings::new(&self.config).int("max_output_tokens", 0);
                (v > 0).then_some(v.min(u32::MAX as i64) as u32)
            },
            reasoning_effort,
            thinking_budget,
            ..Default::default()
        };
        let pool_keys = (rotators.primary_pool_name == "multi").then(|| rotators.primary.len());
        let stopped = {
            let cancel = cancel.clone();
            let soft = soft_stop.clone();
            move || cancel.is_cancelled() || soft.load(Ordering::SeqCst)
        };
        let total = if each { books.len() } else { 1 };
        let progress = |done: usize, failed: usize| {
            self.update_job_progress(
                job_id,
                JobProgress {
                    completed: done,
                    total,
                    failed,
                    percent: if total > 0 { done as f64 / total as f64 * 100.0 } else { 100.0 },
                    eta_seconds: None,
                },
            )
        };

        if !each {
            // Start Review / Start Volume Review: one review of the first book, or of every volume
            let book_id = books[0].id.clone();
            let paths: Vec<PathBuf> = books.iter().map(|b| PathBuf::from(&b.source_path)).collect();
            let folders: Vec<PathBuf> = books.iter().map(|b| PathBuf::from(&b.output_folder)).collect();
            let out_paths = review_paths_for(&folders, settings.volume_mode);
            let send = self.review_sender(
                rotators.clone(),
                model_spec.clone(),
                base_req.clone(),
                cancel.clone(),
                job_id.to_string(),
                book_id.clone(),
            );
            let log = |m: String| self.review_log(job_id, &book_id, review_log_prefix(&m));
            let io = ReviewIo { send: &send, log: &log, stopped: &stopped, model: model_spec.clone(), pool_keys };
            let result = run_review(&paths, &rules, &settings, settings.chunk_workers(), &out_paths, &io).await;
            return match result {
                Some(_) => {
                    for p in &out_paths {
                        self.push_job_output(job_id, p.to_string_lossy().into_owned());
                    }
                    progress(1, 0);
                    Ok(())
                }
                None if stopped() => Ok(()),
                None => {
                    progress(0, 1);
                    Err(anyhow!("No review was generated (see the log)"))
                }
            };
        }

        // Review all Files (run_all_reviews): one review per book, batch size at a time
        let sep = "═".repeat(50);
        let workers = settings.batch_size.min(total).max(1);
        if workers > 1 {
            self.review_log(job_id, "", format!("🔄 Running {workers} reviews in parallel...\n"));
        }
        let run_one = |idx: usize, book: BookRecord| {
            let (send, sep, model_spec) = (
                self.review_sender(
                    rotators.clone(),
                    model_spec.clone(),
                    base_req.clone(),
                    cancel.clone(),
                    job_id.to_string(),
                    book.id.clone(),
                ),
                sep.clone(),
                model_spec.clone(),
            );
            let (settings, rules, stopped) = (&settings, &rules, &stopped);
            async move {
                let path = PathBuf::from(&book.source_path);
                let basename = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.review_log(job_id, &book.id, format!("\n{sep}\n📖 [{}/{total}] {basename}\n{sep}", idx + 1));
                if stopped() {
                    self.review_log(job_id, &book.id, format!("⏹️ Skipped (stopped): {basename}"));
                    return (idx, None, Vec::new());
                }
                let out_paths = review_paths_for(&[PathBuf::from(&book.output_folder)], false);
                let log = |m: String| self.review_log(job_id, &book.id, format!("[{basename}] {m}"));
                let io = ReviewIo { send: &send, log: &log, stopped, model: model_spec, pool_keys };
                let result = run_review(&[path.clone()], rules, settings, settings.batch_size, &out_paths, &io).await;
                self.review_log(job_id, &book.id, format!("✅ Done: {basename}"));
                (idx, result, out_paths)
            }
        };
        let mut completed = 0usize;
        let mut errors = 0usize;
        {
            let mut stream = futures::stream::iter(books.into_iter().enumerate().map(|(i, b)| run_one(i, b)))
                .buffer_unordered(workers);
            while let Some((_idx, result, out_paths)) = stream.next().await {
                completed += 1;
                if result.is_some() {
                    for p in &out_paths {
                        self.push_job_output(job_id, p.to_string_lossy().into_owned());
                    }
                } else if !stopped() {
                    errors += 1;
                }
                progress(completed, errors);
                if stopped() {
                    break;
                }
            }
        }
        self.review_log(
            job_id,
            "",
            format!("\n{sep}\n📊 Finished: {completed}/{total} reviews ({errors} errors)\n{sep}"),
        );
        Ok(())
    }

    pub fn submit_translate_headers_job(
        &self,
        book_id_or_path: String,
        force: bool,
    ) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let total = chapters.len();
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "translate_headers".into(),
            state: "running".into(),
            phase: "Translating Chapter Headers".into(),
            inputs: vec![book.source_path.clone()],
            progress: JobProgress {
                completed: 0,
                total,
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, _, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            engine.check_source_inline(&jid, &book).await;
            let res = match engine
                .translate_headers_inline(&jid, &book, force, false, true, None, &cancel)
                .await
            {
                Ok(outcome) => {
                    let tot = outcome.cache.source_headers.len().max(total);
                    let done = outcome.cache.translated_headers.len();
                    engine.update_job_progress(
                        &jid,
                        JobProgress {
                            completed: done,
                            total: tot,
                            failed: outcome.unresolved,
                            percent: if tot > 0 {
                                (done as f64 / tot as f64) * 100.0
                            } else {
                                100.0
                            },
                            eta_seconds: None,
                        },
                    );
                    let headers_path = Path::new(&book.output_folder)
                        .join(crate::headers::TRANSLATED_HEADERS_FILE);
                    if headers_path.is_file() {
                        engine.push_job_output(
                            &jid,
                            headers_path.to_string_lossy().into_owned(),
                        );
                    }
                    engine.bus.log_stage(
                        &jid,
                        &book.id,
                        "headers",
                        "info",
                        "headers_done",
                        format!(
                            "✅ Chapter headers complete: {} translated ({} new, {} cached, {} unresolved, {} HTML updated)",
                            done,
                            outcome.newly_translated,
                            outcome.reused_from_cache,
                            outcome.unresolved,
                            outcome.html_updated
                        ),
                        None,
                    );
                    Ok(())
                }
                Err(e) => Err(e),
            };
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    pub fn submit_async_batch_job(&self, book_id_or_path: String) -> Result<JobInfo> {
        let book = self
            .db
            .get_book(&book_id_or_path)?
            .ok_or_else(|| anyhow!("Book not found: {book_id_or_path}"))?;
        let job_id = Uuid::new_v4().to_string();
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let pending: Vec<_> = chapters
            .into_iter()
            .filter(|c| !c.is_done())
            .collect();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "async_batch".into(),
            state: "running".into(),
            phase: "Async Batch API".into(),
            inputs: vec![book.source_path.clone()],
            progress: JobProgress {
                completed: 0,
                total: pending.len(),
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, _, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res: Result<()> = async {
                let model_spec = engine
                    .config
                    .get_str("model")
                    .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
                let rotators = build_context_rotators(
                    &engine.config,
                    &engine.providers,
                    KeyContext::Translation,
                    &model_spec,
                );
                let picked_entry = match rotators.primary.pick_for(
                    Some(KeyContext::Translation),
                    &std::collections::HashSet::new(),
                ) {
                    glossarion_providers::PoolPick::Ready(e) => Some(e),
                    _ => None,
                };
                let (manifest, model_id, api_key) = {
                    let reg = engine.providers.lock().unwrap();
                    if let Some(entry) = picked_entry {
                        let (m, id) =
                            reg.resolve_for_key(&entry.provider, &entry.model, &model_spec);
                        (m.clone(), id, entry.api_key)
                    } else {
                        let (m, id) = reg.resolve_model(&model_spec);
                        let key = resolve_api_key_for_provider(&engine.config, &m.id);
                        (m.clone(), id, key)
                    }
                };
                let sys_base = glossarion_core::profiles::fill_translation_system_prompt(
                    &glossarion_core::profiles::active_system_prompt(&engine.config),
                    &engine
                        .config
                        .get_str("output_language")
                        .unwrap_or_else(|| "English".into()),
                );
                let temp = engine
                    .config
                    .get("translation_temperature")
                    .ok()
                    .flatten()
                    .and_then(|v| v.as_f64())
                    .or(Some(0.3))
                    .map(|f| f as f32);
                let max_tok = Some(crate::tsettings::max_output_tokens(&engine.config));
                let mut items = Vec::new();
                for ch in &pending {
                    if let Ok(raw) =
                        read_chapter_source(Path::new(&book.source_path), &ch.source_href)
                    {
                        if !glossarion_qa::split_paragraphs(&raw).is_empty() {
                            // the book's glossary only, like PySide6's batch
                            let request = GlossaryRequest {
                                book_id: &book.id,
                                source_text: Some(&raw),
                                book_only: true,
                                ..Default::default()
                            };
                            let (sys, _) = crate::tsettings::system_with_glossary(
                                &engine.config,
                                &engine.glossary,
                                &sys_base,
                                &request,
                            );
                            items.push(crate::batch::BatchItem {
                                custom_id: ch.key.clone(),
                                system_prompt: sys,
                                user_content: raw,
                            });
                        }
                    }
                }
                let bus = engine.bus.clone();
                let log_jid = jid.clone();
                let bid = book.id.clone();
                // async_poll_interval / async_wait_for_completion; a batch left running by an earlier run
                // (wait off) is checked instead of submitting a new one.
                let wait = crate::batch::BatchWait::from_config(&engine.config);
                let out_dir = Path::new(&book.output_folder).to_path_buf();
                let resume = crate::batch::load_pending_batch(&out_dir)
                    .filter(|p| p.provider == manifest.id);
                let redactions = match &resume {
                    Some(pending) => pending.auto_redaction.clone(),
                    None => crate::batch::redact_items(&engine.config, &mut items),
                };
                let outcome = crate::batch::run_async_batch(
                    &manifest,
                    &model_id,
                    &api_key,
                    &items,
                    temp,
                    max_tok,
                    &wait,
                    resume.as_ref().map(|p| p.batch_id.as_str()),
                    &cancel,
                    move |msg| {
                        bus.log_stage(
                            &log_jid,
                            &bid,
                            "translate",
                            "info",
                            "async_batch",
                            msg,
                            None,
                        );
                    },
                )
                .await;
                let results = match outcome {
                    Ok(crate::batch::BatchOutcome::Done(results)) => {
                        crate::batch::clear_pending_batch(&out_dir);
                        results
                    }
                    Ok(crate::batch::BatchOutcome::Pending { batch_id, status }) => {
                        if resume.is_none() {
                            crate::batch::save_pending_batch(
                                &out_dir,
                                &crate::batch::PendingBatch {
                                    batch_id: batch_id.clone(),
                                    provider: manifest.id.clone(),
                                    model: model_id.clone(),
                                    submitted_at: Utc::now().timestamp(),
                                    auto_redaction: redactions,
                                },
                            )?;
                        }
                        engine.bus.log_stage(
                            &jid,
                            &book.id,
                            "translate",
                            "info",
                            "async_batch_pending",
                            format!(
                                "⏳ Batch {batch_id} is {status}. Run Async Batch API again to check it and collect the results."
                            ),
                            None,
                        );
                        return Ok(());
                    }
                    Err(e) => {
                        if resume.is_some() && e.to_string().contains("ended with status") {
                            crate::batch::clear_pending_batch(&out_dir);
                        }
                        return Err(e);
                    }
                };

                std::fs::create_dir_all(&book.output_folder)?;
                let mut saved = 0usize;
                for ch in &pending {
                    if let Some(tr) = results.get(&ch.key) {
                        let restored = redactions.get(&ch.key).map(|r| r.restore(tr));
                        let tr = restored.as_ref().unwrap_or(tr);
                        let raw =
                            read_chapter_source(Path::new(&book.source_path), &ch.source_href)
                                .unwrap_or_default();
                        let sanitized = crate::postprocess::sanitize_translated_html(&raw, tr);
                        let out_path = Path::new(&book.output_folder).join(&ch.output_file);
                        let _ = atomic_write(&out_path, &sanitized);
                        engine.glossary_name_check_chapter(&jid, &book.id, &out_path, &raw, &cancel).await;
                        let _ = engine.progress.mark_status(
                            &book.id,
                            &ch.key,
                            "completed",
                            &model_spec,
                        );
                        saved += 1;
                    }
                }
                engine.bus.log_stage(
                    &jid,
                    &book.id,
                    "translate",
                    "info",
                    "async_batch_done",
                    format!(
                        "✅ Async Batch complete: saved {saved}/{} chapters.",
                        items.len()
                    ),
                    None,
                );
                engine.glossary_name_check_summary(&jid, &book);
                Ok(())
            }
            .await;
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// Translate the images of one chapter's HTML when image translation is on
    /// (`enable_image_translation`). Returns the HTML and how many images got a translation.
    /// Save a page PySide6 copies instead of translating and record it the way PySide6 does
    /// (`TransateKRtoEN.py` image-only / empty paths): an image-only or cover page is `completed`
    /// with model `COPIED` (or the model that translated its <title> or pictures, `worked_model`),
    /// an empty page is `completed_empty` with no model.
    fn record_copied_chapter(
        &self,
        job_id: &str,
        book: &BookRecord,
        ch: &glossarion_core::progress::ChapterProgress,
        html: &str,
        kind: &str,
        worked_model: Option<&str>,
    ) {
        let out_path = Path::new(&book.output_folder).join(&ch.output_file);
        if atomic_write(&out_path, html).is_ok() {
            write_chapter_sidecars(&self.config, &book.output_folder, &ch.output_file, html);
        }
        let (status, model) = copied_chapter_status(kind, worked_model);
        let _ = self.progress.mark_copied(&book.id, &ch.key, status, model);
        self.bus.emit_chapter_updated(job_id, &book.id, &ch.key, status, "", false, model, 1);
        let message = if kind == "empty" {
            format!("📄 {}: empty page — preserved as it is", ch.title)
        } else if model == glossarion_core::progress::COPIED_MODEL {
            format!("📸 {}: image-only page — preserved as it is (COPIED)", ch.title)
        } else {
            format!("📸 {}: image-only page — saved with its translated title / pictures", ch.title)
        };
        self.bus.log_stage(job_id, &book.id, "translate", "info", "copied", message, None);
    }

    /// PySide6's queue pass (`translation_queue` image-only / empty handling in batch mode): pages
    /// that need no request at all — empty pages, and image-only pages with no <title> to translate
    /// and no picture translation — are copied before the first chapter is sent, so they never stay
    /// Pending while the run works on the rest. Returns the keys copied.
    #[allow(clippy::too_many_arguments)]
    fn copy_non_text_chapters_up_front(
        &self,
        job_id: &str,
        book: &BookRecord,
        pending: &[glossarion_core::progress::ChapterProgress],
        merged_sections: &std::collections::HashMap<String, String>,
        extraction: &crate::extraction::ExtractionSettings,
        translate_title_tags: bool,
        cancel: &CancellationToken,
    ) -> std::collections::HashSet<String> {
        let mut copied = std::collections::HashSet::new();
        let images_on = crate::image_translate::ImageSettings::load(&self.config).enabled;
        for ch in pending {
            if cancel.is_cancelled() {
                break;
            }
            // a chapter that gets a section merged in front of it is decided after the merge
            if merged_sections.contains_key(&ch.source_href) {
                continue;
            }
            let Ok(raw) = read_chapter_source(Path::new(&book.source_path), &ch.source_href) else {
                continue;
            };
            let Some(kind) = non_text_kind(&raw, extraction) else {
                continue;
            };
            if kind == "image_only" {
                let needs_title = translate_title_tags && !crate::chapter_prep::title_tag_payload(&raw).is_empty();
                let needs_images = images_on && raw.to_ascii_lowercase().contains("<img");
                if needs_title || needs_images {
                    continue;
                }
            }
            self.record_copied_chapter(job_id, book, ch, &raw, kind, None);
            copied.insert(ch.key.clone());
        }
        copied
    }

    async fn translate_html_images(
        &self,
        job_id: &str,
        book: &BookRecord,
        chapter_href: &str,
        title: &str,
        html: &str,
        chapter_num: usize,
        chapter: &RequestChapter,
        cancel: &CancellationToken,
    ) -> (String, usize) {
        let mut img_settings = crate::image_translate::ImageSettings::load(&self.config);
        // compressed / cleaned copies (Save Compressed Images, Save Cleaned Images) go to <output>/OCR
        img_settings.output_dir = Some(PathBuf::from(&book.output_folder));
        if !img_settings.enabled || !html.to_ascii_lowercase().contains("<img") {
            return (html.to_string(), 0);
        }
        let settings = crate::manga_settings::MangaSettings::load(&self.config);
        let model_spec = self.config.get_str("model").unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let rotators = build_context_rotators(&self.config, &self.providers, KeyContext::Translation, &model_spec);
        let models = crate::manga_vision::MangaModels::default();
        let env = crate::manga_pipeline::PageEnv {
            config: &self.config,
            providers: &self.providers,
            rotators: &rotators,
            bus: &self.bus,
            cancel,
            glossary: &self.glossary,
            job_id,
            book_id: &book.id,
            model_spec: &model_spec,
            data_dir: self.data_dir.as_path(),
            models: &models,
            settings: &settings,
            ram_gate: None,
            chapter: Some(chapter),
        };
        let source = PathBuf::from(&book.source_path);
        let out_dir = PathBuf::from(&book.output_folder);
        let href = chapter_href.to_string();
        // EPUB images from the EPUB; a PDF's page images from the output folder's images/
        let read = move |src: &str| -> Option<Vec<u8>> { crate::vision_prepass::read_book_image(&source, &out_dir, &href, src) };
        if img_settings.vision_mode {
            crate::image_translate::ensure_ocr_cache(Path::new(&book.output_folder), &img_settings);
        }
        match crate::image_translate::translate_chapter_images(&env, &img_settings, html, title, Some(chapter_num), read).await {
            Ok((out, n)) => {
                if n > 0 {
                    self.bus.log_stage(
                        job_id,
                        &book.id,
                        "translate",
                        "info",
                        "image_translated",
                        format!("🖼️ {title}: translated {n} image(s)"),
                        None,
                    );
                }
                (out, n)
            }
            Err(e) => {
                self.bus.log_stage(job_id, &book.id, "translate", "error", "image_error", format!("❌ {title}: image translation failed: {e}"), None);
                (html.to_string(), 0)
            }
        }
    }

    /// Vision OCR source prepass (`_run_vision_ocr_source_prepass`): OCR (no translation) of the images
    /// of `chapters`, `chapter batch size` chapters at a time when Batch Translation is on. Writes each
    /// chapter's text to `<output>/OCR/chapters/` and the OCR book (`<output>/OCR/<stem>_OCR.epub` or
    /// `_OCR.pdf`); an OCR book newer than the source with every chapter's text is reused.
    async fn run_vision_ocr_source_prepass(
        &self,
        job_id: &str,
        book: &BookRecord,
        chapters: &[glossarion_core::progress::ChapterProgress],
        cancel: &CancellationToken,
    ) {
        use futures::StreamExt;
        let out_dir = PathBuf::from(&book.output_folder);
        let source = PathBuf::from(&book.source_path);
        let ocr_book = crate::vision_prepass::ocr_source_path(&source, &out_dir);
        let rule = crate::chapter_rules::SpecialFileRule::load(&self.config);
        let selected: Vec<&glossarion_core::progress::ChapterProgress> = chapters
            .iter()
            .filter(|c| {
                let href = c.source_href.split('#').next().unwrap_or("");
                let base = href.rsplit(['/', '\\']).next().unwrap_or(href).to_ascii_lowercase();
                !base.contains("cover") && !rule.skip_for_translation(href)
            })
            .collect();
        let log = |level: &str, code: &str, msg: String| self.bus.log_stage(job_id, &book.id, "translate", level, code, msg, None);
        log("info", "vision_ocr_prepass", format!("\u{1F4D6} Vision OCR Source Prepass: {} chapter(s)", selected.len()));
        let all_saved = selected
            .iter()
            .all(|c| crate::vision_prepass::chapter_text_path(&out_dir, c.spine_index).is_file());
        if let Some(p) = &ocr_book {
            if all_saved && crate::vision_prepass::is_fresh(p, &source) {
                log("info", "vision_ocr_prepass_reused", format!("\u{2705} Vision OCR source ready (reused): {}", p.display()));
                return;
            }
        }

        let mut img_settings = crate::image_translate::ImageSettings::load(&self.config);
        img_settings.output_dir = Some(out_dir.clone());
        crate::image_translate::ensure_ocr_cache(&out_dir, &img_settings);
        let settings = crate::manga_settings::MangaSettings::load(&self.config);
        let model_spec = self.config.get_str("model").unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let rotators = build_context_rotators(&self.config, &self.providers, KeyContext::Translation, &model_spec);
        let models = crate::manga_vision::MangaModels::default();
        let env = crate::manga_pipeline::PageEnv {
            config: &self.config,
            providers: &self.providers,
            rotators: &rotators,
            bus: &self.bus,
            cancel,
            glossary: &self.glossary,
            job_id,
            book_id: &book.id,
            model_spec: &model_spec,
            data_dir: self.data_dir.as_path(),
            models: &models,
            settings: &settings,
            ram_gate: None,
            chapter: None,
        };
        let workers = if self.config.get_bool_any(&["batch_translation", "enable_batch_translation"], true) {
            self.config.get_u64_any(&["batch_size"], 5).clamp(1, 64) as usize
        } else {
            1
        };
        let total = selected.len();
        let done = AtomicUsize::new(0);
        let image_count = AtomicUsize::new(0);
        let text_only = AtomicUsize::new(0);
        let env_ref = &env;
        let settings_ref = &img_settings;
        let (source_ref, out_ref) = (&source, &out_dir);
        let (done_ref, images_ref, text_only_ref) = (&done, &image_count, &text_only);
        // owned chapters: a closure over borrowed ones is not Send for every lifetime inside tokio::spawn
        let owned: Vec<glossarion_core::progress::ChapterProgress> = selected.iter().map(|c| (*c).clone()).collect();
        let results: Vec<(i64, String, String, String)> = futures::stream::iter(owned)
            .map(|ch| async move {
            let html = read_chapter_source(source_ref, &ch.source_href).unwrap_or_default();
            let own_text = glossarion_core::sidecar::html_to_markdown(&html);
            let mut texts = Vec::new();
            let sources = crate::image_translate::chapter_image_sources(&html, settings_ref.max_images);
            for (idx, src) in &sources {
                if cancel.is_cancelled() {
                    break;
                }
                let Some(bytes) = crate::vision_prepass::read_book_image(source_ref, out_ref, &ch.source_href, src) else {
                    continue;
                };
                let id = crate::image_translate::ocr_cache_id(ch.spine_index.max(0) as usize + 1, *idx, src);
                match crate::image_translate::ocr_image_bytes(env_ref, settings_ref, &bytes, &format!("{}:{src}", ch.title), Some(&id)).await {
                    Ok(Some(ocr)) => texts.push(ocr.text),
                    Ok(None) => {}
                    Err(e) => {
                        if !cancel.is_cancelled() {
                            self.bus.log_stage(job_id, &book.id, "translate", "warn", "vision_ocr_prepass_image", format!("\u{26A0}\u{FE0F} {}: OCR of {src} failed: {e}", ch.title), None);
                        }
                    }
                }
            }
            if sources.is_empty() {
                text_only_ref.fetch_add(1, Ordering::SeqCst);
            }
            images_ref.fetch_add(sources.len(), Ordering::SeqCst);
            let n = done_ref.fetch_add(1, Ordering::SeqCst) + 1;
            self.update_job_progress(
                job_id,
                JobProgress {
                    completed: n,
                    total,
                    failed: 0,
                    percent: if total > 0 { ((n as f64 / total as f64) * 1000.0).round() / 10.0 } else { 0.0 },
                    eta_seconds: None,
                },
            );
            let combined = crate::vision_prepass::combined_chapter_text(&own_text, &texts);
            (ch.spine_index, ch.source_href.clone(), ch.title.clone(), combined)
        })
        .buffered(workers)
        .collect()
        .await;
        if cancel.is_cancelled() {
            return;
        }
        for (spine, _, title, text) in &results {
            let path = crate::vision_prepass::chapter_text_path(&out_dir, *spine);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = atomic_write(&path, crate::vision_prepass::ocr_chapter_html(title, text));
        }
        let images = image_count.load(Ordering::SeqCst);
        let text_chapters = text_only.load(Ordering::SeqCst);
        let written = match &ocr_book {
            Some(p) if p.extension().map(|e| e.eq_ignore_ascii_case("epub")).unwrap_or(false) => {
                let texts: std::collections::HashMap<String, String> = results
                    .iter()
                    .map(|(_, href, _, text)| (href.split('#').next().unwrap_or("").to_string(), text.clone()))
                    .collect();
                crate::vision_prepass::write_ocr_epub(&source, p, &texts).map(|_| p.clone())
            }
            Some(p) => {
                let pages: Vec<(String, String)> = results.iter().map(|(_, _, title, text)| (title.clone(), text.clone())).collect();
                let opts = glossarion_core::pdf_writer::PdfOptions::from_config(&self.config, &book.author);
                crate::vision_prepass::write_ocr_pdf(p, &book.title, &pages, &opts).map(|_| p.clone())
            }
            None => Ok(crate::vision_prepass::chapter_text_path(&out_dir, 0).parent().map(Path::to_path_buf).unwrap_or_default()),
        };
        match written {
            Ok(p) => log(
                "info",
                "vision_ocr_prepass_done",
                format!(
                    "\u{2705} Vision OCR source ready: {} ({} chapter(s), {images} image(s), {text_chapters} text-only chapter(s))",
                    p.display(),
                    results.len()
                ),
            ),
            Err(e) => log("warn", "vision_ocr_prepass_failed", format!("\u{26A0}\u{FE0F} Writing the Vision OCR source failed: {e}")),
        };
    }

    /// Everything a manga run shares between pages: settings, the model, key rotators, the glossary book
    /// and the local models that are installed.
    fn manga_context(
        &self,
        folder: &str,
    ) -> (
        crate::manga_settings::MangaSettings,
        String,
        crate::dispatch::ContextRotators,
        String,
        crate::manga_vision::MangaModels,
    ) {
        let settings = crate::manga_settings::MangaSettings::load(&self.config);
        let model_spec = self.config.get_str("model").unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let rotators = build_context_rotators(&self.config, &self.providers, KeyContext::Translation, &model_spec);
        let book_id = self
            .db
            .get_book(folder)
            .ok()
            .flatten()
            .map(|b| b.id)
            .unwrap_or_else(|| "global".to_string());
        let (models, _reused) = crate::manga_pipeline::models_for_job(&self.data_dir, &settings);
        (settings, model_spec, rotators, book_id, models)
    }

    pub fn submit_manga_job(&self, folder: String) -> Result<JobInfo> {
        self.submit_manga_inputs(vec![folder])
    }

    /// Translate the pages of several inputs in order (the Manga Studio's image list): image files as
    /// they are, folders and archives expanded. Each page's output goes to `translated/` beside it.
    pub fn submit_manga_inputs(&self, inputs: Vec<String>) -> Result<JobInfo> {
        let pages = crate::manga::discover_manga_inputs(&inputs)?;
        let folder = inputs.first().cloned().unwrap_or_default();
        if pages.is_empty() {
            return Err(anyhow!(
                "No manga images (.png/.jpg/.jpeg/.webp/.bmp/.gif) found in {}",
                inputs.join(", ")
            ));
        }
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "manga".into(),
            state: "running".into(),
            phase: "Translating Manga".into(),
            inputs: inputs.clone(),
            progress: JobProgress {
                completed: 0,
                total: pages.len(),
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let res: Result<()> = async {
                let (settings, model_spec, rotators, book_id, models) = engine.manga_context(&folder);
                let log = |level: &str, cat: &str, text: String| {
                    if crate::manga_pipeline::log_passes(settings.concise_logs, level, &text) {
                        engine.bus.log_stage(&jid, &book_id, "translate", level, cat, text, None);
                    }
                };
                for note in &models.notes {
                    log("warn", "manga_models", format!("⚠️ {note}"));
                }
                let python_only = crate::manga_settings::changed_python_only_settings(&engine.config);
                if !python_only.is_empty() {
                    log(
                        "info",
                        "manga_python_only",
                        format!(
                            "ℹ️ These manga settings only apply to the Python app and are ignored here: {}",
                            python_only.join(", ")
                        ),
                    );
                }
                // Advanced > RAM cap: baseline now, hard mode's Job Object limit
                let mut ram_gate = crate::manga_ram::RamGate::from_settings(&settings);
                if let Some(warning) = ram_gate.as_mut().and_then(|g| g.init()) {
                    log("warn", "manga_ram", warning);
                }
                let pages_root = pages
                    .first()
                    .and_then(|p| p.parent())
                    .unwrap_or_else(|| Path::new(&folder));
                let out_dir = pages_root.join("translated");
                std::fs::create_dir_all(&out_dir)?;

                // Parallel panel translation: panel_max_workers pages at once (one when off or for a
                // single page), each worker with its own local inpainter; page starts staggered by
                // panel_start_stagger_ms (manga_runner's ThreadPoolExecutor loop)
                let workers = if settings.parallel_panel_translation && pages.len() > 1 {
                    settings.panel_max_workers.clamp(1, pages.len())
                } else {
                    1
                };
                let worker_models: Vec<tokio::sync::OnceCell<crate::manga_vision::MangaModels>> =
                    (0..workers).map(|_| tokio::sync::OnceCell::new()).collect();
                let _ = worker_models[0].set(models.clone());
                let extra_inpainter = |data_dir: PathBuf, s: crate::manga_settings::MangaSettings| async move {
                    tokio::task::spawn_blocking(move || crate::manga_pipeline::load_extra_inpainter(&data_dir, &s))
                        .await
                        .ok()
                        .flatten()
                };
                if workers > 1 && models.inpainter.is_some() && settings.preload_local_inpainting_for_panels {
                    log("info", "manga_models", format!("🧰 Preloading {workers} local inpainting instance(s) for panel workers..."));
                    let t0 = std::time::Instant::now();
                    let loads = (1..workers).map(|_| extra_inpainter(engine.data_dir.as_path().to_path_buf(), settings.clone()));
                    for (slot, inp) in futures::future::join_all(loads).await.into_iter().enumerate() {
                        let mut m = models.clone();
                        m.inpainter = inp.or_else(|| models.inpainter.clone());
                        let _ = worker_models[slot + 1].set(m);
                    }
                    log("info", "manga_models", format!("⏱️ Local inpainting preload finished in {:.2}s", t0.elapsed().as_secs_f64()));
                }
                let free_slots = std::sync::Mutex::new((0..workers).rev().collect::<Vec<usize>>());
                let completed = std::sync::atomic::AtomicUsize::new(0);
                let failed_pages = std::sync::atomic::AtomicUsize::new(0);
                let stagger = std::time::Duration::from_millis(settings.panel_start_stagger_ms);
                let started = tokio::time::Instant::now();
                let total = pages.len();
                let run_page = |(idx, page): (usize, PathBuf)| {
                    let engine = &engine;
                    let (settings, models, worker_models, free_slots) = (&settings, &models, &worker_models, &free_slots);
                    let (completed, failed_pages, log, rotators, book_id, model_spec, jid, cancel, soft_stop, out_dir) =
                        (&completed, &failed_pages, &log, &rotators, &book_id, &model_spec, &jid, &cancel, &soft_stop, &out_dir);
                    let ram_gate = ram_gate.as_ref();
                    async move {
                        if workers > 1 && idx > 0 && !stagger.is_zero() {
                            tokio::time::sleep_until(started + stagger * idx as u32).await;
                        }
                        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                            return;
                        }
                        let slot = free_slots.lock().map(|mut f| f.pop().unwrap_or(0)).unwrap_or(0);
                        let page_models = worker_models[slot]
                            .get_or_init(|| async {
                                // lazy: this worker loads its own inpainter on its first page
                                let mut m = models.clone();
                                if m.inpainter.is_some() {
                                    if let Some(inp) = extra_inpainter(engine.data_dir.as_path().to_path_buf(), settings.clone()).await {
                                        m.inpainter = Some(inp);
                                    }
                                }
                                m
                            })
                            .await;
                        let env = crate::manga_pipeline::PageEnv {
                            config: &engine.config,
                            providers: &engine.providers,
                            rotators,
                            bus: &engine.bus,
                            cancel,
                            glossary: &engine.glossary,
                            job_id: jid,
                            book_id,
                            model_spec,
                            data_dir: engine.data_dir.as_path(),
                            models: page_models,
                            settings,
                            ram_gate,
                            chapter: None,
                        };
                        let name = page.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        log("info", "manga_page", format!("🔄 [{}/{}] Translating manga page {name}…", idx + 1, total));
                        let page_out = page.parent().map(|d| d.join("translated")).unwrap_or_else(|| out_dir.clone());
                        let result = crate::manga_pipeline::translate_page(&env, &page, &page_out).await;
                        if let Ok(mut f) = free_slots.lock() {
                            f.push(slot);
                        }
                        match result {
                            Ok(outcome) => {
                                let parsed = outcome.translation;
                                let _ = crate::manga::save_page_translation(
                                    &page,
                                    &parsed.text,
                                    if parsed.bubbles.is_empty() { None } else { Some(&parsed.bubbles) },
                                );
                                if let Some(img) = &outcome.output_image {
                                    engine.push_job_output(jid, img.to_string_lossy().into_owned());
                                }
                                log(
                                    "info",
                                    "manga_done",
                                    format!(
                                        "✅ [{}/{}] {name} translated ({} bubbles{})",
                                        idx + 1,
                                        total,
                                        parsed.bubbles.len(),
                                        if outcome.output_image.is_some() { ", image saved" } else { ", no text found" }
                                    ),
                                );
                            }
                            Err(e) => {
                                failed_pages.fetch_add(1, Ordering::SeqCst);
                                log("error", "manga_error", format!("❌ {name} failed: {e}"));
                            }
                        }
                        let done = completed.fetch_add(1, Ordering::SeqCst) + 1;
                        let pct = (done as f64 / total.max(1) as f64) * 100.0;
                        engine.update_job_progress(
                            jid,
                            JobProgress { completed: done, total, failed: failed_pages.load(Ordering::SeqCst), percent: pct, eta_seconds: None },
                        );
                    }
                };
                use futures::StreamExt;
                futures::stream::iter(pages.iter().cloned().enumerate())
                    .map(run_page)
                    .buffer_unordered(workers)
                    .collect::<Vec<()>>()
                    .await;
                drop(worker_models);
                if crate::manga_pipeline::release_models(&settings) {
                    log("info", "manga_models", "🧹 Unloaded manga models after translation".into());
                }                let combined = crate::manga::build_manga_html_export(&pages);
                let html_path = out_dir.join("manga_translation.html");
                let _ = atomic_write(&html_path, combined);
                engine.push_job_output(&jid, html_path.to_string_lossy().into_owned());
                Ok(())
            }
            .await;
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// Translate a single manga image page on demand with the whole pipeline (detect, read, translate,
    /// clean, typeset) and persist its `.txt`/`.json` output and translated image next to the page.
    pub async fn translate_single_manga_page(
        &self,
        page_path: &Path,
        folder_hint: &str,
    ) -> Result<crate::manga::MangaPageTranslation> {
        let (settings, model_spec, rotators, book_id, models) = self.manga_context(folder_hint);
        let cancel = CancellationToken::new();
        let mut ram_gate = crate::manga_ram::RamGate::from_settings(&settings);
        if let Some(g) = ram_gate.as_mut() {
            g.init();
        }
        let out_dir = page_path
            .parent()
            .map(|p| p.join("translated"))
            .unwrap_or_else(|| PathBuf::from("translated"));
        let env = crate::manga_pipeline::PageEnv {
            config: &self.config,
            providers: &self.providers,
            rotators: &rotators,
            bus: &self.bus,
            cancel: &cancel,
            glossary: &self.glossary,
            job_id: "manga-page",
            book_id: &book_id,
            model_spec: &model_spec,
            data_dir: self.data_dir.as_path(),
            models: &models,
            settings: &settings,
            ram_gate: ram_gate.as_ref(),
            chapter: None,
        };
        let outcome = crate::manga_pipeline::translate_page(&env, page_path, &out_dir).await;
        crate::manga_pipeline::release_models(&settings);
        let outcome = outcome?;
        let parsed = outcome.translation;
        crate::manga::save_page_translation(
            page_path,
            &parsed.text,
            if parsed.bubbles.is_empty() {
                None
            } else {
                Some(&parsed.bubbles)
            },
        )?;
        Ok(parsed)
    }

    /// A game's library book with a row per file with text (see `rpg_progress`).
    pub fn open_rpgmaker_game(&self, path: &Path) -> Result<BookRecord> {
        crate::rpg_progress::open_game(&self.db, &self.progress, &self.config, path)
    }

    /// Translate a game's files (`discover_rpg_files`). `folder`: the game folder, its `data` folder or `Game.exe`.
    pub fn submit_rpgmaker_job(&self, folder: String) -> Result<JobInfo> {
        use crate::rpg_progress as rpg_rows;
        let root = rpg_rows::game_folder(Path::new(&folder));
        let (files, references) = crate::rpgmaker::discover_rpg_files(&root, rpg_rows::translate_plugin_code(&self.config))?;
        if files.is_empty() {
            return Err(anyhow!("No RPG Maker JSON files found in {folder}"));
        }
        let job_id = Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "rpgmaker".into(),
            state: "running".into(),
            phase: "Translating RPG Maker".into(),
            inputs: vec![folder.clone()],
            progress: JobProgress {
                completed: 0,
                total: files.len(),
                failed: 0,
                percent: 0.0,
                eta_seconds: None,
            },
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let engine = self.clone();
        let jid = job_id.clone();
        tokio::spawn(async move {
            let mut game_id = String::new();
            let res: Result<()> = async {
                // Output mode Image (image translation on): the game's image assets only (PySide6
                // `rpgmaker_job`, `translate_game_images`).
                if engine.config.get_bool_any(&["enable_image_translation"], false) {
                    return engine.run_rpgmaker_images(&jid, &root.to_string_lossy(), &cancel, &soft_stop).await;
                }
                let book = engine.open_rpgmaker_game(Path::new(&folder))?;
                game_id = book.id.clone();
                let rows = rpg_rows::GameRows { progress: &engine.progress, bus: &engine.bus, job_id: &jid, book_id: &book.id };
                let translated_before = rows.done_files();
                let model_spec = engine.config.get_str("model").unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
                let rotators = build_context_rotators(
                    &engine.config,
                    &engine.providers,
                    KeyContext::Translation,
                    &model_spec,
                );
                let out_dir = rpg_rows::output_dir(&root);
                std::fs::create_dir_all(&out_dir)?;

                // Target language, prompt, temperature and token limits come from the same settings as the
                // book translator. PySide6 sends no glossary with a game.
                let language = engine.config.get_str("output_language").unwrap_or_else(|| "English".into());
                let base_prompt = glossarion_core::profiles::fill_translation_system_prompt(
                    &glossarion_core::profiles::active_system_prompt(&engine.config),
                    &language,
                )
                .replace("{language}", &language);
                let temperature = engine.config.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
                // `rpgmaker_job`: the Output Token Limit (default 128000) on every request, chunks of
                // max(500, (limit - 200) / compression factor) tokens (factor 3.0 when not positive).
                let max_out = crate::tsettings::max_output_tokens(&engine.config) as usize;
                let budget = rpg_rows::chunk_budget(&engine.config);

                let mut failed_files = 0usize;
                for (idx, file) in files.iter().enumerate() {
                    if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                        break;
                    }
                    // `Actors.json`, or the path from the game folder: `scenario/Scenario.json`
                    let name = file.output.clone();
                    let out_path = out_dir.join(&name);
                    if let Some(parent) = out_path.parent() {
                        std::fs::create_dir_all(parent)?;
                    }
                    let (mut doc, before, after) = match file.read() {
                        Ok(parts) => parts,
                        Err(e) => {
                            failed_files += 1;
                            engine.bus.log_stage(&jid, "", "translate", "error", "rpg_error", format!("❌ {name}: could not be read: {e}"), None);
                            continue;
                        }
                    };
                    let slots = crate::rpgmaker::extract_rpg_file_strings(file, &doc, &references);
                    if slots.is_empty() {
                        let _ = std::fs::copy(&file.path, &out_path);
                        continue;
                    }
                    if translated_before.contains(&name) {
                        engine.bus.log_stage(&jid, "", "translate", "info", "rpg_done", format!("⏭️ [{}/{}] {name} is already translated", idx + 1, files.len()), None);
                        let pct = ((idx + 1) as f64 / files.len().max(1) as f64) * 100.0;
                        engine.update_job_progress(&jid, JobProgress { completed: idx + 1, total: files.len(), failed: failed_files, percent: pct, eta_seconds: None });
                        continue;
                    }
                    let texts: Vec<String> = slots.iter().map(|s| s.original.clone()).collect();
                    let keys: Vec<String> = slots.iter().map(|s| s.id.clone()).collect();
                    let groups = rpg_rows::chunk_groups(&slots, budget);
                    let total_chunks = groups.len();
                    let mut translated_map = std::collections::HashMap::new();
                    let mut chunk_failures = 0usize;
                    rows.file(&name, "in_progress", &model_spec, total_chunks);
                    for (chunk_idx, group) in groups.into_iter().enumerate() {
                        if cancel.is_cancelled() {
                            break;
                        }
                        let fingerprint = rpg_rows::strings_fingerprint(group.iter().map(|&i| &slots[i]));
                        let row = rpg_rows::GameChunk { file: &name, index: chunk_idx, total: total_chunks, fingerprint: &fingerprint };
                        // what an earlier run brought is kept; only the rest is sent
                        let (mut saved, saved_model) = rows.saved(&row);
                        let to_send: Vec<usize> = group.iter().copied().filter(|&i| !saved.contains_key(&keys[i])).collect();
                        if to_send.is_empty() {
                            rows.chunk(&row, "completed", &saved, &saved_model);
                            translated_map.extend(saved);
                            continue;
                        }
                        let chunk_keys: Vec<String> = to_send.iter().map(|&i| keys[i].clone()).collect();
                        let chunk_texts: Vec<String> = to_send.iter().map(|&i| texts[i].clone()).collect();
                        let chunk = crate::rpg_translate::format_chunk(chunk_keys, &chunk_texts);
                        if chunk.prompt.trim().is_empty() {
                            saved.extend(crate::rpg_translate::parse_chunk("", &chunk));
                            rows.chunk(&row, "completed", &saved, &saved_model);
                            translated_map.extend(saved);
                            continue;
                        }
                        rows.chunk(&row, "in_progress", &saved, &model_spec);
                        let req = CompletionRequest {
                            model: model_spec.clone(),
                            system_prompt: base_prompt.clone(),
                            messages: vec![ChatMessage {
                                role: "user".into(),
                                content: chunk.prompt.clone(),
                            }],
                            temperature: Some(temperature),
                            max_tokens: if max_out > 0 { Some(max_out as u32) } else { None },
                            ..Default::default()
                        };
                        match dispatch_completion(DispatchContext {
                            config: &engine.config,
                            providers: &engine.providers,
                            rotators: &rotators,
                            default_model_spec: &model_spec,
                            base_req: &req,
                            max_retries: 3,
                            cancel: &cancel,
                            soft_stop: None,
                            bus: Some(&engine.bus),
                            job_id: &jid,
                            book_id: "",
                            stage: "translate",
                            tag: &name,
                            chapter_key: &name,
                            allow_streaming: false,
                            check_refusals: true,
                            retry_truncated: true,
                        })
                        .await
                        {
                            Ok(res) => {
                                let reply = glossarion_providers::adapter::strip_thinking_tags(&res.response.text);
                                saved.extend(crate::rpg_translate::parse_chunk(&reply, &chunk));
                                let missing = to_send.iter().filter(|&&i| !saved.contains_key(&keys[i])).count();
                                if missing > 0 {
                                    chunk_failures += 1;
                                    engine.bus.log_stage(&jid, "", "translate", "warn", "rpg_error", format!("⚠️ {name}: {missing} of {} strings came back without a translation", to_send.len()), None);
                                }
                                rows.chunk(&row, if missing > 0 { "failed" } else { "completed" }, &saved, &model_spec);
                            }
                            // stopped: the request did not fail, it is sent again next time
                            Err(_) if cancel.is_cancelled() => rows.chunk(&row, "pending", &saved, &saved_model),
                            Err(e) => {
                                chunk_failures += 1;
                                engine.bus.log_stage(&jid, "", "translate", "error", "rpg_error", format!("❌ {name}: request failed: {e}"), None);
                                rows.chunk(&row, "failed", &saved, &model_spec);
                            }
                        }
                        translated_map.extend(saved);
                    }
                    if chunk_failures > 0 {
                        failed_files += 1;
                    }
                    let applied = crate::rpgmaker::apply_rpg_translations(&mut doc, &translated_map);
                    let _ = atomic_write(&out_path, file.render(&doc, &before, &after)?);
                    if !cancel.is_cancelled() {
                        rows.file(&name, if chunk_failures > 0 { "failed" } else { "completed" }, &model_spec, total_chunks);
                    }
                    engine.bus.log_stage(&jid, "", "translate", "info", "rpg_done", format!("💾 [{}/{}] Saved {name} ({applied}/{} strings)", idx + 1, files.len(), slots.len()), None);
                    let done = idx + 1;
                    let pct = (done as f64 / files.len().max(1) as f64) * 100.0;
                    engine.update_job_progress(&jid, JobProgress { completed: done, total: files.len(), failed: failed_files, percent: pct, eta_seconds: None });
                }
                Ok(())
            }
            .await;
            // a stopped or broken run leaves no file or chunk in progress
            if !game_id.is_empty() {
                let _ = engine.progress.restore_in_progress_to_previous(&game_id);
            }
            engine.finish_job(&job_id, res);
        });
        Ok(info)
    }

    /// RPG Maker MV / MZ image assets (PySide6 `translate_game_images`): find the images of the
    /// scanned `img/` folders, ask the model which hold text (`gtool_filter_user_prompt` as the
    /// system prompt, `gtool_scan_user_prompt` as the user text, cached), then have the image model
    /// redraw each with its text translated and write it back into the game (encrypted again when
    /// the original was), keeping a backup of the original.
    async fn run_rpgmaker_images(
        &self,
        job_id: &str,
        folder: &str,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
    ) -> Result<()> {
        use crate::rpg_images as rpg;
        use futures::StreamExt;
        let log = |level: &str, msg: String| {
            self.bus.log_stage(job_id, "", "translate", level, "rpg_images", msg, None);
        };
        let game_dir = rpg::game_dir_of(Path::new(folder));
        if rpg::img_root(&game_dir).is_none() {
            log("error", "⚠️ Image translation is only supported for MV/MZ games".into());
            return Ok(());
        }
        log("info", "🖼️ Output mode: Image — translating game image assets only".into());
        let data_dir = [game_dir.join("www").join("data"), game_dir.join("data")]
            .into_iter()
            .find(|p| p.is_dir())
            .unwrap_or_else(|| game_dir.join("data"));
        let key = rpg::encryption_key(&data_dir);
        let cfg = &self.config;
        let use_batch = cfg.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
        let workers = if use_batch { cfg.get_u64_any(&["batch_size"], 5).max(1) as usize } else { 1 };
        if use_batch {
            log("info", format!("⚡ Batch mode: {workers} parallel workers"));
        }
        log("info", "🖼️ Image mode: scanning game images for text...".into());
        if let Some(k) = &key {
            log("info", format!("🔑 Decrypting with key: {}...", k.chars().take(8).collect::<String>()));
        }
        let (images, errors) = rpg::discover(&game_dir, key.as_deref());
        for (rel, e) in errors {
            log("warn", format!("   ⚠️ Could not read {rel}: {e}"));
        }
        let (scan_dirs, _) = rpg::image_settings(&game_dir);
        log("info", format!("📷 Found {} images in {}", images.len(), scan_dirs.join(", ")));
        if images.is_empty() {
            log("info", "ℹ️ No translatable images found — skipping image phase".into());
            return Ok(());
        }

        let model_spec = cfg.get_str("model").unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
        let language = cfg.get_str("output_language").unwrap_or_else(|| "English".into());
        let temperature = cfg.get_f64_any(&["translation_temperature", "temperature"], 0.3) as f32;
        let rotators = build_context_rotators(cfg, &self.providers, KeyContext::Translation, &model_spec);

        // 1. Which images hold text (YES / NO), cached in image_scan_cache.json
        let filter_system = cfg
            .get_str("gtool_filter_user_prompt")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| rpg::DEFAULT_FILTER_SYSTEM_PROMPT.to_string());
        let filter_user = cfg.get_str("gtool_scan_user_prompt").unwrap_or_default();
        let mut cache = rpg::load_scan_cache(&game_dir);
        let mut with_text: Vec<rpg::GameImage> = Vec::new();
        let mut uncached: Vec<rpg::GameImage> = Vec::new();
        for image in images.iter().cloned() {
            match cache.get(&image.relative_path).and_then(|v| v.as_bool()) {
                Some(true) => with_text.push(image),
                Some(false) => {}
                None => uncached.push(image),
            }
        }
        if uncached.is_empty() {
            log("info", format!("🤖 All {} images cached — {} have text", images.len(), with_text.len()));
        } else {
            log(
                "info",
                format!(
                    "🔍 Scanning {} uncached images ({} cached) with {workers} worker(s)...",
                    uncached.len(),
                    images.len() - uncached.len()
                ),
            );
            let scans: Vec<_> = uncached
                .iter()
                .map(|image| {
                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: filter_system.clone(),
                        messages: vec![ChatMessage { role: "user".into(), content: filter_user.clone() }],
                        images: vec![glossarion_providers::ImageAttachment {
                            mime: crate::interactive_images::sniff_ext(&image.data)
                                .map(|e| if e == "jpg" { "image/jpeg".to_string() } else { format!("image/{e}") })
                                .unwrap_or_else(|_| "image/png".into()),
                            data_b64: base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &image.data),
                        }],
                        temperature: Some(temperature),
                        // a vision scan: an image model answers in text here
                        provider_settings: [("force_vision".to_string(), "1".to_string())].into_iter().collect(),
                        ..Default::default()
                    };
                    let rotators = &rotators;
                    let model_spec = &model_spec;
                    async move {
                        let res = dispatch_completion(DispatchContext {
                            config: cfg,
                            providers: &self.providers,
                            rotators,
                            default_model_spec: model_spec,
                            base_req: &req,
                            max_retries: 3,
                            cancel,
                            soft_stop: None,
                            bus: Some(&self.bus),
                            job_id,
                            book_id: "",
                            stage: "translate",
                            tag: "image_scan",
                            chapter_key: &image.relative_path,
                            allow_streaming: false,
                            check_refusals: false,
                            retry_truncated: false,
                        })
                        .await;
                        (image, res.map(|r| rpg::filter_says_text(&r.response.text)))
                    }
                })
                .collect();
            let results: Vec<_> = futures::stream::iter(scans).buffer_unordered(workers).collect().await;
            for (image, verdict) in results {
                let has_text = match verdict {
                    Ok(v) => v,
                    Err(e) => {
                        if cancel.is_cancelled() || e.to_string().to_ascii_lowercase().contains("cancel") {
                            continue;
                        }
                        // a failed check counts as text: a false positive is better than a miss
                        log("warn", format!("   Warning: Vision check failed for {}: {e}", image.relative_path));
                        true
                    }
                };
                cache.insert(image.relative_path.clone(), Value::Bool(has_text));
                if has_text {
                    with_text.push(image.clone());
                }
            }
            let _ = rpg::save_scan_cache(&game_dir, &cache);
            log("info", format!("Detected text in {} of {} images", with_text.len(), images.len()));
        }
        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            log("info", "⏹️ Image scan stopped by user".into());
            return Ok(());
        }
        if with_text.is_empty() {
            log("info", "ℹ️ No images with detectable text — skipping image phase".into());
            return Ok(());
        }
        let pending: Vec<rpg::GameImage> =
            with_text.into_iter().filter(|i| !rpg::already_translated(&game_dir, i)).collect();
        if pending.is_empty() {
            log("info", "✅ All text images already translated".into());
            return Ok(());
        }
        log("info", format!("🎨 Translating {} image(s) with {workers} worker(s)...", pending.len()));

        // 2. The image model redraws each with its text translated
        let profile_prompt = glossarion_core::profiles::list_profiles(cfg)
            .ok()
            .and_then(|v| v.items.into_iter().find(|i| i.name == "RPGMaker_GTool_Image").map(|i| i.content))
            .filter(|p| !p.trim().is_empty());
        let system = match profile_prompt {
            Some(p) => p.replace("{target_lang}", &language),
            None => rpg::default_image_system_prompt(&language),
        };
        let user_text = rpg::image_user_text(&language);
        let translated_dir = rpg::gtool_dir(&game_dir).join("translated_images");
        let _ = std::fs::create_dir_all(&translated_dir);
        let total = pending.len();
        let jobs: Vec<_> = pending
            .iter()
            .enumerate()
            .map(|(i, image)| {
                let system = &system;
                let user_text = &user_text;
                let translated_dir = &translated_dir;
                let model_spec = &model_spec;
                let game_dir = &game_dir;
                async move {
                    let rel = &image.relative_path;
                    log("info", format!("🎨 [{}/{total}] Translating: {rel}", i + 1));
                    match rpg::backup(game_dir, image) {
                        Ok(true) => log("info", format!("   💾 Backed up: {rel}")),
                        Ok(false) => {}
                        Err(e) => log("warn", format!("   ⚠️ Failed to backup {rel}: {e}")),
                    }
                    let expected = rpg::translated_path(game_dir, image);
                    if let Some(p) = expected.parent() {
                        let _ = std::fs::create_dir_all(p);
                    }
                    if let Ok(bytes) = std::fs::read(&expected) {
                        if !bytes.is_empty() {
                            log("info", format!("   ♻️ Using cached translation: {}", expected.display()));
                            return (image, Ok(bytes));
                        }
                    }
                    let mime = crate::interactive_images::sniff_ext(&image.data)
                        .map(|e| if e == "jpg" { "image/jpeg".to_string() } else { format!("image/{e}") })
                        .unwrap_or_else(|_| "image/png".into());
                    let job = crate::interactive_images::ImageJob {
                        prompt: user_text.clone(),
                        images: vec![(mime, image.data.clone())],
                        aspect: String::new(),
                    };
                    let generated = crate::interactive_images::generate_image(
                        cfg,
                        &self.providers,
                        KeyContext::Translation,
                        model_spec,
                        system,
                        &job,
                        "1K",
                        temperature,
                        translated_dir,
                        cancel,
                        Some(&self.bus),
                        job_id,
                        rel,
                    )
                    .await
                    .map(|(bytes, _)| bytes);
                    if let Ok(bytes) = &generated {
                        let _ = std::fs::write(&expected, bytes);
                        log("info", format!("   📥 Generated image: {}", expected.display()));
                    }
                    (image, generated)
                }
            })
            .collect();
        let mut stream = futures::stream::iter(jobs).buffer_unordered(workers);
        let mut translated = 0usize;
        let mut done = 0usize;
        while let Some((image, generated)) = stream.next().await {
            done += 1;
            if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                log("info", "⏹️ Image translation stopped by user".into());
                break;
            }
            let rel = &image.relative_path;
            match generated.and_then(|bytes| rpg::fit_to_original(&image.data, &bytes)) {
                Ok(png) => match rpg::inject(image, &png, key.as_deref()).and_then(|_| rpg::record_progress(&game_dir, image, "translated")) {
                    Ok(()) => {
                        translated += 1;
                        log("info", format!("   ✅ {rel}: translated and injected"));
                    }
                    Err(e) => log("error", format!("   ❌ Image {rel} failed: {e}")),
                },
                Err(e) => {
                    log("warn", format!("   ⚠️ {rel}: no image returned from AI — skipped"));
                    log("warn", format!("   📝 Response was: {}", e.to_string().chars().take(200).collect::<String>()));
                    let _ = rpg::record_progress(&game_dir, image, "skipped");
                }
            }
            self.update_job_progress(
                job_id,
                JobProgress {
                    completed: done,
                    total,
                    failed: done - translated,
                    percent: (done as f64 / total.max(1) as f64) * 100.0,
                    eta_seconds: None,
                },
            );
        }
        log("info", format!("✅ Image translation complete: {translated} images processed"));
        log("info", format!("📁 Translated images saved to: {}", translated_dir.display()));
        log("info", format!("📁 Backups: {}", rpg::gtool_dir(&game_dir).join("originals_backup").display()));
        Ok(())
    }

    pub(crate) fn finish_job(&self, job_id: &str, result: Result<()>) {
        let mut guard = self.state.lock().unwrap();
        if let Some(mut run) = guard.0.take() {
            let cancelled = run.cancel.is_cancelled() || run.soft_stop.load(Ordering::SeqCst);
            let final_state = match &result {
                Ok(_) if cancelled => "stopped",
                Ok(_) => "done",
                Err(_) if cancelled => "stopped",
                Err(_) => "failed",
            };
            run.info.state = final_state.into();
            run.info.question = None;
            run.info.finished = Some(Utc::now().timestamp_millis() as f64 / 1000.0);
            run.info.error = result.err().map(|e| e.to_string());
            let info = run.info.clone();
            guard.1.insert(0, info.clone());
            guard.1.truncate(100);
            drop(guard);

            self.bus.publish(
                "api_state",
                job_id,
                json!({ "in_flight": 0, "backlog": 0, "waiting": 0 }),
            );
            self.bus.publish(
                "state",
                job_id,
                json!({ "state": final_state, "job": info }),
            );
            self.bus.publish(
                "result",
                job_id,
                json!({ "state": final_state, "error": info.error, "outputs": info.outputs }),
            );
            self.bus.log_stage(
                job_id,
                "",
                "control",
                if final_state == "failed" {
                    "error"
                } else {
                    "info"
                },
                "job_finished",
                format!(
                    "🏁 Job finished (state={final_state}{})",
                    info.error
                        .as_deref()
                        .map(|e| format!(", error={e}"))
                        .unwrap_or_default()
                ),
                None,
            );
        }
    }
}

fn parse_metadata_json_response(raw: &str) -> Option<Value> {
    static THINK_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = THINK_RE.get_or_init(|| {
        regex::Regex::new(
            r"(?is)<(?:think|thinking|thought|reasoning)\b[^>]*>.*?</(?:think|thinking|thought|reasoning)>",
        )
        .unwrap()
    });
    let cleaned = re.replace_all(raw, "");
    let mut trimmed = cleaned.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let body = &rest[nl + 1..];
            if let Some(end) = body.rfind("```") {
                trimmed = body[..end].trim();
            } else {
                trimmed = body.trim();
            }
        }
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        if v.is_object() {
            return Some(v);
        }
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end > start {
            if let Ok(v) = serde_json::from_str::<Value>(&trimmed[start..=end]) {
                if v.is_object() {
                    return Some(v);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{chapter_in_ranges, copied_chapter_status, non_text_kind, parse_chapter_range, parse_metadata_json_response};
    use crate::dispatch::{is_retryable_error, parse_retry_after_secs};

    /// The statuses PySide6 records for the pages it copies (`TransateKRtoEN.py`): image-only /
    /// cover `completed` + `COPIED` (the model when its <title> or pictures were translated), empty
    /// `completed_empty` with no model.
    #[test]
    fn copied_pages_get_pyside6_statuses() {
        let cfg = glossarion_core::config::ConfigStore::new(glossarion_core::db::Db::open_in_memory().unwrap());
        let ex = crate::extraction::ExtractionSettings::load(&cfg, "gpt-4o");
        let cover = r#"<html><head><title>Cover</title></head><body><div><img src="../Images/cover.jpg" alt="cover"/></div></body></html>"#;
        let svg_cover = r#"<html><body><svg><image xlink:href="cover.jpg"/></svg></body></html>"#;
        let blank = "<html><head><title></title></head><body><p> </p></body></html>";
        let text = "<html><body><p>林风走进了天剑宗的大门。</p></body></html>";
        assert_eq!(non_text_kind(cover, &ex), Some("image_only"));
        assert_eq!(non_text_kind(svg_cover, &ex), Some("image_only"));
        assert_eq!(non_text_kind(blank, &ex), Some("empty"));
        assert_eq!(non_text_kind(text, &ex), None);
        assert_eq!(copied_chapter_status("image_only", None), ("completed", "COPIED"));
        assert_eq!(copied_chapter_status("image_only", Some("gpt-4o")), ("completed", "gpt-4o"));
        assert_eq!(copied_chapter_status("empty", None), ("completed_empty", ""));
        assert_eq!(copied_chapter_status("empty", Some("gpt-4o")), ("completed_empty", ""));
    }

    #[test]
    fn the_thinking_preamble_check_runs_inside_the_ai_artifacts_check() {
        use glossarion_core::config::ConfigStore;
        use glossarion_core::db::Db;
        let tmp = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(Db::open(&tmp.path().join("c.db")).unwrap());
        let set = |pairs: serde_json::Value| cfg.patch(pairs.as_object().unwrap()).unwrap();
        set(serde_json::json!({"qa_scanner_settings.check_ai_thinking_preamble": true}));
        assert!(super::build_qa_options(&cfg, glossarion_qa::QaScanMode::Quick).thinking_preamble.is_none());
        set(serde_json::json!({"qa_scanner_settings.check_ai_artifacts": true}));
        let check = super::build_qa_options(&cfg, glossarion_qa::QaScanMode::Quick).thinking_preamble.unwrap();
        assert_eq!(check.sample_size, 500);
        assert_eq!(check.patterns.len(), glossarion_qa::DEFAULT_THINKING_PREAMBLE_PATTERNS.len());
    }

    #[test]
    fn empty_responses_are_retryable() {
        assert!(is_retryable_error("Provider returned an empty response"));
        assert!(is_retryable_error("HTTP 503: overloaded"));
        assert!(!is_retryable_error("HTTP 400: invalid prompt"));
    }

    #[test]
    fn parses_retry_after_and_clamps() {
        assert_eq!(
            parse_retry_after_secs("Provider HTTP 429 (retry_after=12s): rate limit"),
            Some(12)
        );
        assert_eq!(
            parse_retry_after_secs("HTTP 429 (retry_after=600s)"),
            Some(300)
        );
        assert_eq!(parse_retry_after_secs("HTTP 429 rate limit"), None);
    }

    #[test]
    fn parses_chapter_ranges() {
        let r = parse_chapter_range("1-5, 10, 20-").unwrap();
        assert!(chapter_in_ranges(1, &r));
        assert!(chapter_in_ranges(5, &r));
        assert!(!chapter_in_ranges(6, &r));
        assert!(chapter_in_ranges(10, &r));
        assert!(chapter_in_ranges(42, &r));
        assert!(parse_chapter_range("   ").is_none());
    }

    #[test]
    fn parses_metadata_json_with_thinking_and_markdown_fences() {
        let fenced = "<think>translating title</think>\n```json\n{\"title\": \"Love in the Mental Hospital\", \"description\": \"A story\", \"subjects\": [\"Romance\", \"Psychological\"]}\n```";
        let v = parse_metadata_json_response(fenced).expect("should parse fenced JSON");
        assert_eq!(v["title"], "Love in the Mental Hospital");
        assert_eq!(v["description"], "A story");
        assert_eq!(v["subjects"][0], "Romance");

        let wrapped = "Here is the translated metadata:\n{\"title\": \"Sanatorium Love\", \"description\": \"\", \"subjects\": []}\nHope this helps!";
        let v2 = parse_metadata_json_response(wrapped).expect("should parse embedded JSON");
        assert_eq!(v2["title"], "Sanatorium Love");
    }
}

#[cfg(test)]
mod refinement_scope_tests {
    use super::*;
    use crate::refinement::tests::{env, server, user_text, KO};

    fn engine(e: &crate::refinement::tests::Env) -> JobEngine {
        JobEngine::new(e.db.clone(), e.config.clone(), e.glossary.clone(), e.progress.clone(), e.providers.clone(), e.bus.clone())
    }

    // B1 / B2: the multipass phase keeps to the chapter range, and its QA pre-scan (configured scan
    // mode) is what makes a chapter with leftover foreign text a Partial target.
    #[tokio::test(flavor = "multi_thread")]
    async fn multipass_applies_chapter_range_and_prescans() {
        let srv = server(std::sync::Arc::new(|_, _: &Value| "<p>Fixed.</p>".to_string()), None).await;
        let mut e = env(&srv.base, json!({"chapter_range": "2", "scan_phase_mode": "quick-scan"}));
        e.book.source_path = e.out.parent().unwrap().join("book.txt").to_string_lossy().into_owned();
        for n in 1..=3 {
            // translated and not yet scanned: only the pre-scan finds the Korean text
            e.chapter(n, &format!("<html><body><p>Chapter {n} English.</p><p>{n}장 {KO}</p></body></html>"), "completed", &[]);
        }
        let eng = engine(&e);
        let (cancel, soft) = (CancellationToken::new(), AtomicBool::new(false));
        eng.run_refinement("job", &e.book, "partial", None, true, true, false, true, &cancel, &soft).await.unwrap();
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1, "only the chapter in range");
        assert!(user_text(&seen[0]).contains(&format!("2장 {KO}")), "{}", user_text(&seen[0]));
        assert!(e.read(2).contains("<p>Fixed.</p>"));
        assert!(e.read(1).contains(KO) && e.read(3).contains(KO));
    }
}