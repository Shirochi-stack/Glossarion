//! Multipass Refinement and the Refinement output mode: PySide6's `_process_refinement_or_tts_mode`
//! (`TransateKRtoEN.py`) for the six modes:
//! - `full`: every eligible translated chapter (a chunk-translated chapter chunk by chunk);
//! - `full_with_raw`: the same, with each chapter's (or chunk's stored) raw source alongside;
//! - `failed`: QA-failed chapters only (their QA-failed chunks only, when the chunks say so);
//! - `partial`: the foreign-character tags of each QA-flagged chapter, one request per tag group;
//! - `partial.b`: those tag groups in `<glossarion id>` placeholders, one request per chapter;
//! - `partial.b2`: the placeholders of every chapter pooled into JSON batches.
//!
//! The QA pre-scan of the QA-targeted modes is run by the caller (`runner.rs`) with the configured
//! scan mode and QA settings before this is called.

use crate::dispatch::{build_context_rotators, dispatch_completion, resolve_thinking_params, ContextRotators, DispatchContext};
use crate::events::EventBus;
use crate::partial_targets::{self as pt, PartialDetector, PartialDocument, Target};
use anyhow::{bail, Result};
use chrono::Utc;
use futures::StreamExt;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::BookRecord;
use glossarion_core::epub::read_epub_chapter_html;
use glossarion_core::glossary::GlossaryStore;
use glossarion_core::profiles::resolve_refinement_prompt;
use glossarion_core::progress::{extract_marked_chunks, replace_marked_chunk, ChapterProgress, ChunkRecord, ProgressStore};
use glossarion_providers::{ChatMessage, CompletionRequest, KeyContext, ProviderRegistry};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

fn atomic_write(path: &Path, content: impl AsRef<[u8]>) -> std::io::Result<()> {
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

fn read_source_html(source_path: &Path, source_href: &str) -> Result<String> {
    let direct = Path::new(source_href);
    if direct.is_file() {
        return Ok(std::fs::read_to_string(direct)?);
    }
    read_epub_chapter_html(source_path, source_href)
}

/// Archive the pre-refinement chapter file into `<output_folder>/unrefined_backup/<name>`
/// (appending `_<unix_ts>` on collision) — matching Legacy `_backup_unrefined_file`.
pub fn backup_unrefined_file(output_folder: &Path, chapter_file: &Path) -> Result<String> {
    let backup_dir = output_folder.join("unrefined_backup");
    std::fs::create_dir_all(&backup_dir)?;
    let base_name = chapter_file
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "chapter.html".into());
    let mut dest = backup_dir.join(&base_name);
    if dest.exists() {
        let stem = chapter_file
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "chapter".into());
        let ext = chapter_file
            .extension()
            .map(|s| format!(".{}", s.to_string_lossy()))
            .unwrap_or_default();
        dest = backup_dir.join(format!("{stem}_{}{ext}", Utc::now().timestamp()));
    }
    std::fs::copy(chapter_file, &dest)?;
    Ok(format!(
        "unrefined_backup/{}",
        dest.file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or(base_name)
    ))
}

/// Re-scan a freshly refined chapter so `qa_failed` and `qa_issues` reflect verified post-fix state.
pub fn rescan_refined_chapter(
    chapter_key: &str,
    chapter_title: &str,
    out_path: &Path,
    raw_source: &str,
    refined_html: &str,
    glossary_terms: &[glossarion_core::glossary::GlossaryTerm],
) -> (bool, Vec<String>) {
    let report = glossarion_qa::scan_chapters(
        &[glossarion_qa::ChapterScanInput {
            id: chapter_key.to_string(),
            title: chapter_title.to_string(),
            output_file: out_path.to_string_lossy().into_owned(),
            source_html: raw_source.to_string(),
            translated_html: refined_html.to_string(),
        }],
        glossary_terms,
        &glossarion_qa::QaScanOptions::default(),
    );
    if let Some(ch) = report.chapters.into_iter().next() {
        (ch.qa_failed, ch.issues)
    } else {
        (false, Vec::new())
    }
}

fn write_refined_sdlxliff(out_path: &Path, raw_source: &str, refined_html: &str, write_sdlxliff: bool) {
    if !write_sdlxliff {
        return;
    }
    let src_p = glossarion_qa::split_paragraphs(raw_source);
    let tr_p = glossarion_qa::split_paragraphs(refined_html);
    let n = src_p.len().max(tr_p.len());
    let segs: Vec<glossarion_core::sdlxliff::SdlxliffSegment> = (0..n)
        .map(|i| glossarion_core::sdlxliff::SdlxliffSegment {
            id: (i + 1).to_string(),
            source: src_p.get(i).cloned().unwrap_or_default(),
            target: tr_p.get(i).cloned().unwrap_or_default(),
        })
        .collect();
    let _ = glossarion_core::sdlxliff::write_sdlxliff(&out_path.with_extension("sdlxliff"), &segs);
}

#[derive(Debug, Clone, Default)]
pub struct RefinementSummary {
    pub mode: String,
    pub refined_chapters: usize,
    pub skipped_chapters: usize,
    pub failed_chapters: usize,
    pub backups_created: usize,
}

use glossarion_core::relations_view::RequestChapter;

/// What a run refines and how.
#[derive(Debug, Clone, Default)]
pub struct RefinementOptions<'a> {
    /// The refinement mode; `None` reads `multipass_refinement_mode`.
    pub mode_override: Option<&'a str>,
    /// Only these chapters (the run's chapter selection and chapter range, already applied).
    pub chapter_keys: Option<&'a [String]>,
    /// Refine chapters that are already refined (Rust's Refine Only "force").
    pub force: bool,
    /// The Multipass toggle is on (PySide6 `MULTIPASS_MODE`): QA-failed chapters whose issues are
    /// not foreign characters are left alone.
    pub multipass_active: bool,
    /// The chapter this run translated last. PySide6's refinement requests have its genders.
    pub last_translated: Option<&'a RequestChapter>,
    /// A chapter range is set: metadata.json / TOC / header artifacts are not added (Partial.b/b2).
    pub range_active: bool,
}

/// Normalise a stored mode name (old aliases included).
pub fn normalize_mode(raw: &str) -> String {
    match raw.trim().to_ascii_lowercase().as_str() {
        m @ ("full" | "full_with_raw" | "failed" | "partial" | "partial.b" | "partial.b2") => m.to_string(),
        "partial.a" => "partial".into(),
        "partial.c" => "full".into(),
        _ => "full".into(),
    }
}

/// The mode of a run in the Refinement output mode: PySide6 refines in the configured multipass
/// mode only while the Multipass toggle is on, else plain `full` (`direct_multipass_enabled`).
pub fn refinement_output_mode(config: &ConfigStore, multipass_on: bool) -> String {
    if multipass_on {
        normalize_mode(&config.get_str("multipass_refinement_mode").unwrap_or_default())
    } else {
        "full".into()
    }
}

/// PySide6's `_refinement_skip_reason_for_qa`: a reason to leave a chapter alone, from its QA issues.
pub fn refinement_skip_reason(ch: &ChapterProgress, html: &str, failed_mode: bool, has_chunk_qa_failures: bool) -> Option<&'static str> {
    if html.trim().is_empty() {
        return Some("empty output");
    }
    let qa_source = ch.status == "qa_failed" || ch.qa_failed;
    if failed_mode && !qa_source && !has_chunk_qa_failures {
        return Some("completed");
    }
    // An ignored QA failure counts as completed: not a failed-mode target.
    if failed_mode && ch.is_qa_ignored() {
        return Some("completed");
    }
    let mut values: Vec<String> = ch.qa_issues.clone();
    if !ch.refinement_error.is_empty() && ch.refinement_status != "failed" {
        values.push(ch.refinement_error.clone());
    }
    if ch.status == "qa_failed" {
        values.push(ch.status.clone());
    }
    let normalized = values.join(" ").to_lowercase().replace(['-', ' '], "_");
    if normalized.is_empty() {
        return None;
    }
    const BLOCKED: &[(&str, &[&str])] = &[
        ("truncated", &["truncated", "truncation", "max_tokens", "max_length", "finish_reason_length"]),
        ("timeout", &["timeout", "timed_out", "call_timed_out", "api_call_took"]),
        ("prohibited content", &["prohibited_content", "content_filter", "blocked_by_safety", "safety_filter"]),
        ("api error", &["api_error", "api_call_failed", "request_failed", "server_error", "client_error"]),
        ("cancelled", &["cancelled", "canceled", "stop_requested", "stopped_by_user", "graceful_stop"]),
        ("empty output", &["empty_output", "blank_output", "no_usable_output", "no_output"]),
    ];
    BLOCKED
        .iter()
        .find(|(_, markers)| markers.iter().any(|m| normalized.contains(m)))
        .map(|(label, _)| *label)
}

/// `_chunk_record_has_qa_failure`
fn chunk_has_qa_failure(r: &ChunkRecord) -> bool {
    matches!(r.status.trim().to_lowercase().as_str(), "qa_failed" | "failed") || r.qa_failed || !r.qa_issues.is_empty()
}

/// One thing a run refines: a chapter, or a translation artifact file (Partial.b / Partial.b2).
#[derive(Clone)]
struct Item {
    ch: Option<ChapterProgress>,
    artifact: Option<&'static str>,
    label: String,
    out_path: PathBuf,
    /// 1-based spine position for the request ids.
    spine_pos: usize,
}

impl Item {
    fn key(&self) -> String {
        match (&self.ch, self.artifact) {
            (Some(ch), _) => ch.key.clone(),
            (None, Some(a)) => a.to_string(),
            _ => String::new(),
        }
    }
}

enum Outcome {
    Processed,
    /// Not a target of this mode ("not targeted").
    Excluded(String),
    Skipped(String),
    Failed(String),
    /// Stopped before or while refining; the row is as it was (or keeps the completed fragments).
    Stopped(Option<String>),
}

/// A chapter ready to refine.
struct Prepared {
    item: Item,
    html: String,
    raw_source: String,
    chunks: BTreeMap<usize, ChunkRecord>,
    /// The chapter's foreign-character QA issues for `{qa_issues}` (empty unless QA-failed).
    qa_issues_text: String,
    /// Partial modes: the document and its targets.
    partial: Option<(PartialDocument, Vec<Target>)>,
}

struct Ctx<'a> {
    config: &'a ConfigStore,
    glossary: &'a GlossaryStore,
    progress: &'a ProgressStore,
    providers: &'a Arc<Mutex<ProviderRegistry>>,
    bus: &'a EventBus,
    job_id: &'a str,
    book: &'a BookRecord,
    cancel: &'a CancellationToken,
    soft_stop: &'a AtomicBool,
    rotators: ContextRotators,
    mode: String,
    model_spec: String,
    target_lang: String,
    temperature: f32,
    max_tokens: Option<u32>,
    max_retries: usize,
    reasoning_effort: Option<String>,
    thinking_budget: Option<u32>,
    write_sdlxliff: bool,
    use_glossary: bool,
    last_translated: Option<&'a RequestChapter>,
    exclude_applied_glossary: bool,
    extraction: crate::extraction::ExtractionSettings,
    emergency_image_restore: bool,
    detector: PartialDetector,
    use_batch: bool,
    batch_size: usize,
    chapter_count: usize,
    out_dir: PathBuf,
    source_path: PathBuf,
    terms: Vec<glossarion_core::glossary::GlossaryTerm>,
}

/// PySide6's `_text_has_foreign_characters` QA threshold for an artifact file.
fn artifact_threshold(config: &ConfigStore) -> usize {
    config.get_u64_any(&["qa_scanner_settings.foreign_char_threshold", "qa_max_foreign_chars"], 0) as usize
}

impl<'a> Ctx<'a> {
    fn log(&self, level: &str, kind: &str, msg: String) {
        self.bus.log_stage(self.job_id, &self.book.id, "refine", level, kind, msg, None);
    }

    fn graceful(&self) -> bool {
        self.soft_stop.load(Ordering::SeqCst) && !self.cancel.is_cancelled()
    }

    fn hard(&self) -> bool {
        self.cancel.is_cancelled()
    }

    fn stop_new(&self) -> bool {
        self.soft_stop.load(Ordering::SeqCst) || self.cancel.is_cancelled()
    }

    fn partial_mode(&self) -> bool {
        self.mode.starts_with("partial")
    }

    fn failed_mode(&self) -> bool {
        self.mode == "failed" || self.partial_mode()
    }

    /// An error that only says the request was stopped (a graceful stop during the provider's
    /// setup comes back as `Cancelled`).
    fn interrupted(&self, err: &anyhow::Error) -> bool {
        if self.hard() {
            return true;
        }
        let text = err.to_string().to_lowercase();
        self.graceful()
            && (text == "cancelled"
                || text.contains("graceful stop")
                || text.contains("stopped by user")
                || text.contains("force-stopped")
                || text.contains("skipped before api call"))
    }

    /// The system prompt with the glossary for a request (`build_system_prompt`): compressed against
    /// the raw source of what is refined plus the text sent, without entries the translation already
    /// carries.
    fn with_glossary(&self, system: &str, compression_raw: &str, html: &str, label: &str) -> String {
        if !self.use_glossary {
            return system.to_string();
        }
        let source = if compression_raw.trim().is_empty() {
            html.to_string()
        } else {
            format!("{compression_raw}\n\n{html}")
        };
        let (system, inj) = crate::tsettings::system_with_glossary(
            self.config,
            self.glossary,
            system,
            &glossarion_core::glossary_request::GlossaryRequest {
                book_id: &self.book.id,
                source_text: Some(&source),
                translated_text: self.exclude_applied_glossary.then_some(html),
                gender_chapter: self.last_translated,
                ..Default::default()
            },
        );
        self.log(
            "info",
            "refine_glossary",
            format!(
                "🔍 [Refine {label}] Glossary: {}/{} matched, {} already applied & excluded → {} injected",
                inj.matched_count, inj.total_in_glossary, inj.excluded_applied_count, inj.injected_count
            ),
        );
        system
    }
    /// `_build_refinement_messages`: the mode's system prompt (with `{qa_issues}`) and glossary, the
    /// Full + raw source message, the assistant prompt, then the mode's user prompt with the HTML.
    fn build_request(&self, html: &str, qa_issues: &str, raw_content: Option<&str>, compression_raw: &str, label: &str, enhanced: bool) -> CompletionRequest {
        let mut system = resolve_refinement_prompt(self.config, &self.mode, &self.target_lang, qa_issues).trim().to_string();
        let enhanced_text = |key: &str| crate::tsettings::refinement_enhanced_text(self.config, key, &self.target_lang, qa_issues);
        if enhanced {
            system = format!("{system}\n\n{}", enhanced_text("refinement_enhanced_system_prompt").trim()).trim().to_string();
        }
        let compression_raw = match (compression_raw.trim().is_empty(), raw_content) {
            (true, Some(raw)) => raw,
            _ => compression_raw,
        };
        let system = self.with_glossary(&system, compression_raw, html, label);
        let mut messages = Vec::new();
        if let Some(raw) = raw_content {
            if let Some(m) = crate::tsettings::refinement_raw_source_message(self.config, raw) {
                messages.push(m);
            }
        }
        if let Some(assistant) = crate::request_settings::assistant_prefill(self.config) {
            let text = glossarion_core::profiles::replace_qa_issues_placeholder(
                &assistant.replace("{target_lang}", &self.target_lang),
                "",
            );
            if !text.trim().is_empty() {
                messages.push(ChatMessage { role: "assistant".into(), content: text.trim().to_string() });
            }
        }
        let mut user = crate::tsettings::refinement_user_message(self.config, &self.mode, &self.target_lang, html, qa_issues);
        if enhanced {
            user = format!("{}{user}", enhanced_text("refinement_enhanced_user_prefix"));
        }
        messages.push(ChatMessage { role: "user".into(), content: user });
        CompletionRequest {
            model: self.model_spec.clone(),
            system_prompt: system,
            messages,
            temperature: Some(self.temperature),
            max_tokens: self.max_tokens,
            reasoning_effort: self.reasoning_effort.clone(),
            thinking_budget: self.thinking_budget,
            ..Default::default()
        }
    }

    async fn send(&self, req: &CompletionRequest, tag: &str, chapter_key: &str, streaming: bool) -> Result<String> {
        let res = dispatch_completion(DispatchContext {
            config: self.config,
            providers: self.providers,
            rotators: &self.rotators,
            default_model_spec: &self.model_spec,
            base_req: req,
            max_retries: self.max_retries,
            cancel: self.cancel,
            soft_stop: Some(self.soft_stop),
            bus: Some(self.bus),
            job_id: self.job_id,
            book_id: &self.book.id,
            stage: "refine",
            tag,
            chapter_key,
            allow_streaming: streaming,
            check_refusals: true,
            retry_truncated: true,
        })
        .await?;
        let text = res.response.text;
        if text.trim().is_empty() {
            bail!(
                "Refinement returned no usable HTML (finish_reason={})",
                res.response.finish_reason.as_deref().unwrap_or("unknown")
            );
        }
        Ok(text)
    }

    fn restore(&self, item: &Item) {
        if let Some(ch) = &item.ch {
            let _ = self.progress.restore_refinement_snapshot(ch);
            self.bus.emit_chapter_updated(
                self.job_id,
                &self.book.id,
                &ch.key,
                &ch.status,
                &ch.refinement_status,
                ch.qa_failed,
                &ch.model,
                ch.chunks.max(1) as usize,
            );
        }
    }

    fn mark_in_progress(&self, item: &Item) {
        if let Some(ch) = &item.ch {
            let _ = self.progress.mark_refinement_status(&self.book.id, &ch.key, "in_progress", None, None);
            self.bus.emit_chapter_updated(self.job_id, &self.book.id, &ch.key, &ch.status, "in_progress", ch.qa_failed, &ch.model, ch.chunks.max(1) as usize);
        }
    }

    /// A failed refinement: a QA failure stays as it was, the refinement is marked failed.
    fn mark_failed(&self, item: &Item, err: &str) {
        if let Some(ch) = &item.ch {
            if ch.status == "qa_failed" || ch.qa_failed {
                let _ = self.progress.set_chapter_qa(&self.book.id, &ch.key, true, &ch.qa_issues);
            }
            let _ = self.progress.mark_refinement_status(&self.book.id, &ch.key, "failed", None, Some(err));
            self.bus.emit_chapter_updated(self.job_id, &self.book.id, &ch.key, &ch.status, "failed", ch.qa_failed, &ch.model, ch.chunks.max(1) as usize);
        }
    }

    /// The collection step shared by every mode (`_process_one` / `_collect_chapter`).
    fn prepare(&self, item: Item, force: bool, multipass_active: bool) -> Result<Prepared, Outcome> {
        let Ok(html) = std::fs::read_to_string(&item.out_path) else {
            return Err(Outcome::Skipped(format!("translated output not found ({})", item.out_path.display())));
        };
        if let Some(artifact) = item.artifact {
            // only QA-failed artifacts are added: their targets are the foreign-character values
            let (doc, targets) = pt::collect_artifact_targets(artifact, &html, &self.detector);
            if targets.is_empty() {
                return Err(Outcome::Skipped("no foreign-character valid tag or line found".into()));
            }
            return Ok(Prepared { item, html, raw_source: String::new(), chunks: BTreeMap::new(), qa_issues_text: String::new(), partial: Some((doc, targets)) });
        }
        let ch = item.ch.clone().expect("chapter item");
        let qa_source = ch.status == "qa_failed" || ch.qa_failed;
        let has_foreign = ch.qa_issues.iter().any(|i| pt::is_foreign_character_qa_issue(i));
        if multipass_active && qa_source && !has_foreign {
            return Err(Outcome::Excluded("non foreign-character QA issue".into()));
        }
        let chunks: BTreeMap<usize, ChunkRecord> = if extract_marked_chunks(&html).len() > 1 {
            self.progress
                .list_chapter_chunks(&self.book.id, &ch.key)
                .unwrap_or_default()
                .into_iter()
                .map(|r| (r.chunk_index, r))
                .collect()
        } else {
            BTreeMap::new()
        };
        let chunk_qa = chunks.values().any(chunk_has_qa_failure);
        if let Some(reason) = refinement_skip_reason(&ch, &html, self.failed_mode(), chunk_qa) {
            if self.failed_mode() && reason == "completed" {
                return Err(Outcome::Excluded("completed".into()));
            }
            return Err(Outcome::Skipped(reason.into()));
        }
        let partial = if self.partial_mode() {
            if !has_foreign {
                return Err(Outcome::Excluded("no foreign-character QA issue".into()));
            }
            let (doc, targets) = pt::collect_html_targets(&html, &self.detector);
            if targets.is_empty() {
                return Err(Outcome::Skipped("no foreign-character valid tag or line found".into()));
            }
            Some((doc, targets))
        } else {
            None
        };
        if ch.refinement_status == "refined" && !qa_source && !force {
            return Err(Outcome::Skipped("already refined".into()));
        }
        let raw_source = read_source_html(&self.source_path, &ch.source_href).unwrap_or_default();
        let qa_issues_text = if qa_source { pt::qa_issues_for_prompt(&ch.qa_issues) } else { String::new() };
        Ok(Prepared { item, html, raw_source, chunks, qa_issues_text, partial })
    }

    /// Raw source of the chunks behind a request (`_chunk_plan_compression_raw`): `None` when a chunk
    /// has no stored source, so the whole chapter is used.
    fn chunk_compression_raw(p: &Prepared, indices: &[usize]) -> Option<String> {
        if p.chunks.is_empty() || indices.is_empty() {
            return None;
        }
        let mut parts: Vec<&str> = Vec::new();
        for i in indices {
            let src = p.chunks.get(i).map(|r| r.source_html.as_str()).unwrap_or("");
            if src.trim().is_empty() {
                return None;
            }
            if !parts.contains(&src) {
                parts.push(src);
            }
        }
        Some(parts.join("\n\n"))
    }

    /// The marked chunks a partial target sits in (`_partial_target_chunk_indices`).
    fn target_chunks(p: &Prepared, doc: &PartialDocument, target: &Target) -> Vec<usize> {
        if p.chunks.is_empty() {
            return Vec::new();
        }
        let spans = chunk_spans(&p.html);
        let mut out = Vec::new();
        for off in doc.target_offsets(target) {
            if let Some((idx, _, _)) = spans.iter().find(|(_, s, e)| *s <= off && off < *e) {
                if !out.contains(idx) {
                    out.push(*idx);
                }
            }
        }
        out
    }

    /// Write a refined document and record it (PySide6: backup, file, sidecar, progress row).
    fn save(&self, p: &Prepared, refined: &str, refined_chunks: &[usize], incomplete: bool) -> Option<String> {
        let backup_rel = backup_unrefined_file(&self.out_dir, &p.item.out_path).ok();
        let _ = atomic_write(&p.item.out_path, refined);
        let Some(ch) = &p.item.ch else {
            return backup_rel;
        };
        write_refined_sdlxliff(&p.item.out_path, &p.raw_source, refined, self.write_sdlxliff);
        for (idx, _, body) in extract_marked_chunks(refined) {
            if refined_chunks.contains(&idx) {
                let _ = self.progress.mark_chunk_refined(&self.book.id, &ch.key, idx, &body);
            }
        }
        if incomplete {
            // the completed fragments are kept; the chapter stays QA-failed and retryable
            let _ = self.progress.set_chapter_qa(&self.book.id, &ch.key, true, &ch.qa_issues);
            let _ = self.progress.mark_refinement_status(
                &self.book.id,
                &ch.key,
                "failed",
                backup_rel.as_deref(),
                Some("Graceful stop saved only completed refinement fragments"),
            );
            self.bus.emit_chapter_updated(self.job_id, &self.book.id, &ch.key, "qa_failed", "failed", true, &ch.model, ch.chunks.max(1) as usize);
            return backup_rel;
        }
        let (still_qa_failed, remaining) = rescan_refined_chapter(&ch.key, &ch.title, &p.item.out_path, &p.raw_source, refined, &self.terms);
        let _ = self.progress.mark_refinement_status_with_model(&self.book.id, &ch.key, "refined", backup_rel.as_deref(), None, Some(&self.model_spec));
        let _ = self.progress.set_chapter_qa(&self.book.id, &ch.key, still_qa_failed, &remaining);
        self.bus.emit_chapter_updated(
            self.job_id,
            &self.book.id,
            &ch.key,
            if still_qa_failed { "qa_failed" } else { "completed" },
            "refined",
            still_qa_failed,
            &ch.model,
            ch.chunks.max(1) as usize,
        );
        backup_rel
    }

    /// Enhanced (html2text) refinement input: not for the partial modes.
    fn enhanced(&self) -> bool {
        self.extraction.enhanced && !self.partial_mode()
    }

    fn finish_enhanced(&self, refined: &str, headings: Option<&[bool]>, before: &str) -> String {
        let html = self.extraction.finish_chunk_with_headings(refined, headings);
        if self.emergency_image_restore {
            crate::postprocess::restore_missing_images(before, &html)
        } else {
            html
        }
    }

    /// `full` / `full_with_raw` / `failed` on one chapter. `Ok((document, refined chunks, incomplete))`.
    async fn refine_whole(&self, p: &Prepared) -> Result<Option<(String, Vec<usize>, bool)>> {
        let ch = p.item.ch.as_ref().expect("chapter");
        let full_with_raw = self.mode == "full_with_raw";
        let marked = extract_marked_chunks(&p.html);
        if marked.len() > 1 {
            // `_refine_chunked_output`: chunk by chunk, compressed against each chunk's stored source
            let failed: Vec<usize> = marked
                .iter()
                .map(|(i, _, _)| *i)
                .filter(|i| p.chunks.get(i).map(chunk_has_qa_failure).unwrap_or(false))
                .collect();
            let selected: Vec<usize> = if self.mode == "failed" && !failed.is_empty() {
                failed
            } else {
                marked.iter().map(|(i, _, _)| *i).collect()
            };
            let total = marked.len();
            self.log(
                "info",
                "refine_chunks",
                format!("🧩 {}: refining {}/{total} chunk(s) with chunk-scoped glossary compression", ch.title, selected.len()),
            );
            let mut document = p.html.clone();
            let mut refined_idx = Vec::new();
            for idx in &selected {
                if self.stop_new() {
                    if !refined_idx.is_empty() && self.graceful() {
                        break;
                    }
                    return Ok(None);
                }
                let body = marked.iter().find(|(i, _, _)| i == idx).map(|(_, _, b)| b.clone()).unwrap_or_default();
                let record = p.chunks.get(idx);
                let chunk_raw = record.map(|r| r.source_html.clone()).filter(|s| !s.trim().is_empty());
                let raw_input = if full_with_raw {
                    let raw = chunk_raw.clone().unwrap_or_else(|| p.raw_source.clone());
                    if raw.trim().is_empty() {
                        bail!("Full + raw could not resolve raw source HTML for {} chunk {}/{total}", ch.title, idx + 1);
                    }
                    Some(raw)
                } else {
                    None
                };
                // the chunk's own QA findings first (`_chunk_refinement_qa_entry`)
                let qa = match record {
                    Some(r) if !r.qa_issues.is_empty() => pt::qa_issues_for_prompt(&r.qa_issues),
                    _ => p.qa_issues_text.clone(),
                };
                let (input, headings) = if self.enhanced() {
                    let (md, h) = self.extraction.source_for_model_with_headings(&body);
                    (md, h)
                } else {
                    (body.clone(), None)
                };
                let compression = chunk_raw.clone().unwrap_or_else(|| p.raw_source.clone());
                let req = self.build_request(&input, &qa, raw_input.as_deref(), &compression, &ch.title, self.enhanced());
                let tag = format!("{} refine {}/{total}", ch.title, idx + 1);
                let text = self.send(&req, &tag, &ch.key, true).await?;
                if self.hard() {
                    bail!("Refinement force-stopped before saving {}", ch.title);
                }
                let mut refined = pt::strip_code_fence(&text);
                if self.enhanced() {
                    refined = self.finish_enhanced(&refined, headings.as_deref(), &body);
                }
                if let Some(doc) = replace_marked_chunk(&document, &ch.content_hash, *idx, &refined) {
                    document = doc;
                }
                refined_idx.push(*idx);
            }
            let incomplete = refined_idx.len() < selected.len();
            return Ok(Some((document, refined_idx, incomplete)));
        }
        let (input, headings) = if self.enhanced() {
            self.log("info", "refine_enhanced", format!("🔄 {}: using Enhanced/html2text input for refinement", ch.title));
            self.extraction.source_for_model_with_headings(&p.html)
        } else {
            (p.html.clone(), None)
        };
        let raw_input = if full_with_raw {
            if p.raw_source.trim().is_empty() {
                bail!("Full + raw could not resolve raw source HTML for {}", ch.output_file);
            }
            self.log("info", "refine_raw", format!("Raw source mapped for {}: {} ({} chars)", ch.title, ch.source_href, p.raw_source.chars().count()));
            Some(p.raw_source.as_str())
        } else {
            None
        };
        let req = self.build_request(&input, &p.qa_issues_text, raw_input, &p.raw_source, &ch.title, self.enhanced());
        let text = self.send(&req, &format!("{} refine ({})", ch.title, self.mode), &ch.key, true).await?;
        if self.hard() {
            bail!("Refinement force-stopped before saving {}", ch.title);
        }
        let mut refined = pt::strip_code_fence(&text);
        if self.enhanced() {
            refined = self.finish_enhanced(&refined, headings.as_deref(), &p.html);
        }
        Ok(Some((refined, Vec::new(), false)))
    }

    /// Fragment workers of a chapter in `partial` (PySide6: batch size over the chapter slots).
    fn fragment_workers(&self, requests: usize) -> usize {
        if !(self.use_batch && self.batch_size > 1 && requests > 1) {
            return 1;
        }
        let slots = if self.chapter_count > 1 { self.batch_size.min(self.chapter_count) } else { 1 };
        (self.batch_size / slots.max(1)).max(1).min(requests)
    }

    /// `partial` / `partial.b` on one chapter or artifact.
    async fn refine_partial(&self, p: &mut Prepared) -> Result<Option<(String, Vec<usize>, bool)>> {
        let (mut doc, targets) = p.partial.take().expect("partial targets");
        let key = p.item.key();
        let label = p.item.label.clone();
        let target_chunks: Vec<Vec<usize>> = targets.iter().map(|t| Self::target_chunks(p, &doc, t)).collect();
        let compression_for = |idx: &[usize]| Self::chunk_compression_raw(p, idx).unwrap_or_else(|| p.raw_source.clone());

        if self.mode == "partial.b" {
            // one request with every target in its placeholder
            let ids: Vec<String> = (1..=targets.len()).map(|i| pt::spine_request_id(p.item.spine_pos, i)).collect();
            let payload = targets
                .iter()
                .zip(&ids)
                .map(|(t, id)| pt::wrap_placeholder(&doc.fragment(t), id))
                .collect::<Vec<_>>()
                .join("\n");
            let mut all_chunks: Vec<usize> = Vec::new();
            for c in target_chunks.iter().flatten() {
                if !all_chunks.contains(c) {
                    all_chunks.push(*c);
                }
            }
            let req = self.build_request(&payload, &p.qa_issues_text, None, &compression_for(&all_chunks), &label, false);
            let tag = format!("{label} partial.b ({} targets)", targets.len());
            if self.stop_new() {
                return Ok(None);
            }
            let text = self.send(&req, &tag, &key, true).await?;
            if self.hard() {
                bail!("Refinement force-stopped before applying {label} partial batch");
            }
            let by_id = pt::placeholder_response_map(&text, &ids)?;
            for (t, id) in targets.iter().zip(&ids) {
                doc.apply(t, &by_id[id])?;
            }
            return Ok(Some((doc.render(), all_chunks, false)));
        }

        // `partial`: one request per target group
        let requests: Vec<(usize, CompletionRequest)> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let fragment = doc.fragment(t);
                let qa = pt::qa_issues_for_prompt(&self.detector.issues(&fragment));
                (i, self.build_request(&fragment, &qa, None, &compression_for(&target_chunks[i]), &label, false))
            })
            .collect();
        let workers = self.fragment_workers(requests.len());
        if workers > 1 {
            self.log("info", "refine_partial_workers", format!("⚡ Partial refinement batch mode: {workers} parallel fragment workers for {label} ({} request(s))", requests.len()));
        }
        let total = requests.len();
        let requests_ref = &requests;
        let key_ref = key.as_str();
        let label_ref = label.as_str();
        let results: Vec<(usize, Option<Result<String>>)> = futures::stream::iter(0..requests.len())
            .map(move |n| async move {
                let (i, req) = &requests_ref[n];
                if self.stop_new() {
                    return (*i, None);
                }
                let tag = format!("{label_ref} frag {}/{total}", i + 1);
                (*i, Some(self.send(req, &tag, key_ref, false).await))
            })
            .buffer_unordered(workers)
            .collect()
            .await;
        if self.hard() {
            return Ok(None);
        }
        let mut done: HashMap<usize, String> = HashMap::new();
        for (i, r) in results {
            match r {
                Some(Ok(text)) => {
                    done.insert(i, text);
                }
                Some(Err(e)) => {
                    if self.interrupted(&e) {
                        continue;
                    }
                    return Err(e);
                }
                None => {}
            }
        }
        for (i, t) in targets.iter().enumerate() {
            match done.get(&i) {
                Some(text) => doc.apply(t, text)?,
                None if self.stop_new() => continue,
                None => bail!("Partial refinement did not return a response for fragment {}/{total}", i + 1),
            }
        }
        if done.is_empty() && self.stop_new() {
            return Ok(None);
        }
        let incomplete = self.graceful() && done.len() < total;
        let chunks: Vec<usize> = target_chunks
            .iter()
            .enumerate()
            .filter(|(i, _)| done.contains_key(i))
            .flat_map(|(_, c)| c.iter().copied())
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();
        Ok(Some((doc.render(), chunks, incomplete)))
    }

    /// One chapter or artifact in `full` / `full_with_raw` / `failed` / `partial` / `partial.b`.
    async fn process_one(&self, item: Item, force: bool, multipass_active: bool) -> Outcome {
        if self.stop_new() {
            return Outcome::Stopped(None);
        }
        let mut p = match self.prepare(item, force, multipass_active) {
            Ok(p) => p,
            Err(o) => return o,
        };
        self.mark_in_progress(&p.item);
        let label = p.item.label.clone();
        let result = if self.partial_mode() {
            let targets = p.partial.as_ref().map(|(_, t)| pt::target_count(t)).unwrap_or(0);
            self.refine_partial(&mut p).await.map(|r| r.map(|x| (x, targets)))
        } else {
            self.refine_whole(&p).await.map(|r| r.map(|x| (x, 0)))
        };
        match result {
            Ok(None) => {
                self.restore(&p.item);
                Outcome::Stopped(Some(format!("⏹️ Refinement stopped before {label} produced a response")))
            }
            Ok(Some(((refined, chunks, incomplete), targets))) => {
                if self.hard() {
                    self.restore(&p.item);
                    return Outcome::Stopped(Some(format!("⏹️ Force stop restored the previous refinement state for {label}")));
                }
                let backup = self.save(&p, &refined, &chunks, incomplete);
                if incomplete {
                    return Outcome::Stopped(Some(format!(
                        "⏹️ Graceful stop saved the completed refinement work for {label}; the rest stays retryable"
                    )));
                }
                let detail = if self.partial_mode() {
                    format!("Partial refined {label} ({targets} target(s))")
                } else {
                    format!("✨ Refined {label} ({})", self.mode)
                };
                self.log("info", "refine_chapter_done", format!("{detail} (backup={})", backup.as_deref().unwrap_or("none")));
                Outcome::Processed
            }
            Err(e) => {
                if self.interrupted(&e) {
                    self.restore(&p.item);
                    let kind = if self.graceful() { "Graceful stop" } else { "Force stop" };
                    return Outcome::Stopped(Some(format!("⏹️ {kind} restored the previous refinement state for {label}")));
                }
                let msg = e.to_string();
                self.mark_failed(&p.item, &msg);
                Outcome::Failed(format!("❌ Refinement failed for {label}: {msg}"))
            }
        }
    }

    /// `_process_partial_b2_all_chapters`: every target of every chapter in shared JSON batches;
    /// a chapter is written only when all of its targets came back.
    async fn process_b2(&self, items: Vec<Item>, force: bool, multipass_active: bool, tally: &mut Tally) {
        struct Collected {
            p: Prepared,
            doc: PartialDocument,
            targets: Vec<Target>,
            ids: Vec<String>,
            chunks: Vec<usize>,
        }
        struct Req {
            id: String,
            output_file: String,
            qa_issue_prompt: String,
            html: String,
            compression: String,
        }
        let mut collected: Vec<Collected> = Vec::new();
        let mut requests: Vec<Req> = Vec::new();
        for item in items {
            if self.stop_new() {
                self.log("info", "refine_b2_stop", "Stop requested; stopping Partial.b2 collection.".into());
                break;
            }
            let mut p = match self.prepare(item, force, multipass_active) {
                Ok(p) => p,
                Err(o) => {
                    tally.record(self, o);
                    continue;
                }
            };
            let (doc, targets) = p.partial.take().expect("partial targets");
            let mut ids = Vec::new();
            let mut all_chunks = Vec::new();
            let output_file = p.item.out_path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            for (i, t) in targets.iter().enumerate() {
                let id = pt::spine_request_id(p.item.spine_pos, i + 1);
                let fragment = doc.fragment(t);
                let qa = pt::qa_issues_for_prompt(&self.detector.issues(&fragment));
                let chunks = Self::target_chunks(&p, &doc, t);
                for c in &chunks {
                    if !all_chunks.contains(c) {
                        all_chunks.push(*c);
                    }
                }
                let compression = Self::chunk_compression_raw(&p, &chunks).unwrap_or_else(|| p.raw_source.clone());
                requests.push(Req {
                    id: id.clone(),
                    output_file: output_file.clone(),
                    qa_issue_prompt: pt::qa_prompt_text(&qa),
                    html: pt::wrap_placeholder(&fragment, &id),
                    compression,
                });
                ids.push(id);
            }
            collected.push(Collected { p, doc, targets, ids, chunks: all_chunks });
        }
        // Collection sends nothing: a Stop pressed during it starts no JSON call.
        if self.stop_new() {
            self.log("warn", "refine_b2_stop", "⏹️ Stop requested before Partial.b2 dispatch; no new JSON calls will start.".into());
            return;
        }
        if requests.is_empty() {
            self.log(
                "info",
                "refine_noop",
                format!("⚠️ Partial.b2: no refinement targets collected from {} chapter(s) — nothing to refine, ending refinement phase without API calls.", self.chapter_count),
            );
            return;
        }
        let mut seen = HashSet::new();
        let mut dups: Vec<&str> = requests.iter().filter(|r| !seen.insert(r.id.as_str())).map(|r| r.id.as_str()).collect();
        if !dups.is_empty() {
            dups.sort();
            dups.dedup();
            let msg = format!("Partial.b2 generated duplicate request id(s): {}", dups.join(", "));
            for c in &collected {
                self.mark_failed(&c.p.item, &msg);
                tally.record(self, Outcome::Failed(msg.clone()));
            }
            return;
        }

        let per_request = crate::glossary_sizing::partial_b2_entries_per_request(self.config).max(1);
        let batches: Vec<&[Req]> = requests.chunks(per_request).collect();
        let workers = if self.use_batch && batches.len() > 1 && self.batch_size > 1 { self.batch_size.min(batches.len()) } else { 1 };
        self.log(
            "info",
            "refine_b2_plan",
            format!(
                "Partial.b2 batching {} request(s) into {} JSON call(s) of up to {per_request} entries{}",
                requests.len(),
                batches.len(),
                if workers > 1 { format!(" ({workers} parallel JSON workers)") } else { String::new() }
            ),
        );
        for c in &collected {
            self.mark_in_progress(&c.p.item);
        }
        let total = batches.len();
        // a graceful stop leaves batches that have not started; running ones finish
        let batches_ref = &batches;
        let results: Vec<(usize, Option<Result<HashMap<String, String>>>)> = futures::stream::iter(0..batches.len())
            .map(move |bi| async move {
                let batch: &[Req] = batches_ref[bi];
                if self.stop_new() {
                    return (bi, None);
                }
                let payload = serde_json::json!({
                    "requests": batch.iter().map(|r| serde_json::json!({
                        "id": r.id,
                        "output_file": r.output_file,
                        "qa_issue_prompt": r.qa_issue_prompt,
                        "html": r.html,
                    })).collect::<Vec<_>>()
                });
                let payload = serde_json::to_string_pretty(&payload).unwrap_or_default();
                let mut compression: Vec<&str> = Vec::new();
                for r in batch.iter() {
                    if !r.compression.is_empty() && !compression.contains(&r.compression.as_str()) {
                        compression.push(&r.compression);
                    }
                }
                let req = self.build_request(&payload, "", None, &compression.join("\n\n"), &format!("partial.b2 batch {}/{total}", bi + 1), false);
                let tag = format!("partial.b2 batch {}/{total}", bi + 1);
                let ids: Vec<String> = batch.iter().map(|r| r.id.clone()).collect();
                let res = match self.send(&req, &tag, "partial_b2", false).await {
                    Ok(text) => pt::json_response_map(&text, &ids),
                    Err(e) => Err(e),
                };
                (bi, Some(res))
            })
            .buffer_unordered(workers)
            .collect()
            .await;

        let mut by_id: HashMap<String, String> = HashMap::new();
        let mut failure: Option<String> = None;
        for (_, r) in results {
            match r {
                Some(Ok(map)) => by_id.extend(map),
                Some(Err(e)) => {
                    if self.interrupted(&e) || (self.graceful() && !self.hard()) {
                        continue;
                    }
                    failure.get_or_insert(e.to_string());
                }
                None => {}
            }
        }
        if let Some(err) = failure {
            // one failed batch fails the pass: every chapter keeps its QA failure, refinement failed
            for c in &collected {
                self.mark_failed(&c.p.item, &err);
                tally.record(self, Outcome::Failed(format!("Partial.b2 refinement failed for {}: {err}", c.p.item.label)));
            }
            return;
        }
        let missing: Vec<&str> = requests.iter().filter(|r| !by_id.contains_key(&r.id)).map(|r| r.id.as_str()).collect();
        if !missing.is_empty() && !self.stop_new() {
            let err = format!("Partial.b2 refinement missing parsed request id(s): {}", missing.join(", "));
            for c in &collected {
                self.mark_failed(&c.p.item, &err);
                tally.record(self, Outcome::Failed(err.clone()));
            }
            return;
        }
        // all-or-nothing per chapter; every chapter is checked before anything is written
        let mut rendered: Vec<Option<Result<String>>> = Vec::new();
        for c in &mut collected {
            if self.hard() || c.ids.iter().any(|id| !by_id.contains_key(id)) {
                rendered.push(None);
                continue;
            }
            let mut doc = c.doc.clone();
            let applied: Result<()> = c.targets.iter().zip(&c.ids).try_for_each(|(t, id)| doc.apply(t, &by_id[id]));
            rendered.push(Some(applied.map(|_| doc.render())));
        }
        if let Some(err) = rendered.iter().find_map(|r| match r {
            Some(Err(e)) => Some(e.to_string()),
            _ => None,
        }) {
            for c in &collected {
                self.mark_failed(&c.p.item, &err);
                tally.record(self, Outcome::Failed(format!("Partial.b2 refinement failed for {}: {err}", c.p.item.label)));
            }
            return;
        }
        for (c, r) in collected.iter().zip(rendered) {
            match r {
                Some(Ok(refined)) => {
                    let backup = self.save(&c.p, &refined, &c.chunks, false);
                    self.log(
                        "info",
                        "refine_chapter_done",
                        format!(
                            "Partial.b2 refined {}: {} shared JSON request(s), {} target(s) (backup={})",
                            c.p.item.label,
                            total,
                            c.ids.len(),
                            backup.as_deref().unwrap_or("none")
                        ),
                    );
                    tally.record(self, Outcome::Processed);
                }
                _ => {
                    // not all of its targets came back (stop): the row is as it was before the pass
                    self.restore(&c.p.item);
                    tally.record(self, Outcome::Stopped(None));
                }
            }
        }
    }
}

/// `(idx, start, end)` byte spans of each marked chunk block.
fn chunk_spans(html: &str) -> Vec<(usize, usize, usize)> {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(
            r"(?s)<!--\s*GLOSSARION_CHUNK_START\s+key=[^\s]+\s+idx=(\d+)\s+total=\d+\s*-->.*?<!--\s*GLOSSARION_CHUNK_END\s+key=[^\s]+\s+idx=\d+\s+total=\d+\s*-->",
        )
        .unwrap()
    });
    re.captures_iter(html)
        .filter_map(|c| {
            let m = c.get(0)?;
            Some((c[1].parse().ok()?, m.start(), m.end()))
        })
        .collect()
}

#[derive(Default)]
struct Tally {
    processed: usize,
    skipped: usize,
    failed: usize,
    not_targeted: BTreeMap<String, usize>,
    skip_reasons: BTreeMap<String, usize>,
    stopped: usize,
}

impl Tally {
    fn record(&mut self, ctx: &Ctx, o: Outcome) {
        match o {
            Outcome::Processed => self.processed += 1,
            Outcome::Excluded(reason) => *self.not_targeted.entry(reason).or_default() += 1,
            Outcome::Skipped(reason) => {
                self.skipped += 1;
                *self.skip_reasons.entry(reason).or_default() += 1;
            }
            Outcome::Failed(msg) => {
                self.failed += 1;
                ctx.log("error", "refine_error", msg);
            }
            Outcome::Stopped(msg) => {
                self.stopped += 1;
                if let Some(m) = msg {
                    ctx.log("warn", "refine_stopped", m);
                }
            }
        }
    }
}

/// Multipass Refinement / the Refinement output mode on a book's translated chapters.
#[allow(clippy::too_many_arguments)]
pub async fn run_multipass_refinement<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    progress: &ProgressStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    opts: RefinementOptions<'_>,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    mut on_progress: F,
) -> Result<RefinementSummary>
where
    F: FnMut(usize, usize, usize),
{
    let mode = normalize_mode(
        &opts
            .mode_override
            .map(str::to_string)
            .filter(|s| !s.trim().is_empty())
            .or_else(|| config.get_str("multipass_refinement_mode"))
            .unwrap_or_else(|| "full".into()),
    );
    let model_spec = config
        .get_str_any(&["refinement_model", "model"])
        .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
    let rotators = build_context_rotators(config, providers, KeyContext::MultipassRefinement, &model_spec);
    let provider_id = {
        let reg = providers.lock().unwrap();
        reg.resolve_model(&model_spec).0.id.clone()
    };
    let (reasoning_effort, thinking_budget) = resolve_thinking_params(config, &provider_id, &model_spec);
    let s = crate::tsettings::Settings::new(config);
    let ts = crate::tsettings::TranslateSettings::load(config);
    let no_glossary = glossarion_core::glossary_rules::auto_glossary_mode(config)
        .map(|m| m.eq_ignore_ascii_case("no_glossary"))
        .unwrap_or(false);
    let qa_checks = glossarion_qa::file_checks::QaCheckSettings::from_lookup(&|k: &str| config.get(k).ok().flatten());
    let use_batch = config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let batch_size = if use_batch {
        config.get_u64_any(&["multipass_batch_size", "batch_size"], 5).clamp(1, 32) as usize
    } else {
        1
    };

    let (_, mut chapters) = progress.list_chapters(&book.id)?;
    if let Some(filter) = opts.chapter_keys {
        chapters.retain(|c| filter.iter().any(|k| k == &c.key));
    }
    let terms = {
        let t = glossary.list(&book.id).unwrap_or_default();
        if t.is_empty() {
            glossary.list("global").unwrap_or_default()
        } else {
            t
        }
    };
    let out_dir = PathBuf::from(&book.output_folder);
    let source_path = PathBuf::from(&book.source_path);

    // The chapters to refine: copied / image-only pages are left as they are.
    let mut items: Vec<Item> = Vec::new();
    let mut skipped_special = 0usize;
    for ch in chapters {
        if ch.is_copied() || ch.model.eq_ignore_ascii_case("COPIED") || ch.model.eq_ignore_ascii_case("passthrough") {
            skipped_special += 1;
            continue;
        }
        let raw = read_source_html(&source_path, &ch.source_href).unwrap_or_default();
        if glossarion_qa::classify_non_text_html(&raw).is_some() {
            skipped_special += 1;
            continue;
        }
        items.push(Item {
            label: ch.title.clone(),
            out_path: out_dir.join(&ch.output_file),
            spine_pos: (ch.spine_index.max(0) as usize) + 1,
            artifact: None,
            ch: Some(ch),
        });
    }
    if skipped_special > 0 {
        bus.log_stage(job_id, &book.id, "refine", "info", "refine_skip_special", format!("⏭️ Skipping {skipped_special} copied-as-is image-only chapter(s) during refinement"), None);
    }

    let detector = PartialDetector::new(&qa_checks);
    // Partial.b / Partial.b2 also refine QA-failed metadata.json, TOC.txt and translated_headers.txt
    // (`_append_partial_b_translation_artifact_chapters`), but not in a chapter-range run.
    if matches!(mode.as_str(), "partial.b" | "partial.b2") && !opts.range_active {
        let next_spine = items.iter().map(|i| i.spine_pos).max().unwrap_or(0);
        let candidates: [(&'static str, &str, bool); 3] = [
            ("metadata.json", "Metadata", s.boolean("translate_book_title", true)),
            ("TOC.txt", "Table of Contents", s.boolean("use_toc_ncx", s.boolean("translate_toc_ncx", true))),
            ("translated_headers.txt", "Chapter Headers", s.boolean("batch_translate_headers", true)),
        ];
        let threshold = artifact_threshold(config);
        for (n, (file, label, enabled)) in candidates.into_iter().enumerate() {
            let path = out_dir.join(file);
            if !enabled || !path.is_file() {
                continue;
            }
            let text = pt::artifact_qa_text(file, &std::fs::read_to_string(&path).unwrap_or_default());
            // QA-failed: the QA scanner's foreign-character check on the translated values
            if detector.filter.foreign_script_issues(&text, threshold).is_empty() {
                continue;
            }
            bus.log_stage(job_id, &book.id, "refine", "info", "refine_artifact", format!("📄 {mode}: added QA-failed {file} as a translated artifact refinement target"), None);
            items.push(Item { ch: None, artifact: Some(file), label: label.to_string(), out_path: path, spine_pos: next_spine + n + 1 });
        }
    }

    let ctx = Ctx {
        config,
        glossary,
        progress,
        providers,
        bus,
        job_id,
        book,
        cancel,
        soft_stop,
        rotators,
        mode: mode.clone(),
        model_spec: model_spec.clone(),
        target_lang: config.get_str("output_language").unwrap_or_else(|| "English".into()),
        temperature: config.get_f64_any(&["refinement_temperature", "translation_temperature"], 0.3) as f32,
        max_tokens: Some(crate::tsettings::max_output_tokens(config)),
        max_retries: config.get_u64_any(&["max_retries"], 7).clamp(1, 8) as usize,
        reasoning_effort,
        thinking_budget,
        write_sdlxliff: config.get_bool_any(&["output_sdlxliff", "write_sdlxliff"], true),
        use_glossary: !no_glossary && ts.append_glossary,
        last_translated: opts.last_translated,
        exclude_applied_glossary: config.get_bool_any(&["compress_glossary_multipass_exclude_matching"], true),
        extraction: crate::extraction::ExtractionSettings::load(config, &model_spec),
        emergency_image_restore: s.boolean("emergency_image_restore", false),
        detector,
        use_batch,
        batch_size,
        chapter_count: items.len(),
        out_dir,
        source_path,
        terms,
    };

    let total = items.len();
    on_progress(0, total, 0);
    ctx.log(
        "info",
        "refine_start",
        format!(
            "✨ Starting Multipass Refinement Phase (mode={mode}, pool={}, model={model_spec}, temp={:.2}, batch={batch_size} parallel reqs, items={total})",
            ctx.rotators.primary_pool_name, ctx.temperature
        ),
    );

    let mut tally = Tally::default();
    if mode == "partial.b2" {
        ctx.process_b2(items, opts.force, opts.multipass_active, &mut tally).await;
        on_progress(total, total, tally.failed);
    } else {
        let ctx_ref = &ctx;
        let (force, multipass_active) = (opts.force, opts.multipass_active);
        let mut stream = futures::stream::iter(items.into_iter())
            .map(move |item| async move { ctx_ref.process_one(item, force, multipass_active).await })
            .buffer_unordered(batch_size.max(1));
        let mut done = 0usize;
        while let Some(outcome) = stream.next().await {
            tally.record(&ctx, outcome);
            done += 1;
            on_progress(done, total, tally.failed);
        }
    }

    for (reason, n) in &tally.not_targeted {
        ctx.log("info", "refine_not_targeted", format!("☑️ {mode} multipass: {n} chapter(s) not targeted ({reason})"));
    }
    for (reason, n) in &tally.skip_reasons {
        ctx.log("info", "refine_skipped", format!("⏭️ Refinement skipped {n} chapter(s) ({reason})"));
    }
    let not_targeted: usize = tally.not_targeted.values().sum();
    if tally.stopped > 0 {
        ctx.log("warn", "refine_stopped", format!("⏹️ Refinement stopped: {} chapter(s) left for a later run", tally.stopped));
    }
    let summary = RefinementSummary {
        mode: mode.clone(),
        refined_chapters: tally.processed,
        skipped_chapters: tally.skipped + not_targeted + tally.stopped + skipped_special,
        failed_chapters: tally.failed,
        backups_created: tally.processed,
    };
    ctx.log(
        "info",
        "refine_done",
        format!(
            "✅ Multipass Refinement ({mode}) finished: {} refined, {} skipped, {} failed.",
            summary.refined_chapters, summary.skipped_chapters, summary.failed_chapters
        ),
    );
    Ok(summary)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::{json, Value};
    use std::sync::atomic::AtomicUsize;

    pub(crate) type Reply = Arc<dyn Fn(usize, &Value) -> String + Send + Sync>;

    /// A fake OpenAI-compatible endpoint: every request body is recorded; `reply(index, body)`
    /// answers it; `stop_at` sets the graceful stop when that request arrives.
    pub(crate) struct Server {
        pub(crate) base: String,
        pub(crate) seen: Arc<Mutex<Vec<Value>>>,
    }

    pub(crate) async fn server(reply: Reply, stop_at: Option<(usize, Arc<AtomicBool>)>) -> Server {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
        let seen2 = seen.clone();
        let counter = Arc::new(AtomicUsize::new(0));
        tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else { return };
                let (seen, reply, stop_at, counter) = (seen2.clone(), reply.clone(), stop_at.clone(), counter.clone());
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 65536];
                    let body = loop {
                        let n = sock.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else { continue };
                        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
                        let len: usize = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0)))
                            .unwrap_or(0);
                        if buf.len() >= end + 4 + len {
                            break buf[end + 4..end + 4 + len].to_vec();
                        }
                    };
                    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                    let index = counter.fetch_add(1, Ordering::SeqCst);
                    seen.lock().unwrap().push(v.clone());
                    if let Some((at, flag)) = &stop_at {
                        if *at == index {
                            flag.store(true, Ordering::SeqCst);
                        }
                    }
                    let text = json!({
                        "id": "x", "object": "chat.completion", "model": "gpt-4o-mini",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply(index, &v)}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}",
                        text.len()
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                });
            }
        });
        Server { base, seen }
    }

    pub(crate) struct Env {
        _dir: tempfile::TempDir,
        _providers_dir: tempfile::TempDir,
        pub(crate) out: PathBuf,
        pub(crate) config: ConfigStore,
        pub(crate) glossary: GlossaryStore,
        pub(crate) progress: ProgressStore,
        pub(crate) providers: Arc<Mutex<ProviderRegistry>>,
        pub(crate) bus: EventBus,
        pub(crate) book: BookRecord,
        pub(crate) db: Db,
    }

    pub(crate) const KO: &str = "안녕하세요 친구야 오늘은 날씨가 정말 좋네요 같이 산책하러 갈까요";

    pub(crate) fn env(base: &str, extra: Value) -> Env {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let db = Db::open_in_memory().unwrap();
        let providers_dir = tempfile::tempdir().unwrap();
        let config = ConfigStore::new(db.clone());
        let mut cfg = json!({
            "delay": 0, "use_custom_openai_endpoint": true, "openai_base_url": base, "api_key": "test-key",
            "model": "gpt-4o-mini", "enable_streaming": false, "assistant_prompt": "", "max_retries": 1,
            "batch_translation": false, "output_sdlxliff": false
        });
        for (k, v) in extra.as_object().unwrap() {
            cfg[k] = v.clone();
        }
        config.patch(cfg.as_object().unwrap()).unwrap();
        let book = BookRecord {
            id: "book".into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: dir.path().join("book.epub").to_string_lossy().into_owned(),
            output_folder: out.to_string_lossy().into_owned(),
            cover_href: None,
            accent: String::new(),
            total_chapters: 0,
            completed_chapters: 0,
            status: String::new(),
            created_at: 0,
            updated_at: 0,
        };
        db.upsert_book(&book).unwrap();
        Env {
            out,
            config,
            glossary: GlossaryStore::new(db.clone()),
            progress: ProgressStore::new(db.clone()),
            providers: Arc::new(Mutex::new(ProviderRegistry::load(providers_dir.path()).unwrap())),
            bus: EventBus::new(1024),
            book,
            db,
            _dir: dir,
            _providers_dir: providers_dir,
        }
    }

    impl Env {
        /// A translated chapter `n` (1-based) with its raw source file and progress row.
        pub(crate) fn chapter(&self, n: usize, html: &str, status: &str, qa_issues: &[&str]) -> ChapterProgress {
            let raw = self.out.parent().unwrap().join(format!("raw_{n}.xhtml"));
            std::fs::write(&raw, format!("<html><body><p>원문 {n} {KO}</p></body></html>")).unwrap();
            let output_file = format!("response_{n:04}.html");
            std::fs::write(self.out.join(&output_file), html).unwrap();
            let ch: ChapterProgress = serde_json::from_value(json!({
                "book_id": "book", "key": format!("ch{n}"), "spine_index": n as i64 - 1, "title": format!("Chapter {n}"),
                "subtitle": "", "source_href": raw.to_string_lossy(), "output_file": output_file, "status": status,
                "model": "gpt-4o-mini", "chunks": 1, "qa_failed": status == "qa_failed",
                "qa_issues": qa_issues, "content_hash": format!("hash{n}")
            }))
            .unwrap();
            self.progress.upsert_chapter(&ch).unwrap();
            ch
        }

        pub(crate) fn read(&self, n: usize) -> String {
            std::fs::read_to_string(self.out.join(format!("response_{n:04}.html"))).unwrap()
        }

        pub(crate) fn row(&self, n: usize) -> ChapterProgress {
            let (_, chs) = self.progress.list_chapters("book").unwrap();
            chs.into_iter().find(|c| c.key == format!("ch{n}")).unwrap()
        }

        async fn run(&self, mode: &str, opts: RefinementOptions<'_>, soft: &AtomicBool) -> RefinementSummary {
            let cancel = CancellationToken::new();
            run_multipass_refinement(
                &self.config,
                &self.glossary,
                &self.progress,
                &self.providers,
                &self.bus,
                "job",
                &self.book,
                RefinementOptions { mode_override: Some(mode), ..opts },
                &cancel,
                soft,
                |_, _, _| {},
            )
            .await
            .unwrap()
        }
    }

    pub(crate) fn user_text(v: &Value) -> String {
        v["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "user").map(|m| m["content"].as_str().unwrap_or("").to_string()).collect()
    }

    fn all_text(v: &Value) -> String {
        v["messages"].as_array().unwrap().iter().map(|m| m["content"].as_str().unwrap_or("").to_string()).collect::<Vec<_>>().join("\n")
    }

    fn system_text(v: &Value) -> String {
        v["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "system").map(|m| m["content"].as_str().unwrap_or("").to_string()).collect()
    }

    fn ids_in(text: &str) -> Vec<String> {
        let re = regex::Regex::new(r"spine-\d{5}-\d{4}").unwrap();
        let mut out: Vec<String> = Vec::new();
        for m in re.find_iter(text) {
            if !out.iter().any(|x| x == m.as_str()) {
                out.push(m.as_str().to_string());
            }
        }
        out
    }

    /// A Partial.b2 reply answering every id it was sent with `<p>Refined ID</p>`.
    fn b2_reply() -> Reply {
        Arc::new(|_, v: &Value| {
            let ids = ids_in(&user_text(v));
            json!({"requests": ids.iter().map(|id| json!({
                "id": id, "qa_issue_prompt": "", "html": format!("<glossarion id=\"{id}\"><p>Refined {id}</p></glossarion>")
            })).collect::<Vec<_>>()})
            .to_string()
        })
    }

    pub(crate) const FOREIGN_ISSUE: &str = "korean_text_found_30_chars_[안녕하세요]";

    fn chapter_html(foreign: &str) -> String {
        format!("<html><head><title>T</title></head><body><h1>Chapter</h1><p>Hello there.</p><p>{foreign}</p><div><span>Plain English line.</span></div></body></html>")
    }

    // B3 / B4 / B12: Partial sends only the foreign-character tag, with no fixed sentence of its
    // own, and splices the fenced reply back into the same tag.
    #[tokio::test]
    async fn partial_sends_only_foreign_tags_and_splices_fenced_reply() {
        let srv = server(Arc::new(|_, _: &Value| "```html\n<p>Hello friend, the weather is nice.</p>\n```".to_string()), None).await;
        let e = env(&srv.base, json!({}));
        e.chapter(1, &chapter_html(KO), "qa_failed", &[FOREIGN_ISSUE]);
        let soft = AtomicBool::new(false);
        let s = e.run("partial", RefinementOptions::default(), &soft).await;
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1, "one foreign tag, one request");
        let user = user_text(&seen[0]);
        assert!(user.contains(&format!("<p>{KO}</p>")), "{user}");
        assert!(!user.contains("Hello there.") && !user.contains("Plain English line."), "{user}");
        for text in seen.iter().map(all_text) {
            assert!(!text.contains("Translate remaining untranslated foreign text naturally"), "{text}");
            assert!(!text.contains("<!-- QA:"), "{text}");
        }
        let out = e.read(1);
        assert!(out.contains("<p>Hello friend, the weather is nice.</p>"), "{out}");
        assert!(out.contains("<p>Hello there.</p>") && out.contains("<span>Plain English line.</span>"), "{out}");
        assert!(!out.contains("```") && !out.contains(KO), "{out}");
        assert_eq!(s.refined_chapters, 1);
        assert_eq!(e.row(1).refinement_status, "refined");
    }

    // B3: a QA-failed chapter whose issues are not foreign characters is not a partial target, and
    // with the Multipass toggle on it is left alone in Full mode too.
    #[tokio::test]
    async fn non_foreign_qa_failures_are_not_targeted() {
        let srv = server(Arc::new(|_, _: &Value| "<html><body><p>x</p></body></html>".to_string()), None).await;
        let e = env(&srv.base, json!({}));
        e.chapter(1, &chapter_html("Already English text here."), "qa_failed", &["missing_images"]);
        let soft = AtomicBool::new(false);
        e.run("partial", RefinementOptions::default(), &soft).await;
        e.run("full", RefinementOptions { multipass_active: true, ..Default::default() }, &soft).await;
        assert!(srv.seen.lock().unwrap().is_empty());
        assert_eq!(e.row(1).refinement_status, "");
    }

    // B5 / B6: Partial.b2 pools every chapter's targets into JSON with output_file and the QA
    // issue prompt, sends the compressed glossary, and writes every chapter.
    #[tokio::test]
    async fn partial_b2_sends_output_file_qa_prompt_and_glossary() {
        let srv = server(b2_reply(), None).await;
        let e = env(&srv.base, json!({}));
        e.glossary
            .add("book", &serde_json::from_value(json!({"source": "친구야", "translation": "Buddy"})).unwrap())
            .unwrap();
        e.chapter(1, &chapter_html(KO), "qa_failed", &[FOREIGN_ISSUE]);
        e.chapter(2, &chapter_html(KO), "qa_failed", &[FOREIGN_ISSUE]);
        let soft = AtomicBool::new(false);
        let s = e.run("partial.b2", RefinementOptions::default(), &soft).await;
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let user = user_text(&seen[0]);
        assert!(user.contains("\"output_file\": \"response_0001.html\"") && user.contains("\"output_file\": \"response_0002.html\""), "{user}");
        assert!(user.contains("\"qa_issue_prompt\": \"QA issue(s) to address: "), "{user}");
        assert!(system_text(&seen[0]).contains("Buddy"), "the glossary goes with the batch: {}", system_text(&seen[0]));
        assert_eq!(s.refined_chapters, 2);
        assert!(e.read(1).contains("<p>Refined spine-00001-0001</p>"));
        assert!(e.read(2).contains("<p>Refined spine-00002-0001</p>"));
    }

    // B5: a reply without one chapter's id fails the pass; no chapter file is written.
    #[tokio::test]
    async fn partial_b2_missing_id_writes_nothing() {
        let srv = server(
            Arc::new(|_, v: &Value| {
                let id = ids_in(&user_text(v))[0].clone();
                json!({"requests": [{"id": id, "qa_issue_prompt": "", "html": format!("<glossarion id=\"{id}\"><p>Only one</p></glossarion>")}]}).to_string()
            }),
            None,
        )
        .await;
        let e = env(&srv.base, json!({}));
        let html = chapter_html(KO);
        e.chapter(1, &html, "qa_failed", &[FOREIGN_ISSUE]);
        e.chapter(2, &html, "qa_failed", &[FOREIGN_ISSUE]);
        let soft = AtomicBool::new(false);
        let s = e.run("partial.b2", RefinementOptions::default(), &soft).await;
        assert_eq!(s.refined_chapters, 0);
        assert_eq!((e.read(1), e.read(2)), (html.clone(), html));
        for n in [1, 2] {
            let row = e.row(n);
            assert_eq!((row.status.as_str(), row.qa_failed, row.refinement_status.as_str()), ("qa_failed", true, "failed"));
        }
    }

    // B5 / B7: a graceful stop between Partial.b2 waves: the running batch finishes and its chapter
    // is written; the unsent chapter's row is put back as it was.
    #[tokio::test]
    async fn partial_b2_graceful_stop_between_waves_restores_unsent_chapter() {
        let soft = Arc::new(AtomicBool::new(false));
        let srv = server(b2_reply(), Some((0, soft.clone()))).await;
        let e = env(&srv.base, json!({"partial_b2_entries_per_request": 1}));
        let html = chapter_html(KO);
        e.chapter(1, &html, "qa_failed", &[FOREIGN_ISSUE]);
        let before = e.chapter(2, &html, "qa_failed", &[FOREIGN_ISSUE]);
        let s = e.run("partial.b2", RefinementOptions::default(), &soft).await;
        assert_eq!(srv.seen.lock().unwrap().len(), 1, "the second wave is not sent");
        assert_eq!(s.refined_chapters, 1);
        assert!(e.read(1).contains("Refined spine-00001-0001"));
        assert_eq!(e.read(2), html);
        let row = e.row(2);
        assert_eq!((row.status, row.qa_failed, row.qa_issues, row.refinement_status), (before.status, true, before.qa_issues, String::new()));
    }

    // B7: a graceful stop in Partial keeps the fragments that came back and leaves the chapter
    // QA-failed and retryable.
    #[tokio::test]
    async fn partial_graceful_stop_keeps_completed_fragments() {
        let soft = Arc::new(AtomicBool::new(false));
        let srv = server(Arc::new(|_, _: &Value| "<p>First fixed.</p>".to_string()), Some((0, soft.clone()))).await;
        let e = env(&srv.base, json!({}));
        let html = format!("<html><body><p>{KO}</p><h1>Middle</h1><p>{KO} 두번째</p></body></html>");
        e.chapter(1, &html, "qa_failed", &[FOREIGN_ISSUE]);
        e.run("partial", RefinementOptions::default(), &soft).await;
        assert_eq!(srv.seen.lock().unwrap().len(), 1);
        let out = e.read(1);
        assert!(out.contains("<p>First fixed.</p>") && out.contains(&format!("<p>{KO} 두번째</p>")), "{out}");
        let row = e.row(1);
        assert_eq!((row.qa_failed, row.refinement_status.as_str()), (true, "failed"));
        assert_eq!(row.refinement_error, "Graceful stop saved only completed refinement fragments");
    }

    fn chunked_html(hash: &str, bodies: &[&str]) -> String {
        let blocks: Vec<String> = bodies
            .iter()
            .enumerate()
            .map(|(i, b)| glossarion_core::progress::wrap_chunk_html(hash, i, bodies.len(), b))
            .collect();
        format!("<html><body>\n{}\n</body></html>", blocks.join("\n"))
    }

    // B8: Failed mode refines only the QA-failed chunk of a chunk-translated chapter.
    #[tokio::test]
    async fn failed_mode_refines_only_failed_chunks() {
        let srv = server(Arc::new(|_, _: &Value| "<p>Chunk two fixed.</p>".to_string()), None).await;
        let e = env(&srv.base, json!({}));
        let html = chunked_html("hash1", &["<p>Chunk one.</p>", "<p>Chunk two.</p>"]);
        let mut ch = e.chapter(1, &html, "qa_failed", &["word_count_ratio"]);
        ch.chunks = 2;
        e.progress.upsert_chapter(&ch).unwrap();
        for i in 0..2 {
            e.progress.save_chunk("book", "ch1", i, 2, "x").unwrap();
        }
        e.db.with_conn(|c| {
            c.execute("UPDATE chapter_chunks SET qa_failed = 1 WHERE chapter_key = 'ch1' AND chunk_index = 1", [])?;
            Ok(())
        })
        .unwrap();
        e.run("failed", RefinementOptions::default(), &AtomicBool::new(false)).await;
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let user = user_text(&seen[0]);
        assert!(user.contains("<p>Chunk two.</p>") && !user.contains("Chunk one."), "{user}");
        let out = e.read(1);
        assert!(out.contains("<p>Chunk one.</p>") && out.contains("<p>Chunk two fixed.</p>"), "{out}");
    }

    // B9: Full + raw sends each chunk's stored source, not a re-split of the chapter.
    #[tokio::test]
    async fn full_with_raw_sends_stored_chunk_source() {
        let srv = server(Arc::new(|i, _: &Value| format!("<p>Refined {i}</p>")), None).await;
        let e = env(&srv.base, json!({}));
        let html = chunked_html("hash1", &["<p>Chunk one.</p>", "<p>Chunk two.</p>"]);
        e.chapter(1, &html, "completed", &[]);
        for (i, src) in ["STORED SOURCE ONE", "STORED SOURCE TWO"].iter().enumerate() {
            e.progress.save_chunk("book", "ch1", i, 2, "x").unwrap();
            e.progress.save_chunk_source("book", "ch1", i, src).unwrap();
        }
        e.run("full_with_raw", RefinementOptions::default(), &AtomicBool::new(false)).await;
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        let texts: Vec<String> = seen.iter().map(all_text).collect();
        assert!(texts.iter().any(|t| t.contains("STORED SOURCE ONE") && !t.contains("STORED SOURCE TWO") && t.contains("Chunk one.")), "{texts:?}");
        assert!(texts.iter().any(|t| t.contains("STORED SOURCE TWO") && !t.contains("STORED SOURCE ONE") && t.contains("Chunk two.")), "{texts:?}");
    }

    // B8: truncated / timeout / prohibited / API error / cancelled / empty rows are skipped.
    #[test]
    fn skip_reasons_follow_pyside6() {
        let ch = |status: &str, issues: &[&str]| -> ChapterProgress {
            serde_json::from_value(json!({
                "book_id": "b", "key": "k", "spine_index": 0, "title": "t", "subtitle": "", "source_href": "", "output_file": "o",
                "status": status, "model": "m", "chunks": 1, "qa_failed": status == "qa_failed", "qa_issues": issues
            }))
            .unwrap()
        };
        assert_eq!(refinement_skip_reason(&ch("qa_failed", &["TRUNCATED"]), "<p>x</p>", true, false), Some("truncated"));
        assert_eq!(refinement_skip_reason(&ch("qa_failed", &["API call timed out"]), "<p>x</p>", true, false), Some("timeout"));
        assert_eq!(refinement_skip_reason(&ch("qa_failed", &["prohibited content"]), "<p>x</p>", true, false), Some("prohibited content"));
        assert_eq!(refinement_skip_reason(&ch("qa_failed", &["API error 500"]), "<p>x</p>", true, false), Some("api error"));
        assert_eq!(refinement_skip_reason(&ch("qa_failed", &["stopped by user"]), "<p>x</p>", true, false), Some("cancelled"));
        assert_eq!(refinement_skip_reason(&ch("completed", &[]), "  ", false, false), Some("empty output"));
        assert_eq!(refinement_skip_reason(&ch("completed", &[]), "<p>x</p>", true, false), Some("completed"));
        assert_eq!(refinement_skip_reason(&ch("completed", &[]), "<p>x</p>", true, true), None, "a failed chunk makes it a target");
        assert_eq!(refinement_skip_reason(&ch("qa_failed", &[FOREIGN_ISSUE]), "<p>x</p>", true, false), None);
    }

    // B10: the Refinement output mode uses the multipass mode only while the toggle is on.
    #[test]
    fn refinement_output_mode_respects_multipass_toggle() {
        let db = Db::open_in_memory().unwrap();
        let cfg = ConfigStore::new(db);
        cfg.patch(json!({"multipass_refinement_mode": "partial.b2"}).as_object().unwrap()).unwrap();
        assert_eq!(refinement_output_mode(&cfg, true), "partial.b2");
        assert_eq!(refinement_output_mode(&cfg, false), "full");
    }

    // B11: Partial.b also refines a QA-failed metadata.json, but not in a chapter-range run.
    #[tokio::test]
    async fn partial_b_adds_qa_failed_metadata_unless_range_is_set() {
        let srv = server(
            Arc::new(|_, v: &Value| {
                ids_in(&user_text(v)).iter().map(|id| format!("<glossarion id=\"{id}\">The Fixed Title</glossarion>")).collect::<Vec<_>>().join("\n")
            }),
            None,
        )
        .await;
        let e = env(&srv.base, json!({}));
        let meta = format!("{{\"original_title\": \"원제\", \"title\": \"{KO}\", \"title_translated\": true}}");
        std::fs::write(e.out.join("metadata.json"), &meta).unwrap();
        let soft = AtomicBool::new(false);
        e.run("partial.b", RefinementOptions { range_active: true, ..Default::default() }, &soft).await;
        assert!(srv.seen.lock().unwrap().is_empty());
        assert_eq!(std::fs::read_to_string(e.out.join("metadata.json")).unwrap(), meta);
        e.run("partial.b", RefinementOptions::default(), &soft).await;
        assert_eq!(srv.seen.lock().unwrap().len(), 1);
        let after = std::fs::read_to_string(e.out.join("metadata.json")).unwrap();
        assert!(after.contains("The Fixed Title") && after.contains("원제"), "{after}");
    }

    // B13: Enhanced (html2text) input is refined as markdown with PySide6's enhanced texts, and the
    // assistant prompt goes as an assistant message.
    #[tokio::test]
    async fn enhanced_input_and_assistant_prompt() {
        let srv = server(Arc::new(|_, _: &Value| "Refined paragraph.".to_string()), None).await;
        let e = env(&srv.base, json!({"text_extraction_method": "enhanced", "assistant_prompt": "Ready to refine."}));
        e.chapter(1, "<html><body><p>Some <b>bold</b> text.</p></body></html>", "completed", &[]);
        e.run("full", RefinementOptions::default(), &AtomicBool::new(false)).await;
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        let messages = seen[0]["messages"].as_array().unwrap().clone();
        assert!(messages.iter().any(|m| m["role"] == "assistant" && m["content"] == "Ready to refine."), "{messages:?}");
        // the untouched settings send PySide6's default texts
        let default = |key| crate::tsettings::taxonomy_default(key).unwrap().as_str().unwrap().to_string();
        assert!(system_text(&seen[0]).contains("Enhanced html2text extraction path"));
        assert!(system_text(&seen[0]).ends_with(&default("refinement_enhanced_system_prompt")), "{}", system_text(&seen[0]));
        let user = user_text(&seen[0]);
        assert!(user.starts_with(&default("refinement_enhanced_user_prefix")), "{user}");
        assert!(user.contains("**bold**") && !user.contains("<b>"), "{user}");
        assert!(e.read(1).contains("Refined paragraph."));
    }

    /// The system and user text of the one request a Full refinement of an Enhanced chapter sends.
    async fn enhanced_request(extra: Value) -> (String, String) {
        let srv = server(Arc::new(|_, _: &Value| "Refined paragraph.".to_string()), None).await;
        let mut config = json!({"text_extraction_method": "enhanced"});
        config.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let e = env(&srv.base, config);
        e.chapter(1, "<html><body><p>Some <b>bold</b> text.</p></body></html>", "completed", &[]);
        e.run("full", RefinementOptions::default(), &AtomicBool::new(false)).await;
        let seen = srv.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 1);
        (system_text(&seen[0]), user_text(&seen[0]))
    }

    // The Enhanced texts are the two editable settings: what is saved is what is sent, whitespace of the
    // prefix included, and a blank one adds nothing.
    #[tokio::test]
    async fn enhanced_texts_are_the_configured_ones_and_blank_sends_nothing() {
        let (system, user) = enhanced_request(json!({
            "refinement_system_prompt": "BASE", "output_language": "German",
            "refinement_enhanced_system_prompt": "Markdown into {target_lang}.",
            "refinement_enhanced_user_prefix": "Only this:\n\n\n",
        }))
        .await;
        assert_eq!(system, "BASE\n\nMarkdown into German.");
        assert!(user.starts_with("Only this:\n\n\nSome **bold** text."), "{user}");

        let (system, user) = enhanced_request(json!({
            "refinement_system_prompt": "BASE", "refinement_enhanced_system_prompt": "", "refinement_enhanced_user_prefix": "",
        }))
        .await;
        assert_eq!(system, "BASE");
        assert!(user.starts_with("Some **bold** text."), "{user}");
    }
}