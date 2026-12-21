use crate::dispatch::{
    build_context_rotators, dispatch_completion, resolve_thinking_params, DispatchContext,
};
use crate::events::EventBus;
use anyhow::Result;
use chrono::Utc;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::BookRecord;
use glossarion_core::epub::read_epub_chapter_html;
use glossarion_core::glossary::GlossaryStore;
use glossarion_core::profiles::resolve_refinement_prompt;
use glossarion_core::progress::{
    extract_marked_chunks, wrap_chunk_html, ChapterProgress, ProgressStore,
};
use glossarion_providers::{ChatMessage, CompletionRequest, KeyContext, ProviderRegistry};
use serde_json::Value;
use std::collections::HashMap;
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

fn has_foreign_cjk_chars(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(c as u32,
            0x3040..=0x30FF |
            0x3400..=0x4DBF |
            0x4E00..=0x9FFF |
            0xAC00..=0xD7AF
        )
    })
}

/// A targeted HTML fragment flagged by QA for `partial` / `partial.b` / `partial.b2` repair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QaTargetFragment {
    pub start: usize,
    pub end: usize,
    pub html: String,
    pub issue_prompt: String,
}

/// Extract block elements (`<p>`, `<h1>`..`<h6>`, `<li>`, `<blockquote>`) that still contain
/// untranslated foreign script characters, returning `(byte_start, byte_end, raw_block_html)`.
pub fn collect_foreign_fragments(html: &str) -> Vec<(usize, usize, String)> {
    static BLOCK_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = BLOCK_RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<(p|h[1-6]|li|blockquote)\b[^>]*>.*?</(?:p|h[1-6]|li|blockquote)>")
            .unwrap()
    });
    let mut out = Vec::new();
    for m in re.find_iter(html) {
        let seg = m.as_str();
        if has_foreign_cjk_chars(seg) {
            out.push((m.start(), m.end(), seg.to_string()));
        }
    }
    out
}

/// Extract ALL QA-affected block elements in `draft_html` — covering leftover foreign-script text,
/// glossary mismatches (`source → expected`), AI artifacts, and leaked tags — each annotated
/// with a concise `issue_prompt` for `partial`, `partial.b`, and `partial.b2` repair.
pub fn collect_qa_fragments(
    draft_html: &str,
    raw_source: &str,
    glossary_terms: &[glossarion_core::glossary::GlossaryTerm],
) -> Vec<QaTargetFragment> {
    static BLOCK_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static TAG_STRIP_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = BLOCK_RE.get_or_init(|| {
        regex::Regex::new(r"(?is)<(p|h[1-6]|li|blockquote)\b[^>]*>.*?</(?:p|h[1-6]|li|blockquote)>")
            .unwrap()
    });
    let strip_re = TAG_STRIP_RE.get_or_init(|| regex::Regex::new(r"(?is)<[^>]+>").unwrap());

    // Build per-paragraph QA issue hints from `glossarion_qa::analyze_chapter_diff`
    let mut qa_by_para_text: HashMap<String, Vec<String>> = HashMap::new();
    if !raw_source.trim().is_empty() || !glossary_terms.is_empty() {
        let diff = glossarion_qa::analyze_chapter_diff(
            "fragment_scan",
            "",
            raw_source,
            draft_html,
            glossary_terms,
            &glossarion_qa::QaScanOptions::default(),
        );
        for p in diff.paragraphs {
            let high_issues: Vec<_> = p
                .issues
                .into_iter()
                .filter(|iss| iss.severity != "advisory")
                .collect();
            if high_issues.is_empty() {
                continue;
            }
            let mut keys: Vec<String> = p
                .translation
                .lines()
                .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
                .filter(|k| !k.is_empty())
                .collect();
            let whole: String = p.translation.split_whitespace().collect::<Vec<_>>().join(" ");
            if !whole.is_empty() && !keys.contains(&whole) {
                keys.push(whole);
            }
            for key in keys {
                let entry = qa_by_para_text.entry(key).or_default();
                for iss in &high_issues {
                    let desc = if !iss.token.is_empty() && !iss.expected.is_empty() {
                        format!("{}: {} -> {}", iss.label, iss.token, iss.expected)
                    } else if !iss.token.is_empty() {
                        format!("{}: {}", iss.label, iss.token)
                    } else {
                        iss.label.clone()
                    };
                    if !entry.contains(&desc) {
                        entry.push(desc);
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    for m in re.find_iter(draft_html) {
        let seg = m.as_str();
        let mut reasons: Vec<String> = Vec::new();
        if has_foreign_cjk_chars(seg) {
            reasons.push("Translate remaining untranslated foreign text naturally".into());
        }
        let plain: String = strip_re
            .replace_all(seg, " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if let Some(issues) = qa_by_para_text.get(&plain) {
            for r in issues {
                if !reasons.contains(r) {
                    reasons.push(r.clone());
                }
            }
        }
        if !reasons.is_empty() {
            out.push(QaTargetFragment {
                start: m.start(),
                end: m.end(),
                html: seg.to_string(),
                issue_prompt: reasons.join("; "),
            });
        }
    }
    out
}

/// Parse `<glossarion id="..." ...>...</glossarion>` placeholder blocks back into `id -> inner_html`.
pub fn parse_glossarion_placeholders(raw: &str) -> HashMap<String, String> {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(r#"(?is)<glossarion\b[^>]*\bid=["']([^"']+)["'][^>]*>(.*?)</glossarion>"#)
            .unwrap()
    });
    let mut map = HashMap::new();
    for cap in re.captures_iter(raw) {
        let id = cap[1].trim().to_string();
        let inner = cap[2].trim().to_string();
        if !id.is_empty() && !inner.is_empty() {
            map.insert(id, inner);
        }
    }
    map
}

/// Parse a `partial.b2` JSON response — supports BOTH Legacy's structured
/// `{"requests": [{"id": "...", "html": "<glossarion ...>"}]}` shape AND flat
/// `{"id": "<glossarion ...>"}` maps, with XML fallback.
pub fn parse_partial_b2_response(raw: &str) -> HashMap<String, String> {
    let trimmed = raw.trim();
    let json_slice = trimmed
        .find('{')
        .and_then(|s| trimmed.rfind('}').filter(|&e| e >= s).map(|e| &trimmed[s..=e]))
        .unwrap_or(trimmed);

    let mut resolved = HashMap::new();
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(json_slice) {
        if let Some(Value::Array(reqs)) = obj.get("requests") {
            for item in reqs {
                if let Some(id) = item.get("id").and_then(|v| v.as_str()).map(str::trim) {
                    if let Some(html_str) = item.get("html").and_then(|v| v.as_str()) {
                        let unwrapped = parse_glossarion_placeholders(html_str)
                            .remove(id)
                            .unwrap_or_else(|| html_str.trim().to_string());
                        if !id.is_empty() && !unwrapped.is_empty() {
                            resolved.insert(id.to_string(), unwrapped);
                        }
                    }
                }
            }
            if !resolved.is_empty() {
                return resolved;
            }
        }
        for (k, v) in obj {
            if let Some(val_str) = v.as_str() {
                let unwrapped = parse_glossarion_placeholders(val_str)
                    .remove(&k)
                    .unwrap_or_else(|| val_str.trim().to_string());
                if !unwrapped.is_empty() {
                    resolved.insert(k, unwrapped);
                }
            } else if let Some(html_str) = v.get("html").and_then(|x| x.as_str()) {
                let unwrapped = parse_glossarion_placeholders(html_str)
                    .remove(&k)
                    .unwrap_or_else(|| html_str.trim().to_string());
                if !unwrapped.is_empty() {
                    resolved.insert(k, unwrapped);
                }
            }
        }
        if !resolved.is_empty() {
            return resolved;
        }
    }
    parse_glossarion_placeholders(trimmed)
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

fn splice_fragments(html: &str, replacements: &[(usize, usize, String)]) -> String {
    let mut out = html.to_string();
    // Apply from right to left so earlier byte offsets stay valid
    let mut sorted = replacements.to_vec();
    sorted.sort_by(|a, b| b.0.cmp(&a.0));
    for (start, end, new_seg) in sorted {
        if start <= end && end <= out.len() {
            out.replace_range(start..end, &new_seg);
        }
    }
    out
}

fn write_refined_sdlxliff(
    out_path: &Path,
    raw_source: &str,
    refined_html: &str,
    write_sdlxliff: bool,
) {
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

/// Complete-phase Multipass Refinement engine matching Legacy's 6 modes:
/// - `full`: refines every eligible translated chapter (chunk-scoped!)
/// - `full_with_raw`: includes original raw source HTML alongside translated draft
/// - `failed`: runs QA pre-scan if needed, refines only QA-failed chapters
/// - `partial`: extracts only foreign-char HTML blocks and refines fragment-by-fragment
/// - `partial.b`: wraps all affected fragments in a chapter into `<glossarion id="...">` placeholders (1 req/ch)
/// - `partial.b2`: pools affected fragments across ALL chapters into cross-chapter JSON batches
#[allow(clippy::too_many_arguments)]
pub async fn run_multipass_refinement<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    progress: &ProgressStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    mode_override: Option<&str>,
    chapter_keys_filter: Option<&[String]>,
    force_re_refine: bool,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    mut on_progress: F,
) -> Result<RefinementSummary>
where
    F: FnMut(usize, usize, usize),
{
    let raw_mode = mode_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| config.get_str("multipass_refinement_mode"))
        .unwrap_or_else(|| "full".into());
    // Normalize legacy/old UI aliases cleanly
    let mode = match raw_mode.to_ascii_lowercase().as_str() {
        "full" | "full_with_raw" | "failed" | "partial" | "partial.b" | "partial.b2" => {
            raw_mode.to_ascii_lowercase()
        }
        "partial.a" => "partial".into(),
        "partial.c" => "full".into(),
        _ => "full".into(),
    };

    let model_spec = config
        .get_str_any(&["refinement_model", "model"])
        .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
    let rotators = build_context_rotators(
        config,
        providers,
        KeyContext::MultipassRefinement,
        &model_spec,
    );
    let target_lang = config
        .get_str("output_language")
        .unwrap_or_else(|| "English".into());
    let ref_temp =
        config.get_f64_any(&["refinement_temperature", "translation_temperature"], 0.3) as f32;
    let max_tokens = Some(crate::tsettings::max_output_tokens(config));
    let max_retries = config.get_u64_any(&["max_retries"], 7).clamp(1, 8) as usize;
    let write_sdlxliff = config.get_bool_any(&["output_sdlxliff", "write_sdlxliff"], true);
    let remove_ai_artifacts = crate::output_cleanup::ai_artifacts_level(config);
    let exclude_applied_glossary =
        config.get_bool_any(&["compress_glossary_multipass_exclude_matching"], true);
    let no_glossary = glossarion_core::glossary_rules::auto_glossary_mode(config)
        .map(|s| s.eq_ignore_ascii_case("no_glossary"))
        .unwrap_or(false);

    let out_dir = Path::new(&book.output_folder);
    let source_epub = Path::new(&book.source_path);

    let (_, mut chapters) = progress.list_chapters(&book.id)?;
    if let Some(filter) = chapter_keys_filter {
        if !filter.is_empty() {
            chapters.retain(|c| filter.iter().any(|k| k == &c.key));
        }
    }

    // For QA-targeted modes (`failed`, `partial`, `partial.b`, `partial.b2`), run a quick QA scan first
    // if no chapters are flagged yet, so we know exactly which chapters have leftover foreign chars.
    if matches!(
        mode.as_str(),
        "failed" | "partial" | "partial.b" | "partial.b2"
    ) {
        let any_flagged = chapters
            .iter()
            .any(|c| c.needs_qa_retry());
        if !any_flagged {
            bus.log_stage(
                job_id,
                &book.id,
                "refine",
                "info",
                "refine_qa_prescan",
                format!("🔍 [Refine:{mode}] Running pre-refinement QA scan to identify foreign-character chapters…"),
                None,
            );
            let mut scan_inputs = Vec::new();
            for ch in &chapters {
                let p = out_dir.join(&ch.output_file);
                if p.is_file() {
                    let translated_html = std::fs::read_to_string(&p).unwrap_or_default();
                    let source_html =
                        read_source_html(source_epub, &ch.source_href).unwrap_or_default();
                    scan_inputs.push(glossarion_qa::ChapterScanInput {
                        id: ch.key.clone(),
                        title: ch.title.clone(),
                        output_file: p.to_string_lossy().into_owned(),
                        source_html,
                        translated_html,
                    });
                }
            }
            if !scan_inputs.is_empty() {
                let terms = glossary.list(&book.id).unwrap_or_default();
                let report = glossarion_qa::scan_chapters(
                    &scan_inputs,
                    &terms,
                    &glossarion_qa::QaScanOptions::default(),
                );
                for rep in &report.chapters {
                    let _ = progress.set_chapter_qa(&book.id, &rep.id, rep.qa_failed, &rep.issues);
                }
                let (_, refreshed) = progress.list_chapters(&book.id)?;
                chapters = refreshed;
                if let Some(filter) = chapter_keys_filter {
                    if !filter.is_empty() {
                        chapters.retain(|c| filter.iter().any(|k| k == &c.key));
                    }
                }
            }
        }
    }

    // Filter eligible chapters
    let mut eligible: Vec<ChapterProgress> = Vec::new();
    let mut skipped_chapters = 0usize;
    for ch in chapters {
        if ch.is_copied() || ch.model.eq_ignore_ascii_case("COPIED") || ch.model.eq_ignore_ascii_case("passthrough") {
            skipped_chapters += 1;
            continue;
        }
        let out_path = out_dir.join(&ch.output_file);
        if !out_path.is_file() {
            skipped_chapters += 1;
            continue;
        }
        let raw_src_check = read_source_html(source_epub, &ch.source_href).unwrap_or_default();
        if glossarion_qa::classify_non_text_html(&raw_src_check).is_some() {
            skipped_chapters += 1;
            continue;
        }
        if !force_re_refine && ch.refinement_status == "refined" {
            skipped_chapters += 1;
            continue;
        }
        // Ignored QA failures are treated as completed: the "failed" mode leaves them alone.
        if mode == "failed" && !ch.needs_qa_retry() {
            skipped_chapters += 1;
            continue;
        }
        eligible.push(ch);
    }

    let batch_enabled =
        config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let concurrency = if batch_enabled {
        config
            .get_u64_any(&["multipass_batch_size", "batch_size"], 5)
            .clamp(1, 32) as usize
    } else {
        1
    };

    let total_eligible = eligible.len();
    on_progress(0, total_eligible, 0);
    bus.log_stage(
        job_id,
        &book.id,
        "refine",
        "info",
        "refine_start",
        format!(
            "✨ Starting Multipass Refinement Phase (mode={mode}, pool={}, model={model_spec}, temp={ref_temp:.2}, batch={concurrency} parallel reqs, eligible={total_eligible}, skipped={skipped_chapters})",
            rotators.primary_pool_name,
        ),
        None,
    );

    if eligible.is_empty() {
        bus.log_stage(
            job_id,
            &book.id,
            "refine",
            "info",
            "refine_noop",
            "✨ Multipass Refinement: no eligible chapters need refinement.",
            None,
        );
        return Ok(RefinementSummary {
            mode,
            refined_chapters: 0,
            skipped_chapters,
            failed_chapters: 0,
            backups_created: 0,
        });
    }

    let mut summary = RefinementSummary {
        mode: mode.clone(),
        refined_chapters: 0,
        skipped_chapters,
        failed_chapters: 0,
        backups_created: 0,
    };

    // -----------------------------------------------------------------------
    // Mode `partial.b2`: Cross-Chapter JSON Fragment Batching
    // -----------------------------------------------------------------------
    if mode == "partial.b2" {
        struct ChapterFrags {
            ch: ChapterProgress,
            out_path: PathBuf,
            raw_source: String,
            draft_html: String,
            frags: Vec<(String, usize, usize, String)>, // (frag_id, start, end, html)
        }

        let book_terms = {
            let t = glossary.list(&book.id).unwrap_or_default();
            if t.is_empty() {
                glossary.list("global").unwrap_or_default()
            } else {
                t
            }
        };

        let mut chapter_map: Vec<ChapterFrags> = Vec::new();
        let mut all_items: Vec<(String, String, String)> = Vec::new(); // (frag_id, issue_prompt, wrapped)

        for ch in &eligible {
            let out_path = out_dir.join(&ch.output_file);
            let draft_html = std::fs::read_to_string(&out_path).unwrap_or_default();
            let raw_source = read_source_html(source_epub, &ch.source_href).unwrap_or_default();
            let found = collect_qa_fragments(&draft_html, &raw_source, &book_terms);
            if found.is_empty() {
                summary.skipped_chapters += 1;
                continue;
            }
            let mut frags = Vec::new();
            for (idx, frag) in found.into_iter().enumerate() {
                let fid = format!("ch{}-f{}", ch.key, idx + 1);
                let wrapped = format!("<glossarion id=\"{fid}\">{}</glossarion>", frag.html);
                all_items.push((fid.clone(), frag.issue_prompt, wrapped));
                frags.push((fid, frag.start, frag.end, frag.html));
            }
            chapter_map.push(ChapterFrags {
                ch: ch.clone(),
                out_path,
                raw_source,
                draft_html,
                frags,
            });
        }

        if all_items.is_empty() {
            bus.log_stage(
                job_id,
                &book.id,
                "refine",
                "info",
                "refine_noop",
                "✨ [Refine:partial.b2] No QA-flagged fragments found across chapters.",
                None,
            );
            return Ok(summary);
        }

        // -1 (default): automatic, from the output limit and compression factor
        let entries_per_req = crate::glossary_sizing::partial_b2_entries_per_request(config).max(1);
        let total_batches = all_items.chunks(entries_per_req).len();
        bus.log_stage(
            job_id,
            &book.id,
            "refine",
            "info",
            "refine_b2_plan",
            format!(
                "✨ [Refine:partial.b2] Collected {} QA-flagged fragment(s) across {} chapter(s) → {total_batches} cross-chapter JSON batch(es)",
                all_items.len(),
                chapter_map.len()
            ),
            None,
        );

        let mut resolved_map: HashMap<String, String> = HashMap::new();
        let sys_prompt = resolve_refinement_prompt(config, "partial.b2", &target_lang, "");
        let b2_batches: Vec<(usize, Vec<(String, String, String)>)> = all_items
            .chunks(entries_per_req)
            .enumerate()
            .map(|(i, s)| (i, s.to_vec()))
            .collect();

        for wave in b2_batches.chunks(concurrency) {
            if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
                break;
            }
            let wave_futs = wave.iter().map(|(b_idx, batch)| {
                let b_idx = *b_idx;
                let batch = batch.clone();
                let model_spec = model_spec.clone();
                let sys_prompt = sys_prompt.clone();
                let target_lang = target_lang.clone();
                let rotators_ref = &rotators;

                async move {
                    let req_arr: Vec<Value> = batch
                        .iter()
                        .map(|(fid, issue, wrapped)| {
                            serde_json::json!({
                                "id": fid,
                                "qa_issue_prompt": issue,
                                "html": wrapped,
                            })
                        })
                        .collect();
                    let payload = serde_json::json!({ "requests": req_arr });
                    let tag = format!("partial.b2 batch {}/{total_batches}", b_idx + 1);
                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: sys_prompt,
                        messages: vec![ChatMessage {
                            role: "user".into(),
                            content: crate::tsettings::refinement_user_message(
                                config,
                                "partial.b2",
                                &target_lang,
                                &payload.to_string(),
                                "",
                            ),
                        }],
                        temperature: Some(ref_temp),
                        max_tokens,
                        ..Default::default()
                    };
                    match dispatch_completion(DispatchContext {
                        config,
                        providers,
                        rotators: rotators_ref,
                        default_model_spec: &model_spec,
                        base_req: &req,
                        max_retries,
                        cancel,
                        soft_stop: Some(&*soft_stop),
                        bus: Some(bus),
                        job_id,
                        book_id: &book.id,
                        stage: "refine",
                        tag: &tag,
                        chapter_key: "partial_b2",
                        allow_streaming: false,
                        check_refusals: true,
                        retry_truncated: true,
                    })
                    .await
                    {
                        Ok(res) => parse_partial_b2_response(&res.response.text),
                        Err(e) => {
                            bus.log_stage(
                                job_id,
                                &book.id,
                                "refine",
                                "error",
                                "refine_error",
                                format!("❌ [{tag}] Batch failed: {e}"),
                                None,
                            );
                            HashMap::new()
                        }
                    }
                }
            });
            for partial_map in futures::future::join_all(wave_futs).await {
                resolved_map.extend(partial_map);
            }
        }

        for (idx, cf) in chapter_map.into_iter().enumerate() {
            let mut reps = Vec::new();
            for (fid, s, e, _orig) in &cf.frags {
                if let Some(new_seg) = resolved_map.get(fid) {
                    reps.push((*s, *e, new_seg.clone()));
                }
            }
            if reps.is_empty() {
                summary.failed_chapters += 1;
                let _ = progress.mark_refinement_status(
                    &book.id,
                    &cf.ch.key,
                    "failed",
                    None,
                    Some("No fragments returned by partial.b2 batch"),
                );
                continue;
            }
            let backup_rel = backup_unrefined_file(out_dir, &cf.out_path).ok();
            if backup_rel.is_some() {
                summary.backups_created += 1;
            }
            let updated_html = splice_fragments(&cf.draft_html, &reps);
            let _ = atomic_write(&cf.out_path, &updated_html);
            write_refined_sdlxliff(&cf.out_path, &cf.raw_source, &updated_html, write_sdlxliff);
            let (still_qa_failed, remaining_issues) = rescan_refined_chapter(
                &cf.ch.key,
                &cf.ch.title,
                &cf.out_path,
                &cf.raw_source,
                &updated_html,
                &book_terms,
            );
            let _ = progress.mark_refinement_status_with_model(
                &book.id,
                &cf.ch.key,
                "refined",
                backup_rel.as_deref(),
                None,
                Some(&model_spec),
            );
            let _ = progress.set_chapter_qa(
                &book.id,
                &cf.ch.key,
                still_qa_failed,
                &remaining_issues,
            );
            let next_status = if still_qa_failed {
                "qa_failed"
            } else {
                "completed"
            };
            bus.emit_chapter_updated(
                job_id,
                &book.id,
                &cf.ch.key,
                next_status,
                "refined",
                still_qa_failed,
                &cf.ch.model,
                cf.ch.chunks.max(1) as usize,
            );
            let qa_note = if still_qa_failed {
                format!(", {} QA issue(s) remain", remaining_issues.len())
            } else {
                ", QA verified clean".into()
            };
            bus.log_stage(
                job_id,
                &book.id,
                "refine",
                "info",
                "refine_chapter_done",
                format!(
                    "✨ [{}] Refined {}/{} fragments via partial.b2 (backup={}{qa_note})",
                    cf.ch.title,
                    reps.len(),
                    cf.frags.len(),
                    backup_rel.as_deref().unwrap_or("none")
                ),
                None,
            );
            summary.refined_chapters += 1;
            on_progress(idx + 1, total_eligible, summary.failed_chapters);
        }
        return Ok(summary);
    }

    // -----------------------------------------------------------------------
    // Per-Chapter Modes: `full`, `full_with_raw`, `failed`, `partial`, `partial.b`
    // -----------------------------------------------------------------------
    let provider_id_for_think = {
        let reg = providers.lock().unwrap();
        reg.resolve_model(&model_spec).0.id.clone()
    };
    let (reasoning_effort, thinking_budget) =
        resolve_thinking_params(config, &provider_id_for_think);

    let processed_count = std::sync::atomic::AtomicUsize::new(0);
    let refined_count = std::sync::atomic::AtomicUsize::new(0);
    let skipped_count = std::sync::atomic::AtomicUsize::new(summary.skipped_chapters);
    let failed_count = std::sync::atomic::AtomicUsize::new(0);
    let backups_count = std::sync::atomic::AtomicUsize::new(0);
    let progress_cb = Mutex::new(&mut on_progress);

    for wave in eligible.chunks(concurrency) {
        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            bus.log_stage(
                job_id,
                &book.id,
                "refine",
                "warn",
                "refine_stopped",
                format!(
                    "🛑 Multipass refinement stopped cleanly after {}/{total_eligible} chapters.",
                    processed_count.load(Ordering::SeqCst)
                ),
                None,
            );
            break;
        }

        let wave_futs = wave.iter().map(|ch| {
            let ch = ch.clone();
            let mode = mode.clone();
            let model_spec = model_spec.clone();
            let target_lang = target_lang.clone();
            let remove_ai_artifacts = remove_ai_artifacts.clone();
            let reasoning_effort = reasoning_effort.clone();
            let rotators_ref = &rotators;
            let processed_ref = &processed_count;
            let refined_ref = &refined_count;
            let skipped_ref = &skipped_count;
            let failed_ref = &failed_count;
            let backups_ref = &backups_count;
            let progress_cb_ref = &progress_cb;

            async move {
                if cancel.is_cancelled() {
                    return;
                }
                let out_path = out_dir.join(&ch.output_file);
                let draft_html = match std::fs::read_to_string(&out_path) {
                    Ok(h) if !h.trim().is_empty() => h,
                    _ => {
                        skipped_ref.fetch_add(1, Ordering::SeqCst);
                        let done = processed_ref.fetch_add(1, Ordering::SeqCst) + 1;
                        if let Ok(mut cb) = progress_cb_ref.lock() {
                            (*cb)(done, total_eligible, failed_ref.load(Ordering::SeqCst));
                        }
                        return;
                    }
                };
                let raw_source = read_source_html(source_epub, &ch.source_href).unwrap_or_default();
                let qa_issues_str = ch.qa_issues.join("; ");

                let _ = progress.mark_refinement_status(&book.id, &ch.key, "in_progress", None, None);
                bus.emit_chapter_updated(
                    job_id,
                    &book.id,
                    &ch.key,
                    &ch.status,
                    "in_progress",
                    ch.qa_failed,
                    &ch.model,
                    ch.chunks.max(1) as usize,
                );

                // Compute raw-source glossary excluding already-applied terms!
                let mut sys_prompt = resolve_refinement_prompt(config, &mode, &target_lang, &qa_issues_str);
                if !no_glossary {
            let exclude_text = if exclude_applied_glossary {
                Some(draft_html.as_str())
            } else {
                None
            };
            if let Ok(inj) = glossary.format_glossary_prompt(
                &book.id,
                if raw_source.is_empty() {
                    &draft_html
                } else {
                    &raw_source
                },
                exclude_text,
                16_000,
                true,
            ) {
                if !inj.prompt_block.is_empty() {
                    sys_prompt.push_str(&inj.prompt_block);
                }
                bus.log_stage(
                    job_id,
                    &book.id,
                    "refine",
                    "info",
                    "refine_glossary",
                    format!(
                        "🔍 [Refine {}] Glossary: {}/{} matched, {} already applied & excluded → {} injected",
                        ch.title,
                        inj.matched_count,
                        inj.total_in_glossary,
                        inj.excluded_applied_count,
                        inj.injected_count
                    ),
                    None,
                );
            }
        }

        // Handle `partial` and `partial.b` fragment modes (foreign text, glossary mismatches, AI artifacts)
        let chapter_terms = {
            let t = glossary.list(&book.id).unwrap_or_default();
            if t.is_empty() {
                glossary.list("global").unwrap_or_default()
            } else {
                t
            }
        };
        let refined_result: Result<Option<String>> = if mode == "partial" || mode == "partial.b" {
            let frags = collect_qa_fragments(&draft_html, &raw_source, &chapter_terms);
            if frags.is_empty() {
                bus.log_stage(
                    job_id,
                    &book.id,
                    "refine",
                    "info",
                    "refine_skip_clean",
                    format!("⏭️ [{}] No QA-flagged fragments left — skipping {mode}.", ch.title),
                    None,
                );
                Ok(None)
            } else if mode == "partial.b" {
                let mut wrapped_blocks = String::new();
                let mut id_list = Vec::new();
                for (f_idx, frag) in frags.iter().enumerate() {
                    let fid = format!("ch{}-f{}", ch.key, f_idx + 1);
                    if !frag.issue_prompt.is_empty() {
                        wrapped_blocks.push_str(&format!("<!-- QA: {} -->\n", frag.issue_prompt));
                    }
                    wrapped_blocks.push_str(&format!(
                        "<glossarion id=\"{fid}\">{}</glossarion>\n",
                        frag.html
                    ));
                    id_list.push((fid, frag.start, frag.end));
                }
                let req = CompletionRequest {
                    model: model_spec.clone(),
                    system_prompt: sys_prompt,
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: crate::tsettings::refinement_user_message(
                            config,
                            &mode,
                            &target_lang,
                            &wrapped_blocks,
                            &qa_issues_str,
                        ),
                    }],
                    temperature: Some(ref_temp),
                    max_tokens,
                    reasoning_effort: reasoning_effort.clone(),
                    thinking_budget,
                    ..Default::default()
                };
                match dispatch_completion(DispatchContext {
                    config,
                    providers,
                    rotators: rotators_ref,
                    default_model_spec: &model_spec,
                    base_req: &req,
                    max_retries,
                    cancel,
                    soft_stop: Some(&*soft_stop),
                    bus: Some(bus),
                    job_id,
                    book_id: &book.id,
                    stage: "refine",
                    tag: &format!("{} partial.b ({} frags)", ch.title, frags.len()),
                    chapter_key: &ch.key,
                    allow_streaming: true,
                    check_refusals: true,
                    retry_truncated: true,
                })
                .await
                {
                    Ok(res) => {
                        let parsed = parse_glossarion_placeholders(&res.response.text);
                        let mut reps = Vec::new();
                        for (fid, s, e) in id_list {
                            if let Some(new_seg) = parsed.get(&fid) {
                                reps.push((s, e, new_seg.clone()));
                            }
                        }
                        if reps.is_empty() {
                            Err(anyhow::anyhow!(
                                "partial.b returned 0 matching <glossarion id> blocks"
                            ))
                        } else {
                            Ok(Some(splice_fragments(&draft_html, &reps)))
                        }
                    }
                    Err(e) => Err(e),
                }
            } else {
                // `partial`: one request per QA-flagged fragment
                let mut reps = Vec::new();
                let mut frag_err = None;
                for (f_idx, frag) in frags.iter().enumerate() {
                    if cancel.is_cancelled() {
                        frag_err = Some(anyhow::anyhow!("Cancelled"));
                        break;
                    }
                    let user_content = crate::tsettings::refinement_user_message(
                        config,
                        &mode,
                        &target_lang,
                        &frag.html,
                        &frag.issue_prompt,
                    );
                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: sys_prompt.clone(),
                        messages: vec![ChatMessage {
                            role: "user".into(),
                            content: user_content,
                        }],
                        temperature: Some(ref_temp),
                        max_tokens,
                        reasoning_effort: reasoning_effort.clone(),
                        thinking_budget,
                        ..Default::default()
                    };
                    match dispatch_completion(DispatchContext {
                        config,
                        providers,
                        rotators: rotators_ref,
                        default_model_spec: &model_spec,
                        base_req: &req,
                        max_retries,
                        cancel,
                        soft_stop: Some(&*soft_stop),
                        bus: Some(bus),
                        job_id,
                        book_id: &book.id,
                        stage: "refine",
                        tag: &format!("{} frag {}/{}", ch.title, f_idx + 1, frags.len()),
                        chapter_key: &ch.key,
                        allow_streaming: false,
                        check_refusals: true,
                        retry_truncated: false,
                    })
                    .await
                    {
                        Ok(res) => reps.push((frag.start, frag.end, res.response.text)),
                        Err(err) => {
                            frag_err = Some(err);
                            break;
                        }
                    }
                }
                if let Some(err) = frag_err {
                    Err(err)
                } else {
                    Ok(Some(splice_fragments(&draft_html, &reps)))
                }
            }
        } else {
            // `full`, `full_with_raw`, `failed`: chunk-scoped refinement!
            let marked_chunks = extract_marked_chunks(&draft_html);
            let source_chunks = if marked_chunks.len() > 1 && !raw_source.is_empty() {
                let budget = crate::tsettings::chunk_budget_tokens(config);
                crate::chunker::split_html_chunks(&raw_source, budget)
            } else {
                vec![raw_source.clone()]
            };

            if marked_chunks.len() > 1 {
                let total_c = marked_chunks.len();
                let mut refined_blocks = Vec::with_capacity(total_c);
                let mut chunk_err = None;
                for (c_idx, (_idx, tot, chunk_body)) in marked_chunks.into_iter().enumerate() {
                    if cancel.is_cancelled() {
                        chunk_err = Some(anyhow::anyhow!("Cancelled"));
                        break;
                    }
                    let mut messages = Vec::new();
                    if mode == "full_with_raw" {
                        if let Some(src_c) = source_chunks.get(c_idx).filter(|s| !s.trim().is_empty()) {
                            if let Some(raw_msg) = crate::tsettings::refinement_raw_source_message(config, src_c) {
                                messages.push(raw_msg);
                            }
                        }
                    }
                    messages.push(ChatMessage {
                        role: "user".into(),
                        content: crate::tsettings::refinement_user_message(
                            config,
                            &mode,
                            &target_lang,
                            &chunk_body,
                            &qa_issues_str,
                        ),
                    });
                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: sys_prompt.clone(),
                        messages,
                        temperature: Some(ref_temp),
                        max_tokens,
                        reasoning_effort: reasoning_effort.clone(),
                        thinking_budget,
                        ..Default::default()
                    };
                    match dispatch_completion(DispatchContext {
                        config,
                        providers,
                        rotators: rotators_ref,
                        default_model_spec: &model_spec,
                        base_req: &req,
                        max_retries,
                        cancel,
                        soft_stop: Some(&*soft_stop),
                        bus: Some(bus),
                        job_id,
                        book_id: &book.id,
                        stage: "refine",
                        tag: &format!("{} refine {}/{total_c}", ch.title, c_idx + 1),
                        chapter_key: &ch.key,
                        allow_streaming: true,
                        check_refusals: true,
                        retry_truncated: true,
                    })
                    .await
                    {
                        Ok(res) => {
                            let cleaned = crate::postprocess::strip_ai_artifacts(
                                &res.response.text,
                                &remove_ai_artifacts,
                            );
                            let _ = progress.mark_chunk_refined(&book.id, &ch.key, c_idx, &cleaned);
                            refined_blocks.push(wrap_chunk_html(
                                &ch.content_hash,
                                c_idx,
                                tot.max(total_c),
                                &cleaned,
                            ));
                        }
                        Err(e) => {
                            chunk_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = chunk_err {
                    Err(e)
                } else {
                    Ok(Some(refined_blocks.join("\n")))
                }
            } else {
                // Single-chunk chapter
                let mut single_messages: Vec<ChatMessage> = Vec::new();
                if mode == "full_with_raw" {
                    if let Some(raw_msg) = crate::tsettings::refinement_raw_source_message(config, &raw_source) {
                        single_messages.push(raw_msg);
                    }
                }
                single_messages.push(ChatMessage {
                    role: "user".into(),
                    content: crate::tsettings::refinement_user_message(
                        config,
                        &mode,
                        &target_lang,
                        &draft_html,
                        &qa_issues_str,
                    ),
                });
                let req = CompletionRequest {
                    model: model_spec.clone(),
                    system_prompt: sys_prompt,
                    messages: single_messages,
                    temperature: Some(ref_temp),
                    max_tokens,
                    reasoning_effort: reasoning_effort.clone(),
                    thinking_budget,
                    ..Default::default()
                };
                match dispatch_completion(DispatchContext {
                    config,
                    providers,
                    rotators: rotators_ref,
                    default_model_spec: &model_spec,
                    base_req: &req,
                    max_retries,
                    cancel,
                    soft_stop: Some(&*soft_stop),
                    bus: Some(bus),
                    job_id,
                    book_id: &book.id,
                    stage: "refine",
                    tag: &format!("{} refine ({mode})", ch.title),
                    chapter_key: &ch.key,
                    allow_streaming: true,
                    check_refusals: true,
                    retry_truncated: true,
                })
                .await
                {
                    Ok(res) => {
                        let deartifacted = crate::postprocess::strip_ai_artifacts(
                            &res.response.text,
                            &remove_ai_artifacts,
                        );
                        let sanitized = if !raw_source.is_empty() {
                            crate::postprocess::sanitize_translated_html(&raw_source, &deartifacted)
                        } else {
                            deartifacted
                        };
                        Ok(Some(sanitized))
                    }
                    Err(e) => Err(e),
                }
            }
        };

        match refined_result {
            Ok(Some(refined_html)) => {
                let backup_rel = backup_unrefined_file(out_dir, &out_path).ok();
                if backup_rel.is_some() {
                    backups_ref.fetch_add(1, Ordering::SeqCst);
                }
                let _ = atomic_write(&out_path, &refined_html);
                write_refined_sdlxliff(&out_path, &raw_source, &refined_html, write_sdlxliff);
                let (still_qa_failed, remaining_issues) = rescan_refined_chapter(
                    &ch.key,
                    &ch.title,
                    &out_path,
                    &raw_source,
                    &refined_html,
                    &chapter_terms,
                );
                let _ = progress.mark_refinement_status_with_model(
                    &book.id,
                    &ch.key,
                    "refined",
                    backup_rel.as_deref(),
                    None,
                    Some(&model_spec),
                );
                let _ = progress.set_chapter_qa(
                    &book.id,
                    &ch.key,
                    still_qa_failed,
                    &remaining_issues,
                );
                let next_status = if still_qa_failed {
                    "qa_failed"
                } else {
                    "completed"
                };
                bus.emit_chapter_updated(
                    job_id,
                    &book.id,
                    &ch.key,
                    next_status,
                    "refined",
                    still_qa_failed,
                    &ch.model,
                    ch.chunks.max(1) as usize,
                );
                let qa_note = if still_qa_failed {
                    format!(", {} QA issue(s) remain", remaining_issues.len())
                } else {
                    ", QA verified clean".into()
                };
                bus.log_stage(
                    job_id,
                    &book.id,
                    "refine",
                    "info",
                    "refine_chapter_done",
                    format!(
                        "✨ [{}] Refined ({mode}, {} → {} chars, backup={}{qa_note})",
                        ch.title,
                        draft_html.chars().count(),
                        refined_html.chars().count(),
                        backup_rel.as_deref().unwrap_or("none")
                    ),
                    None,
                );
                refined_ref.fetch_add(1, Ordering::SeqCst);
            }
            Ok(None) => {
                let _ = progress.mark_refinement_status_with_model(
                    &book.id,
                    &ch.key,
                    "refined",
                    None,
                    None,
                    Some(&model_spec),
                );
                skipped_ref.fetch_add(1, Ordering::SeqCst);
            }
            Err(e) => {
                if cancel.is_cancelled() {
                    let _ = progress.mark_refinement_status(&book.id, &ch.key, "", None, None);
                    return;
                }
                let err_str = e.to_string();
                let _ = progress.mark_refinement_status(
                    &book.id,
                    &ch.key,
                    "failed",
                    None,
                    Some(&err_str),
                );
                bus.emit_chapter_updated(
                    job_id,
                    &book.id,
                    &ch.key,
                    &ch.status,
                    "failed",
                    ch.qa_failed,
                    &ch.model,
                    ch.chunks.max(1) as usize,
                );
                bus.log_stage(
                    job_id,
                    &book.id,
                    "refine",
                    "error",
                    "refine_error",
                    format!("❌ [{}] Refinement ({mode}) failed: {err_str}", ch.title),
                    None,
                );
                failed_ref.fetch_add(1, Ordering::SeqCst);
            }
        }

        let done = processed_ref.fetch_add(1, Ordering::SeqCst) + 1;
        if let Ok(mut cb) = progress_cb_ref.lock() {
            (*cb)(done, total_eligible, failed_ref.load(Ordering::SeqCst));
        }
            }
        });

        let _ = futures::future::join_all(wave_futs).await;
    }

    summary.refined_chapters = refined_count.load(Ordering::SeqCst);
    summary.skipped_chapters = skipped_count.load(Ordering::SeqCst);
    summary.failed_chapters = failed_count.load(Ordering::SeqCst);
    summary.backups_created = backups_count.load(Ordering::SeqCst);

    bus.log_stage(
        job_id,
        &book.id,
        "refine",
        "info",
        "refine_done",
        format!(
            "✅ Multipass Refinement ({mode}) finished: {} refined, {} skipped, {} failed ({} pre-refinement backups saved to unrefined_backup/).",
            summary.refined_chapters,
            summary.skipped_chapters,
            summary.failed_chapters,
            summary.backups_created,
        ),
        None,
    );

    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::glossary::GlossaryTerm;

    #[test]
    fn collects_foreign_glossary_mismatch_and_ai_artifact_fragments() {
        let raw_source = "<p>林风走进了剑宗。</p><p>第二段正常。</p><p>第三段正常。</p>";
        let draft_html = "<p>Lin Feng walked into the Blade Clan.</p>\
<p>The second paragraph still has 未翻译 text.</p>\
<p>Here is the translation: The third paragraph is normal.</p>";
        let glossary = vec![GlossaryTerm {
            id: 1,
            book_id: "b1".into(),
            source: "剑宗".into(),
            translation: "Sword Sect".into(),
            category: "Location".into(),
            gender: String::new(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            occurrences: 5,
            first_chapter: String::new(),
            extra: Default::default(),
        }];

        let frags = collect_qa_fragments(draft_html, raw_source, &glossary);
        assert_eq!(frags.len(), 3, "Expected all 3 QA-affected paragraphs: {frags:?}");
        assert!(
            frags[0].issue_prompt.contains("Sword Sect"),
            "Expected glossary mismatch hint, got: {}",
            frags[0].issue_prompt
        );
        assert!(
            frags[1].issue_prompt.contains("untranslated foreign"),
            "Expected foreign text hint, got: {}",
            frags[1].issue_prompt
        );
        assert!(
            frags[2].issue_prompt.to_ascii_lowercase().contains("ai")
                || frags[2].issue_prompt.to_ascii_lowercase().contains("artifact")
                || frags[2].issue_prompt.to_ascii_lowercase().contains("here is"),
            "Expected AI artifact hint, got: {}",
            frags[2].issue_prompt
        );

        // Verify splicing preserves byte boundaries and post-fix rescan clears QA failure
        let reps = vec![
            (
                frags[0].start,
                frags[0].end,
                "<p>Lin Feng walked into the Sword Sect.</p>".to_string(),
            ),
            (
                frags[1].start,
                frags[1].end,
                "<p>The second paragraph is now translated.</p>".to_string(),
            ),
            (
                frags[2].start,
                frags[2].end,
                "<p>The third paragraph is normal.</p>".to_string(),
            ),
        ];
        let fixed = splice_fragments(draft_html, &reps);
        assert!(!has_foreign_cjk_chars(&fixed));
        assert!(fixed.contains("Sword Sect"));
        let (still_failed, issues) = rescan_refined_chapter(
            "ch1",
            "Chapter 1",
            Path::new("/tmp/ch1.html"),
            raw_source,
            &fixed,
            &glossary,
        );
        assert!(!still_failed, "Expected clean post-fix QA scan, got: {issues:?}");
    }

    #[test]
    fn parses_both_structured_and_flat_partial_b2_responses() {
        let structured = r#"```json
{"requests": [
  {"id": "ch1-f1", "html": "<glossarion id=\"ch1-f1\"><p>Fixed one.</p></glossarion>"},
  {"id": "ch2-f1", "html": "<p>Fixed two.</p>"}
]}
```"#;
        let parsed = parse_partial_b2_response(structured);
        assert_eq!(parsed.get("ch1-f1").map(String::as_str), Some("<p>Fixed one.</p>"));
        assert_eq!(parsed.get("ch2-f1").map(String::as_str), Some("<p>Fixed two.</p>"));

        let flat = r#"{"ch1-f1": "<glossarion id=\"ch1-f1\" issue=\"test\"><p>Flat fixed.</p></glossarion>"}"#;
        let parsed_flat = parse_partial_b2_response(flat);
        assert_eq!(
            parsed_flat.get("ch1-f1").map(String::as_str),
            Some("<p>Flat fixed.</p>")
        );
    }
}
