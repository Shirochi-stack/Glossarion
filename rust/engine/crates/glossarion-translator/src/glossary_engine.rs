use crate::chunker::{count_tokens, split_html_chunks};
use crate::dispatch::{
    build_context_rotators, dispatch_completion, resolve_thinking_params, served_model_spec,
    DispatchContext,
};
use crate::events::EventBus;
use anyhow::Result;
use chrono::Utc;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::BookRecord;
use glossarion_core::epub::read_epub_chapter_html;
use glossarion_core::glossary::{
    compute_refinement_chunk_hash, compute_refinement_identity_hash, parse_extraction_response,
    parse_extraction_response_for,
    strip_html_to_text, GlossaryRefinementProgress, GlossaryStore, NewGlossaryTerm, ParsedGlossaryResponse,
};
use glossarion_core::glossary_history::{self, PassInfo};
use glossarion_core::glossary_merge::{MergeOptions, MergeReport, RowOrder};
use glossarion_core::profiles;
use glossarion_core::progress::ChapterProgress;
use glossarion_core::relations_tracking::{self, ChapterUnit, RecordBatch, RecordChapter, RelationRow};
use glossarion_providers::{ChatMessage, CompletionRequest, KeyContext, ProviderRegistry};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

/// The source text glossary extraction reads for a chapter: in the Vision OCR output mode the
/// chapter's OCR source (`_load_glossary_chapters_from_ocr_source`), else the chapter itself.
fn glossary_source_html(config: &ConfigStore, book: &BookRecord, source_epub: &Path, ch: &ChapterProgress) -> String {
    crate::vision_prepass::read_ocr_chapter(config, Path::new(&book.output_folder), ch.spine_index)
        .unwrap_or_else(|| read_source_html(source_epub, &ch.source_href).unwrap_or_default())
}

fn read_source_html(source_path: &Path, source_href: &str) -> Result<String> {
    let direct = Path::new(source_href);
    if direct.is_file() {
        return Ok(std::fs::read_to_string(direct)?);
    }
    read_epub_chapter_html(source_path, source_href)
}

/// Build a Single-Pass translation system prompt combining translation + inline `<glossary>` extraction.
///
/// Same as Glossarion: the Single Pass Glossary Header Prompt setting (empty means its default text)
/// is filled with the active glossary prompt and the translation prompt.
pub fn build_single_pass_system_prompt(
    config: &glossarion_core::config::ConfigStore,
    base_system_prompt: &str,
    target_lang: &str,
) -> String {
    let glossary_prompt = profiles::list_glossary_profiles(config)
        .ok()
        .map(|p| {
            p.buckets
                .get("balanced_full")
                .and_then(|b| {
                    b.items
                        .iter()
                        .find(|i| i.name == b.active)
                        .map(|i| i.content.clone())
                })
                .unwrap_or_else(|| p.prompt.clone())
        })
        .unwrap_or_default();
    let glossary_prompt = if glossary_prompt.trim().is_empty() {
        profiles::default_glossary_prompt("balanced_full").to_string()
    } else {
        glossary_prompt
    };
    // {glossary_prompt} of the Single Pass Header is the Balanced/Full prompt as its builder makes it.
    let glossary_prompt = profiles::fill_glossary_request_placeholders(
        &glossarion_core::glossary_prompt::build_balanced_prompt(
            &glossary_prompt,
            &prompt_settings_for(config, target_lang),
        ),
        "",
    );
    let header = config.get_str("single_pass_glossary_header_prompt").unwrap_or_default();
    crate::tsettings::build_single_pass_prompt(&header, glossary_prompt.trim(), base_system_prompt)
}

/// The glossary prompt settings (`glossary_settings::prompt_settings`) with `{language}` as given.
fn prompt_settings_for(
    config: &glossarion_core::config::ConfigStore,
    target_lang: &str,
) -> glossarion_core::glossary_prompt::GlossaryPromptSettings {
    let mut settings = crate::glossary_settings::prompt_settings(config);
    if !target_lang.trim().is_empty() {
        settings.language = target_lang.trim().to_string();
    }
    settings
}
/// Split a Single-Pass response into `(optional_glossary_block, translated_html)`.
/// Handles `<glossary>...</glossary>` as well as HTML-escaped `&lt;glossary&gt;...&lt;/glossary&gt;`.
pub fn split_single_pass_response(raw: &str) -> (Option<String>, String) {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = RE.get_or_init(|| {
        regex::Regex::new(
            r"(?is)(?:<glossary>|&lt;glossary&gt;)(.*?)(?:</glossary>|&lt;/glossary&gt;)",
        )
        .unwrap()
    });
    if let Some(cap) = re.captures(raw) {
        let g_block = cap[1].trim().to_string();
        let remainder = re.replace(raw, "").trim().to_string();
        return (Some(g_block), remainder);
    }
    (None, raw.to_string())
}

/// Harvest a Single Pass `<glossary>` block: its entries are merged into the book's glossary (one
/// deduplication of both, the diff history's pass `history`), the glossary files are written and a
/// live `glossary_updated` frame is pushed.
pub fn harvest_and_sync_glossary(
    glossary: &GlossaryStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapter_label: &str,
    raw_block: &str,
    history: &PassInfo,
    place: &ChapterPlace,
) {
    let harvest = harvested_terms(glossary, book, raw_block, false);
    let (mut added, mut merged) = (0, 0);
    if !harvest.parsed.terms.is_empty() {
        let items = with_chapter(&harvest.parsed.terms, chapter_label);
        let gpath = book_glossary_csv(book);
        let config = glossary.settings();
        record_relation_rows(&config, bus, job_id, book, &harvest.relations, &[(place, "")]);
        record_gender_observations(&config, &gpath, &book.source_path, &harvest.parsed.terms, &[(place, "")]);
        let chapter = chapter_label.trim().parse().ok();
        let options = MergeOptions::default();
        match merge_and_record(glossary, &gpath, &book.id, &items, options, Some(history), chapter) {
            Ok(report) => (added, merged) = (report.added, report.merged),
            Err(e) => tracing::warn!("could not merge the entries into the glossary: {e}"),
        }
    }
    let total = glossary.export_book_files(&book.id, Path::new(&book.output_folder)).map(|(n, _, _)| n).ok();
    report_harvest(glossary, bus, job_id, book, chapter_label, raw_block, &harvest, (added, merged), total);
}

fn with_chapter(terms: &[NewGlossaryTerm], chapter_label: &str) -> Vec<(NewGlossaryTerm, String)> {
    terms.iter().map(|t| (t.clone(), chapter_label.to_string())).collect()
}

/// [`GlossaryStore::merge_terms`] for the glossary file `gpath`, as `skip_duplicate_entries` with its
/// `glossary_path`: the file's gender tracker decides, the pass goes into its diff history (`history`,
/// tracking on) and the descriptions of the folded rows into its Description tracker.
pub fn merge_and_record(
    glossary: &GlossaryStore,
    gpath: &Path,
    book_id: &str,
    items: &[(NewGlossaryTerm, String)],
    mut options: MergeOptions,
    history: Option<&PassInfo>,
    chapter: Option<i64>,
) -> Result<MergeReport> {
    options.glossary_csv = Some(gpath.to_path_buf());
    let report = glossary.merge_terms(book_id, items, &options)?;
    let config = glossary.settings();
    let after = tracked_rows(&report.after);
    if !report.replaced.is_empty() {
        let new = tracked_rows(&report.before);
        record_replaced_descriptions(&config, gpath, &tracked_rows(&report.replaced), &new, "merge", chapter, &[]);
    }
    if let Some(info) = history {
        glossary_history::record_dedup(gpath, info, &report.before, &report.after, &config);
    }
    record_replaced_descriptions(&config, gpath, &tracked_rows(&report.before), &after, "dedup", chapter, &report.folded);
    Ok(report)
}

/// The book glossary file whose diff history gets a run's versions (what the extraction exports).
fn book_glossary_csv(book: &BookRecord) -> std::path::PathBuf {
    Path::new(&book.output_folder).join("glossary.csv")
}

/// What started a glossary extraction run: the dedup passes and stop of the diff history say it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtractionOrigin {
    /// Extract Glossary (and the Parallel EPUB Glossary).
    Extraction,
    /// A translation's automatic glossary (Balanced / Full / Minimal before translating).
    Translation,
}

impl ExtractionOrigin {
    fn dedup_operation(self) -> &'static str {
        match self {
            Self::Extraction => "dedup_extraction",
            Self::Translation => "dedup_auto_glossary",
        }
    }

    fn stop_operation(self) -> &'static str {
        match self {
            Self::Extraction => "stop_extraction",
            Self::Translation => "stop_auto_glossary",
        }
    }

    /// The run's name at the head of its passes' contexts (PySide6's: "Glossary extraction",
    /// "Translation auto-glossary (Minimal)").
    fn run_name(self, mode: &str) -> String {
        match self {
            Self::Extraction => "Glossary extraction".into(),
            Self::Translation => {
                let mode = mode.trim();
                let mut chars = mode.chars();
                match chars.next() {
                    Some(first) => format!("Translation auto-glossary ({}{})", first.to_uppercase(), chars.as_str()),
                    None => "Translation auto-glossary".into(),
                }
            }
        }
    }
}

/// How far an extraction run got (its stop version): the pass running (its stop operation and run
/// name) and its batches.
#[derive(Default)]
struct RunTrack {
    run: Mutex<(&'static str, String)>,
    batches_done: std::sync::atomic::AtomicUsize,
    batches_total: std::sync::atomic::AtomicUsize,
}

/// Where the Relations & Gender Tracker files a chapter: its place in the book's chapters (from 0), its
/// number and its file name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChapterPlace {
    pub index: i64,
    pub num: i64,
    pub file: String,
}

impl ChapterPlace {
    fn recorded(&self) -> RecordChapter {
        RecordChapter { index: json!(self.index), num: json!(self.num), file: self.file.clone() }
    }
}

/// `_chapter_positions`: the places of an extraction's `chapters`, by chapter key. In an EPUB the
/// number is the last one in the file name; with "Use Spine Order" it is the place among
/// `reading_order`'s files (file, special). Every other source counts its chapters.
fn chapter_places(
    use_spine_order: bool,
    chapters: &[&ChapterProgress],
    reading_order: &[(String, bool)],
) -> HashMap<String, ChapterPlace> {
    use crate::chapter_numbers::{base_name, last_number, strip_last_extension};
    let mut spine: HashMap<String, i64> = HashMap::new();
    if use_spine_order {
        for (at, (file, _)) in reading_order.iter().filter(|(_, special)| !special).enumerate() {
            let name = base_name(file);
            spine.insert(strip_last_extension(&name).to_string(), at as i64 + 1);
            spine.insert(name, at as i64 + 1);
        }
    }
    let files: Vec<String> = chapters.iter().map(|c| base_name(&c.source_href)).collect();
    let in_spine = |file: &str| spine.get(file).or_else(|| spine.get(strip_last_extension(file))).copied();
    let by_spine = files.iter().any(|f| in_spine(f).is_some());
    chapters
        .iter()
        .zip(files)
        .enumerate()
        .map(|(i, (ch, file))| {
            let index = i as i64;
            let num = if by_spine {
                in_spine(&file)
            } else if reading_order.is_empty() {
                None
            } else {
                last_number(strip_last_extension(&file))
            };
            (ch.key.clone(), ChapterPlace { index, num: num.unwrap_or(index + 1), file })
        })
        .collect()
}

/// What a request's answer gives.
struct Harvest {
    /// The entries the glossary takes.
    parsed: ParsedGlossaryResponse,
    /// How many were left out.
    skipped: usize,
    /// The entries as the Relations Tracker reads them (empty while it is off).
    relations: Vec<RelationRow>,
}

/// The entries of a request's answer that the glossary takes: the parser's checks, the entry type and
/// script filters and, in Minimal, "Remove honorifics from extracted names".
fn harvested_terms(glossary: &GlossaryStore, book: &BookRecord, raw_block: &str, minimal: bool) -> Harvest {
    let config = glossary.settings();
    let settings = crate::glossary_settings::prompt_settings(&config);
    let mut fields = crate::glossary_settings::response_custom_fields(&config, minimal);
    let mut relations = Vec::new();
    let mut answer = std::borrow::Cow::from(raw_block);
    if minimal && fields.iter().any(|f| settings.is_relations_field(f)) {
        let known: Vec<String> = glossary.list(&book.id).unwrap_or_default().iter().map(|t| t.source.clone()).collect();
        let (rest, rows) = without_relations(raw_block, &fields, &settings.relations_field(), &known);
        fields.retain(|f| !settings.is_relations_field(f));
        (answer, relations) = (rest.into(), rows);
    }
    let mut parsed = parse_extraction_response_for(&answer, &fields);
    let before = parsed.terms.len() + parsed.skipped;
    let source_is_cjk = || glossarion_core::unified_glossary::book_source_is_cjk(glossary, &book.id);
    filter_extracted_terms(&config, &mut parsed.terms, source_is_cjk, &mut parsed.warnings);
    crate::glossary_settings::filter_harvested_terms(&config, &mut parsed.terms, minimal);
    if settings.relations_tracker && !minimal {
        relations = parsed.terms.iter().map(|t| relation_row(t, &settings)).collect();
    }
    // The rows' cells after gender are the prompt's custom columns; the relations column (the
    // Relations Tracker's) is not kept in the glossary.
    let kept_fields = glossarion_core::glossary_output::persisted_custom_fields(&config);
    for t in &mut parsed.terms {
        t.extra.retain(|k, _| kept_fields.iter().any(|f| f == k));
    }
    Harvest { skipped: before - parsed.terms.len(), parsed, relations }
}

/// A Minimal answer without its relations column (`custom` are the prompt's columns after gender), and
/// its rows that had a relations cell. An answer in JSON is left as it is.
fn without_relations(answer: &str, custom: &[String], field: &str, known: &[String]) -> (String, Vec<RelationRow>) {
    let text = glossarion_core::glossary::strip_fences_and_thinking(answer);
    if text.starts_with(['[', '{']) {
        return (text, Vec::new());
    }
    let text = text.replace("\\x1F", "\u{1f}").replace("\\x1f", "\u{1f}");
    let sep = ['\u{1f}', '\t'].into_iter().find(|c| text.contains(*c)).unwrap_or(',');
    let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let base = ["type", "raw_name", "translated_name", "gender"].map(String::from);
    let columns: Vec<String> = base.into_iter().chain(custom.iter().cloned()).collect();
    let known = known.iter().map(|raw| relations_tracking::tracker_key(raw));
    let (lines, rows) = relations_tracking::detach_relations_cells(&lines, sep, &columns, field, known);
    (lines.join("\n"), rows)
}

/// An extraction request's entries, stored as they came; the run deduplicates them with the batch and
/// settles them with the trackers then.
fn harvest_request(
    glossary: &GlossaryStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapter_label: &str,
    raw_block: &str,
    minimal: bool,
) -> Harvest {
    let harvest = harvested_terms(glossary, book, raw_block, minimal);
    let added =
        glossary.append_terms(&book.id, &with_chapter(&harvest.parsed.terms, chapter_label)).unwrap_or_else(|e| {
            tracing::warn!("could not store the glossary entries: {e}");
            0
        });
    let total = glossary.write_book_files(&book.id, Path::new(&book.output_folder)).map(|(n, _, _)| n).ok();
    report_harvest(glossary, bus, job_id, book, chapter_label, raw_block, &harvest, (added, 0), total);
    harvest
}

/// Tell the log and the open windows what a request gave (`(added, merged)`) and how many entries the
/// glossary has now.
#[allow(clippy::too_many_arguments)]
fn report_harvest(
    glossary: &GlossaryStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapter_label: &str,
    raw_block: &str,
    Harvest { parsed, skipped, .. }: &Harvest,
    (added, merged): (usize, usize),
    total: Option<usize>,
) {
    let total = total.unwrap_or_else(|| glossary.list(&book.id).map(|v| v.len()).unwrap_or(0));
    for warn in &parsed.warnings {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "warn",
            "glossary_parse_warn",
            format!("⚠️ [Glossary {chapter_label}] {warn}"),
            Some(json!({ "raw_preview": raw_block.chars().take(500).collect::<String>() })),
        );
    }

    let preview: Vec<String> =
        parsed.terms.iter().take(8).map(|t| format!("{} → {}", t.source, t.translation)).collect();
    if added > 0 || merged > 0 {
        bus.emit_glossary_updated(job_id, &book.id, added, merged, total, preview.clone());
    }

    let preview_str = if preview.is_empty() {
        String::new()
    } else {
        format!(" [{}]", preview.join(", "))
    };
    bus.log_stage(
        job_id,
        &book.id,
        "glossary",
        "info",
        "glossary_harvest",
        format!(
            "📚 [Glossary {chapter_label}] Parsed {} ({} terms) → +{added} added, {merged} merged, {skipped} skipped (total: {total}){preview_str}",
            parsed.format,
            parsed.terms.len()
        ),
        Some(json!({
            "chapter": chapter_label,
            "format": parsed.format,
            "parsed": parsed.terms.len(),
            "added": added,
            "merged": merged,
            "skipped": skipped,
            "total": total,
            "new_terms": preview,
        })),
    );
}

/// The relations and descriptions of one answer in the Relations Tracker, each at the chapter of the
/// request (`chapters`, with their texts) that shows it (`_record_relations_batches`).
fn record_relation_rows(
    config: &ConfigStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    rows: &[RelationRow],
    chapters: &[(&ChapterPlace, &str)],
) {
    if rows.is_empty() || !config.get_bool_any(&[relations_tracking::CONFIG_ENABLE], false) {
        return;
    }
    let batches = match chapters {
        [(only, _)] => vec![RecordBatch { chapter: only.recorded(), rows: rows.to_vec() }],
        _ => {
            let units: Vec<ChapterUnit> =
                chapters.iter().map(|(place, text)| ChapterUnit { chapter: place.recorded(), text }).collect();
            relations_tracking::bucket_by_chapter(rows, &units, 0)
        }
    };
    let (level, lines) = match relations_tracking::record_batches(&book_glossary_csv(book), &book.source_path, &batches) {
        Ok(lines) => ("info", lines),
        Err(e) => ("warn", vec![format!("⚠️ Could not record relations: {e}")]),
    };
    for line in lines {
        bus.log_stage(job_id, &book.id, "glossary", level, "relations", line, None);
    }
}

/// `update_gender_tracker` for one request's entries: each entry is recorded at the first chapter of
/// the request whose text contains its raw name (else the request's first chapter), as PySide6
/// buckets a merged request's entries.
fn record_gender_observations(
    config: &ConfigStore,
    glossary_csv: &Path,
    source_path: &str,
    terms: &[NewGlossaryTerm],
    chapters: &[(&ChapterPlace, &str)],
) {
    use glossarion_core::gender_tracking::{update_tracker_file, ChapterRef, Observed};
    if terms.is_empty() || chapters.is_empty() || glossarion_core::gender_tracking::tracking_disabled(config) {
        return;
    }
    let mut buckets: Vec<Vec<Observed<'_>>> = chapters.iter().map(|_| Vec::new()).collect();
    for t in terms {
        let raw = t.source.trim();
        let at = chapters.iter().position(|(_, text)| !raw.is_empty() && text.contains(raw)).unwrap_or(0);
        buckets[at].push(Observed {
            raw_name: &t.source,
            translated_name: &t.translation,
            gender: &t.gender,
            entry_type: &t.category,
        });
    }
    for ((place, _), entries) in chapters.iter().zip(buckets).filter(|(_, entries)| !entries.is_empty()) {
        let chapter = ChapterRef { index: Some(place.index), num: Some(place.num), file: place.file.clone() };
        if let Err(e) = update_tracker_file(config, glossary_csv, source_path, &entries, &chapter) {
            tracing::warn!("could not write the gender tracker: {e}");
        }
    }
}
/// Minimal mode's filtered text in request-sized pieces: whole, or at "Chapter Split Threshold"
/// characters, or (threshold 0) by lines to the input token budget.
fn filtered_text_chunks(text: &str, chapter_split: bool, split_chars: usize, token_budget: usize) -> Vec<String> {
    if !chapter_split {
        return vec![text.to_string()];
    }
    if split_chars > 0 {
        let chars: Vec<char> = text.chars().collect();
        if chars.len() <= split_chars {
            return vec![text.to_string()];
        }
        return chars.chunks(split_chars).map(|c| c.iter().collect()).collect();
    }
    if crate::chunker::count_tokens(text) <= token_budget {
        return vec![text.to_string()];
    }
    crate::chunker::split_by_lines(text, token_budget, None)
}

/// The parser's entry checks on a new response, as Glossarion's extractor applies them:
/// "Entry Type Filter Mode" (`glossary_entry_type_filter_mode`: strict / loose / none against the
/// enabled entry types) and "Filter CJK script entries" (`glossary_cjk_script_filter`: for a
/// known non-CJK output language and a CJK source, drop untranslated CJK names and raw names
/// without CJK; `source_is_cjk`: what the book says, else its raw names decide). Returns how many
/// entries were dropped.
pub fn filter_extracted_terms(
    config: &ConfigStore,
    terms: &mut Vec<NewGlossaryTerm>,
    source_is_cjk: impl FnOnce() -> Option<bool>,
    warnings: &mut Vec<String>,
) -> usize {
    use glossarion_core::glossary_rules as rules;
    let before = terms.len();
    let mode = config
        .get_str("glossary_entry_type_filter_mode")
        .unwrap_or_else(|| "none".into());
    if !mode.trim().eq_ignore_ascii_case("none") {
        let enabled = rules::EntryTypes::from_config(config).enabled();
        let mut dropped = Vec::new();
        terms.retain(|t| {
            let ok = rules::entry_type_accepted(&mode, &t.category, &enabled);
            if !ok {
                dropped.push(t.category.clone());
            }
            ok
        });
        if !dropped.is_empty() {
            dropped.sort();
            dropped.dedup();
            warnings.push(format!(
                "Entry type filter ({mode}): rejected entries of type {}",
                dropped.join(", ")
            ));
        }
    }
    if rules::cjk_filter_active(config) {
        let cjk_source =
            source_is_cjk().unwrap_or_else(|| rules::names_are_cjk(terms.iter().map(|t| t.source.as_str())));
        let mut rejected = 0usize;
        terms.retain(|t| {
            let reject =
                rules::cjk_filter_reject(&t.category, &t.source, &t.translation, cjk_source)
                    .is_some();
            if reject {
                rejected += 1;
            }
            !reject
        });
        if rejected > 0 {
            warnings.push(format!("CJK Filter: {rejected} removed"));
        }
    }
    before - terms.len()
}

/// Output token limit of a glossary request: `glossary_max_output_tokens` when positive, else
/// (-1, its default, or unset) the main `max_output_tokens` (default 128000), lowered to the key
/// pool's limit while a glossary or multi-key pool is on (`_effective_glossary_output_limit`).
pub fn glossary_output_limit(config: &ConfigStore) -> i64 {
    crate::glossary_sizing::glossary_output_limit(config)
}

/// Input tokens one glossary request may carry: `(output limit - 500) / compression factor`, at
/// least 1000, as Glossarion's extractor budgets a chunk. The output limit is
/// `glossary_max_output_tokens` (-1 or unset: the main output token limit); the factor is the
/// "Auto" table for that limit when `glossary_auto_compression` is on (default), otherwise
/// `glossary_compression_factor`.
pub fn glossary_input_budget(config: &ConfigStore) -> usize {
    glossary_input_budget_for_limit(config, glossary_output_limit(config))
}

/// [`glossary_output_limit`] for a model: lowered to the output limit a provider said this model
/// accepts this session (`_effective_glossary_output_limit`'s `UnifiedClient._model_token_limits`).
pub fn glossary_output_limit_for_model(config: &ConfigStore, model_id: &str) -> i64 {
    let limit = glossary_output_limit(config).clamp(1, u32::MAX as i64) as u32;
    glossarion_providers::output_limits::capped_output_limit(model_id, limit) as i64
}

/// [`glossary_input_budget`] for a given (possibly lowered) output limit. The Auto factor comes
/// from the configured limit, not `limit`: PySide6 fixes `glossary_compression_factor` before the
/// run and `_effective_glossary_output_limit` lowers only the output limit.
pub fn glossary_input_budget_for_limit(config: &ConfigStore, limit: i64) -> usize {
    let factor = if config.get_bool_any(&["glossary_auto_compression"], true) {
        glossary_auto_compression_factor(
            crate::glossary_sizing::glossary_configured_output_limit(config),
        )
    } else {
        let f = config.get_f64_any(&["glossary_compression_factor"], 1.0);
        if f > 0.0 {
            f
        } else {
            1e-12
        }
    };
    (((limit - 500) as f64 / factor) as i64).max(1000) as usize
}

/// Minimal mode's "Filter mode": `all` keeps everything; `only_with_honorifics` keeps character
/// entries whose raw name carries an honorific; `only_without_honorifics` keeps terms and
/// character entries without one.
pub fn minimal_filter_keeps(filter_mode: &str, entry_type: &str, raw_name: &str) -> bool {
    let t = entry_type.trim().to_lowercase();
    let raw = raw_name.trim();
    let has_honorific = glossarion_core::glossary::strip_honorifics(raw).trim() != raw;
    match filter_mode.trim() {
        "only_with_honorifics" => t == "character" && has_honorific,
        "only_without_honorifics" => t == "term" || (t == "character" && !has_honorific),
        _ => true,
    }
}

/// One extraction request's pieces of a merged chapter group: whole when request splitting is
/// off; Minimal mode with a character threshold cuts the text every `split_chars` characters;
/// otherwise it is split to the token budget.
pub fn extraction_chunks(
    combined_html: &str,
    chapter_split: bool,
    split_chars: usize,
    token_budget: usize,
) -> Vec<String> {
    if !chapter_split {
        return vec![combined_html.to_string()];
    }
    if split_chars > 0 {
        let plain = strip_html_to_text(combined_html);
        if plain.chars().count() <= split_chars {
            return vec![combined_html.to_string()];
        }
        let chars: Vec<char> = plain.chars().collect();
        return chars
            .chunks(split_chars)
            .map(|c| c.iter().collect::<String>())
            .collect();
    }
    split_html_chunks(combined_html, token_budget)
}

/// The glossary "Auto" compression factor for an output limit (`glossary_auto_compression_factor`
/// in Glossarion's settings rules).
pub fn glossary_auto_compression_factor(limit: i64) -> f64 {
    if limit < 16_379 {
        1.0
    } else if limit < 32_769 {
        1.2
    } else if limit < 65_536 {
        1.4
    } else {
        1.5
    }
}

#[derive(Debug, Clone)]
pub struct ExtractionSummary {
    pub chapters_processed: usize,
    pub chapters_total: usize,
    pub terms_added: usize,
    pub terms_merged: usize,
    pub total_terms: usize,
}

/// The translated book title: `metadata.json` of the output folder, else the stored one.
fn translated_book_title(book: &BookRecord) -> String {
    std::fs::read_to_string(Path::new(&book.output_folder).join("metadata.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| {
            v.get("translated_title")
                .or_else(|| v.get("title"))
                .and_then(|x| x.as_str())
                .map(str::to_string)
        })
        .or_else(|| book.translated_title.clone())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// `_ensure_book_title_csv_lines`: a `book` row (raw title -> translated title) at the top of the
/// glossary unless one is there already. Either title stands in for a missing other; nothing is added
/// when both are missing. Returns whether a row was added.
pub fn ensure_book_title_term(glossary: &GlossaryStore, book: &BookRecord) -> Result<bool> {
    let raw = book.title.trim().to_string();
    let translated = translated_book_title(book);
    if raw.is_empty() && translated.is_empty() {
        return Ok(false);
    }
    let (raw_lc, tr_lc) = (raw.to_lowercase(), translated.to_lowercase());
    let present = glossary.list(&book.id)?.iter().any(|t| {
        t.category.eq_ignore_ascii_case("book")
            || (!raw_lc.is_empty() && t.source.trim().to_lowercase() == raw_lc)
            || (!tr_lc.is_empty() && t.translation.trim().to_lowercase() == tr_lc)
    });
    if present {
        return Ok(false);
    }
    glossary.add(
        &book.id,
        &glossarion_core::glossary::NewGlossaryTerm {
            source: if raw.is_empty() { translated.clone() } else { raw.clone() },
            translation: if translated.is_empty() { raw } else { translated },
            category: "book".into(),
            gender: String::new(),
            aliases: Vec::new(),
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        },
    )?;
    Ok(true)
}

/// Full-featured, resumable, real-time Glossary Extraction engine supporting `minimal`, `balanced`,
/// and `full` modes, chapter chunking, rolling existing glossary context, dedicated `glossary` key
/// pool, atomic disk export (`glossary.csv` + `glossary.json`), and live WS `glossary_updated` pushes.
#[allow(clippy::too_many_arguments)]
pub async fn run_glossary_extraction<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapters: &[ChapterProgress],
    mode: &str,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    on_progress: F,
) -> Result<ExtractionSummary>
where
    F: FnMut(usize, usize),
{
    run_extraction(
        config, glossary, providers, bus, job_id, book, chapters, mode, None, cancel, soft_stop,
        on_progress, ExtractionOrigin::Extraction,
    )
    .await
}

/// [`run_glossary_extraction`] for a translation's automatic glossary: the same run, its dedup
/// passes and stop named after the translation's auto-glossary in the diff history.
#[allow(clippy::too_many_arguments)]
pub async fn run_auto_glossary_extraction<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapters: &[ChapterProgress],
    mode: &str,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    on_progress: F,
) -> Result<ExtractionSummary>
where
    F: FnMut(usize, usize),
{
    run_extraction(
        config, glossary, providers, bus, job_id, book, chapters, mode, None, cancel, soft_stop,
        on_progress, ExtractionOrigin::Translation,
    )
    .await
}

/// [`run_glossary_extraction`] with the system prompt given instead of the glossary profile's (the
/// Parallel EPUB Glossary's pair prompt). Folds the book into the unified glossary at both ends of
/// the run, leaves the "after extraction" editor backup and, with "Save Glossary Backup in Output",
/// copies the glossary into the output's `Glossary_Backup/`.
#[allow(clippy::too_many_arguments)]
pub async fn run_glossary_extraction_with_prompt<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapters: &[ChapterProgress],
    mode: &str,
    system_prompt_override: Option<&str>,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    on_progress: F,
) -> Result<ExtractionSummary>
where
    F: FnMut(usize, usize),
{
    run_extraction(
        config, glossary, providers, bus, job_id, book, chapters, mode, system_prompt_override,
        cancel, soft_stop, on_progress, ExtractionOrigin::Extraction,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_extraction<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapters: &[ChapterProgress],
    mode: &str,
    system_prompt_override: Option<&str>,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    on_progress: F,
    origin: ExtractionOrigin,
) -> Result<ExtractionSummary>
where
    F: FnMut(usize, usize),
{
    // The diff history: the glossary as the run finds it (a change made elsewhere is its own
    // version), kept for the stop version when a stop ends the run.
    let gpath = book_glossary_csv(book);
    let run_start = glossary_history::run_start_snapshot(|| glossary.list(&book.id).unwrap_or_default(), config);
    if let Some(start) = &run_start {
        glossary_history::catch_up(&gpath, start, config, "outside");
    }
    let track = RunTrack::default();
    sync_unified_glossary(config, glossary, bus, job_id, book, "start");
    let result = extraction_passes(
        config, glossary, providers, bus, job_id, book, chapters, mode, system_prompt_override,
        cancel, soft_stop, on_progress, origin, &track,
    )
    .await;
    let stopped = cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst);
    if let (true, Some(start)) = (stopped, &run_start) {
        let (stop_op, run_name) = track.run.lock().map(|r| r.clone()).unwrap_or_default();
        let (stop_op, run_name) =
            if stop_op.is_empty() { (origin.stop_operation(), origin.run_name(mode)) } else { (stop_op, run_name) };
        let done = track.batches_done.load(Ordering::SeqCst);
        let where_ = if done > 0 {
            format!("after batch {done}/{}", track.batches_total.load(Ordering::SeqCst))
        } else {
            "before the first batch".to_string()
        };
        // the first Stop lets the running requests finish (graceful); a second one cancels them
        let context = glossary_history::stop_context(&run_name, &where_, !cancel.is_cancelled());
        let now = glossary.list(&book.id).unwrap_or_default();
        let before: Vec<glossary_history::SnapshotEntry> = start.iter().map(Into::into).collect();
        let after: Vec<glossary_history::SnapshotEntry> = now.iter().map(Into::into).collect();
        glossary_history::record_pass(&gpath, &PassInfo::stop(stop_op, context), &before, &after, config);
    }
    after_glossary_extraction(config, glossary, bus, job_id, book, result.is_ok() && !stopped, stopped);
    sync_unified_glossary(config, glossary, bus, job_id, book, "end");
    result
}

/// The cross-novel unified glossary's start / end hook for this book (`unified_glossary.sync_phase`).
pub fn sync_unified_glossary(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    stage: &str,
) {
    let mut log = |text: String| {
        bus.log_stage(job_id, &book.id, "glossary", "info", "unified_glossary", text, None);
    };
    glossarion_core::unified_glossary::sync_phase(config, glossary, &book.id, stage, &mut log);
}

/// `backup_extracted_glossary` and `_mirror_glossary_outputs_to_backup` at the end of an extraction.
pub fn after_glossary_extraction(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    complete: bool,
    stopped: bool,
) {
    use glossarion_core::glossary_files as gf;
    let out_dir = Path::new(&book.output_folder);
    let gpath = out_dir.join("glossary.csv");
    let terms = glossary.list(&book.id).unwrap_or_default();
    if !terms.is_empty() && config.get_bool_any(&["glossary_auto_backup"], true) {
        let data = gf::entries_data(&terms);
        if gf::newest_backup_with_same_data(&gpath, &data).is_none() {
            let op = gf::extraction_backup_operation(complete, stopped);
            if let Ok(gf::BackupOutcome::Written(path, _)) =
                gf::create_glossary_backup(config, &gpath, &data, op)
            {
                bus.log_stage(
                    job_id,
                    &book.id,
                    "glossary",
                    "info",
                    "glossary_backup",
                    format!(
                        "💾 Glossary backup ({}): {}",
                        gf::backup_operation_label(op),
                        path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                    ),
                    None,
                );
            }
        }
    }
    let files: Vec<std::path::PathBuf> = ["glossary.csv", "glossary.json"]
        .iter()
        .map(|n| out_dir.join(n))
        .collect();
    let copied = gf::mirror_to_output_backup(config, out_dir, &files);
    if !copied.is_empty() {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_backup",
            format!(
                "💾 Saved glossary backup in output: {}",
                gf::output_backup_dir(out_dir).display()
            ),
            None,
        );
    }
}

#[allow(clippy::too_many_arguments)]
async fn extraction_passes<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapters: &[ChapterProgress],
    mode: &str,
    system_prompt_override: Option<&str>,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    on_progress: F,
    origin: ExtractionOrigin,
    track: &RunTrack,
) -> Result<ExtractionSummary>
where
    F: FnMut(usize, usize),
{
    let mode_lc = mode.trim().to_ascii_lowercase();
    // "Add minimal glossary pass": Balanced / Full run the Minimal extractor first; its entries
    // merge into the same glossary. Its chapter progress is kept apart (`minimal_pass:` keys) so
    // the main pass still extracts every chapter.
    if matches!(mode_lc.as_str(), "balanced" | "full")
        && config.get_bool_any(&["glossary_add_minimal_pass"], false)
        && !cancel.is_cancelled()
        && !soft_stop.load(Ordering::SeqCst)
    {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_minimal_pass",
            "➕ Add minimal glossary pass: running the Minimal extractor first".to_string(),
            None,
        );
        extraction_pass(
            config,
            glossary,
            providers,
            bus,
            job_id,
            book,
            chapters,
            "minimal",
            MINIMAL_PASS_KEY_PREFIX,
            None,
            cancel,
            soft_stop,
            |_, _| {},
            origin,
            track,
        )
        .await?;
    }
    extraction_pass(
        config, glossary, providers, bus, job_id, book, chapters, mode, "",
        system_prompt_override, cancel, soft_stop, on_progress, origin, track,
    )
    .await
}

/// Chapter progress keys of the "Add minimal glossary pass" pre-pass.
pub const MINIMAL_PASS_KEY_PREFIX: &str = "minimal_pass:";

#[allow(clippy::too_many_arguments)]
async fn extraction_pass<F>(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    chapters: &[ChapterProgress],
    mode: &str,
    key_prefix: &str,
    system_prompt_override: Option<&str>,
    cancel: &CancellationToken,
    soft_stop: &AtomicBool,
    mut on_progress: F,
    origin: ExtractionOrigin,
    track: &RunTrack,
) -> Result<ExtractionSummary>
where
    F: FnMut(usize, usize),
{
    let progress_key = |key: &str| format!("{key_prefix}{key}");
    // The diff history's names for this pass: the "Add minimal glossary pass" pre-pass is its own source.
    let is_minimal_prepass = key_prefix == MINIMAL_PASS_KEY_PREFIX;
    let (dedup_op, stop_op, run_name) = if is_minimal_prepass {
        ("dedup_minimal", "stop_minimal", "Minimal glossary pass".to_string())
    } else {
        (origin.dedup_operation(), origin.stop_operation(), origin.run_name(mode))
    };
    if let Ok(mut r) = track.run.lock() {
        *r = (stop_op, run_name.clone());
    }
    let history_source = run_name.as_str();
    track.batches_done.store(0, Ordering::SeqCst);
    track.batches_total.store(0, Ordering::SeqCst);
    let mode_lc = mode.trim().to_ascii_lowercase();
    let model_spec = config
        .get_str_any(&["glossary_model", "model"])
        .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
    let g_provider_id = {
        let reg = providers.lock().unwrap();
        reg.resolve_model(&model_spec).0.id.clone()
    };
    let g_model_id = {
        let reg = providers.lock().unwrap();
        reg.resolve_model(&model_spec).1
    };
    let (g_reasoning_effort, g_thinking_budget) = if config
        .get_bool_any(&["disable_glossary_thinking", "glossary_disable_thinking"], false)
    {
        (None, None)
    } else {
        resolve_thinking_params(config, &g_provider_id, &g_model_id)
    };
    let rotators = build_context_rotators(
        config,
        providers,
        KeyContext::GlossaryExtraction,
        &model_spec,
    );
    let g_temp = config
        .get_f64_any(
            // "temperature": the Glossary Progress refinement fallback of Glossarion.
            &["manual_glossary_temperature", "glossary_temperature", "temperature"],
            0.3,
        )
        .clamp(0.0, 2.0) as f32;
    let g_output_limit = glossary_output_limit_for_model(config, &g_model_id);
    let g_max_tokens = g_output_limit.clamp(1, u32::MAX as i64) as u32;
    let target_lang = crate::glossary_settings::glossary_target_language(config);
    let skip_title_header_only = crate::glossary_settings::skip_title_header_only(config);
    let is_minimal = mode_lc == "minimal";

    // 0 means ALL chapters (matching Legacy); user can optionally cap via `glossary_extract_chapters`
    let max_chapters_cfg = config.get_u64_any(&["glossary_extract_chapters"], 0) as usize;
    let merge_count = if mode_lc == "balanced" {
        config
            .get_u64_any(&["glossary_request_merge_count"], 10)
            .clamp(1, 20) as usize
    } else if mode_lc == "minimal" {
        config
            .get_u64_any(&["glossary_request_merge_count"], 10)
            .clamp(1, 30) as usize
    } else {
        // Full: one chapter per request unless "Glossary Request Merging" is on
        crate::glossary_settings::full_mode_merge_count(config)
    };
    // "Dynamic request splitting" (`glossary_enable_chapter_split`, default on): a request larger
    // than the extraction input budget is split; off, each merged group is sent whole.
    let chapter_split = config.get_bool_any(&["glossary_enable_chapter_split"], true);
    let chunk_token_budget = glossary_input_budget_for_limit(config, g_output_limit);
    // Minimal mode's "Chapter Split Threshold": split at this many characters (0 = by tokens).
    let minimal_split_chars = if mode_lc == "minimal" {
        config.get_u64_any(&["glossary_chapter_split_threshold"], 0) as usize
    } else {
        0
    };
    // "Disable Glossary History" (default on): no earlier extraction results are sent as
    // conversation memory. Off, they are sent when contextual translation is on.
    let send_history = !config.get_bool_any(&["disable_glossary_history"], true)
        && config.get_bool_any(&["contextual"], false);
    // "Manual Context Limit": the earlier exchanges remembered (rolling window), in
    // `{book}_glossary_history.json` beside the glossary.
    let ctx_limit = crate::glossary_sizing::context_limit(config);
    let history_file =
        crate::glossary_sizing::history_path(Path::new(&book.output_folder), &book.source_path);
    let mut history = if send_history {
        crate::glossary_sizing::load_history(&history_file)
    } else {
        Vec::new()
    };
    let glossary_csv = Path::new(&book.output_folder).join("glossary.csv");

    let active_gprof = profiles::list_glossary_profiles(config).ok();
    let target_bucket_key = if mode_lc == "minimal" {
        "minimal"
    } else {
        "balanced_full"
    };
    let resolved_gprof: Option<(String, String)> = active_gprof.as_ref().and_then(|p| {
        if let Some(b) = p.buckets.get(target_bucket_key) {
            let prompt = b
                .items
                .iter()
                .find(|i| i.name == b.active)
                .map(|i| i.content.clone())
                .unwrap_or_else(|| p.prompt.clone());
            Some((format!("{} ({target_bucket_key})", b.active), prompt))
        } else {
            Some((format!("{} ({})", p.active, p.active_bucket), p.prompt.clone()))
        }
    });
    let profile_label = resolved_gprof
        .as_ref()
        .map(|(lbl, _)| lbl.clone())
        .unwrap_or_else(|| "Default".into());
    // The active profile's prompt (PySide6's default when empty), its placeholders filled as PySide6's
    // builders fill them; {marker} is filled for each request.
    let g_template = resolved_gprof
        .map(|(_, pr)| pr.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| profiles::default_glossary_prompt(target_bucket_key).to_string());
    let g_template = if target_bucket_key == "minimal" {
        crate::glossary_settings::fill_minimal_limits(&g_template, config)
    } else {
        g_template
    };
    let g_template = match system_prompt_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(over) => over.to_string(),
        None => g_template,
    };
    let g_system_prompt = glossarion_core::glossary_prompt::build_extraction_prompt(
        &g_template,
        target_bucket_key,
        &prompt_settings_for(config, &target_lang),
    );

    let batch_enabled =
        config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let concurrency = if batch_enabled {
        config
            .get_u64_any(&["glossary_batch_size", "batch_size"], 5)
            .clamp(1, 32) as usize
    } else {
        1
    };

    let already_done: HashSet<String> = glossary
        .completed_extraction_keys(&book.id)
        .unwrap_or_default();

    let mut target_chapters: Vec<&ChapterProgress> = chapters.iter().collect();
    let mut spine: Vec<(String, bool)> = Vec::new();
    // An EPUB's special files are left out (`extract_glossary_from_epub`), decided over the book's
    // whole reading order so "Never Consider in Between Files as Special" sees its real boundaries.
    if book.source_path.to_ascii_lowercase().ends_with(".epub") {
        let mut reading_order: Vec<String> = glossarion_core::epub::inspect_epub(Path::new(&book.source_path))
            .map(|m| m.spine.into_iter().map(|s| s.full_path).collect())
            .unwrap_or_default();
        if reading_order.is_empty() {
            let mut ordered: Vec<&ChapterProgress> = chapters.iter().collect();
            ordered.sort_by_key(|c| c.spine_index);
            reading_order = ordered.iter().map(|c| c.source_href.clone()).collect();
        }
        let flags = crate::chapter_rules::glossary_special_file_flags(config, &reading_order);
        spine = reading_order.into_iter().zip(flags).collect();
        let special: HashSet<&str> =
            spine.iter().filter(|(_, special)| *special).map(|(name, _)| name.as_str()).collect();
        let before = target_chapters.len();
        target_chapters.retain(|c| !special.contains(c.source_href.as_str()));
        let skipped = before - target_chapters.len();
        if skipped > 0 {
            bus.log_stage(
                job_id,
                &book.id,
                "glossary",
                "info",
                "glossary_special_files",
                format!("⏭️ Skipped {skipped} special file(s) (enable 'Translate Special Files' to include them)"),
                None,
            );
        }
    }
    if max_chapters_cfg > 0 && target_chapters.len() > max_chapters_cfg {
        target_chapters.truncate(max_chapters_cfg);
    }
    let places = chapter_places(config.get_bool_any(&["use_spine_order"], false), &target_chapters, &spine);
    let pending_chapters: Vec<&ChapterProgress> = target_chapters
        .iter()
        .copied()
        .filter(|ch| !already_done.contains(&progress_key(&ch.key)))
        .collect();

    let total_selected = target_chapters.len();
    let mut processed = total_selected.saturating_sub(pending_chapters.len());
    let mut total_added = 0usize;
    let mut total_merged = 0usize;

    on_progress(processed, total_selected);

    bus.log_stage(
        job_id,
        &book.id,
        "glossary",
        "info",
        "glossary_start",
        format!(
            "📚 Starting Glossary Extraction (mode={mode_lc}, profile={profile_label}, pool={}, model={model_spec}, temp={g_temp:.2}, max_tok={g_max_tokens}, merge={merge_count} ch/req, batch={concurrency} parallel reqs, pending={}/{total_selected}, resumed={})",
            rotators.primary_pool_name,
            pending_chapters.len(),
            processed,
        ),
        None,
    );
    // PySide6's start log (text_jobs): the "Format" line with the manual custom fields
    // (`manual_custom_fields`).
    let mut format_parts: Vec<String> = ["type", "raw_name", "translated_name", "gender"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    format_parts.extend(glossarion_core::glossary_prompt::string_list(
        config.get("manual_custom_fields").ok().flatten(),
    ));
    bus.log_stage(
        job_id,
        &book.id,
        "glossary",
        "info",
        "glossary_format",
        format!("   Format: Simple ({})", format_parts.join(", ")),
        None,
    );

    if pending_chapters.is_empty() {
        let existing_total = glossary.list(&book.id).map(|v| v.len()).unwrap_or(0);
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_done",
            format!("✅ Glossary extraction already 100% complete ({existing_total} terms)."),
            None,
        );
        on_progress(total_selected, total_selected);
        return Ok(ExtractionSummary {
            chapters_processed: total_selected,
            chapters_total: total_selected,
            terms_added: 0,
            terms_merged: 0,
            total_terms: existing_total,
        });
    }

    let source_epub = Path::new(&book.source_path);
    // Minimal mode with "Smart Filtering" on: the pending chapters' text is joined and filtered
    // once (GlossaryManager._filter_text_for_glossary), and the filtered text is sent in
    // request-sized pieces; each piece is a group of all those chapters.
    let use_smart_filter = is_minimal && crate::glossary_smart_filter::smart_filter_enabled(config);
    let mut filtered_texts: Vec<(&ChapterProgress, String)> = Vec::new();
    let merged_groups: Vec<(usize, Vec<&ChapterProgress>, Option<String>)> = if use_smart_filter {
        let mut kept: Vec<&ChapterProgress> = Vec::new();
        for ch in &pending_chapters {
            let html = glossary_source_html(config, book, source_epub, ch);
            let plain = strip_html_to_text(&html);
            if plain.trim().is_empty()
                || (skip_title_header_only && crate::glossary_settings::is_title_header_only(&html))
            {
                let _ = glossary.mark_chapter_extracted(
                    &book.id,
                    &progress_key(&ch.key),
                    "completed",
                    &model_spec,
                    "",
                    0,
                    &[],
                );
                processed += 1;
                continue;
            }
            kept.push(*ch);
            filtered_texts.push((*ch, plain));
        }
        let all_text = filtered_texts
            .iter()
            .map(|(_, t)| t.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let opts = crate::glossary_smart_filter::FilterOptions::from_config(config);
        let filtered = crate::glossary_smart_filter::filter_text_for_glossary(&all_text, &opts);
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_smart_filter",
            format!(
                "📑 Smart filter: {} → {} chars, {} sentences, {} terms (min frequency {}, max sentences {})",
                all_text.chars().count(),
                filtered.text.chars().count(),
                filtered.sentences,
                filtered.frequent_terms.len(),
                opts.min_frequency,
                opts.max_sentences,
            ),
            None,
        );
        if filtered.text.trim().is_empty() {
            Vec::new()
        } else {
            filtered_text_chunks(&filtered.text, chapter_split, minimal_split_chars, chunk_token_budget)
                .into_iter()
                .enumerate()
                .map(|(idx, text)| (idx, kept.clone(), Some(text)))
                .collect()
        }
    } else {
        pending_chapters
            .chunks(merge_count)
            .enumerate()
            .map(|(idx, slice)| (idx, slice.to_vec(), None))
            .collect()
    };
    let filtered_texts = &filtered_texts;
    let glossary_csv = &glossary_csv;
    let filtered_failed = AtomicBool::new(false);
    let total_batches = merged_groups.len();
    let total_waves = total_batches.div_ceil(concurrency);
    track.batches_total.store(total_waves, Ordering::SeqCst);
    let request_mode = if concurrency > 1 && total_batches > 1 { "parallel" } else { "sequential" };
    // The rows stored from here on are this run's: each request's entries are stored as they come and
    // deduplicated with the whole glossary after every batch (Minimal: once, at the end).
    let run_start = glossary.last_id(&book.id)?;
    let mut failed: Option<anyhow::Error> = None;
    // `counted`: the new entries reported so far, for the glossary event.
    let deduplicate = |order: RowOrder, since: i64, counted: usize, chapter: Option<i64>, context: Option<String>| {
        let info = context.map(|c| PassInfo::dedup(dedup_op, format!("{history_source} – {c}")));
        // Minimal's passes know no gender tracker; "Skip frequency check" leaves the duplicates of a
        // single request
        let options = MergeOptions {
            order,
            new_since: Some(since),
            without_tracker: is_minimal && order != RowOrder::File,
            only_replace: order == RowOrder::NewFirst
                && total_batches == 1
                && config.get_bool_any(&["glossary_skip_frequency_check"], false),
            ..Default::default()
        };
        let report = merge_and_record(glossary, glossary_csv, &book.id, &[], options, info.as_ref(), chapter)?;
        // Minimal's own passes save the glossary as it is, without its trackers
        let folder = Path::new(&book.output_folder);
        let saved = match order {
            RowOrder::Run | RowOrder::File => glossary.export_book_files(&book.id, folder),
            _ => glossary.write_book_files(&book.id, folder),
        };
        let total = saved.map(|(n, _, _)| n).unwrap_or(report.after.len());
        if report.removed > 0 {
            let added = if since == run_start { report.added.saturating_sub(counted) } else { report.added };
            bus.emit_glossary_updated(job_id, &book.id, added, report.merged, total, Vec::new());
        }
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_dedup",
            format!("🔀 [Glossary] Deduplicated: {} → {total} entries", report.before.len() + report.replaced.len()),
            None,
        );
        Ok::<MergeReport, anyhow::Error>(report)
    };
    // Minimal's relations, recorded together at the end of the run.
    let minimal_relations: Mutex<Vec<RelationRow>> = Mutex::new(Vec::new());
    let minimal_tracking = is_minimal && crate::glossary_settings::prompt_settings(config).minimal_tracking();
    // One request's entries: stored, then recorded by the trackers at the request's chapters. Each
    // Minimal request is a version of its own in the diff history, and its genders are not tracked.
    // Returns how many entries it gave.
    let record_chunk = |batch: usize, part: usize, parts: usize, tag: &str, answer: &str, chapters: &[(&ChapterPlace, &str)]| -> usize {
        let before = (is_minimal && !is_minimal_prepass && glossary_history::is_enabled(config))
            .then(|| glossary.list(&book.id).unwrap_or_default());
        let Harvest { parsed: ParsedGlossaryResponse { terms, .. }, relations, .. } =
            harvest_request(glossary, bus, job_id, book, tag, answer, is_minimal);
        if let Some(before) = before {
            let info = PassInfo::dedup(dedup_op, "").batch_chunk(batch + 1, total_batches, part + 1, parts);
            let context = format!("{history_source} – chunk {} ({} entries, {request_mode} requests)", info.chunk, terms.len());
            let after = glossary.list(&book.id).unwrap_or_default();
            glossary_history::record_dedup(glossary_csv, &PassInfo { context, ..info }, &before, &after, config);
        }
        if !is_minimal {
            record_relation_rows(config, bus, job_id, book, &relations, chapters);
            record_gender_observations(config, glossary_csv, &book.source_path, &terms, chapters);
        } else if minimal_tracking {
            if let Ok(mut all) = minimal_relations.lock() {
                all.extend(relations);
            }
        }
        terms.len()
    };
    let max_retries = config.get_u64_any(&["max_retries"], 7).clamp(1, 8) as usize;

    let processed_atomic = std::sync::atomic::AtomicUsize::new(processed);
    let progress_cb = Mutex::new(&mut on_progress);

    for (wave_idx, wave) in merged_groups.chunks(concurrency).enumerate() {
        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            let cur_done = processed_atomic.load(Ordering::SeqCst);
            bus.log_stage(
                job_id,
                &book.id,
                "glossary",
                "warn",
                "glossary_stopped",
                format!(
                    "🛑 Glossary extraction stopped cleanly at {cur_done}/{total_selected} chapters (all extracted terms saved)."
                ),
                None,
            );
            break;
        }

        let wave_start = glossary.last_id(&book.id)?;
        let wave_prompt = g_system_prompt.clone();
        // The context history as it stands at the start of the wave (trim_context_history): the
        // earlier answers, sent as assistant memory, never inside the system prompt.
        let context_msgs: Vec<ChatMessage> = if send_history {
            crate::glossary_sizing::context_messages(&history, ctx_limit, &model_spec)
        } else {
            Vec::new()
        };

        let wave_futures = wave.iter().map(|(b_idx, batch, prebuilt)| {
            let b_idx = *b_idx;
            let batch = batch.clone();
            let prebuilt = prebuilt.clone();
            let wave_prompt = wave_prompt.clone();
            let context_msgs = context_msgs.clone();
            let record_chunk = &record_chunk;
            let filtered_failed = &filtered_failed;
            let places = &places;
            let model_spec = model_spec.clone();
            let g_reasoning_effort = g_reasoning_effort.clone();
            let processed_ref = &processed_atomic;
            let progress_cb_ref = &progress_cb;
            let rotators_ref = &rotators;

            async move {
                if cancel.is_cancelled() {
                    return Ok::<Vec<(String, String)>, anyhow::Error>(Vec::new());
                }

                // The exchanges (sent text, answer) this group adds to the context history.
                let mut exchanges: Vec<(String, String)> = Vec::new();
                if let Some(text) = prebuilt {
                    // A piece of Minimal mode's filtered text: one request; the chapters are marked
                    // when every piece is done.
                    let tag = if total_batches > 1 {
                        format!("Filtered text part {}/{total_batches}", b_idx + 1)
                    } else {
                        "Filtered text".to_string()
                    };
                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: profiles::fill_glossary_request_placeholders(&wave_prompt, &text),
                        messages: context_msgs
                            .iter()
                            .cloned()
                            .chain(std::iter::once(ChatMessage { role: "user".into(), content: text.clone() }))
                            .collect(),
                        temperature: Some(g_temp),
                        max_tokens: Some(g_max_tokens),
                        reasoning_effort: g_reasoning_effort.clone(),
                        thinking_budget: g_thinking_budget,
                        ..Default::default()
                    };
                    let res = match dispatch_completion(DispatchContext {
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
                        stage: "glossary",
                        tag: &tag,
                        chapter_key: &batch[0].key,
                        allow_streaming: false,
                        check_refusals: true,
                        retry_truncated: false,
                    })
                    .await
                    {
                        Ok(r) => r,
                        Err(e) => {
                            if cancel.is_cancelled() {
                                return Err(e);
                            }
                            filtered_failed.store(true, Ordering::SeqCst);
                            let err_s = e.to_string();
                            for ch in &batch {
                                let _ = glossary.mark_chapter_extracted(
                                    &book.id,
                                    &progress_key(&ch.key),
                                    "failed",
                                    &model_spec,
                                    "",
                                    0,
                                    std::slice::from_ref(&err_s),
                                );
                            }
                            bus.log_stage(
                                job_id,
                                &book.id,
                                "glossary",
                                "error",
                                "glossary_batch_failed",
                                format!("❌ [Glossary {tag}] Failed after retries ({err_s}) — marked chapters failed so re-running Extract Glossary retries them."),
                                None,
                            );
                            return Ok(exchanges);
                        }
                    };
                    record_chunk(b_idx, 0, 1, &tag, &res.response.text, &[]);
                    exchanges.push((text, res.response.text.clone()));
                    return Ok(exchanges);
                }

                // Build full text for this merged group (chunked properly if huge, never truncated!)
                let mut combined_html = String::new();
                let mut chapter_plain: Vec<(&ChapterPlace, String)> = Vec::new();
                for ch in &batch {
                    let html = glossary_source_html(config, book, source_epub, ch);
                    let plain = strip_html_to_text(&html);
                    // "Skip title/header-only chapters": no request for a chapter whose only text is
                    // its <title> / headings
                    if plain.trim().is_empty()
                        || (skip_title_header_only
                            && crate::glossary_settings::is_title_header_only(&html))
                    {
                        let _ = glossary.mark_chapter_extracted(
                            &book.id,
                            &progress_key(&ch.key),
                            "completed",
                            &model_spec,
                            "",
                            0,
                            &[],
                        );
                        continue;
                    }
                    if !combined_html.is_empty() {
                        combined_html.push_str("\n\n---\n\n");
                    }
                    combined_html.push_str(&format!("<p>[{}]</p>\n{}", ch.title, html));
                    chapter_plain.push((&places[&ch.key], plain));
                }
                let chapter_texts: Vec<(&ChapterPlace, &str)> =
                    chapter_plain.iter().map(|(place, text)| (*place, text.as_str())).collect();

                if combined_html.trim().is_empty() {
                    let done_now = processed_ref.fetch_add(batch.len(), Ordering::SeqCst) + batch.len();
                    if let Ok(mut cb) = progress_cb_ref.lock() {
                        (*cb)(done_now, total_selected);
                    }
                    return Ok(exchanges);
                }

                let chunks = extraction_chunks(
                    &combined_html,
                    chapter_split,
                    minimal_split_chars,
                    chunk_token_budget,
                );
                let batch_tag = if batch.len() == 1 {
                    batch[0].title.clone()
                } else {
                    format!("Batch {}/{total_batches} ({} ch)", b_idx + 1, batch.len())
                };

                let mut batch_added = 0usize;
                let mut batch_key_used = String::new();
                let mut batch_model_used = model_spec.clone();

                for (c_idx, chunk_html) in chunks.iter().enumerate() {
                    if cancel.is_cancelled() {
                        break;
                    }
                    let plain_chunk = strip_html_to_text(chunk_html);
                    if plain_chunk.trim().is_empty() {
                        continue;
                    }

                    let tag = if chunks.len() > 1 {
                        format!("{batch_tag} part {}/{}", c_idx + 1, chunks.len())
                    } else {
                        batch_tag.clone()
                    };

                    let req = CompletionRequest {
                        model: model_spec.clone(),
                        system_prompt: profiles::fill_glossary_request_placeholders(
                            &wave_prompt,
                            &plain_chunk,
                        ),
                        messages: context_msgs
                            .iter()
                            .cloned()
                            .chain(std::iter::once(ChatMessage {
                                role: "user".into(),
                                content: plain_chunk.clone(),
                            }))
                            .collect(),
                        temperature: Some(g_temp),
                        max_tokens: Some(g_max_tokens),
                        reasoning_effort: g_reasoning_effort.clone(),
                        thinking_budget: g_thinking_budget,
                        ..Default::default()
                    };

                    let res = match dispatch_completion(DispatchContext {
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
                        stage: "glossary",
                        tag: &tag,
                        chapter_key: &batch[0].key,
                        allow_streaming: false,
                        check_refusals: true,
                        retry_truncated: false,
                    })
                    .await
                    {
                        Ok(r) => r,
                        Err(e) => {
                            if cancel.is_cancelled() {
                                return Err(e);
                            }
                            let err_s = e.to_string();
                            for ch in &batch {
                                let _ = glossary.mark_chapter_extracted(
                                    &book.id,
                                    &progress_key(&ch.key),
                                    "failed",
                                    &model_spec,
                                    "",
                                    0,
                                    std::slice::from_ref(&err_s),
                                );
                            }
                            bus.log_stage(
                                job_id,
                                &book.id,
                                "glossary",
                                "error",
                                "glossary_batch_failed",
                                format!("❌ [Glossary {tag}] Failed after retries ({err_s}) — marked chapters failed so re-running Extract Glossary retries them."),
                                None,
                            );
                            return Ok(exchanges);
                        }
                    };

                    batch_key_used = res.key_label.clone();
                    batch_model_used = served_model_spec(
                        &res.response.model,
                        if res.model_id.contains('/') || res.provider_id.is_empty() {
                            res.model_id.clone()
                        } else {
                            format!("{}/{}", res.provider_id, res.model_id)
                        },
                    );

                    batch_added += record_chunk(b_idx, c_idx, chunks.len(), &tag, &res.response.text, &chapter_texts);
                    exchanges.push((plain_chunk, res.response.text.clone()));
                }

                if !cancel.is_cancelled() {
                    for ch in &batch {
                        let _ = glossary.mark_chapter_extracted(
                            &book.id,
                            &progress_key(&ch.key),
                            "completed",
                            &batch_model_used,
                            &batch_key_used,
                            batch_added,
                            &[],
                        );
                    }
                    let done_now = processed_ref.fetch_add(batch.len(), Ordering::SeqCst) + batch.len();
                    if let Ok(mut cb) = progress_cb_ref.lock() {
                        (*cb)(done_now, total_selected);
                    }
                }
                Ok(exchanges)
            }
        });

        let results = futures::future::join_all(wave_futures).await;
        if !cancel.is_cancelled() {
            track.batches_done.fetch_add(1, Ordering::SeqCst);
        }
        if !is_minimal && glossary.last_id(&book.id)? > wave_start {
            let (n, chapters) = (wave_idx + 1, wave.iter().map(|(_, group, _)| group.len()).sum::<usize>());
            let chapter = (chapters == 1).then(|| places[&wave[0].1[0].key].num);
            let unit = if chapters == 1 { "chapter" } else { "chapters" };
            let context = if cancel.is_cancelled() {
                format!("stopped during batch {n}/{total_waves} dedup")
            } else if concurrency > 1 {
                format!("batch {n}/{total_waves} dedup ({chapters} {unit}, parallel requests)")
            } else if let Some(chapter) = chapter {
                format!("chapter {chapter} dedup (sequential)")
            } else {
                format!("batch {n}/{total_waves} dedup ({chapters} {unit}, sequential requests)")
            };
            // one request at a time: the glossary keeps the order the entries came in, as PySide6's list
            let since = if concurrency > 1 { wave_start } else { run_start };
            let chapter = chapter.filter(|_| concurrency == 1);
            let report = deduplicate(RowOrder::Run, since, total_added, chapter, Some(context))?;
            // a pass over the whole run counts the entries of the batches before it again
            total_added = if since == run_start { report.added } else { total_added + report.added };
            total_merged += report.merged;
        }
        let mut history_changed = false;
        for r in results {
            let exchanges = match r {
                Ok(exchanges) => exchanges,
                Err(e) => {
                    failed.get_or_insert(e);
                    continue;
                }
            };
            // in request order, after the wave (HistoryManager.append_to_history)
            if send_history {
                for (user, assistant) in exchanges {
                    crate::glossary_sizing::append_exchange(&mut history, &user, &assistant, ctx_limit);
                    history_changed = true;
                }
            }
        }
        if history_changed {
            if let Err(e) = crate::glossary_sizing::save_history(&history_file, &history) {
                tracing::warn!("could not save the glossary history: {e}");
            }
        }
        if failed.is_some() {
            break;
        }
    }

    // Minimal mode's "Filter mode" (`glossary_filter_mode`) on the final glossary: before the
    // deduplication of several requests, after that of one.
    let apply_filter_mode = || {
        let filter_mode = config.get_str("glossary_filter_mode").unwrap_or_else(|| "all".into());
        let all_terms = glossary.list(&book.id).unwrap_or_default();
        let drop: Vec<i64> = all_terms
            .iter()
            .filter(|t| !minimal_filter_keeps(&filter_mode, &t.category, &t.source))
            .map(|t| t.id)
            .collect();
        if drop.is_empty() {
            return;
        }
        let _ = glossary.delete_many(&drop);
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_filter_mode",
            format!("📑 Filter '{filter_mode}': {} entries kept from {}", all_terms.len() - drop.len(), all_terms.len()),
            None,
        );
    };
    let run_ended = failed.is_none();
    if is_minimal && run_ended && total_batches > 1 {
        apply_filter_mode();
    }
    if is_minimal && glossary.last_id(&book.id)? > run_start {
        let report = if is_minimal_prepass {
            // the pass's own entries first, then both glossaries
            let pass = deduplicate(RowOrder::NewOnly, run_start, 0, None, None)?;
            total_merged += pass.merged;
            let existing = glossary.list(&book.id)?.len() - pass.after.len();
            let context = format!("merge dedup ({} pass entries into {existing} existing)", pass.after.len());
            deduplicate(RowOrder::File, run_start, pass.added, None, Some(context))?
        } else {
            let context = match total_batches {
                1 => "dedup (single request)".to_string(),
                n => format!("final dedup after {n} chunks ({request_mode} requests)"),
            };
            let chapter = pending_chapters.as_slice();
            let chapter = if let [only] = chapter { Some(places[&only.key].num) } else { None };
            deduplicate(RowOrder::NewFirst, run_start, 0, chapter, Some(context))?
        };
        total_added = report.added;
        total_merged += report.merged;
    }
    if is_minimal && run_ended && total_batches <= 1 {
        apply_filter_mode();
    }
    if let Some(e) = failed {
        return Err(e);
    }

    // The filtered Minimal text is done: its chapters are extracted unless a piece failed.
    if use_smart_filter && !cancel.is_cancelled() && !filtered_failed.load(Ordering::SeqCst) {
        let done: Vec<&ChapterProgress> = filtered_texts.iter().map(|(ch, _)| *ch).collect();
        for ch in &done {
            let _ = glossary.mark_chapter_extracted(
                &book.id,
                &progress_key(&ch.key),
                "completed",
                &model_spec,
                "",
                total_added,
                &[],
            );
        }
        let done_now = processed_atomic.fetch_add(done.len(), Ordering::SeqCst) + done.len();
        if let Ok(mut cb) = progress_cb.lock() {
            (*cb)(done_now, total_selected);
        }
    }

    let relations = minimal_relations.into_inner().unwrap_or_default();
    if !relations.is_empty() {
        // Minimal's requests carry no chapter: each relation is filed under the first chapter of the
        // book that shows it
        let numbers = crate::runner::book_chapter_numbers(config, book, chapters);
        let units: Vec<(ChapterPlace, String)> = target_chapters
            .iter()
            .map(|ch| {
                let place = places[&ch.key].clone();
                let num = if is_minimal_prepass { place.num } else { numbers.actual(ch) };
                (ChapterPlace { num, ..place }, strip_html_to_text(&glossary_source_html(config, book, source_epub, ch)))
            })
            .collect();
        let units: Vec<(&ChapterPlace, &str)> = units.iter().map(|(place, text)| (place, text.as_str())).collect();
        record_relation_rows(config, bus, job_id, book, &relations, &units);
    }

    processed = processed_atomic.load(Ordering::SeqCst);

    // `include_book_title_glossary`: the book title row is added while the glossary is generated
    if crate::tsettings::Settings::new(config).boolean("include_book_title_glossary", false) {
        if let Ok(true) = ensure_book_title_term(glossary, book) {
            bus.log_stage(job_id, &book.id, "glossary", "info", "glossary_book_title",
                "📑 Added the book title to the glossary", None);
        }
    }

    let folder = Path::new(&book.output_folder);
    let saved = if is_minimal && !is_minimal_prepass {
        glossary.write_book_files(&book.id, folder)
    } else {
        glossary.export_book_files(&book.id, folder)
    };
    let final_total = saved
        .map(|(n, _, _)| n)
        .unwrap_or_else(|_| glossary.list(&book.id).map(|v| v.len()).unwrap_or(0));

    if let Ok(all_terms) = glossary.list(&book.id) {
        // the "Add minimal glossary pass" pre-pass's file version has its own name
        let operation = if is_minimal_prepass { "minimal_pass" } else { "extraction" };
        let _ = glossary_history::record(&book_glossary_csv(book), operation, &all_terms, config, false, "");
    }

    bus.log_stage(
        job_id,
        &book.id,
        "glossary",
        "info",
        "glossary_done",
        format!(
            "✅ Glossary extraction finished: {processed}/{total_selected} chapters processed, +{total_added} added, {total_merged} merged ({final_total} total terms exported to glossary.csv & glossary.json)."
        ),
        None,
    );

    Ok(ExtractionSummary {
        chapters_processed: processed,
        chapters_total: total_selected,
        terms_added: total_added,
        terms_merged: total_merged,
        total_terms: final_total,
    })
}

const DEFAULT_REFINEMENT_SYSTEM_PROMPT: &str = "\
You are refining an already extracted translation glossary.

Your job is cleanup, not broad re-extraction. Preserve useful entries and return only the refined glossary entries for the provided entry type or entry types.

Glossary schema:
{fields}

Active refinement entry types:
{entries}

Critical refinement rules:
- Keep the existing glossary schema and fields. Return refined glossary CSV data rows only, using the columns and delimiter shown in the glossary schema above. Do not include a header row.
- Keep the exact same column order, do not rearrange it.
- Remove duplicate entries, near-duplicates, and entries that only differ by trivial spacing, casing, honorifics, or punctuation.
- Remove generic or unnecessary entries that are not useful for translation consistency.
- {surname_tracking_instruction}
- Reject useless entries where raw_name and translated_name are essentially the same word or duplicate text.
- Do not invent entries, translations, genders, descriptions, aliases, or facts that are not present in the provided glossary content.
- In the description column, fix pronouns that contradict a character's gender column and translate the same name or term the same way everywhere.
- {relations_linking_instruction}
- If two entries conflict, keep the more specific and translation-useful one.
- Keep active custom entry types separate; do not move entries into another type unless the current entry type is plainly wrong.

Return only the refined glossary content. Do not include markdown, explanations, comments, or surrounding prose.";

/// Expand `{surname_tracking_instruction}` (and `{{...}}`) in a Glossary Refinement prompt
/// (`_apply_surname_tracking_placeholder`): PySide6's text, or the user's ("Edit placeholder text"),
/// while its conditions hold (built in: an enabled Surnames entry type exists).
#[cfg(test)]
fn apply_surname_tracking_placeholder(prompt: &str, config: &ConfigStore) -> String {
    glossarion_core::glossary_prompt::apply_surname_tracking_placeholder(
        prompt,
        &crate::glossary_settings::prompt_settings(config),
    )
}

/// The refinement prompt placeholders `_render_prompt_placeholders` expands from the settings:
/// `{surname_tracking_instruction}`, then `{relations_linking_instruction}`
/// (`_apply_relations_linking_placeholder`: the stored or built-in text with `{field}` = the
/// relations column while the Relations Tracker is on; its line is removed otherwise).
fn apply_refinement_rule_placeholders(prompt: &str, config: &ConfigStore) -> String {
    let settings = crate::glossary_settings::prompt_settings(config);
    let prompt = glossarion_core::glossary_prompt::apply_surname_tracking_placeholder(prompt, &settings);
    glossarion_core::glossary_prompt::apply_relations_linking_placeholder(&prompt, &settings)
}

/// True when the Description tracker (Glossary Refinement settings) is on.
fn description_tracker_on(config: &ConfigStore) -> bool {
    use glossarion_core::description_tracker as dt;
    dt::TrackerSettings::from_map(&config.get_all().unwrap_or_default()).enabled
}

/// The entry types the Description tracker keeps (PySide6 `description_tracking.type_selected`): Characters = the
/// types with "Include gender field" on, else the Glossary Compliance / Interactive Images filter (All / Custom).
pub fn description_tracker_selector(cfg: &serde_json::Map<String, serde_json::Value>) -> impl Fn(&str) -> bool {
    use glossarion_core::description_tracker as dt;
    let settings = dt::TrackerSettings::from_map(cfg);
    let types = glossarion_core::glossary_output::entry_types_from_value(cfg.get("custom_entry_types"));
    move |kind: &str| -> bool {
        if settings.mode == "characters" {
            crate::interactive_images::is_character_kind(kind, &types)
        } else {
            crate::interactive_images::entry_type_allowed(kind, &settings.mode, &settings.custom_types)
        }
    }
}

/// Rows as the Description tracker sees them.
pub fn tracked_rows<T>(items: &[T]) -> Vec<glossarion_core::description_tracker::TrackedRow>
where
    for<'a> &'a T: Into<glossarion_core::description_tracker::TrackedRow>,
{
    items.iter().map(Into::into).collect()
}

/// `description_tracking.record_replaced`: keep in the Description tracker the descriptions `after` lost from
/// `before` for the selected entry types ([`description_tracker_selector`]); `merged_into`: the `(kept, dropped)`
/// raw names of the rows a dedup or a merge folded into another (PySide6 `dedup_log`). Nothing while the tracker is
/// off. Errors are logged, never fatal. Shared by the extraction merge, refinement and the Glossary Editor's Remove
/// Duplicates.
pub fn record_replaced_descriptions(
    config: &ConfigStore,
    glossary_path: &Path,
    before: &[glossarion_core::description_tracker::TrackedRow],
    after: &[glossarion_core::description_tracker::TrackedRow],
    source: &str,
    chapter: Option<i64>,
    merged_into: &[(String, String)],
) -> usize {
    use glossarion_core::description_tracker as dt;
    let cfg = config.get_all().unwrap_or_default();
    if !dt::TrackerSettings::from_map(&cfg).enabled {
        return 0;
    }
    let selected = description_tracker_selector(&cfg);
    match dt::record_replaced(glossary_path, before, after, source, chapter, &selected, merged_into) {
        Ok(n) => n,
        Err(e) => {
            tracing::warn!("description tracker: {e}");
            0
        }
    }
}

/// `_refinement_description_field` + `_with_previous_descriptions`: while the Description tracker keeps any earlier
/// description, every refinement row carries the extra `previous_descriptions` column, filled for the selected entry
/// types only (empty otherwise; data only, the glossary file never holds it), the newest "Max previous descriptions"
/// of them. Returns whether the column was added (a tracker with nothing in it, or a maximum of 0, adds no column).
fn with_previous_descriptions(
    terms: &mut [glossarion_core::glossary::GlossaryTerm],
    glossary_path: &Path,
    cfg: &serde_json::Map<String, serde_json::Value>,
) -> bool {
    use glossarion_core::description_tracker as dt;
    let limit = dt::max_previous(cfg);
    if limit == 0 {
        return false;
    }
    let tracker = dt::load_tracker(&dt::tracker_path_for_glossary(glossary_path));
    if !dt::has_entries(&tracker) {
        return false;
    }
    let selected = description_tracker_selector(cfg);
    for t in terms {
        let cell =
            if selected(&t.category) { dt::refinement_cell(&tracker, &t.source, &t.note, limit) } else { String::new() };
        t.extra.insert(dt::FIELD.to_string(), cell);
    }
    true
}

/// `_with_tracker_relations`: the relations column `field` of every entry holds what the glossary's
/// Relations Tracker knows (empty when nothing).
fn with_tracker_relations(
    terms: &mut [glossarion_core::glossary::GlossaryTerm],
    field: &str,
    settings: &glossarion_core::glossary_prompt::GlossaryPromptSettings,
    glossary_path: &Path,
) {
    use glossarion_core::relations_tracking as links;
    let cells = links::refinement_cells_for_glossary(glossary_path);
    for t in terms {
        t.extra.retain(|k, _| !settings.is_relations_field(k));
        let cell = cells.get(&links::tracker_key(&t.source)).cloned().unwrap_or_default();
        t.extra.insert(field.to_string(), cell);
    }
}

/// A new entry as the Relations Tracker reads it: with its relations cell, which the glossary never
/// holds.
fn relation_row(
    t: &NewGlossaryTerm,
    settings: &glossarion_core::glossary_prompt::GlossaryPromptSettings,
) -> glossarion_core::relations_tracking::RelationRow {
    let cell = t.extra.iter().find(|(k, v)| settings.is_relations_field(k) && !v.trim().is_empty());
    glossarion_core::relations_tracking::RelationRow {
        raw_name: t.source.clone(),
        translated_name: t.translation.clone(),
        kind: t.category.clone(),
        relations: cell.map(|(_, v)| v.clone()).unwrap_or_default(),
        description: t.note.clone(),
    }
}

/// `_record_refinement_relations`: record the relations cells of the refined `terms` in the
/// Relations Tracker of the glossary at `glossary_path`, then take the column off the terms (the
/// glossary file never holds it). Returns the log line, if any.
fn record_refinement_relations(
    terms: &mut [NewGlossaryTerm],
    settings: &glossarion_core::glossary_prompt::GlossaryPromptSettings,
    glossary_path: &Path,
) -> Option<(&'static str, String)> {
    use glossarion_core::relations_tracking as links;
    let rows: Vec<links::RelationRow> = terms.iter().map(|t| relation_row(t, settings)).collect();
    for t in terms.iter_mut() {
        t.extra.retain(|k, _| !settings.is_relations_field(k));
    }
    match links::record_refinement_links_for_glossary(glossary_path, &rows) {
        Ok(stats) if stats.new > 0 => Some((
            "info",
            format!("🔗 Relations tracker: glossary refinement linked {} new pair(s).", stats.new),
        )),
        Ok(_) => None,
        Err(e) => Some((
            "warn",
            format!("⚠️ Could not record the relations glossary refinement returned: {e}"),
        )),
    }
}
fn refinement_type_key(value: &str) -> String {
    let key = value.trim().to_lowercase();
    if key == "term" || key == "terms" {
        return "terms".into();
    }
    if key.len() > 3 && key.ends_with("ies") {
        return format!("{}y", &key[..key.len() - 3]);
    }
    if key.ends_with("sses")
        || key.ends_with("xes")
        || key.ends_with("ches")
        || key.ends_with("shes")
        || key.ends_with("zes")
    {
        return key[..key.len() - 2].to_string();
    }
    if key.len() > 1
        && key.ends_with('s')
        && !key.ends_with("ss")
        && !key.ends_with("us")
        && !key.ends_with("is")
    {
        return key[..key.len() - 1].to_string();
    }
    key
}

fn refinement_type_priority(entry_type: &str) -> u8 {
    match refinement_type_key(entry_type).as_str() {
        "character" => 0,
        "surname" => 1,
        "title" | "nickname" | "epithet" => 2,
        _ => 3,
    }
}

fn prompt_requests_unit_separator(system_prompt: &str, user_prompt: &str) -> bool {
    let combined = format!("{system_prompt}\n{user_prompt}");
    combined.contains("{fields1}")
        || combined.contains("{{fields1}}")
        || combined.contains("Unit Separator")
        || combined.contains("\\x1F")
        || combined.contains("\\x1f")
        || combined.contains('\u{001F}')
}

fn format_csv_cell(val: &str, delimiter: char) -> String {
    if delimiter == '\u{001F}' {
        return val.replace(['\r', '\n', '\u{001F}'], " ");
    }
    let clean = val.replace('\r', " ").replace('\n', " ");
    if clean.contains(delimiter) || clean.contains('"') {
        format!("\"{}\"", clean.replace('"', "\"\""))
    } else {
        clean
    }
}

/// The refinement column schema (`_entry_columns`): type, raw_name, translated_name, gender, the
/// description column while it is a custom column (`custom_fields`), then the other custom columns in
/// their order, then any other column an entry has a value in.
fn refinement_columns(
    entries: &[glossarion_core::glossary::GlossaryTerm],
    custom_fields: &[String],
) -> Vec<String> {
    let mut cols: Vec<String> = ["type", "raw_name", "translated_name", "gender"]
        .iter()
        .map(|c| c.to_string())
        .collect();
    let standard = ["type", "raw_name", "translated_name", "gender", "description"];
    let fields: Vec<&str> = custom_fields
        .iter()
        .map(|f| f.trim())
        .filter(|f| !f.is_empty())
        .collect();
    if let Some(desc) = fields.iter().find(|f| f.eq_ignore_ascii_case("description")) {
        cols.push(desc.to_string());
    }
    for f in &fields {
        if !standard.contains(&f.to_lowercase().as_str()) && !cols.iter().any(|c| c == f) {
            cols.push(f.to_string());
        }
    }
    for t in entries {
        for k in t.extra.keys() {
            if !standard.contains(&k.to_lowercase().as_str()) && !cols.iter().any(|c| c == k) {
                cols.push(k.clone());
            }
        }
    }
    cols
}

fn as_strs(columns: &[String]) -> Vec<&str> {
    columns.iter().map(String::as_str).collect()
}

fn serialize_refinement_rows(
    entries: &[glossarion_core::glossary::GlossaryTerm],
    columns: &[&str],
    delimiter: char,
) -> String {
    let mut lines = Vec::with_capacity(entries.len());
    for t in entries {
        let mut cells = Vec::with_capacity(columns.len());
        for &col in columns {
            let val = match col {
                "type" => t.category.as_str(),
                "raw_name" => t.source.as_str(),
                "translated_name" => t.translation.as_str(),
                "gender" => t.gender.as_str(),
                c if c.eq_ignore_ascii_case("description") => t.note.as_str(),
                other => t.extra.get(other).map(String::as_str).unwrap_or(""),
            };
            cells.push(format_csv_cell(val, delimiter));
        }
        lines.push(cells.join(&delimiter.to_string()));
    }
    lines.join("\n")
}

/// Partition entries greedily on row boundaries within a strict BPE token budget.
fn partition_entries_for_budget(
    entries: &[glossarion_core::glossary::GlossaryTerm],
    columns: &[&str],
    delimiter: char,
    budget: usize,
) -> Vec<Vec<glossarion_core::glossary::GlossaryTerm>> {
    if entries.is_empty() {
        return Vec::new();
    }
    let budget = budget.max(1);
    let mut parts: Vec<Vec<glossarion_core::glossary::GlossaryTerm>> = Vec::new();
    let mut current: Vec<glossarion_core::glossary::GlossaryTerm> = Vec::new();
    let mut current_tokens = 0usize;

    for entry in entries {
        let row_payload = serialize_refinement_rows(std::slice::from_ref(entry), columns, delimiter);
        let row_tokens = count_tokens(&row_payload).max(1);
        let sep = usize::from(!current.is_empty());
        if !current.is_empty() && current_tokens + sep + row_tokens > budget {
            parts.push(std::mem::take(&mut current));
            current.push(entry.clone());
            current_tokens = row_tokens;
        } else {
            current.push(entry.clone());
            current_tokens += sep + row_tokens;
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

/// Binary-split any partition whose serialized payload still slightly exceeds `budget`
/// due to BPE boundary non-additivity (matches Legacy `fit_rows`).
fn fit_rows_to_budget(
    entries: Vec<glossarion_core::glossary::GlossaryTerm>,
    columns: &[&str],
    delimiter: char,
    budget: usize,
) -> Vec<Vec<glossarion_core::glossary::GlossaryTerm>> {
    if entries.len() <= 1 {
        return if entries.is_empty() {
            Vec::new()
        } else {
            vec![entries]
        };
    }
    let payload = serialize_refinement_rows(&entries, columns, delimiter);
    if count_tokens(&payload) <= budget {
        return vec![entries];
    }
    let mid = entries.len() / 2;
    let right = entries[mid..].to_vec();
    let left = entries[..mid].to_vec();
    let mut out = fit_rows_to_budget(left, columns, delimiter, budget);
    out.extend(fit_rows_to_budget(right, columns, delimiter, budget));
    out
}

/// Priority-aware first-fit bin packing matching Legacy `_partition_prioritized_types`:
/// packs Characters + Surnames + gendered types together first, splitting a type only when
/// it exceeds `budget`, and packing smaller types into remaining headroom.
fn partition_prioritized_types(
    entries_by_type: &[(String, Vec<glossarion_core::glossary::GlossaryTerm>)],
    columns: &[&str],
    delimiter: char,
    budget: usize,
) -> Vec<Vec<glossarion_core::glossary::GlossaryTerm>> {
    let budget = budget.max(1);
    let mut ordered: Vec<&(String, Vec<glossarion_core::glossary::GlossaryTerm>)> =
        entries_by_type.iter().collect();
    ordered.sort_by_key(|(cat, _)| refinement_type_priority(cat));

    let mut partitions: Vec<Vec<glossarion_core::glossary::GlossaryTerm>> = Vec::new();
    for (_cat, items) in ordered {
        if items.is_empty() {
            continue;
        }
        let whole_tokens = count_tokens(&serialize_refinement_rows(items, columns, delimiter));
        let groups: Vec<Vec<glossarion_core::glossary::GlossaryTerm>> = if whole_tokens <= budget {
            vec![items.clone()]
        } else {
            partition_entries_for_budget(items, columns, delimiter, budget)
                .into_iter()
                .flat_map(|p| fit_rows_to_budget(p, columns, delimiter, budget))
                .collect()
        };
        for group in groups {
            let mut placed = false;
            for part in &mut partitions {
                let mut candidate = part.clone();
                candidate.extend(group.iter().cloned());
                if count_tokens(&serialize_refinement_rows(&candidate, columns, delimiter)) <= budget
                {
                    part.extend(group.iter().cloned());
                    placed = true;
                    break;
                }
            }
            if !placed {
                partitions.push(group);
            }
        }
    }
    partitions
}

fn parse_csv_line_rfc4180(line: &str, delimiter: char) -> Vec<String> {
    if delimiter == '\u{001F}' {
        return line.split('\u{001F}').map(|s| s.trim().to_string()).collect();
    }
    let mut cells = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && cur.trim().is_empty() {
            cur.clear();
            in_quotes = true;
        } else if ch == delimiter {
            cells.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    cells.push(cur.trim().to_string());
    cells
}

fn strip_refinement_wrapper(raw: &str) -> String {
    static THINK_RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = THINK_RE.get_or_init(|| {
        regex::Regex::new(
            r"(?is)<(?:think|thinking|thought|reasoning)\b[^>]*>.*?</(?:think|thinking|thought|reasoning)>",
        )
        .unwrap()
    });
    let cleaned = re.replace_all(raw, "");
    let trimmed = cleaned.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        if let Some(nl) = rest.find('\n') {
            let body = &rest[nl + 1..];
            if let Some(stripped) = body.trim_end().strip_suffix("```") {
                return stripped.trim().to_string();
            }
        }
    }
    trimmed.to_string()
}

/// Schema-aware parser for refinement CSV/Unit-Separator output, falling back to the
/// general multi-format `parse_extraction_response` when the LLM returns JSON or bullets.
fn parse_refinement_response(
    raw: &str,
    columns: &[&str],
    delimiter: char,
) -> (Vec<NewGlossaryTerm>, &'static str) {
    let cleaned = strip_refinement_wrapper(raw);
    if cleaned.is_empty() {
        return (Vec::new(), "empty");
    }

    // If the model returned JSON despite CSV instructions, delegate to the JSON-capable parser.
    if cleaned.starts_with('[') || cleaned.starts_with('{') {
        let parsed = parse_extraction_response(&cleaned);
        if !parsed.terms.is_empty() {
            return (parsed.terms, "json_fallback");
        }
    }

    let type_idx = columns.iter().position(|&c| c == "type").unwrap_or(0);
    let raw_idx = columns.iter().position(|&c| c == "raw_name").unwrap_or(1);
    let trans_idx = columns
        .iter()
        .position(|&c| c == "translated_name")
        .unwrap_or(2);
    let gender_idx = columns.iter().position(|&c| c == "gender");
    let desc_idx = columns.iter().position(|&c| c.eq_ignore_ascii_case("description"));
    let custom_idx: Vec<(usize, &str)> = columns
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, c)| {
            !matches!(c, "type" | "raw_name" | "translated_name" | "gender")
                && !c.eq_ignore_ascii_case("description")
        })
        .collect();

    let mut out = Vec::new();
    let normalized = if delimiter == '\u{001F}' {
        cleaned.replace("\\x1F", "\u{001F}").replace("\\x1f", "\u{001F}")
    } else {
        cleaned.clone()
    };

    for line in normalized.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("```") {
            continue;
        }
        let cells = parse_csv_line_rfc4180(trimmed, delimiter);
        if cells.len() < 3 {
            continue;
        }
        let cat = cells.get(type_idx).map(String::as_str).unwrap_or("").trim();
        let src = cells.get(raw_idx).map(String::as_str).unwrap_or("").trim();
        let tr = cells.get(trans_idx).map(String::as_str).unwrap_or("").trim();
        if src.is_empty() || tr.is_empty() {
            continue;
        }
        // Skip echoed CSV header row
        if matches!(
            cat.to_ascii_lowercase().as_str(),
            "type" | "category"
        ) && matches!(
            src.to_ascii_lowercase().as_str(),
            "raw_name" | "source" | "original" | "raw"
        ) {
            continue;
        }
        let gender = gender_idx
            .and_then(|i| cells.get(i))
            .map(String::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let note = desc_idx
            .and_then(|i| cells.get(i))
            .map(String::as_str)
            .unwrap_or("")
            .trim()
            .to_string();
        let extra: std::collections::BTreeMap<String, String> = custom_idx
            .iter()
            .filter_map(|&(i, c)| {
                let v = cells.get(i).map(|s| s.trim()).unwrap_or("");
                (!v.is_empty()).then(|| (c.to_string(), v.to_string()))
            })
            .collect();
        out.push(NewGlossaryTerm {
            source: src.to_string(),
            translation: tr.to_string(),
            category: if cat.is_empty() {
                "Character".into()
            } else {
                cat.to_string()
            },
            gender,
            aliases: Vec::new(),
            note,
            auto_inject: true,
            extra,
        });
    }

    if !out.is_empty() {
        return (
            out,
            if delimiter == '\u{001F}' {
                "unit_separator"
            } else {
                "csv"
            },
        );
    }

    let fallback = parse_extraction_response(&cleaned);
    (fallback.terms, "fallback")
}

fn is_truncated_finish(finish_reason: Option<&str>) -> bool {
    crate::dispatch::is_truncated_finish_reason(finish_reason)
}

/// Real LLM-driven Glossary Refinement pass matching Legacy `glossary_refinement.py`:
/// - Pre-refinement safety backup
/// - Compact CSV (or Unit Separator) payloads (3-4x smaller than pretty JSON)
/// - Exact BPE token-budget planning derived from `glossary_max_output_tokens` and compression factor
/// - Priority-aware first-fit bin packing (Characters & Surnames first) in `all` mode
/// - Per-type row-safe token-budgeted chunking in `by_type` / `separate` mode
/// - Truncation detection, retry, and non-destructive fallback so entries are never wiped out
pub async fn run_glossary_refinement(
    config: &ConfigStore,
    glossary: &GlossaryStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    job_id: &str,
    book: &BookRecord,
    cancel: &CancellationToken,
    force: bool,
    mut on_progress: impl FnMut(usize, usize),
) -> Result<(usize, usize)> {
    let existing = glossary.list(&book.id)?;
    let before_count = existing.len();
    if before_count == 0 {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "warn",
            "glossary_refine_empty",
            "ℹ️ Glossary is empty — nothing to refine.",
            None,
        );
        return Ok((0, 0));
    }
    if force {
        let _ = glossary.clear_refinement_chunks(&book.id);
    }
    // The diff history: the glossary as the refinement finds it first, so the refinement's own
    // version shows only the refinement (and the stop version starts from it).
    let gpath = book_glossary_csv(book);
    let tracking = glossary_history::is_enabled(config);
    if tracking {
        glossary_history::catch_up(&gpath, &existing, config, "outside");
    }
    let record_stop = |chunks_done: usize, total: usize| {
        if tracking {
            let now = glossary.list(&book.id).unwrap_or_default();
            let where_ = format!("after chunk {chunks_done}/{total}");
            let info = PassInfo::stop("stop_refinement", glossary_history::stop_context("Glossary refinement", &where_, false));
            glossary_history::record_dedup(&gpath, &info, &existing, &now, config);
        }
    };

    // 1. Pre-refinement safety backup
    let backup_dir = Path::new(&book.output_folder).join("glossary_backups");
    let _ = std::fs::create_dir_all(&backup_dir);
    let backup_path = backup_dir.join(format!(
        "glossary_pre_refine_{}.json",
        Utc::now().format("%Y%m%d_%H%M%S")
    ));
    if let Ok(pretty) = serde_json::to_string_pretty(&existing) {
        let _ = std::fs::write(&backup_path, pretty);
    }

    let model_spec = config
        .get_str_any(&["glossary_refinement_model", "glossary_model", "model"])
        .unwrap_or_else(|| glossarion_core::taxonomy::DEFAULT_MODEL.into());
    let rotators = build_context_rotators(
        config,
        providers,
        KeyContext::GlossaryRefinement,
        &model_spec,
    );
    let target_lang = crate::glossary_settings::glossary_target_language(config);
    let g_temp = config
        .get_f64_any(
            // "temperature": the Glossary Progress refinement fallback of Glossarion.
            &["manual_glossary_temperature", "glossary_temperature", "temperature"],
            0.3,
        )
        .clamp(0.0, 2.0) as f32;
    // PySide6: the refinement pool's output limit (else the extraction limit), and
    // `_compute_safe_input_tokens` with GLOSSARY_REFINEMENT_COMPRESSION_FACTOR, the main effective
    // compression factor.
    let (refine_out, available_tokens, compression_factor) =
        crate::glossary_sizing::refinement_sizing(config);
    let g_max_tokens = refine_out.clamp(1, u32::MAX as i64) as u32;

    let raw_system_prompt = config
        .get_str_any(&["glossary_refinement_system_prompt", "glossary_refinement_prompt"])
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_REFINEMENT_SYSTEM_PROMPT.to_string());
    let raw_system_prompt = apply_refinement_rule_placeholders(&raw_system_prompt, config);
    let user_prompt_template = config
        .get_str("glossary_refinement_user_prompt")
        .unwrap_or_default();
    let user_prompt_template = apply_refinement_rule_placeholders(&user_prompt_template, config);
    // With the Relations Tracker on, the relations column is sent filled from the tracker (the
    // glossary file never holds it) and the links refinement adds are recorded back
    // (`_refinement_relations_field` / `_with_tracker_relations` / `_record_refinement_relations`).
    let prompt_settings = crate::glossary_settings::prompt_settings(config);
    let relations_field = prompt_settings
        .relations_tracker
        .then(|| prompt_settings.relations_field());
    let delimiter = if prompt_requests_unit_separator(&raw_system_prompt, &user_prompt_template) {
        '\u{001F}'
    } else {
        ','
    };

    let type_mode = config
        .get_str("glossary_refinement_type_mode")
        .unwrap_or_else(|| "all".into())
        .to_ascii_lowercase();
    let selected_types: HashSet<String> = config
        .get("glossary_refinement_selected_types")
        .ok()
        .flatten()
        .map(|v| match v {
            serde_json::Value::Array(arr) => arr
                .into_iter()
                .filter_map(|x| x.as_str().map(refinement_type_key))
                .filter(|s| !s.is_empty())
                .collect(),
            serde_json::Value::String(s) => s
                .split([',', ';', '\n'])
                .map(refinement_type_key)
                .filter(|p| !p.is_empty())
                .collect(),
            _ => HashSet::new(),
        })
        .unwrap_or_default();
    let chunking_mode = config
        .get_str("glossary_refinement_chunking_mode")
        .unwrap_or_else(|| "all".into())
        .trim()
        .to_ascii_lowercase();
    let skip_dedupe = config.get_bool_any(&["glossary_refinement_skip_dedupe"], false);
    let max_retries = config.get_u64_any(&["max_retries"], 7).clamp(1, 6) as usize;

    // Preserve user aliases & auto_inject flags by normalized source name
    let mut meta_by_source: std::collections::HashMap<String, (Vec<String>, bool)> =
        std::collections::HashMap::with_capacity(existing.len());
    for t in &existing {
        meta_by_source.insert(
            t.source.trim().to_lowercase(),
            (t.aliases.clone(), t.auto_inject),
        );
    }

    // The entries to refine (with `type_mode == "selected"` the rest stay as they are)
    let mut to_refine = Vec::new();
    for t in &existing {
        if type_mode == "selected"
            && !selected_types.is_empty()
            && !selected_types.contains(&refinement_type_key(&t.category))
        {
            continue;
        }
        to_refine.push(t.clone());
    }

    if to_refine.is_empty() {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_refine_noop",
            "ℹ️ No glossary entries matched the selected refinement types.",
            None,
        );
        return Ok((before_count, before_count));
    }

    if let Some(field) = &relations_field {
        with_tracker_relations(&mut to_refine, field, &prompt_settings, &gpath);
    }
    let description_tracker = description_tracker_on(config);
    if description_tracker {
        // the column only while the tracker keeps anything (PySide6 `_refinement_description_field`)
        with_previous_descriptions(&mut to_refine, &gpath, &config.get_all().unwrap_or_default());
    }

    // Group entries by canonical category key while preserving display label
    let mut by_cat_map: std::collections::BTreeMap<
        String,
        (String, Vec<glossarion_core::glossary::GlossaryTerm>),
    > = std::collections::BTreeMap::new();
    for t in &to_refine {
        let display = if t.category.trim().is_empty() {
            "Other".to_string()
        } else {
            t.category.trim().to_string()
        };
        let key = refinement_type_key(&display);
        by_cat_map
            .entry(key)
            .or_insert_with(|| (display, Vec::new()))
            .1
            .push(t.clone());
    }

    // Per-type resumable refinement progress with Legacy `raw-name-v2` identity hashing:
    // skip types that are already completed (unless `force` or source terms changed when reopen is enabled).
    let saved_progress: std::collections::HashMap<String, GlossaryRefinementProgress> = glossary
        .list_refinement_progress(&book.id)
        .unwrap_or_default()
        .into_iter()
        .map(|r| (r.type_key.clone(), r))
        .collect();
    let reopen_on_source_change =
        config.get_bool_any(&["glossary_refinement_reopen_on_source_change"], false);
    // The glossary's custom columns: the refinement rows carry them (`_entry_columns`).
    let refine_custom_fields = glossarion_core::glossary_output::persisted_custom_fields(config);

    let mut entries_by_type: Vec<(String, Vec<glossarion_core::glossary::GlossaryTerm>)> =
        Vec::new();
    let mut input_hashes: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut input_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut display_by_key: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut skipped_completed: Vec<String> = Vec::new();

    for (t_key, (display, items)) in by_cat_map {
        let src_refs: Vec<&str> = items.iter().map(|t| t.source.as_str()).collect();
        let id_hash = compute_refinement_identity_hash(&t_key, &src_refs);
        if !force {
            if let Some(prev) = saved_progress.get(&t_key) {
                if prev.status == "completed" {
                    let hash_matches = id_hash == prev.input_identity_hash
                        || id_hash == prev.output_identity_hash;
                    if !reopen_on_source_change || hash_matches {
                        skipped_completed.push(format!("{} ({})", display, items.len()));
                        continue;
                    }
                }
            }
        }
        input_hashes.insert(t_key.clone(), id_hash);
        input_counts.insert(t_key.clone(), items.len());
        display_by_key.insert(t_key, display.clone());
        entries_by_type.push((display, items));
    }

    if !skipped_completed.is_empty() {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_refine_skip_completed",
            format!(
                "⏭️ Skipping already-refined glossary types: {}",
                skipped_completed.join(", ")
            ),
            None,
        );
    }

    if entries_by_type.is_empty() {
        bus.log_stage(
            job_id,
            &book.id,
            "glossary",
            "info",
            "glossary_refine_already_done",
            "✅ All selected glossary entry types are already refined (enable Force to re-refine).",
            None,
        );
        return Ok((before_count, before_count));
    }

    // Recompute `to_refine` from only pending types so chunk planning excludes already-refined types
    to_refine = entries_by_type
        .iter()
        .flat_map(|(_, items)| items.iter().cloned())
        .collect();
    entries_by_type.sort_by_key(|(cat, _)| refinement_type_priority(cat));
    let active_type_names: Vec<String> = entries_by_type.iter().map(|(c, _)| c.clone()).collect();

    // Plan row-safe, BPE-token-budgeted chunks matching Legacy `plan_refinement`
    struct PlannedChunk {
        idx: usize,
        label: String,
        columns: Vec<String>,
        entries: Vec<glossarion_core::glossary::GlossaryTerm>,
        payload: String,
        tokens: usize,
        chunk_hash: String,
    }

    let mut planned: Vec<PlannedChunk> = Vec::new();
    match chunking_mode.as_str() {
        "by_type" | "separate" => {
            for (cat, items) in &entries_by_type {
                let cols_owned = refinement_columns(items, &refine_custom_fields);
                let cols = as_strs(&cols_owned);
                let parts: Vec<Vec<glossarion_core::glossary::GlossaryTerm>> =
                    partition_entries_for_budget(items, &cols, delimiter, available_tokens)
                        .into_iter()
                        .flat_map(|p| fit_rows_to_budget(p, &cols, delimiter, available_tokens))
                        .collect();
                for part in parts {
                    let payload = serialize_refinement_rows(&part, &cols, delimiter);
                    let tokens = count_tokens(&payload);
                    let chunk_hash = compute_refinement_chunk_hash(&cols, delimiter, &payload);
                    planned.push(PlannedChunk {
                        idx: planned.len(),
                        label: cat.clone(),
                        columns: cols_owned.clone(),
                        entries: part,
                        payload,
                        tokens,
                        chunk_hash,
                    });
                }
            }
        }
        "chunked" => {
            let cols_owned = refinement_columns(&to_refine, &refine_custom_fields);
            let cols = as_strs(&cols_owned);
            let mut sorted = to_refine.clone();
            sorted.sort_by_key(|t| refinement_type_priority(&t.category));
            let parts: Vec<Vec<glossarion_core::glossary::GlossaryTerm>> =
                partition_entries_for_budget(&sorted, &cols, delimiter, available_tokens)
                    .into_iter()
                    .flat_map(|p| fit_rows_to_budget(p, &cols, delimiter, available_tokens))
                    .collect();
            for part in parts {
                let payload = serialize_refinement_rows(&part, &cols, delimiter);
                let tokens = count_tokens(&payload);
                let chunk_hash = compute_refinement_chunk_hash(&cols, delimiter, &payload);
                planned.push(PlannedChunk {
                    idx: planned.len(),
                    label: "selected entries".into(),
                    columns: cols_owned.clone(),
                    entries: part,
                    payload,
                    tokens,
                    chunk_hash,
                });
            }
        }
        _ => {
            // "all" (default): single request if it fits in `available_tokens`,
            // otherwise priority-aware first-fit bin packing (Characters -> Surnames -> gendered -> rest).
            let cols_owned = refinement_columns(&to_refine, &refine_custom_fields);
            let cols = as_strs(&cols_owned);
            let combined: Vec<glossarion_core::glossary::GlossaryTerm> = entries_by_type
                .iter()
                .flat_map(|(_, items)| items.iter().cloned())
                .collect();
            let combined_payload = serialize_refinement_rows(&combined, &cols, delimiter);
            let combined_tokens = count_tokens(&combined_payload);
            let parts = if combined_tokens <= available_tokens {
                vec![combined]
            } else {
                partition_prioritized_types(&entries_by_type, &cols, delimiter, available_tokens)
            };
            for part in parts {
                let payload = serialize_refinement_rows(&part, &cols, delimiter);
                let tokens = count_tokens(&payload);
                let chunk_hash = compute_refinement_chunk_hash(&cols, delimiter, &payload);
                planned.push(PlannedChunk {
                    idx: planned.len(),
                    label: "selected entries".into(),
                    columns: cols_owned.clone(),
                    entries: part,
                    payload,
                    tokens,
                    chunk_hash,
                });
            }
        }
    }

    let total_batches = planned.len();
    let total_payload_tokens: usize = planned.iter().map(|c| c.tokens).sum();

    bus.log_stage(
        job_id,
        &book.id,
        "glossary",
        "info",
        "glossary_refine_start",
        format!(
            "✨ Starting LLM Glossary Refinement on {} terms ({} chunk(s), ~{} payload tok, budget {} tok from max_out={g_max_tokens} / {compression_factor:.2}x, mode={chunking_mode}, pool={}, model={model_spec}, backup={})",
            to_refine.len(),
            total_batches,
            total_payload_tokens,
            available_tokens,
            rotators.primary_pool_name,
            backup_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default()
        ),
        None,
    );

    let batch_enabled =
        config.get_bool_any(&["batch_translation", "enable_batch_translation"], true);
    let concurrency = if batch_enabled {
        config
            .get_u64_any(&["glossary_batch_size", "batch_size"], 5)
            .clamp(1, 16) as usize
    } else {
        1
    };

    let refine_provider_id = {
        let reg = providers.lock().unwrap();
        reg.resolve_model(&model_spec).0.id.clone()
    };
    let (refine_reasoning_effort, refine_thinking_budget) = if config
        .get_bool_any(&["disable_glossary_thinking", "glossary_disable_thinking"], false)
    {
        (None, None)
    } else {
        resolve_thinking_params(config, &refine_provider_id, &model_spec)
    };

    let active_entries_str = active_type_names.join(", ");

    // Count how many chunks touch each canonical type key and mark them `in_progress`
    let mut type_total_chunks: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let chunk_type_keys: Vec<HashSet<String>> = planned
        .iter()
        .map(|chunk| {
            let mut set = HashSet::new();
            for e in &chunk.entries {
                set.insert(refinement_type_key(&e.category));
            }
            for k in &set {
                *type_total_chunks.entry(k.clone()).or_insert(0) += 1;
            }
            set
        })
        .collect();

    for (t_key, display) in &display_by_key {
        let _ = glossary.upsert_refinement_progress(&GlossaryRefinementProgress {
            book_id: book.id.clone(),
            type_key: t_key.clone(),
            entry_type: display.clone(),
            status: "in_progress".into(),
            input_identity_hash: input_hashes.get(t_key).cloned().unwrap_or_default(),
            output_identity_hash: String::new(),
            model_name: model_spec.clone(),
            entry_count_before: *input_counts.get(t_key).unwrap_or(&0),
            entry_count_after: 0,
            completed_chunks: 0,
            total_chunks: *type_total_chunks.get(t_key).unwrap_or(&0),
            error: String::new(),
            updated_at: Utc::now().timestamp(),
        });
    }

    let mut type_completed_chunks: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut type_failed_error: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut type_model_used: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    let mut chunk_results: Vec<Option<Vec<NewGlossaryTerm>>> = vec![None; total_batches];
    let mut chunks_done = 0usize;
    let mut pending_indices: Vec<usize> = Vec::new();

    // Reuse any already-completed chunk checkpoints saved in SQLite from a previous stopped/partial run
    for chunk in &planned {
        if !force {
            if let Ok(Some((saved_terms, saved_model))) =
                glossary.get_refinement_chunk(&book.id, &chunk.chunk_hash)
            {
                chunks_done += 1;
                if let Some(t_keys) = chunk_type_keys.get(chunk.idx) {
                    for tk in t_keys {
                        *type_completed_chunks.entry(tk.clone()).or_insert(0) += 1;
                        if !saved_model.is_empty() {
                            type_model_used.insert(tk.clone(), saved_model.clone());
                        }
                    }
                }
                bus.log_stage(
                    job_id,
                    &book.id,
                    "glossary",
                    "info",
                    "glossary_refine_chunk_cached",
                    format!(
                        "⏭️ [Glossary Refine {}/{total_batches} ({})] Reusing saved refined chunk ({} entries)",
                        chunk.idx + 1,
                        chunk.label,
                        saved_terms.len()
                    ),
                    None,
                );
                chunk_results[chunk.idx] = Some(saved_terms);
                continue;
            }
        }
        pending_indices.push(chunk.idx);
    }

    on_progress(chunks_done, total_batches);

    for wave_indices in pending_indices.chunks(concurrency) {
        if cancel.is_cancelled() {
            for (t_key, display) in &display_by_key {
                let done_c = *type_completed_chunks.get(t_key).unwrap_or(&0);
                let tot_c = *type_total_chunks.get(t_key).unwrap_or(&0);
                if done_c < tot_c {
                    let _ = glossary.upsert_refinement_progress(&GlossaryRefinementProgress {
                        book_id: book.id.clone(),
                        type_key: t_key.clone(),
                        entry_type: display.clone(),
                        status: "not_refined".into(),
                        input_identity_hash: input_hashes.get(t_key).cloned().unwrap_or_default(),
                        output_identity_hash: String::new(),
                        model_name: type_model_used
                            .get(t_key)
                            .cloned()
                            .unwrap_or_else(|| model_spec.clone()),
                        entry_count_before: *input_counts.get(t_key).unwrap_or(&0),
                        entry_count_after: 0,
                        completed_chunks: done_c,
                        total_chunks: tot_c,
                        error: String::new(),
                        updated_at: Utc::now().timestamp(),
                    });
                }
            }
            record_stop(chunks_done, total_batches);
            anyhow::bail!("Cancelled");
        }
        let wave_futures = wave_indices.iter().map(|&ci| {
            let chunk = &planned[ci];
            let model_spec = model_spec.clone();
            let raw_system_prompt = raw_system_prompt.clone();
            let user_prompt_template = user_prompt_template.clone();
            let refine_reasoning_effort = refine_reasoning_effort.clone();
            let target_lang = target_lang.clone();
            let active_entries_str = active_entries_str.clone();
            let rotators_ref = &rotators;
            let records_relations = relations_field.is_some();
            let prompt_settings = &prompt_settings;
            let gpath = &gpath;

            async move {
                let delim_str = if delimiter == '\u{001F}' { "\\x1F" } else { "," };
                let fields_schema = chunk.columns.join(delim_str);
                // `_render_prompt_placeholders`: {fields} / {columns} are "Columns:" and the comma list,
                // {fields1} the Unit Separator list.
                let fields_text = format!("Columns:\n{}", chunk.columns.join(", "));
                let fields1_text = format!(
                    "Columns (separated by Unit Separator character \\x1F):\n{}",
                    chunk.columns.join("\u{001F}")
                );
                let system_prompt = raw_system_prompt
                    .replace("{fields1}", &fields1_text)
                    .replace("{{fields1}}", &fields1_text)
                    .replace("{fields}", &fields_text)
                    .replace("{{fields}}", &fields_text)
                    .replace("{columns}", &fields_text)
                    .replace("{{columns}}", &fields_text)
                    .replace("{entries}", &active_entries_str)
                    .replace("{language}", &target_lang)
                    .replace("{target_lang}", &target_lang);

                let user_content = if user_prompt_template.trim().is_empty() {
                    format!(
                        "Refine the following glossary rows ({} entries, chunk {}/{total_batches}). Return ONLY the refined CSV data rows using columns `{fields_schema}` (no header, no markdown):\n\n{}",
                        chunk.entries.len(),
                        chunk.idx + 1,
                        chunk.payload
                    )
                } else if user_prompt_template.contains("{glossary}") {
                    user_prompt_template.replace("{glossary}", &chunk.payload)
                } else {
                    format!("{user_prompt_template}\n\n{}", chunk.payload)
                };

                let tag = format!(
                    "Glossary Refine {}/{total_batches} ({}, {} rows, ~{} tok)",
                    chunk.idx + 1,
                    chunk.label,
                    chunk.entries.len(),
                    chunk.tokens
                );

                let fallback_original = || -> Vec<NewGlossaryTerm> {
                    chunk
                        .entries
                        .iter()
                        .map(NewGlossaryTerm::from)
                        .collect()
                };

                let req = CompletionRequest {
                    model: model_spec.clone(),
                    system_prompt,
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: user_content,
                    }],
                    temperature: Some(g_temp),
                    max_tokens: Some(g_max_tokens),
                    reasoning_effort: refine_reasoning_effort,
                    thinking_budget: refine_thinking_budget,
                    ..Default::default()
                };

                let res = match dispatch_completion(DispatchContext {
                    config,
                    providers,
                    rotators: rotators_ref,
                    default_model_spec: &model_spec,
                    base_req: &req,
                    max_retries,
                    cancel,
                    soft_stop: None,
                    bus: Some(bus),
                    job_id,
                    book_id: &book.id,
                    stage: "glossary",
                    tag: &tag,
                    chapter_key: "glossary_refine",
                    allow_streaming: false,
                    check_refusals: false,
                    retry_truncated: true,
                })
                .await
                {
                    Ok(r) => r,
                    Err(e) => {
                        if cancel.is_cancelled() {
                            return Err(e);
                        }
                        let err_s = e.to_string();
                        bus.log_stage(
                            job_id,
                            &book.id,
                            "glossary",
                            "warn",
                            "glossary_refine_chunk_error",
                            format!(
                                "⚠️ [{tag}] Refinement request failed ({err_s}) — keeping original {} entries intact.",
                                chunk.entries.len()
                            ),
                            None,
                        );
                        return Ok::<(usize, Vec<NewGlossaryTerm>, String, Option<String>), anyhow::Error>((
                            chunk.idx,
                            fallback_original(),
                            model_spec,
                            Some(err_s),
                        ));
                    }
                };

                let used_model = served_model_spec(
                    &res.response.model,
                    if res.model_id.contains('/') || res.provider_id.is_empty() {
                        res.model_id.clone()
                    } else {
                        format!("{}/{}", res.provider_id, res.model_id)
                    },
                );

                if is_truncated_finish(res.response.finish_reason.as_deref()) {
                    bus.log_stage(
                        job_id,
                        &book.id,
                        "glossary",
                        "warn",
                        "glossary_refine_truncated",
                        format!(
                            "⚠️ [{tag}] Refinement response was truncated (finish_reason={:?}) — keeping original {} entries intact.",
                            res.response.finish_reason,
                            chunk.entries.len()
                        ),
                        None,
                    );
                    return Ok((
                        chunk.idx,
                        fallback_original(),
                        used_model,
                        Some("TRUNCATED".into()),
                    ));
                }

                let (mut parsed_terms, fmt) = parse_refinement_response(
                    &res.response.text,
                    &as_strs(&chunk.columns),
                    delimiter,
                );
                if parsed_terms.is_empty() {
                    bus.log_stage(
                        job_id,
                        &book.id,
                        "glossary",
                        "warn",
                        "glossary_refine_fallback",
                        format!(
                            "⚠️ [{tag}] Refinement returned 0 valid entries — keeping original {} entries intact.",
                            chunk.entries.len()
                        ),
                        None,
                    );
                    Ok((
                        chunk.idx,
                        fallback_original(),
                        used_model,
                        Some("empty_or_invalid_response".into()),
                    ))
                } else {
                    if records_relations {
                        if let Some((level, line)) =
                            record_refinement_relations(&mut parsed_terms, prompt_settings, gpath)
                        {
                            bus.log_stage(
                                job_id,
                                &book.id,
                                "glossary",
                                level,
                                "glossary_refine_relations",
                                line,
                                None,
                            );
                        }
                    }
                    bus.log_stage(
                        job_id,
                        &book.id,
                        "glossary",
                        "info",
                        "glossary_refine_batch",
                        format!(
                            "✨ [{tag}] Refined {} → {} entries ({fmt})",
                            chunk.entries.len(),
                            parsed_terms.len()
                        ),
                        None,
                    );
                    Ok((chunk.idx, parsed_terms, used_model, None))
                }
            }
        });

        let results = futures::future::join_all(wave_futures).await;
        if cancel.is_cancelled() && results.iter().any(|r| r.is_err()) {
            record_stop(chunks_done, total_batches);
        }
        for r in results {
            let (chunk_idx, mut batch_terms, used_model, chunk_err) = r?;
            for term in &mut batch_terms {
                if let Some((orig_aliases, orig_auto_inject)) =
                    meta_by_source.get(&term.source.trim().to_lowercase())
                {
                    if term.aliases.is_empty() && !orig_aliases.is_empty() {
                        term.aliases = orig_aliases.clone();
                    }
                    term.auto_inject = *orig_auto_inject;
                }
            }
            if let Some(t_keys) = chunk_type_keys.get(chunk_idx) {
                if chunk_err.is_none() {
                    let tk_vec: Vec<String> = t_keys.iter().cloned().collect();
                    let _ = glossary.save_refinement_chunk(
                        &book.id,
                        &planned[chunk_idx].chunk_hash,
                        &tk_vec,
                        &planned[chunk_idx].label,
                        &used_model,
                        &batch_terms,
                    );
                }
                for tk in t_keys {
                    type_model_used.insert(tk.clone(), used_model.clone());
                    if let Some(ref err) = chunk_err {
                        type_failed_error.entry(tk.clone()).or_insert_with(|| err.clone());
                    } else {
                        let done_c = type_completed_chunks.entry(tk.clone()).or_insert(0);
                        *done_c += 1;
                        if let Some(display) = display_by_key.get(tk) {
                            let tot_c = *type_total_chunks.get(tk).unwrap_or(&0);
                            let _ = glossary.upsert_refinement_progress(&GlossaryRefinementProgress {
                                book_id: book.id.clone(),
                                type_key: tk.clone(),
                                entry_type: display.clone(),
                                status: "in_progress".into(),
                                input_identity_hash: input_hashes.get(tk).cloned().unwrap_or_default(),
                                output_identity_hash: String::new(),
                                model_name: used_model.clone(),
                                entry_count_before: *input_counts.get(tk).unwrap_or(&0),
                                entry_count_after: 0,
                                completed_chunks: *done_c,
                                total_chunks: tot_c,
                                error: String::new(),
                                updated_at: Utc::now().timestamp(),
                            });
                        }
                    }
                }
            }
            chunk_results[chunk_idx] = Some(batch_terms);
            chunks_done += 1;
            on_progress(chunks_done, total_batches);
        }
    }

    // A type is refined once every chunk with its rows succeeded: what the chunks gave of that type,
    // deduplicated (nothing left, or a failed chunk: its original rows).
    let mut refined_by_type: Vec<(String, Vec<NewGlossaryTerm>)> = Vec::new();
    for (display, originals) in &entries_by_type {
        let key = refinement_type_key(display);
        if type_failed_error.contains_key(&key) {
            continue;
        }
        let mut typed: Vec<NewGlossaryTerm> = chunk_results
            .iter()
            .zip(&chunk_type_keys)
            .filter(|(_, keys)| keys.contains(&key))
            .flat_map(|(terms, _)| terms.iter().flatten())
            .filter(|t| refinement_type_key(&t.category) == key)
            .cloned()
            .collect();
        if !skip_dedupe {
            let deduped = glossary.deduplicate_rows(&book.id, &typed);
            if tracking {
                let info = PassInfo::dedup(
                    "dedup_refinement",
                    format!(
                        "Glossary refinement – {display} entries dedup ({} chunk(s) of {} entries)",
                        type_total_chunks.get(&key).unwrap_or(&0),
                        originals.len()
                    ),
                );
                let snapshot = |rows: &[NewGlossaryTerm]| rows.iter().map(Into::into).collect::<Vec<_>>();
                glossary_history::record_pass(&gpath, &info, &snapshot(&typed), &snapshot(&deduped), config);
            }
            typed = deduped;
        }
        if typed.is_empty() {
            typed = originals.iter().map(NewGlossaryTerm::from).collect();
        }
        refined_by_type.push((key, typed));
    }
    let after_sources: std::collections::HashMap<String, Vec<String>> = refined_by_type
        .iter()
        .map(|(key, terms)| (key.clone(), terms.iter().map(|t| t.source.clone()).collect()))
        .collect();
    // no type refined: the glossary stays as it is
    let skip_dedupe = skip_dedupe || after_sources.is_empty();
    // the rows of every other type as the glossary file has them, then the refined types in order
    let mut refined_terms: Vec<NewGlossaryTerm> = glossarion_core::glossary_output::ExportOptions::from_config(config)
        .sorted(&existing)
        .into_iter()
        .filter(|t| !after_sources.contains_key(&refinement_type_key(&t.category)))
        .map(NewGlossaryTerm::from)
        .collect();
    refined_terms.extend(refined_by_type.into_iter().flat_map(|(_, terms)| terms));
    if relations_field.is_some() {
        // the relations column is never saved in the glossary (kept-original chunks still carry it)
        for t in &mut refined_terms {
            t.extra.retain(|k, _| !prompt_settings.is_relations_field(k));
        }
    }
    if description_tracker {
        // nor is the previous_descriptions column (the descriptions refinement replaced are kept after the final
        // merge below)
        for t in &mut refined_terms {
            t.extra.remove(glossarion_core::description_tracker::FIELD);
        }
    }

    // Persist per-type refinement completion/failure records with output identity hashes
    for (t_key, display) in &display_by_key {
        let done_c = *type_completed_chunks.get(t_key).unwrap_or(&0);
        let tot_c = *type_total_chunks.get(t_key).unwrap_or(&0);
        let after_sources: Vec<&str> = match after_sources.get(t_key) {
            Some(names) => names.iter().map(String::as_str).collect(),
            None => existing
                .iter()
                .filter(|t| refinement_type_key(&t.category) == *t_key)
                .map(|t| t.source.as_str())
                .collect(),
        };
        let out_hash = compute_refinement_identity_hash(t_key, &after_sources);
        let (status, err_msg) = if let Some(err) = type_failed_error.get(t_key) {
            ("failed".to_string(), err.clone())
        } else {
            ("completed".to_string(), String::new())
        };
        let _ = glossary.upsert_refinement_progress(&GlossaryRefinementProgress {
            book_id: book.id.clone(),
            type_key: t_key.clone(),
            entry_type: display.clone(),
            status,
            input_identity_hash: input_hashes.get(t_key).cloned().unwrap_or_default(),
            output_identity_hash: out_hash,
            model_name: type_model_used
                .get(t_key)
                .cloned()
                .unwrap_or_else(|| model_spec.clone()),
            entry_count_before: *input_counts.get(t_key).unwrap_or(&0),
            entry_count_after: after_sources.len(),
            completed_chunks: done_c,
            total_chunks: tot_c,
            error: err_msg,
            updated_at: Utc::now().timestamp(),
        });
    }

    let after_count = glossary.replace_all(&book.id, &refined_terms)?;
    let dupes_removed = if skip_dedupe {
        0
    } else {
        // the final merge's dedup is a pass of the diff history (the Description tracker gets the whole
        // refinement below)
        let options = MergeOptions { order: RowOrder::Stored, without_tracker: true, ..Default::default() };
        let report = glossary.merge_terms(&book.id, &[], &options)?;
        let info = PassInfo::dedup(
            "dedup_refinement",
            format!("Glossary refinement – final merge dedup ({active_entries_str})"),
        );
        glossary_history::record_dedup(&gpath, &info, &report.before, &report.after, config);
        report.removed
    };
    let final_count = after_count.saturating_sub(dupes_removed);
    if description_tracker {
        // one "refinement" pass: the glossary refinement started from -> the glossary after its final merge dedup
        // (PySide6 `_record_refinement_descriptions(original_glossary, rebuilt)`)
        let after = glossary.list(&book.id).unwrap_or_default();
        record_replaced_descriptions(
            config,
            &gpath,
            &tracked_rows(&existing),
            &tracked_rows(&after),
            "refinement",
            None,
            &[],
        );
    }
    if type_failed_error.is_empty() {
        let _ = glossary.clear_refinement_chunks(&book.id);
    }
    let _ = glossary.export_book_files(&book.id, Path::new(&book.output_folder));
    if let Ok(all_terms) = glossary.list(&book.id) {
        let _ = glossary_history::record(&gpath, "refinement", &all_terms, config, false, "");
    }
    bus.emit_glossary_updated(job_id, &book.id, 0, dupes_removed, final_count, vec![]);

    bus.log_stage(
        job_id,
        &book.id,
        "glossary",
        "info",
        "glossary_refine_done",
        format!(
            "✅ LLM Glossary Refinement complete: {before_count} → {final_count} canonical terms (backup saved)."
        ),
        None,
    );

    Ok((before_count, final_count))
}

#[cfg(test)]
mod refinement_tests {
    use super::*;
    use glossarion_core::glossary::GlossaryTerm;

    fn sample_term(cat: &str, src: &str, tr: &str, gender: &str, note: &str) -> GlossaryTerm {
        GlossaryTerm {
            id: 0,
            book_id: "b1".into(),
            source: src.into(),
            translation: tr.into(),
            category: cat.into(),
            gender: gender.into(),
            aliases: vec![],
            note: note.into(),
            auto_inject: true,
            occurrences: 1,
            first_chapter: String::new(),
            extra: Default::default(),
        }
    }

    #[test]
    fn refinement_csv_roundtrip_preserves_custom_categories_and_commas() {
        let terms = vec![
            sample_term("Species", "火鬃野猪", "Fire-Mane Wild Boar", "", "Fierce beast, tier 2"),
            sample_term("Character", "陈淮生", "Chen Huaisheng", "Male", "Protagonist"),
        ];
        let cols_owned = refinement_columns(&terms, &["description".to_string()]);
        assert_eq!(cols_owned, vec!["type", "raw_name", "translated_name", "gender", "description"]);
        let cols = as_strs(&cols_owned);
        let csv_text = serialize_refinement_rows(&terms, &cols, ',');
        let (parsed, fmt) = parse_refinement_response(&csv_text, &cols, ',');
        assert_eq!(fmt, "csv");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].category, "Species");
        assert_eq!(parsed[0].source, "火鬃野猪");
        assert_eq!(parsed[0].note, "Fierce beast, tier 2");
        assert_eq!(parsed[1].gender, "Male");
    }

    #[test]
    fn the_previous_descriptions_column_goes_only_with_tracker_entries_and_selected_types() {
        // PySide6 _refinement_description_field / _with_previous_descriptions
        use glossarion_core::description_tracker as dt;
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path().join("glossary.csv");
        let cfg = json!({"glossary_description_tracker": true}).as_object().unwrap().clone();
        let mut terms = vec![
            sample_term("character", "미라", "Mira", "Female", "a young mage"),
            sample_term("terms", "등불", "Lantern", "", "a lamp"),
        ];
        let desc = ["description".to_string()];
        // a tracker with nothing in it: no column at all
        assert!(!with_previous_descriptions(&mut terms, &g, &cfg));
        assert!(terms.iter().all(|t| !t.extra.contains_key(dt::FIELD)));
        assert!(!refinement_columns(&terms, &desc).iter().any(|c| c == dt::FIELD));
        let rows = |a: &str, b: &str| {
            vec![
                dt::TrackedRow { raw_name: "미라".into(), translated_name: "Mira".into(), kind: "character".into(), description: a.into() },
                dt::TrackedRow { raw_name: "등불".into(), translated_name: "Lantern".into(), kind: "terms".into(), description: b.into() },
            ]
        };
        dt::record_replaced(&g, &rows("a child", "an oil lamp"), &rows("a young mage", "a lamp"), "dedup", None, &|_k: &str| true, &[])
            .unwrap();
        // the column is sent, filled only for the selected types (Characters: terms has no gender field)
        assert!(with_previous_descriptions(&mut terms, &g, &cfg));
        assert_eq!(terms[0].extra.get(dt::FIELD).map(|s| s.as_str()), Some("a child"));
        assert_eq!(terms[1].extra.get(dt::FIELD).map(|s| s.as_str()), Some(""));
        assert!(refinement_columns(&terms, &desc).iter().any(|c| c == dt::FIELD));
        let all = json!({"glossary_description_tracker": true, "glossary_description_tracker_mode": "all"});
        assert!(with_previous_descriptions(&mut terms, &g, all.as_object().unwrap()));
        assert_eq!(terms[1].extra.get(dt::FIELD).map(|s| s.as_str()), Some("an oil lamp"));
    }

    #[test]
    fn refinement_gets_the_newest_max_previous_descriptions() {
        // PySide6 test_refinement_gets_the_newest_max_previous_descriptions: 5 kept, -1 / 0 / 3 (and unset = 3)
        use glossarion_core::description_tracker as dt;
        let tmp = tempfile::tempdir().unwrap();
        let g = tmp.path().join("glossary.csv");
        let mira = |d: &str| dt::TrackedRow { raw_name: "m".into(), translated_name: "Mira".into(), kind: "character".into(), description: d.into() };
        let mut tracker = dt::empty_tracker();
        for text in ["one", "two", "three", "four", "five"] {
            dt::record_previous(&mut tracker, &mira("a young mage"), text, "dedup", None);
        }
        dt::write_tracker(&dt::tracker_path_for_glossary(&g), &mut tracker).unwrap();
        let cell = |max: Option<i64>| -> Option<String> {
            let mut cfg = json!({"glossary_description_tracker": true});
            if let Some(m) = max {
                cfg["glossary_description_tracker_max"] = json!(m);
            }
            let mut terms = vec![sample_term("character", "m", "Mira", "Female", "a young mage")];
            with_previous_descriptions(&mut terms, &g, cfg.as_object().unwrap())
                .then(|| terms[0].extra.get(dt::FIELD).cloned().unwrap_or_default())
        };
        assert_eq!(cell(None).as_deref(), Some("three | four | five"));
        assert_eq!(cell(Some(3)).as_deref(), Some("three | four | five"));
        assert_eq!(cell(Some(-1)).as_deref(), Some("one | two | three | four | five"));
        assert_eq!(cell(Some(0)), None); // 0 = no column at all
        // the tracker file keeps all five whatever the setting
        let kept = dt::load_tracker(&dt::tracker_path_for_glossary(&g));
        assert_eq!(dt::previous_descriptions(&kept, "m", "a young mage").len(), 5);
    }

    #[test]
    fn refinement_rows_carry_the_custom_columns() {
        let mut lin = sample_term("Character", "林风", "Lin Feng", "Male", "Hero");
        lin.extra.insert("power".into(), "Fire".into());
        let fields = vec!["description".to_string(), "power".to_string()];
        let cols_owned = refinement_columns(std::slice::from_ref(&lin), &fields);
        assert_eq!(cols_owned, vec!["type", "raw_name", "translated_name", "gender", "description", "power"]);
        let cols = as_strs(&cols_owned);
        let csv_text = serialize_refinement_rows(std::slice::from_ref(&lin), &cols, ',');
        assert_eq!(csv_text, "Character,林风,Lin Feng,Male,Hero,Fire");
        let (parsed, _) = parse_refinement_response(&csv_text, &cols, ',');
        assert_eq!(parsed[0].note, "Hero");
        assert_eq!(parsed[0].extra.get("power").map(String::as_str), Some("Fire"));
        // Without description in the custom columns, its column is not sent.
        let cols_owned = refinement_columns(std::slice::from_ref(&lin), &["power".to_string()]);
        assert_eq!(cols_owned, vec!["type", "raw_name", "translated_name", "gender", "power"]);
    }

    #[test]
    fn prioritized_partitioning_splits_large_glossaries_within_budget() {
        let mut by_type = Vec::new();
        let chars: Vec<GlossaryTerm> = (0..60)
            .map(|i| sample_term("Character", &format!("角色{i}"), &format!("Character Name {i}"), "Male", "Desc"))
            .collect();
        let locs: Vec<GlossaryTerm> = (0..40)
            .map(|i| sample_term("Location", &format!("地点{i}"), &format!("Location Place {i}"), "", "Place"))
            .collect();
        by_type.push(("Location".into(), locs));
        by_type.push(("Character".into(), chars));

        let cols = vec!["type", "raw_name", "translated_name", "gender", "description"];
        let budget = 250;
        let parts = partition_prioritized_types(&by_type, &cols, ',', budget);
        assert!(parts.len() > 2, "should split into multiple token-safe chunks");
        assert_eq!(parts[0][0].category, "Character", "Characters must be prioritized first");
        for part in &parts {
            let toks = count_tokens(&serialize_refinement_rows(part, &cols, ','));
            assert!(toks <= budget, "chunk exceeded token budget: {toks} > {budget}");
        }
    }
}

#[cfg(test)]
mod settings_tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::Value;

    fn cfg_with(entries: &[(&str, Value)]) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut map = serde_json::Map::new();
        for (k, v) in entries {
            map.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&map).unwrap();
        cfg
    }

    fn nt(cat: &str, src: &str, tr: &str) -> NewGlossaryTerm {
        NewGlossaryTerm {
            source: src.into(),
            translation: tr.into(),
            category: cat.into(),
            gender: String::new(),
            aliases: vec![],
            note: String::new(),
            auto_inject: true,
            extra: Default::default(),
        }
    }

    #[test]
    fn surname_tracking_line_follows_the_surnames_entry_type() {
        let rule = "- Remove generic entries.\n- {surname_tracking_instruction}\n- Reject useless entries.";
        // Default entry types have Surnames enabled: the rule is written out.
        let out = apply_surname_tracking_placeholder(rule, &cfg_with(&[]));
        assert_eq!(
            out,
            format!(
                "- Remove generic entries.\n- {}\n- Reject useless entries.",
                glossarion_core::glossary_prompt::spec().texts["surname_tracking_instruction"]
            )
        );
        // Surnames off: the line is removed.
        let off = cfg_with(&[(
            "custom_entry_types",
            serde_json::json!({"character": {"enabled": true, "has_gender": true},
                               "surnames": {"enabled": false, "has_gender": false}}),
        )]);
        assert_eq!(
            apply_surname_tracking_placeholder(rule, &off),
            "- Remove generic entries.\n- Reject useless entries."
        );
        // A stored text and stored conditions ("Edit placeholder text").
        let edited = cfg_with(&[(
            "glossary_placeholder_texts",
            serde_json::json!({"surname_tracking_instruction": "Mine.",
                               "@conditions": {"surname_tracking_instruction": []}}),
        ), (
            "custom_entry_types",
            serde_json::json!({"surnames": {"enabled": false}}),
        )]);
        assert_eq!(
            apply_surname_tracking_placeholder(rule, &edited),
            "- Remove generic entries.\n- Mine.\n- Reject useless entries."
        );
        // The built-in prompt has the placeholder, as Glossarion's.
        assert!(DEFAULT_REFINEMENT_SYSTEM_PROMPT.contains("- {surname_tracking_instruction}\n"));
    }

    const GENDER_LINE: &str = "- In the description column, fix pronouns that contradict a character's gender column and translate the same name or term the same way everywhere.";

    /// The built-in Refinement system prompt is PySide6's (`DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT`,
    /// copied into pyside6_defaults.json by rust/scripts/sync_settings_defaults.py).
    #[test]
    fn default_refinement_prompt_is_pyside6s() {
        let defaults: Value =
            serde_json::from_str(include_str!("../../glossarion-core/src/pyside6_defaults.json")).unwrap();
        let pyside6 = defaults
            .as_object()
            .and_then(|m| m.values().find_map(|v| v.get("glossary_refinement_system_prompt")).or_else(|| m.get("glossary_refinement_system_prompt")))
            .and_then(Value::as_str)
            .expect("pyside6_defaults.json has the refinement prompt");
        assert_eq!(DEFAULT_REFINEMENT_SYSTEM_PROMPT, pyside6);
        // test_default_prompt_has_the_gender_line_and_the_linking_placeholder_line
        assert_eq!(
            DEFAULT_REFINEMENT_SYSTEM_PROMPT
                .matches(&format!("{GENDER_LINE}\n- {{relations_linking_instruction}}\n"))
                .count(),
            1
        );
        assert!(DEFAULT_REFINEMENT_SYSTEM_PROMPT.contains(&format!("content.\n{GENDER_LINE}")));
        assert_eq!(DEFAULT_REFINEMENT_SYSTEM_PROMPT.chars().count(), 1560);
    }

    #[test]
    fn linking_line_follows_the_relations_tracker() {
        // off: the line is removed, the gender line is always sent
        let off = apply_refinement_rule_placeholders(DEFAULT_REFINEMENT_SYSTEM_PROMPT, &cfg_with(&[]));
        assert!(!off.contains("relations_linking_instruction") && !off.contains("same character"));
        assert!(off.contains(&format!("{GENDER_LINE}\n- If two entries conflict")));
        // on: the built-in text naming the relations column
        let on = cfg_with(&[
            ("glossary_enable_relations_tracker", Value::Bool(true)),
            ("glossary_relations_field_name", Value::String("links".into())),
        ]);
        let text = glossarion_core::glossary_prompt::spec().texts["relations_linking_instruction"].replace("{field}", "links");
        let out = apply_refinement_rule_placeholders(DEFAULT_REFINEMENT_SYSTEM_PROMPT, &on);
        assert!(out.contains(&format!("{GENDER_LINE}\n- {text}\n- If two")));
        // no migration: a saved older default is sent as it is
        let old = DEFAULT_REFINEMENT_SYSTEM_PROMPT.replace(&format!("{GENDER_LINE}\n- {{relations_linking_instruction}}\n"), "");
        assert_eq!(old.chars().count(), 1379);
        let sent = apply_refinement_rule_placeholders(&old, &on);
        assert!(!sent.contains(GENDER_LINE) && !sent.contains("same character"));
    }

    /// test_refinement_sends_the_tracker_relations_and_records_the_links_it_adds: the request rows
    /// carry the tracker's relations, the links the response adds are recorded and the column is
    /// never kept in the glossary.
    #[test]
    fn refinement_sends_the_tracker_relations_and_records_the_links_it_adds() {
        use glossarion_core::relations_tracking as links;
        let tmp = tempfile::tempdir().unwrap();
        let gpath = tmp.path().join("glossary.csv");
        let tracker = serde_json::json!({"version": 1, "entries": {
            "김민수": {"raw_name": "김민수", "translated_name": "Kim Min-su", "relations": {
                "김민지": {"target_raw": "김민지", "occurrences": [
                    {"label": "Older Sister", "chapter_index": 2, "chapter_num": 3, "chapter_file": "ch003.xhtml"}]}}},
            "검후": {"raw_name": "검후", "relations": {}, "descriptions": [
                {"text": "Kim Min-ji's title", "chapter_index": 6, "chapter_num": 7, "chapter_file": "ch007.xhtml"}]}
        }});
        std::fs::write(links::tracker_path_for_glossary(&gpath), tracker.to_string()).unwrap();
        let cfg = cfg_with(&[
            ("glossary_enable_relations_tracker", Value::Bool(true)),
            ("custom_glossary_fields", serde_json::json!(["description", "relations"])),
        ]);
        let settings = crate::glossary_settings::prompt_settings(&cfg);
        let term = |raw: &str, tr: &str, gender: &str, note: &str| glossarion_core::glossary::GlossaryTerm {
            id: 0,
            book_id: "b".into(),
            source: raw.into(),
            translation: tr.into(),
            category: "character".into(),
            gender: gender.into(),
            aliases: vec![],
            note: note.into(),
            auto_inject: true,
            occurrences: 1,
            first_chapter: String::new(),
            extra: Default::default(),
        };
        let mut entries = vec![
            term("김민지", "Kim Min-ji", "female", "A swordswoman"),
            term("김민수", "Kim Min-su", "male", "Her brother"),
            term("검후", "Sword Empress", "female", "Kim Min-ji's title"),
        ];
        with_tracker_relations(&mut entries, &settings.relations_field(), &settings, &gpath);
        let fields = glossarion_core::glossary_output::persisted_custom_fields(&cfg);
        let cols_owned = refinement_columns(&entries, &fields);
        assert_eq!(cols_owned, ["type", "raw_name", "translated_name", "gender", "description", "relations"]);
        let cols = as_strs(&cols_owned);
        let payload = serialize_refinement_rows(&entries, &cols, ',');
        let lines: Vec<&str> = payload.lines().collect();
        assert_eq!(lines[0], "character,김민지,Kim Min-ji,female,A swordswoman,김민수: Older Sister");
        assert_eq!(lines[1], "character,김민수,Kim Min-su,male,Her brother,");
        assert_eq!(lines[2], "character,검후,Sword Empress,female,Kim Min-ji's title,");

        let response = format!("{}\n{}\n{}", lines[0], lines[1], "character,검후,Sword Empress,female,Kim Min-ji's title,김민지: Title");
        let (mut parsed, _) = parse_refinement_response(&response, &cols, ',');
        assert_eq!(parsed[2].extra.get("relations").map(String::as_str), Some("김민지: Title"));
        let log = record_refinement_relations(&mut parsed, &settings, &gpath);
        assert_eq!(log, Some(("info", "🔗 Relations tracker: glossary refinement linked 1 new pair(s).".to_string())));
        assert!(parsed.iter().all(|t| !t.extra.contains_key("relations")));

        let back = links::load_for_glossary(&gpath).unwrap();
        let link = &back["entries"]["김민지"]["relations"]["검후"];
        assert_eq!(link["occurrences"][0]["label"], "Title");
        assert_eq!(link["occurrences"][0]["chapter_num"], 7);
        assert_eq!(link["same_character"], true);
        assert_eq!(back["entries"]["김민수"]["relations"]["김민지"]["occurrences"].as_array().unwrap().len(), 1);
        // the next refinement sends the link on 검후's row
        let mut again = vec![term("검후", "Sword Empress", "female", "")];
        with_tracker_relations(&mut again, "relations", &settings, &gpath);
        assert_eq!(again[0].extra["relations"], "김민지: Title");
    }

    #[test]
    fn input_budget_follows_auto_compression_and_factor() {
        // Default: glossary limit inherits max_output_tokens' default 128000, auto factor 1.5.
        let cfg = cfg_with(&[]);
        assert_eq!(glossary_input_budget(&cfg), ((128_000 - 500) as f64 / 1.5) as usize);
        // PySide6's saved default "-1" also means "use the main limit".
        let cfg = cfg_with(&[
            ("glossary_max_output_tokens", serde_json::json!("-1")),
            ("max_output_tokens", serde_json::json!(40_000)),
        ]);
        assert_eq!(glossary_output_limit(&cfg), 40_000);
        assert_eq!(glossary_input_budget(&cfg), ((40_000 - 500) as f64 / 1.4) as usize);
        assert_eq!(glossary_output_limit(&cfg_with(&[])), 128_000);
        let cfg = cfg_with(&[("glossary_max_output_tokens", serde_json::json!(16_000))]);
        assert_eq!(glossary_input_budget(&cfg), 15_500);
        let cfg = cfg_with(&[
            ("glossary_max_output_tokens", serde_json::json!(16_000)),
            ("glossary_auto_compression", serde_json::json!(false)),
            ("glossary_compression_factor", serde_json::json!(2.0)),
        ]);
        assert_eq!(glossary_input_budget(&cfg), 7_750);
        assert_eq!(glossary_auto_compression_factor(20_000), 1.2);
        assert_eq!(glossary_auto_compression_factor(40_000), 1.4);
    }

    #[test]
    fn glossary_limit_follows_the_limit_a_provider_reported() {
        // `_effective_glossary_output_limit`: lowered to the model's cached limit, and the chunk
        // budget follows it.
        let cfg = cfg_with(&[("max_output_tokens", serde_json::json!(40_000))]);
        let model = "glossary-limit-test-model";
        assert_eq!(glossary_output_limit_for_model(&cfg, model), 40_000);
        glossarion_providers::output_limits::remember_output_limit(model, 16_000);
        assert_eq!(glossary_output_limit_for_model(&cfg, model), 16_000);
        // the Auto factor stays the configured limit's (40000 -> 1.4); only the limit is lowered
        assert_eq!(glossary_input_budget_for_limit(&cfg, 16_000), 11_071);
        assert_eq!(glossary_output_limit_for_model(&cfg, "glossary-limit-other-model"), 40_000);
    }

    #[test]
    fn key_pool_limit_lowers_the_budget_but_not_the_auto_factor() {
        // main 128000 (factor 1.5), glossary keys capped at 8192: (8192 - 500) / 1.5
        let cfg = cfg_with(&[
            ("use_glossary_keys", serde_json::json!(true)),
            (
                "glossary_keys",
                serde_json::json!([{"api_key": "a", "individual_output_token_limit": 8192}]),
            ),
        ]);
        assert_eq!(glossary_output_limit(&cfg), 8192);
        assert_eq!(glossary_input_budget(&cfg), 5128);
    }

    #[test]
    fn chapter_split_switch_and_minimal_threshold() {
        let html = format!("<p>{}</p>", "가".repeat(250));
        assert_eq!(extraction_chunks(&html, false, 100, 10).len(), 1);
        assert_eq!(extraction_chunks(&html, true, 100, 100_000).len(), 3);
        assert_eq!(extraction_chunks(&html, true, 0, 100_000).len(), 1);
    }

    #[test]
    fn minimal_filter_mode_keeps_by_honorific() {
        assert!(minimal_filter_keeps("all", "location", "서울"));
        assert!(minimal_filter_keeps("only_with_honorifics", "character", "유카리님"));
        assert!(!minimal_filter_keeps("only_with_honorifics", "character", "유카리"));
        assert!(!minimal_filter_keeps("only_with_honorifics", "term", "성좌"));
        assert!(minimal_filter_keeps("only_without_honorifics", "term", "성좌"));
        assert!(minimal_filter_keeps("only_without_honorifics", "character", "유카리"));
        assert!(!minimal_filter_keeps("only_without_honorifics", "character", "유카리님"));
        assert!(!minimal_filter_keeps("only_without_honorifics", "location", "서울"));
    }

    #[test]
    fn entry_type_and_cjk_filters_drop_entries() {
        let mut warnings = Vec::new();
        let cfg = cfg_with(&[("glossary_entry_type_filter_mode", serde_json::json!("strict"))]);
        let mut terms = vec![nt("character", "성좌", "Seongjwa"), nt("weapon", "검", "Sword")];
        assert_eq!(filter_extracted_terms(&cfg, &mut terms, || None, &mut warnings), 1);
        assert_eq!(terms.len(), 1);

        let cfg = cfg_with(&[("glossary_cjk_script_filter", serde_json::json!(true))]);
        let mut terms = vec![
            nt("term", "성좌", "Constellation"),
            nt("term", "마왕", "마왕"),
            nt("term", "Sword", "Sword"),
        ];
        assert_eq!(filter_extracted_terms(&cfg, &mut terms, || Some(true), &mut warnings), 2);
        assert_eq!(terms[0].source, "성좌");
        // Off by default.
        let cfg = cfg_with(&[]);
        let mut terms = vec![nt("term", "마왕", "마왕")];
        assert_eq!(filter_extracted_terms(&cfg, &mut terms, || None, &mut warnings), 0);
    }
}

#[cfg(test)]
mod book_title_tests {
    use super::*;
    use glossarion_core::db::Db;

    fn book(dir: &Path) -> BookRecord {
        BookRecord {
            id: "b1".into(),
            title: "전지적 독자 시점".into(),
            translated_title: None,
            author: String::new(),
            source_path: String::new(),
            output_folder: dir.to_string_lossy().into_owned(),
            cover_href: None,
            accent: String::new(),
            total_chapters: 0,
            completed_chapters: 0,
            status: String::new(),
            created_at: 0,
            updated_at: 0,
        }
    }

    #[test]
    fn adds_the_book_title_row_once() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("metadata.json"),
            r#"{"translated_title": "Omniscient Reader's Viewpoint"}"#,
        )
        .unwrap();
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        let b = book(dir.path());
        assert!(ensure_book_title_term(&store, &b).unwrap());
        assert!(!ensure_book_title_term(&store, &b).unwrap());
        let terms = store.list("b1").unwrap();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].category, "book");
        assert_eq!(terms[0].source, "전지적 독자 시점");
        assert_eq!(terms[0].translation, "Omniscient Reader's Viewpoint");
    }
}

#[cfg(test)]
mod diff_history_tests {
    use super::*;
    use glossarion_core::db::Db;

    #[test]
    fn a_harvest_with_history_is_a_dedup_pass_of_its_chunk() {
        let dir = tempfile::tempdir().unwrap();
        let store = GlossaryStore::new(Db::open_in_memory().unwrap());
        let mut on = serde_json::Map::new();
        on.insert(glossary_history::SETTING_TRACKING.into(), serde_json::json!(true));
        store.settings().patch(&on).unwrap();
        let book = BookRecord {
            id: "b1".into(),
            title: "Book".into(),
            translated_title: None,
            author: String::new(),
            source_path: String::new(),
            output_folder: dir.path().to_string_lossy().into_owned(),
            cover_href: None,
            accent: String::new(),
            total_chapters: 0,
            completed_chapters: 0,
            status: String::new(),
            created_at: 0,
            updated_at: 0,
        };
        let bus = EventBus::new(16);
        let info = PassInfo::dedup("dedup_single_pass", "Single Pass glossary – Chapter 1 2/3 dedup").chunk(2, 3);
        harvest_and_sync_glossary(
            &store,
            &bus,
            "job",
            &book,
            "Chapter 1 2/3",
            "type,raw_name,translated_name,gender\ncharacter,아서,Arthur,male\n",
            &info,
            &ChapterPlace { index: 2, num: 3, file: "c3.xhtml".into() },
        );
        let rows = glossary_history::versions(&dir.path().join("glossary.csv"));
        assert_eq!(rows.len(), 1, "{rows:?}");
        assert_eq!(rows[0].kind, glossary_history::KIND_DEDUP);
        assert_eq!(rows[0].operation, "dedup_single_pass");
        assert_eq!(rows[0].chunk, "2/3");
        // the rows given to the pass: the new ones too
        assert_eq!(rows[0].entries_before, Some(1));
        assert_eq!(rows[0].label, "Dedup · Single Pass Chapter 1 2/3");

        // tracking off: nothing is recorded
        let mut off = serde_json::Map::new();
        off.insert(glossary_history::SETTING_TRACKING.into(), serde_json::json!(false));
        store.settings().patch(&off).unwrap();
        harvest_and_sync_glossary(&store, &bus, "job", &book, "c", "character,미라,Mira,female", &info, &ChapterPlace::default());
        assert_eq!(glossary_history::versions(&dir.path().join("glossary.csv")).len(), 1);
    }

    fn chapter(key: &str, spine_index: i64, href: String) -> ChapterProgress {
        ChapterProgress { key: key.into(), spine_index, title: format!("Chapter {key}"), source_href: href, ..blank_chapter() }
    }

    fn blank_chapter() -> ChapterProgress {
        serde_json::from_value(json!({
            "book_id": "book", "key": "", "spine_index": 0, "title": "", "subtitle": "", "source_href": "",
            "output_file": "", "status": "pending", "previous_status": "", "model": "", "key_identifier": "",
            "chunks": 0, "qa_failed": false, "qa_issues": [], "qa_issue_previews": [], "content_hash": "",
            "refinement_status": "", "refinement_model": "", "updated_at": 0
        }))
        .unwrap()
    }

    #[test]
    fn chapters_are_numbered_as_pyside6_does_when_it_extracts() {
        let files = ["OEBPS/cover.xhtml", "OEBPS/notice.xhtml", "OEBPS/ch_012.xhtml", "OEBPS/v2_ch013.xhtml"];
        let chapters: Vec<ChapterProgress> =
            files.iter().enumerate().map(|(i, f)| chapter(&i.to_string(), i as i64, f.to_string())).collect();
        let order: Vec<(String, bool)> = files.iter().map(|f| (f.to_string(), f.contains("cover"))).collect();
        // the cover is a special file, so it is not extracted
        let extracted: Vec<&ChapterProgress> = chapters[1..].iter().collect();
        let numbers = |spine_order: bool, order: &[(String, bool)]| -> Vec<(i64, i64, String)> {
            let places = chapter_places(spine_order, &extracted, order);
            extracted.iter().map(|c| &places[&c.key]).map(|p| (p.index, p.num, p.file.clone())).collect()
        };
        let row = |i: i64, n: i64, f: &str| (i, n, f.to_string());
        assert_eq!(
            numbers(false, &order),
            [row(0, 1, "notice.xhtml"), row(1, 12, "ch_012.xhtml"), row(2, 13, "v2_ch013.xhtml")]
        );
        assert_eq!(
            numbers(true, &order),
            [row(0, 1, "notice.xhtml"), row(1, 2, "ch_012.xhtml"), row(2, 3, "v2_ch013.xhtml")]
        );
        // no reading order: not an EPUB
        assert_eq!(
            numbers(true, &[]),
            [row(0, 1, "notice.xhtml"), row(1, 2, "ch_012.xhtml"), row(2, 3, "v2_ch013.xhtml")]
        );
    }

    const HEADER: &str = "type,raw_name,translated_name,gender,relations";

    /// Extract three small chapters with `mode`; `reply` answers each request. Returns the run's folder.
    async fn extract(mode: &str, extra: serde_json::Value, reply: crate::refinement::tests::Reply) -> crate::refinement::tests::Env {
        extract_and_count(mode, extra, reply).await.0
    }

    async fn extract_and_count(
        mode: &str,
        extra: serde_json::Value,
        reply: crate::refinement::tests::Reply,
    ) -> (crate::refinement::tests::Env, ExtractionSummary) {
        let server = crate::refinement::tests::server(reply, None).await;
        let mut settings = json!({
            "glossary_enable_relations_tracker": true, "custom_glossary_fields": ["relations"],
            "glossary_minimal_include_relations": true, "compress_glossary_prompt": true,
        });
        for (k, v) in extra.as_object().unwrap() {
            settings[k] = v.clone();
        }
        let e = crate::refinement::tests::env(&server.base, settings);
        let mut chapters = Vec::new();
        for (i, text) in ["하린이 도윤을 만났다.", "도윤은 서연을 보았다.", "하린과 서연은 자매였다."].iter().enumerate() {
            let file = e.out.join(format!("part{}.html", i + 1));
            std::fs::write(&file, format!("<html><body><p>{text}</p></body></html>")).unwrap();
            chapters.push(chapter(&format!("{}", i + 1), i as i64, file.to_string_lossy().into_owned()));
        }
        let summary = run_glossary_extraction(
            &e.config, &e.glossary, &e.providers, &e.bus, "job", &e.book, &chapters, mode,
            &CancellationToken::new(), &AtomicBool::new(false), |_, _| {},
        )
        .await
        .unwrap();
        (e, summary)
    }

    #[tokio::test]
    async fn a_run_counts_each_new_entry_once() {
        let reply = |index: usize, _: &serde_json::Value| {
            let name = ["하린,Harin", "도윤,Doyun", "서연,Seoyeon"][index % 3];
            format!("type,raw_name,translated_name,gender\ncharacter,{name},\ncharacter,마루,Maru,")
        };
        for batch in [false, true] {
            let settings = json!({"batch_translation": batch, "batch_size": 3, "glossary_request_merge_count": 1});
            let (_e, counted) = extract_and_count("balanced", settings, Arc::new(reply)).await;
            let seen = (counted.total_terms, counted.terms_added, counted.terms_merged);
            assert_eq!(seen, (4, 4, 2), "parallel requests: {batch}");
        }
    }

    fn tracker(e: &crate::refinement::tests::Env, name: &str) -> serde_json::Value {
        std::fs::read_to_string(e.out.join(name)).map(|t| serde_json::from_str(&t).unwrap()).unwrap_or_default()
    }

    /// `(label, chapter_num)` of what the first name is told to be to the second.
    fn relation(t: &serde_json::Value, a: &str, b: &str) -> Vec<(String, i64)> {
        let seen = t["entries"][a]["relations"][b]["occurrences"].as_array().cloned().unwrap_or_default();
        seen.iter().map(|o| (o["label"].as_str().unwrap().into(), o["chapter_num"].as_i64().unwrap())).collect()
    }

    #[tokio::test]
    async fn an_extraction_records_genders_and_relations_by_chapter_and_settles_the_rows() {
        let e = extract(
            "balanced",
            json!({"glossary_request_merge_count": 2, "glossary_dedup_algorithm": "auto"}),
            Arc::new(|index, _| match index {
                0 => format!("{HEADER}\ncharacter,하린,Harin,female,도윤: Friend\ncharacter,도윤,Doyun,male,서연: Teacher"),
                _ => format!("{HEADER}\ncharacter,하린,Harin,male,서연: Older sister\ncharacter,서연,Seoyeon,female,"),
            }),
        )
        .await;
        let relations = tracker(&e, "relations_tracker.json");
        // each relation is filed at the chapter of its request that shows both names
        assert_eq!(relation(&relations, "도윤", "하린"), [("Friend".to_string(), 1)]);
        assert_eq!(relation(&relations, "서연", "도윤"), [("Teacher".to_string(), 2)]);
        assert_eq!(relation(&relations, "서연", "하린"), [("Older sister".to_string(), 3)]);
        let genders = tracker(&e, "gender_gender_tracker.json");
        let seen: Vec<(&str, i64)> = genders["entries"]["하린"]["occurrences"]
            .as_array()
            .unwrap()
            .iter()
            .map(|o| (o["gender"].as_str().unwrap(), o["chapter_num"].as_i64().unwrap()))
            .collect();
        assert_eq!(seen, [("female", 1), ("male", 3)]);
        // one row for a name seen with both genders, and no relations column in the glossary
        let rows = e.glossary.list("book").unwrap();
        assert_eq!(rows.iter().filter(|t| t.source == "하린").count(), 1, "{rows:?}");
        assert!(!std::fs::read_to_string(e.out.join("glossary.csv")).unwrap().contains("Friend"));
    }

    #[tokio::test]
    async fn a_minimal_run_records_its_relations_at_the_end_and_no_genders() {
        let e = extract(
            "minimal",
            json!({"glossary_request_merge_count": 3, "glossary_use_smart_filter": false}),
            Arc::new(|_, _| format!("{HEADER}\ncharacter,하린,Harin,female,서연: Older sister\ncharacter,서연,Seoyeon,female,")),
        )
        .await;
        assert_eq!(relation(&tracker(&e, "relations_tracker.json"), "서연", "하린"), [("Older sister".to_string(), 3)]);
        assert!(tracker(&e, "gender_gender_tracker.json").is_null());
        let off = extract(
            "balanced",
            json!({"glossary_enable_relations_tracker": false}),
            Arc::new(|_, _| "type,raw_name,translated_name,gender\ncharacter,하린,Harin,female".into()),
        )
        .await;
        assert!(tracker(&off, "relations_tracker.json").is_null() && !tracker(&off, "gender_gender_tracker.json").is_null());
    }

    #[test]
    fn a_single_pass_answer_is_recorded_at_its_chapter() {
        let e = crate::refinement::tests::env("http://127.0.0.1:9", json!({
            "glossary_enable_relations_tracker": true, "custom_glossary_fields": ["relations"],
        }));
        let info = PassInfo::dedup("dedup_single_pass", "x");
        let place = ChapterPlace { index: 6, num: 7, file: "c7.xhtml".into() };
        let answer = |gender: &str| format!("{HEADER}\ncharacter,하린,Harin,{gender},도윤: Friend");
        for gender in ["male", "female", "female"] {
            harvest_and_sync_glossary(&e.glossary, &e.bus, "job", &e.book, "7", &answer(gender), &info, &place);
        }
        assert_eq!(relation(&tracker(&e, "relations_tracker.json"), "도윤", "하린"), [("Friend".to_string(), 7)]);
        let seen = &tracker(&e, "gender_gender_tracker.json")["entries"]["하린"]["occurrences"][0];
        assert_eq!((seen["chapter_index"].as_i64(), seen["chapter_file"].as_str()), (Some(6), Some("c7.xhtml")));
        let rows = e.glossary.list("book").unwrap();
        assert_eq!(rows.len(), 1, "{rows:?}");
    }
}