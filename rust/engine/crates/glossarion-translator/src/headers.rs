//! Legacy-parity Batch Chapter Header Translation & Cache (`translated_headers.txt` / `TOC.txt`).
//!
//! Matches Legacy Glossarion's `translate_headers_standalone.py` and `metadata_batch_translator.py`:
//! - Strict OPF spine ordering with filename-stem alignment (`rekey_header_cache`) so adding or
//!   removing chapters in a source EPUB never shifts later chapter titles.
//! - Legacy-compatible `translated_headers.txt` / `TOC.txt` persistence with `Status: ... translation failed`
//!   tracking so failed entries are retried on the next run instead of overwriting good headings.
//! - Glossary-aware batching (injects matching glossary terms for each header batch).
//! - Optional `batch_header_prepend_number_pattern` applied only at HTML/TOC sinks (keeping caches clean).
//! - Safe HTML `<title>` and `<h1>`–`<h3>` header rewriting without mangling chapter body markup.

use crate::dispatch::{dispatch_completion, ContextRotators, DispatchContext};
use crate::events::EventBus;
use anyhow::Result;
use glossarion_core::config::ConfigStore;
use glossarion_core::epub::{extract_html_heading, is_generic_chapter_stem};
use glossarion_core::glossary::GlossaryTerm;
use glossarion_providers::{ChatMessage, CompletionRequest, ProviderRegistry};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

pub const TRANSLATED_HEADERS_FILE: &str = "translated_headers.txt";
pub const TOC_FILE: &str = "TOC.txt";

pub const DEFAULT_BATCH_HEADER_SYSTEM_PROMPT: &str =
    "You are a professional translator specializing in novel chapter titles. You must translate the chapter titles to {target_lang}. Respond with only the translated JSON, nothing else. Maintain the original tone and style while making titles natural in the target language.";

pub const DEFAULT_BATCH_HEADER_PROMPT: &str =
    "Translate these chapter titles to {target_lang}.\n\
- For titles with parenthetical text, translate both the main title and the parenthetical content.\n\
- Translate the meaning accurately - don't use overly dramatic words unless the original implies them.\n\
- Preserve the chapter number format exactly as shown entirely in {target_lang}.\n\
Return ONLY a JSON object with chapter numbers as keys.\n\
Format: {\"1\": \"translated title\", \"2\": \"translated title\"}";

/// The `batch_header_prompt` default up to 9.15.x: its "Preserve the chapter number format exactly as shown."
/// line kept source chapter numbers untranslated; PySide6 `metadata_defaults.OLD_BATCH_HEADER_PROMPT`.
pub const OLD_BATCH_HEADER_PROMPT: &str =
    "Translate these chapter titles to {target_lang}.\n\
- For titles with parenthetical text, translate both the main title and the parenthetical content.\n\
- Translate the meaning accurately - don't use overly dramatic words unless the original implies them.\n\
- Preserve the chapter number format exactly as shown.\n\
Return ONLY a JSON object with chapter numbers as keys.\n\
Format: {\"1\": \"translated title\", \"2\": \"translated title\"}";

/// A saved `batch_header_prompt` that is exactly [`OLD_BATCH_HEADER_PROMPT`] (`\r\n` line endings accepted)
/// becomes [`DEFAULT_BATCH_HEADER_PROMPT`]; any other text, even one character different, stays
/// (PySide6 `metadata_defaults.upgrade_old_batch_header_prompt`).
pub fn upgrade_old_batch_header_prompt(text: &str) -> String {
    if text.replace("\r\n", "\n") == OLD_BATCH_HEADER_PROMPT {
        DEFAULT_BATCH_HEADER_PROMPT.to_string()
    } else {
        text.to_string()
    }
}

/// The config write of the batch header prompt upgrade, run when the engine opens its settings: the saved
/// prompt when it is exactly the old default, else empty.
pub fn stored_prompt_migration(cfg: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    let mut updates = serde_json::Map::new();
    if let Some(text) = cfg.get("batch_header_prompt").and_then(Value::as_str) {
        let new = upgrade_old_batch_header_prompt(text);
        if new != text {
            updates.insert("batch_header_prompt".into(), Value::String(new));
        }
    }
    updates
}

/// Parsed `translated_headers.txt` or `TOC.txt` cache.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeaderCache {
    /// 1-based chapter number -> original source title.
    pub source_headers: BTreeMap<usize, String>,
    /// 1-based chapter number -> successfully translated title (failed entries excluded).
    pub translated_headers: BTreeMap<usize, String>,
    /// 1-based chapter number -> output filename / normalized stem.
    pub output_files: BTreeMap<usize, String>,
    /// Count of explicitly failed entries skipped when loading.
    pub failed_count: usize,
}

/// Canonical spine chapter descriptor used to align, translate, and apply chapter headers.
#[derive(Debug, Clone, Default)]
pub struct SpineHeaderInfo {
    /// 1-based chapter number: for an EPUB, PySide6's (`numbered_source_headers`: the spine
    /// documents that have a header, in spine order from 1).
    pub number: usize,
    /// Stable chapter key from `ProgressStore`.
    pub chapter_key: String,
    /// Source title (the document's first heading, as PySide6 reads it; else EPUB heading / TOC / DB).
    pub source_title: String,
    /// Normalized stem (without `response_` prefix or `.html`/`.xhtml` extensions).
    pub stem: String,
    /// Output HTML filename inside `output_dir` (e.g. `response_0001_ch1.html`).
    pub output_file: String,
    /// The source document's file name without extensions (EPUB only): what PySide6 records as
    /// the entry's `Output File` and matches cached entries by.
    pub source_basename: String,
    /// The header is translated in this run (false: kept as cached, e.g. a chapter without output
    /// yet while compiling).
    pub translate: bool,
}

impl SpineHeaderInfo {
    /// The `Output File` a cache entry of this chapter records (PySide6: the source basename).
    fn cache_output_name(&self) -> String {
        if !self.source_basename.is_empty() {
            self.source_basename.clone()
        } else if self.output_file.is_empty() {
            self.stem.clone()
        } else {
            self.output_file.clone()
        }
    }
}

/// The chapters of a book as header numbers (`numbered_source_headers` for an EPUB source; every
/// row from 1 for other books). With `only_existing_outputs`, only chapters whose output file exists
/// are translated (`translate`), but every chapter is listed so cached entries of the others are kept.
pub fn spine_header_infos(
    source_path: &Path,
    output_dir: &Path,
    chapters: &[glossarion_core::progress::ChapterProgress],
    only_existing_outputs: bool,
) -> Vec<SpineHeaderInfo> {
    let is_epub = source_path.is_file()
        && source_path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("epub"));
    let epub_meta = if is_epub { glossarion_core::epub::inspect_epub(source_path).ok() } else { None };
    let numbered: HashMap<String, (usize, String)> = if is_epub {
        let mapping = glossarion_core::source_headers::source_header_mapping(source_path);
        glossarion_core::source_headers::numbered_source_headers(&mapping)
            .into_iter()
            .enumerate()
            .map(|(i, (basename, title))| (basename, (i + 1, title)))
            .collect()
    } else {
        HashMap::new()
    };
    let mut extra_number = numbered.len();
    let mut used_basenames = HashSet::new();
    let mut spine = Vec::new();
    for (idx, ch) in chapters.iter().enumerate() {
        let out_file = if ch.output_file.is_empty() {
            format!("chapter_{:04}.html", ch.spine_index + 1)
        } else {
            ch.output_file.clone()
        };
        let translate = !only_existing_outputs || {
            let p = Path::new(&out_file);
            if p.is_absolute() { p.is_file() } else { output_dir.join(p).is_file() }
        };
        let stem = normalize_output_stem(if !out_file.is_empty() {
            &out_file
        } else if !ch.source_href.is_empty() {
            &ch.source_href
        } else {
            &ch.key
        });
        let basename = glossarion_core::source_headers::basename_without_ext(&ch.source_href);
        if let Some((number, title)) = numbered.get(&basename).filter(|_| used_basenames.insert(basename.clone())) {
            spine.push(SpineHeaderInfo {
                number: *number,
                chapter_key: ch.key.clone(),
                source_title: title.clone(),
                stem,
                output_file: out_file,
                source_basename: basename,
                translate,
            });
            continue;
        }
        let epub_title = epub_meta
            .as_ref()
            .and_then(|m| m.spine.get(ch.spine_index.max(0) as usize))
            .map(|s| s.title.as_str())
            .unwrap_or("");
        let source_title = if !epub_title.is_empty()
            && !is_generic_chapter_stem(epub_title, &ch.source_href, &ch.key)
            && is_generic_chapter_stem(&ch.title, &ch.source_href, &ch.key)
        {
            epub_title.to_string()
        } else {
            ch.title.clone()
        };
        let number = if is_epub {
            // an EPUB chapter without a heading PySide6 would read (a TOC-label title): numbered
            // after PySide6's chapters so it never takes one of their numbers
            extra_number += 1;
            extra_number
        } else {
            idx + 1
        };
        spine.push(SpineHeaderInfo {
            number,
            chapter_key: ch.key.clone(),
            source_title,
            stem,
            output_file: out_file,
            source_basename: if is_epub { basename } else { String::new() },
            translate,
        });
    }
    spine
}

/// Normalize a filename to its clean stem (matching Legacy `_output_stem`).
pub fn normalize_output_stem(name: &str) -> String {
    let base = Path::new(name)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| name.to_string());
    let mut stem = base;
    loop {
        let lower = stem.to_ascii_lowercase();
        let stripped = [".xhtml", ".html", ".htm", ".xml"]
            .iter()
            .find_map(|ext| lower.ends_with(ext).then(|| stem[..stem.len() - ext.len()].to_string()));
        match stripped {
            Some(next) => stem = next,
            None => break,
        }
    }
    if let Some(rest) = stem.strip_prefix("response_") {
        rest.to_string()
    } else {
        stem
    }
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Parse a Legacy-format `translated_headers.txt` or `TOC.txt` file.
pub fn load_header_cache(path: &Path) -> HeaderCache {
    let Ok(content) = std::fs::read_to_string(path) else {
        return HeaderCache::default();
    };
    parse_header_cache_text(&content)
}

pub fn parse_header_cache_text(content: &str) -> HeaderCache {
    static SEP_RE: OnceLock<Regex> = OnceLock::new();
    static CH_RE: OnceLock<Regex> = OnceLock::new();
    static ORIG_RE: OnceLock<Regex> = OnceLock::new();
    static TRANS_RE: OnceLock<Regex> = OnceLock::new();
    static OUT_RE: OnceLock<Regex> = OnceLock::new();
    static STATUS_RE: OnceLock<Regex> = OnceLock::new();

    let sep_re = SEP_RE.get_or_init(|| Regex::new(r"(?m)^-{3,}\s*$").unwrap());
    let ch_re = CH_RE.get_or_init(|| Regex::new(r"Chapter\s+(\d+):").unwrap());
    let orig_re = ORIG_RE.get_or_init(|| Regex::new(r"(?m)^\s*Original:\s*(.+?)\s*$").unwrap());
    let trans_re = TRANS_RE.get_or_init(|| Regex::new(r"(?m)^\s*Translated:\s*(.+?)\s*$").unwrap());
    let out_re = OUT_RE
        .get_or_init(|| Regex::new(r"(?m)^\s*(?:Output File|Target URI):\s*(.+?)\s*$").unwrap());
    let status_re = STATUS_RE.get_or_init(|| Regex::new(r"(?im)^\s*Status:\s*(.*?)\s*$").unwrap());

    let mut cache = HeaderCache::default();
    for block in sep_re.split(content) {
        if block.trim().is_empty() {
            continue;
        }
        let Some(num) = ch_re
            .captures(block)
            .and_then(|c| c[1].parse::<usize>().ok())
        else {
            continue;
        };
        if let Some(c) = orig_re.captures(block) {
            let orig = c[1].trim();
            if !orig.is_empty() {
                cache.source_headers.insert(num, orig.to_string());
            }
        }
        let failed = status_re
            .captures(block)
            .map(|c| c[1].to_ascii_lowercase().contains("translation failed"))
            .unwrap_or(false);
        if let Some(c) = trans_re.captures(block) {
            let tr = c[1].trim();
            if !tr.is_empty() {
                if failed {
                    cache.failed_count += 1;
                } else {
                    cache.translated_headers.insert(num, tr.to_string());
                }
            }
        }
        if let Some(c) = out_re.captures(block) {
            let out = c[1].trim();
            if !out.is_empty() {
                cache.output_files.insert(num, out.to_string());
            }
        }
    }
    cache
}

/// Write `translated_headers.txt` in exact Legacy format (sorted by chapter number;
/// entries missing a translation are marked `Status: ⚠️ Using original (translation failed)`).
pub fn write_header_cache(path: &Path, cache: &HeaderCache) -> Result<()> {
    let mut out = String::new();
    out.push_str("Chapter Header Translations\n");
    out.push_str(&"=".repeat(50));
    out.push_str("\n\n");
    if cache.source_headers.contains_key(&0) {
        out.push_str("Note: This novel uses 0-based chapter numbering (starts with Chapter 0)\n");
        out.push_str(&"-".repeat(50));
        out.push_str("\n\n");
    }
    for (&num, orig) in &cache.source_headers {
        let translated = cache.translated_headers.get(&num).unwrap_or(orig);
        out.push_str(&format!("Chapter {num}:\n"));
        out.push_str(&format!("  Original:   {orig}\n"));
        out.push_str(&format!("  Translated: {translated}\n"));
        if let Some(file) = cache.output_files.get(&num) {
            if !file.is_empty() {
                out.push_str(&format!("  Output File: {file}\n"));
            }
        }
        if !cache.translated_headers.contains_key(&num) {
            out.push_str("  Status:     ⚠️ Using original (translation failed)\n");
        }
        out.push_str(&"-".repeat(40));
        out.push('\n');
    }
    out.push_str("\nSummary:\n");
    out.push_str(&format!("Total chapters: {}\n", cache.source_headers.len()));
    if let (Some(first), Some(last)) = (cache.source_headers.keys().next(), cache.source_headers.keys().next_back()) {
        out.push_str(&format!("Chapter range: {first} to {last}\n"));
    }
    out.push_str(&format!(
        "Successfully translated: {}\n",
        cache.translated_headers.len()
    ));

    let tmp = path.with_extension("txt.tmp");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Align an existing `HeaderCache` to the current spine order (`SpineHeaderInfo` list),
/// matching first by normalized output stem and then by unique original title.
/// Entries whose source title changed or whose chapter disappeared are dropped safely.
pub fn rekey_header_cache(existing: &HeaderCache, current: &[SpineHeaderInfo]) -> HeaderCache {
    let mut by_stem: HashMap<String, usize> = HashMap::new();
    let mut by_title: HashMap<String, Vec<usize>> = HashMap::new();
    let mut info_by_num: HashMap<usize, &SpineHeaderInfo> = HashMap::new();

    // An `Output File` names the source document (PySide6) or the Rust output file: both are matched,
    // source names first.
    for info in current {
        if !info.source_basename.is_empty() {
            by_stem.entry(info.source_basename.clone()).or_insert(info.number);
        }
    }
    for info in current {
        info_by_num.insert(info.number, info);
        if !info.stem.is_empty() {
            by_stem.entry(info.stem.clone()).or_insert(info.number);
        }
        let norm = normalize_ws(&info.source_title);
        if !norm.is_empty() {
            by_title.entry(norm).or_default().push(info.number);
        }
    }

    let mut aligned = HeaderCache::default();
    for (&old_num, orig) in &existing.source_headers {
        let out_name = existing.output_files.get(&old_num).map(String::as_str);
        let mut target = out_name
            .map(normalize_output_stem)
            .and_then(|st| by_stem.get(&st).copied());
        if target.is_none() {
            let norm = normalize_ws(orig);
            if let Some(matches) = by_title.get(&norm) {
                if matches.len() == 1 {
                    target = Some(matches[0]);
                }
            }
        }
        if target.is_none() && out_name.is_none() {
            if let Some(cur) = info_by_num.get(&old_num) {
                if normalize_ws(&cur.source_title) == normalize_ws(orig) {
                    target = Some(old_num);
                }
            }
        }
        let Some(new_num) = target else {
            continue;
        };
        if aligned.source_headers.contains_key(&new_num) {
            continue;
        }
        let Some(cur) = info_by_num.get(&new_num) else {
            continue;
        };
        if normalize_ws(&cur.source_title) != normalize_ws(orig) {
            continue;
        }
        aligned
            .source_headers
            .insert(new_num, cur.source_title.clone());
        if let Some(tr) = existing.translated_headers.get(&old_num) {
            aligned.translated_headers.insert(new_num, tr.clone());
        }
        // PySide6 keeps the entry's own `Output File` (`out or basename`); one that names the Rust
        // output file becomes the source basename, which PySide6 can match
        let out_value = match out_name {
            Some(o) if !cur.source_basename.is_empty() && normalize_output_stem(o) == cur.source_basename => o.to_string(),
            _ => cur.cache_output_name(),
        };
        aligned.output_files.insert(new_num, out_value);
    }
    aligned
}

fn same_cache(a: &HeaderCache, b: &HeaderCache) -> bool {
    a.source_headers == b.source_headers && a.translated_headers == b.translated_headers && a.output_files == b.output_files
}

/// The cached translated header of each chapter (by chapter key), for compile and the EPUB preview:
/// `translated_headers.txt` (then `TOC.txt`) moved to this book's chapter numbers by
/// [`rekey_header_cache`] (output file first, then the one chapter with its `Original` header; the
/// `Original` always checked), so an added or removed chapter never shifts another chapter's
/// title and a title is never taken by position alone.
pub fn load_compile_headers(output_dir: &Path, spine: &[SpineHeaderInfo]) -> HashMap<String, String> {
    let key_of: HashMap<usize, &str> = spine.iter().map(|i| (i.number, i.chapter_key.as_str())).collect();
    let mut out = HashMap::new();
    for path in [output_dir.join(TRANSLATED_HEADERS_FILE), output_dir.join(TOC_FILE)] {
        if !path.is_file() {
            continue;
        }
        let aligned = rekey_header_cache(&load_header_cache(&path), spine);
        for (num, tr) in aligned.translated_headers {
            if let Some(key) = key_of.get(&num) {
                out.entry(key.to_string()).or_insert(tr);
            }
        }
    }
    out
}

/// PySide6's compile step (`epub_converter`): `translated_headers.txt` renumbered to the source
/// EPUB's chapters and written back when that changed it. Returns whether the file was rewritten.
pub fn rekey_header_file(output_dir: &Path, spine: &[SpineHeaderInfo]) -> Result<bool> {
    let path = output_dir.join(TRANSLATED_HEADERS_FILE);
    if !path.is_file() || spine.is_empty() {
        return Ok(false);
    }
    let loaded = load_header_cache(&path);
    let rekeyed = rekey_header_cache(&loaded, spine);
    if same_cache(&loaded, &rekeyed) {
        return Ok(false);
    }
    write_header_cache(&path, &rekeyed)?;
    Ok(true)
}

/// Apply Legacy's `batch_header_prepend_number_pattern` to a single translated label at 0-based `offset`.
///
/// The LAST integer in `pattern` is the starting value and keeps its zero-padding:
/// - `"Chapter 1"` + offset 0 -> `"Chapter 1 <title>"`, offset 1 -> `"Chapter 2 <title>"`
/// - `"01"` + offset 0 -> `"01 <title>"`, offset 1 -> `"02 <title>"`
/// - `"Part"` (no digits) + offset 0 -> `"Part 0 <title>"`
/// Idempotent: if `label` already begins with the computed prefix, it is not duplicated.
pub fn prepend_number_pattern(pattern: &str, label: &str, offset: usize) -> String {
    let pat = pattern.trim();
    if pat.is_empty() {
        return label.to_string();
    }
    static NUM_RE: OnceLock<Regex> = OnceLock::new();
    let re = NUM_RE.get_or_init(|| Regex::new(r"\d+").unwrap());
    let prefix = if let Some(last) = re.find_iter(pat).last() {
        let start_val = last.as_str().parse::<usize>().unwrap_or(0);
        let width = last.as_str().len();
        let val = start_val + offset;
        let formatted = format!("{val:0width$}");
        format!("{}{}{}", &pat[..last.start()], formatted, &pat[last.end()..])
    } else {
        format!("{pat} {offset}")
    };
    let clean_label = label.trim();
    if clean_label
        .to_ascii_lowercase()
        .starts_with(&prefix.to_ascii_lowercase())
    {
        clean_label.to_string()
    } else if clean_label.is_empty() {
        prefix
    } else {
        format!("{prefix} {clean_label}")
    }
}

/// Parse an LLM JSON response mapping chapter numbers (string or int keys) to translated titles.
pub fn parse_batch_header_response(raw: &str) -> BTreeMap<usize, String> {
    let trimmed = raw.trim();
    // Strip markdown ```json ... ``` fences if present
    let candidate = if let Some(start) = trimmed.find('{') {
        if let Some(end) = trimmed.rfind('}') {
            if end >= start {
                &trimmed[start..=end]
            } else {
                trimmed
            }
        } else {
            trimmed
        }
    } else {
        trimmed
    };

    let mut out = BTreeMap::new();
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(candidate) {
        for (k, v) in map {
            let num_opt = k
                .trim()
                .trim_start_matches("Chapter")
                .trim_start_matches("chapter")
                .trim()
                .parse::<usize>()
                .ok();
            if let (Some(num), Some(val)) = (num_opt, v.as_str()) {
                let cleaned = normalize_ws(val);
                if !cleaned.is_empty() {
                    out.insert(num, cleaned);
                }
            }
        }
        return out;
    }

    // Line-by-line fallback (`"1": "Title"` or `1: Title`)
    static LINE_RE: OnceLock<Regex> = OnceLock::new();
    let re = LINE_RE
        .get_or_init(|| Regex::new(r#"(?m)^\s*"?(\d+)"?\s*[:=]\s*"?(.+?)"?\s*,?\s*$"#).unwrap());
    for cap in re.captures_iter(candidate) {
        if let Ok(num) = cap[1].parse::<usize>() {
            let val = cap[2].trim().trim_end_matches(',').trim_matches('"').trim();
            let cleaned = normalize_ws(val);
            if !cleaned.is_empty() {
                out.insert(num, cleaned);
            }
        }
    }
    out
}

fn escape_html_text(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// Update `<title>` and the first `<h1>`/`<h2>`/`<h3>` inside a chapter HTML string
/// with `new_title` without disturbing the chapter body. If no `<h1>`–`<h6>` exists,
/// prepends `<h1>{new_title}</h1>` inside `<body>` (or at top of fragment).
pub fn rewrite_html_header(html: &str, new_title: &str) -> (String, bool) {
    static TITLE_RE: OnceLock<Regex> = OnceLock::new();
    static ANY_H_RE: OnceLock<Regex> = OnceLock::new();
    static FIRST_H_RE: OnceLock<Regex> = OnceLock::new();
    static BODY_OPEN_RE: OnceLock<Regex> = OnceLock::new();

    let escaped = escape_html_text(new_title.trim());
    if escaped.is_empty() {
        return (html.to_string(), false);
    }

    let title_re =
        TITLE_RE.get_or_init(|| Regex::new(r"(?is)(<title\b[^>]*>)(.*?)(</title>)").unwrap());
    let any_h_re = ANY_H_RE.get_or_init(|| Regex::new(r"(?is)<h[1-6]\b").unwrap());
    let first_h_re = FIRST_H_RE
        .get_or_init(|| Regex::new(r"(?is)(<h[1-3]\b[^>]*>)(.*?)(</h[1-3]>)").unwrap());
    let body_open_re = BODY_OPEN_RE.get_or_init(|| Regex::new(r"(?is)<body\b[^>]*>").unwrap());

    let mut content = html.to_string();
    let mut changed = false;

    if let Some(m) = title_re.captures(&content) {
        if normalize_ws(&m[2]) != normalize_ws(&escaped) {
            let mut next = String::with_capacity(content.len() + escaped.len());
            let full = m.get(0).unwrap();
            next.push_str(&content[..full.start()]);
            next.push_str(&m[1]);
            next.push_str(&escaped);
            next.push_str(&m[3]);
            next.push_str(&content[full.end()..]);
            content = next;
            changed = true;
        }
    }

    if !any_h_re.is_match(&content) {
        let heading = format!("<h1>{escaped}</h1>\n");
        if let Some(bm) = body_open_re.find(&content) {
            let mut next = String::with_capacity(content.len() + heading.len() + 1);
            next.push_str(&content[..bm.end()]);
            next.push('\n');
            next.push_str(&heading);
            next.push_str(&content[bm.end()..]);
            content = next;
        } else {
            content = format!("{heading}{content}");
        }
        changed = true;
    } else if let Some(cap) = first_h_re.captures(&content) {
        if normalize_ws(&cap[2]) != normalize_ws(&escaped) {
            let full = cap.get(0).unwrap();
            let mut next = String::with_capacity(content.len() + escaped.len());
            next.push_str(&content[..full.start()]);
            next.push_str(&cap[1]);
            next.push_str(&escaped);
            next.push_str(&cap[3]);
            next.push_str(&content[full.end()..]);
            content = next;
            changed = true;
        }
    }

    (content, changed)
}

/// What [`apply_headers_to_html_dir`] did with the translated headers of a run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeaderApplyStats {
    /// Chapters of this run that have a translated header.
    pub total: usize,
    /// Files rewritten with the translated header.
    pub updated: usize,
    /// Files whose `<title>` and heading already were the translated header (PySide6's
    /// "already up-to-date (skipped write)").
    pub up_to_date: usize,
    /// Chapters without an output file on disk.
    pub no_file: usize,
    /// Files that could not be read or written.
    pub failed: usize,
}

impl HeaderApplyStats {
    /// The log line: how many files got their header and why the others did not.
    pub fn log_line(&self) -> String {
        let mut line = format!(
            "📝 Applied translated headers to {} of {} chapter HTML file(s)",
            self.updated, self.total
        );
        let mut why = Vec::new();
        if self.up_to_date > 0 {
            why.push(format!("{} already had the translated header", self.up_to_date));
        }
        if self.no_file > 0 {
            why.push(format!("{} had no output file", self.no_file));
        }
        if self.failed > 0 {
            why.push(format!("{} could not be read or written", self.failed));
        }
        if !why.is_empty() {
            line.push_str("; ");
            line.push_str(&why.join(", "));
        }
        line
    }
}

/// Apply translated headers (with optional `batch_header_prepend_number_pattern`) directly to
/// translated HTML files on disk in `output_dir`.
pub fn apply_headers_to_html_dir(
    output_dir: &Path,
    spine: &[SpineHeaderInfo],
    translated: &BTreeMap<usize, String>,
    prepend_pattern: &str,
) -> HeaderApplyStats {
    let mut stats = HeaderApplyStats::default();
    let mut seq_offset = 0usize;

    for info in spine {
        if !info.translate {
            continue;
        }
        let Some(raw_title) = translated.get(&info.number) else {
            continue;
        };
        stats.total += 1;
        let final_title = prepend_number_pattern(prepend_pattern, raw_title, seq_offset);
        seq_offset += 1;

        if info.output_file.is_empty() {
            stats.no_file += 1;
            continue;
        }
        let html_path = {
            let p = Path::new(&info.output_file);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                output_dir.join(p)
            }
        };
        if !html_path.is_file() {
            stats.no_file += 1;
            continue;
        }
        match std::fs::read_to_string(&html_path) {
            Ok(html) => {
                let (rewritten, changed) = rewrite_html_header(&html, &final_title);
                if !changed {
                    stats.up_to_date += 1;
                    continue;
                }
                let tmp = html_path.with_extension("html.tmp");
                if std::fs::write(&tmp, &rewritten).is_ok() && std::fs::rename(&tmp, &html_path).is_ok() {
                    stats.updated += 1;
                } else {
                    let _ = std::fs::remove_file(&tmp);
                    stats.failed += 1;
                }
            }
            Err(_) => stats.failed += 1,
        }
    }
    stats
}

/// Build a concise glossary reference snippet containing only terms whose source text appears
/// in any of the chapter titles in `batch`.
///
/// The lead-in is the Glossary Append Prompt setting (the same text Glossarion puts in front of a glossary).
fn build_batch_glossary_hint(
    batch: &[(usize, String)],
    glossary: &[GlossaryTerm],
    lead_in: &str,
) -> String {
    if glossary.is_empty() {
        return String::new();
    }
    let combined: String = batch
        .iter()
        .map(|(_, t)| t.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let mut lines = Vec::new();
    let mut seen = HashSet::new();
    for term in glossary {
        let src = term.source.trim();
        let tr = term.translation.trim();
        if src.is_empty() || tr.is_empty() || !seen.insert(src) {
            continue;
        }
        if combined.contains(src) {
            lines.push(format!("- {src} => {tr}"));
            if lines.len() >= 120 {
                break;
            }
        }
    }
    if lines.is_empty() {
        String::new()
    } else {
        format!(
            "\n\n{}\n{}",
            lead_in.trim_end_matches('\n'),
            lines.join("\n")
        )
    }
}

/// The titles of a request as PySide6 sends them (`json.dumps(batch, ensure_ascii=False, indent=2)`):
/// in chapter order. A `serde_json::Map` sorts its keys as text, which put "10" and "100" before "2".
fn header_batch_json(batch: &[(usize, String)]) -> String {
    if batch.is_empty() {
        return "{}".into();
    }
    let rows: Vec<String> = batch
        .iter()
        .map(|(num, title)| format!("  \"{num}\": {}", serde_json::to_string(title).unwrap_or_else(|_| "\"\"".into())))
        .collect();
    format!("{{\n{}\n}}", rows.join(",\n"))
}

/// The first entry of each distinct (trimmed) source title, as Glossarion's TOC translation sends them
/// when `skip_duplicate_toc_translation` is on.
fn unique_by_title(pending: &[(usize, String)]) -> Vec<(usize, String)> {
    let mut seen = HashSet::new();
    pending
        .iter()
        .filter(|(_, t)| seen.insert(t.trim().to_string()))
        .cloned()
        .collect()
}

/// Duplicates reuse the translation of the first entry with the same source title. Returns how many
/// entries were filled.
fn copy_translations_to_duplicates(cache: &mut HeaderCache) -> usize {
    let mut by_title: HashMap<String, String> = HashMap::new();
    for (num, orig) in &cache.source_headers {
        if let Some(tr) = cache.translated_headers.get(num) {
            by_title.entry(orig.trim().to_string()).or_insert_with(|| tr.clone());
        }
    }
    let mut filled = 0usize;
    for (num, orig) in &cache.source_headers {
        if cache.translated_headers.contains_key(num) {
            continue;
        }
        if let Some(tr) = by_title.get(orig.trim()) {
            cache.translated_headers.insert(*num, tr.clone());
            filled += 1;
        }
    }
    filled
}

/// Split headers into batches honoring `headers_per_batch` (when `> 0`) or Legacy's auto-sizing
/// (`<= 0`, packing up to 80 headers / ~6,000 chars per request).
fn partition_header_batches(
    pending: Vec<(usize, String)>,
    headers_per_batch: i64,
) -> Vec<Vec<(usize, String)>> {
    if pending.is_empty() {
        return Vec::new();
    }
    if headers_per_batch > 0 {
        let size = (headers_per_batch as usize).clamp(1, 200);
        return pending.chunks(size).map(|c| c.to_vec()).collect();
    }
    // Auto mode (-1): up to 80 titles or ~6,000 chars per batch
    let mut batches = Vec::new();
    let mut cur = Vec::new();
    let mut cur_chars = 0usize;
    for (num, title) in pending {
        let cost = title.chars().count() + 16;
        if !cur.is_empty() && (cur.len() >= 80 || cur_chars + cost > 6000) {
            batches.push(cur);
            cur = Vec::new();
            cur_chars = 0;
        }
        cur_chars += cost;
        cur.push((num, title));
    }
    if !cur.is_empty() {
        batches.push(cur);
    }
    batches
}

#[derive(Debug, Clone)]
pub struct BatchHeaderOutcome {
    pub cache: HeaderCache,
    pub newly_translated: usize,
    pub reused_from_cache: usize,
    pub unresolved: usize,
    pub html_updated: usize,
}

/// Run Legacy-parity batch header translation for a book:
/// 1. Loads `translated_headers.txt` and cross-references `TOC.txt`, aligning by filename stem.
/// 2. Identifies missing / previously-failed headers (skipping generic filename stems with no real title).
/// 3. Translates missing headers in glossary-aware JSON batches using `KeyContext::Metadata`.
/// 4. Retries unresolved entries up to `failed_translation_retry_attempts`.
/// 5. Persists `translated_headers.txt` and optionally updates translated HTML files on disk.
#[allow(clippy::too_many_arguments)]
pub async fn translate_book_headers(
    config: &ConfigStore,
    providers: &Arc<Mutex<ProviderRegistry>>,
    bus: &EventBus,
    rotators: &ContextRotators,
    job_id: &str,
    book_id: &str,
    output_dir: &Path,
    spine: &[SpineHeaderInfo],
    glossary: &[GlossaryTerm],
    model_spec: &str,
    force_retranslate: bool,
    update_html_files: bool,
    toc_per_batch: Option<i64>,
    cancel: &CancellationToken,
) -> Result<BatchHeaderOutcome> {
    std::fs::create_dir_all(output_dir)?;
    let headers_path = output_dir.join(TRANSLATED_HEADERS_FILE);
    let toc_path = output_dir.join(TOC_FILE);

    // 1. Load & align existing caches (`translated_headers.txt` + two-way `TOC.txt` reuse)
    let mut cache = if force_retranslate {
        HeaderCache::default()
    } else {
        let existing = load_header_cache(&headers_path);
        let mut aligned = rekey_header_cache(&existing, spine);
        if toc_path.is_file() {
            let toc_existing = load_header_cache(&toc_path);
            let toc_aligned = rekey_header_cache(&toc_existing, spine);
            for (num, tr) in toc_aligned.translated_headers {
                aligned.translated_headers.entry(num).or_insert(tr);
            }
        }
        aligned
    };

    // Populate current spine entries into cache.source_headers / output_files (chapters not translated
    // in this run keep only what the cache already has for them)
    let translatable: HashSet<usize> = spine.iter().filter(|i| i.translate).map(|i| i.number).collect();
    for info in spine {
        if !info.translate
            || info.source_title.trim().is_empty()
            || is_generic_chapter_stem(&info.source_title, &info.stem, &info.chapter_key)
        {
            continue;
        }
        cache
            .source_headers
            .insert(info.number, info.source_title.clone());
        cache
            .output_files
            .entry(info.number)
            .or_insert_with(|| info.cache_output_name());
    }

    let total_headers = cache.source_headers.len();
    let reused_from_cache = cache.translated_headers.len();
    let mut newly_translated = 0usize;

    let missing_initial: Vec<(usize, String)> = cache
        .source_headers
        .iter()
        .filter(|&(&num, _)| translatable.contains(&num) && !cache.translated_headers.contains_key(&num))
        .map(|(&num, orig)| (num, orig.clone()))
        .collect();

    if total_headers == 0 {
        bus.log_stage(
            job_id,
            book_id,
            "headers",
            "info",
            "headers_empty",
            "ℹ️ No chapter headers found to translate.",
            None,
        );
        return Ok(BatchHeaderOutcome {
            cache,
            newly_translated: 0,
            reused_from_cache: 0,
            unresolved: 0,
            html_updated: 0,
        });
    }

    if missing_initial.is_empty() {
        bus.log_stage(
            job_id,
            book_id,
            "headers",
            "info",
            "headers_cached",
            format!("📋 Reusing all {reused_from_cache} cached chapter header translations from {TRANSLATED_HEADERS_FILE}"),
            None,
        );
    } else {
        let output_lang = config
            .get_str("output_language")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "English".into());
        let sys_tmpl = config
            .get_str("batch_header_system_prompt")
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_BATCH_HEADER_SYSTEM_PROMPT.into());
        let user_tmpl = config
            .get_str("batch_header_prompt")
            .filter(|s| !s.trim().is_empty())
            .map(|s| upgrade_old_batch_header_prompt(&s))
            .unwrap_or_else(|| DEFAULT_BATCH_HEADER_PROMPT.into());
        let system_prompt = sys_tmpl.replace("{target_lang}", &output_lang);
        let user_prompt_base = user_tmpl.replace("{target_lang}", &output_lang);
        // A TOC-only run (Translate TOC with batch header translation off) uses "TOC Entries per
        // Batch" (`toc_ncx_per_batch`, -1 = auto).
        let headers_per_batch = toc_per_batch.unwrap_or_else(|| {
            config
                .get("headers_per_batch")
                .ok()
                .flatten()
                .and_then(|v| v.as_i64())
                .unwrap_or(-1)
        });
        let max_retry_rounds = config
            .get_u64_any(&["failed_translation_retry_attempts"], 3)
            .min(10) as usize;
        let skip_duplicates =
            crate::tsettings::Settings::new(config).boolean("skip_duplicate_toc_translation", false);

        bus.log_stage(
            job_id,
            book_id,
            "headers",
            "info",
            "headers_start",
            format!(
                "🏷️ Batch translating {} chapter header(s) ({reused_from_cache} cached, {} total)…",
                missing_initial.len(),
                total_headers
            ),
            None,
        );
        bus.publish(
            "progress",
            job_id,
            json!({
                "job_id": job_id,
                "completed": reused_from_cache,
                "total": total_headers,
                "current_chapter": "Translating chapter headers…",
            }),
        );

        let mut remaining = missing_initial;
        for round in 0..=max_retry_rounds {
            if remaining.is_empty() || cancel.is_cancelled() {
                break;
            }
            if round > 0 {
                bus.log_stage(
                    job_id,
                    book_id,
                    "headers",
                    "warn",
                    "headers_retry",
                    format!(
                        "🔁 Retrying {} unresolved chapter header(s) (pass {round}/{max_retry_rounds})…",
                        remaining.len()
                    ),
                    None,
                );
            }

            // `skip_duplicate_toc_translation`: identical source titles are sent once
            let to_send = if skip_duplicates {
                unique_by_title(&remaining)
            } else {
                remaining.clone()
            };
            let batches = partition_header_batches(to_send, headers_per_batch);
            let total_batches = batches.len();

            for (b_idx, batch) in batches.into_iter().enumerate() {
                if cancel.is_cancelled() {
                    break;
                }
                let glossary_hint = build_batch_glossary_hint(
                    &batch,
                    glossary,
                    &crate::tsettings::Settings::new(config).prompt("append_glossary_prompt", ""),
                );
                let user_msg = format!("{user_prompt_base}{glossary_hint}\n\n{}", header_batch_json(&batch));

                let req = CompletionRequest {
                    model: model_spec.to_string(),
                    system_prompt: system_prompt.clone(),
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: user_msg,
                    }],
                    temperature: Some(0.2),
                    max_tokens: Some(4096),
                    stream: false,
                    ..Default::default()
                };

                let tag = format!("Headers {}/{}", b_idx + 1, total_batches);
                let ctx = DispatchContext {
                    config,
                    providers,
                    rotators,
                    default_model_spec: model_spec,
                    base_req: &req,
                    max_retries: 2,
                    cancel,
                    soft_stop: None,
                    bus: Some(bus),
                    job_id,
                    book_id,
                    stage: "headers",
                    tag: &tag,
                    chapter_key: TRANSLATED_HEADERS_FILE,
                    allow_streaming: false,
                    check_refusals: false,
                    retry_truncated: false,
                };

                match dispatch_completion(ctx).await {
                    Ok(out) => {
                        let parsed = parse_batch_header_response(&out.response.text);
                        let mut got = 0usize;
                        for (num, _) in &batch {
                            if let Some(tr) = parsed.get(num) {
                                cache.translated_headers.insert(*num, tr.clone());
                                newly_translated += 1;
                                got += 1;
                            }
                        }
                        bus.log_stage(
                            job_id,
                            book_id,
                            "headers",
                            "info",
                            "headers_batch_done",
                            format!(
                                "✅ {tag}: translated {got}/{} headers ({})",
                                batch.len(),
                                out.model_id
                            ),
                            None,
                        );
                        bus.publish(
                            "progress",
                            job_id,
                            json!({
                                "job_id": job_id,
                                "completed": cache.translated_headers.len(),
                                "total": total_headers,
                                "current_chapter": format!("Chapter headers ({}/{total_headers})", cache.translated_headers.len()),
                            }),
                        );
                    }
                    Err(e) => {
                        bus.log_stage(
                            job_id,
                            book_id,
                            "headers",
                            "warn",
                            "headers_batch_err",
                            format!("⚠️ {tag} failed: {e}"),
                            None,
                        );
                    }
                }
            }

            if skip_duplicates {
                newly_translated += copy_translations_to_duplicates(&mut cache);
            }

            // Persist incrementally after every round so Stop/Resume never loses work!
            let _ = write_header_cache(&headers_path, &cache);

            remaining = cache
                .source_headers
                .iter()
                .filter(|&(&num, _)| translatable.contains(&num) && !cache.translated_headers.contains_key(&num))
                .map(|(&num, orig)| (num, orig.clone()))
                .collect();
        }
    }

    let save_enabled = config.get_bool_any(&["save_header_translations"], true);
    if save_enabled || headers_path.is_file() {
        write_header_cache(&headers_path, &cache)?;
    }

    let prepend_pattern = config
        .get_str("batch_header_prepend_number_pattern")
        .unwrap_or_default();
    let html_updated = if update_html_files && !cache.translated_headers.is_empty() {
        let stats =
            apply_headers_to_html_dir(output_dir, spine, &cache.translated_headers, &prepend_pattern);
        if stats.total > 0 {
            bus.log_stage(
                job_id,
                book_id,
                "headers",
                if stats.failed > 0 { "warn" } else { "info" },
                "headers_applied",
                stats.log_line(),
                None,
            );
        }
        stats.updated
    } else {
        0
    };

    let unresolved = cache
        .source_headers
        .keys()
        .filter(|&&num| translatable.contains(&num) && !cache.translated_headers.contains_key(&num))
        .count();

    Ok(BatchHeaderOutcome {
        cache,
        newly_translated,
        reused_from_cache,
        unresolved,
        html_updated,
    })
}

/// `TitleExtractor.extract_from_html`'s first-paragraph candidates, used only with
/// `use_p_tag_toc_fallback`: `Chapter X: Title` gives the title part, else a short paragraph (3-100
/// characters) is the title.
pub fn first_paragraph_title(html: &str) -> Option<String> {
    static P_RE: OnceLock<Regex> = OnceLock::new();
    static CH_RE: OnceLock<Regex> = OnceLock::new();
    let p_re = P_RE.get_or_init(|| Regex::new(r"(?is)<p\b[^>]*>(.*?)</p\s*>").unwrap());
    let ch_re = CH_RE.get_or_init(|| {
        Regex::new(r"(?i)^(Chapter\s+[\dIVXLCDM]+\s*[:\-\x{2013}\x{2014}]\s*)(.{2,100})(?:\.|$)").unwrap()
    });
    let inner = p_re.captures(html)?.get(1)?.as_str().to_string();
    let text: String = crate::chunker::strip_tags(&inner)
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if let Some(c) = ch_re.captures(&text) {
        let part = c[2].trim();
        if !part.is_empty() {
            return Some(part.to_string());
        }
    }
    let n = text.chars().count();
    (n > 2 && n <= 100).then_some(text)
}

/// Convenience helper for compile-time fallback: resolves a translated title from the chapter's
/// cached header ([`load_compile_headers`]) -> `extract_html_heading(html)` -> (with
/// `use_p_tag_toc_fallback`) the first paragraph -> `fallback_title`,
/// then applies `batch_header_prepend_number_pattern` if configured.
pub fn resolve_compile_chapter_title(
    cached: Option<&str>,
    html: &str,
    fallback_title: &str,
    prepend_pattern: &str,
    toc_offset: usize,
    allow_p_fallback: bool,
) -> String {
    let base = cached
        .map(str::to_string)
        .or_else(|| extract_html_heading(html))
        .or_else(|| if allow_p_fallback { first_paragraph_title(html) } else { None })
        .unwrap_or_else(|| fallback_title.to_string());
    prepend_number_pattern(prepend_pattern, &base, toc_offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_old_batch_header_default_is_upgraded_and_edited_prompts_stay() {
        assert_eq!(OLD_BATCH_HEADER_PROMPT.chars().count(), 420);
        assert_eq!(DEFAULT_BATCH_HEADER_PROMPT.chars().count(), 446);
        assert_eq!(
            DEFAULT_BATCH_HEADER_PROMPT,
            OLD_BATCH_HEADER_PROMPT.replace(
                "- Preserve the chapter number format exactly as shown.\n",
                "- Preserve the chapter number format exactly as shown entirely in {target_lang}.\n"
            )
        );
        // the exact old default (also with CRLF line endings) becomes the new default
        assert_eq!(upgrade_old_batch_header_prompt(OLD_BATCH_HEADER_PROMPT), DEFAULT_BATCH_HEADER_PROMPT);
        let crlf = OLD_BATCH_HEADER_PROMPT.replace('\n', "\r\n");
        assert_eq!(upgrade_old_batch_header_prompt(&crlf), DEFAULT_BATCH_HEADER_PROMPT);
        // the new default and any edited text stay as they are
        assert_eq!(upgrade_old_batch_header_prompt(DEFAULT_BATCH_HEADER_PROMPT), DEFAULT_BATCH_HEADER_PROMPT);
        let edited = format!("{OLD_BATCH_HEADER_PROMPT} ");
        assert_eq!(upgrade_old_batch_header_prompt(&edited), edited);
        let edited = OLD_BATCH_HEADER_PROMPT.replace("accurately", "faithfully");
        assert_eq!(upgrade_old_batch_header_prompt(&edited), edited);
        // the stored-config migration writes only the exact old default
        let cfg = json!({"batch_header_prompt": OLD_BATCH_HEADER_PROMPT});
        let updates = stored_prompt_migration(cfg.as_object().unwrap());
        assert_eq!(updates.get("batch_header_prompt").and_then(Value::as_str), Some(DEFAULT_BATCH_HEADER_PROMPT));
        for kept in [json!({"batch_header_prompt": edited}), json!({"batch_header_prompt": DEFAULT_BATCH_HEADER_PROMPT}), json!({})] {
            assert!(stored_prompt_migration(kept.as_object().unwrap()).is_empty());
        }
    }

    #[test]
    fn roundtrips_legacy_translated_headers_txt_and_excludes_failed_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(TRANSLATED_HEADERS_FILE);
        let mut cache = HeaderCache::default();
        cache.source_headers.insert(1, "甲卷 第一节 奇遇".into());
        cache.translated_headers.insert(1, "Book One, Section 1: Strange Encounter".into());
        cache.output_files.insert(1, "response_0001_ch1.html".into());

        cache.source_headers.insert(2, "甲卷 第二节 迷雾".into());
        cache.output_files.insert(2, "response_0002_ch2.html".into());

        write_header_cache(&path, &cache).unwrap();
        let loaded = load_header_cache(&path);
        assert_eq!(loaded.source_headers.len(), 2);
        assert_eq!(loaded.translated_headers.len(), 1);
        assert_eq!(loaded.failed_count, 1);
        assert_eq!(
            loaded.translated_headers.get(&1).map(String::as_str),
            Some("Book One, Section 1: Strange Encounter")
        );
        assert!(!loaded.translated_headers.contains_key(&2));
    }

    #[test]
    fn rekeys_cache_by_output_stem_when_chapters_shift() {
        let mut existing = HeaderCache::default();
        existing.source_headers.insert(1, "第一章 开端".into());
        existing.translated_headers.insert(1, "Chapter 1: Beginning".into());
        existing.output_files.insert(1, "chapter0001".into());

        let spine = vec![
            SpineHeaderInfo {
                number: 1,
                chapter_key: "prologue.xhtml".into(),
                source_title: "序章".into(),
                stem: "prologue".into(),
                output_file: "response_0001_prologue.html".into(),
                translate: true,
                ..Default::default()
            },
            SpineHeaderInfo {
                number: 2,
                chapter_key: "chapter0001.xhtml".into(),
                source_title: "第一章 开端".into(),
                stem: "chapter0001".into(),
                output_file: "response_chapter0001.html".into(),
                translate: true,
                ..Default::default()
            },
        ];
        let aligned = rekey_header_cache(&existing, &spine);
        assert!(!aligned.translated_headers.contains_key(&1));
        assert_eq!(
            aligned.translated_headers.get(&2).map(String::as_str),
            Some("Chapter 1: Beginning")
        );
    }

    #[test]
    fn prepends_number_pattern_preserving_padding_and_idempotency() {
        assert_eq!(
            prepend_number_pattern("Chapter 01:", "The Beginning", 0),
            "Chapter 01: The Beginning"
        );
        assert_eq!(
            prepend_number_pattern("Chapter 01:", "The Beginning", 4),
            "Chapter 05: The Beginning"
        );
        assert_eq!(
            prepend_number_pattern("Chapter 01:", "Chapter 01: The Beginning", 0),
            "Chapter 01: The Beginning"
        );
        assert_eq!(
            prepend_number_pattern("Part", "Dawn", 0),
            "Part 0 Dawn"
        );
        assert_eq!(prepend_number_pattern("", "Dawn", 0), "Dawn");
    }

    #[test]
    fn rewrites_html_title_and_heading_or_inserts_when_missing() {
        let html = "<html><head><title>第一章</title></head><body><h1>第一章</h1><p>Body</p></body></html>";
        let (out, changed) = rewrite_html_header(html, "Chapter 1: Dawn & Dusk");
        assert!(changed);
        assert!(out.contains("<title>Chapter 1: Dawn &amp; Dusk</title>"));
        assert!(out.contains("<h1>Chapter 1: Dawn &amp; Dusk</h1>"));
        assert!(out.contains("<p>Body</p>"));

        let no_h = "<html><body><p>Only paragraph</p></body></html>";
        let (out2, changed2) = rewrite_html_header(no_h, "Prologue");
        assert!(changed2);
        assert!(out2.contains("<h1>Prologue</h1>"));
        assert!(out2.contains("<p>Only paragraph</p>"));
    }

    #[test]
    fn duplicate_titles_are_sent_once_and_share_the_translation() {
        let pending = vec![(1, "서장".to_string()), (2, "제1화".to_string()), (3, " 서장 ".to_string())];
        assert_eq!(unique_by_title(&pending).iter().map(|(n, _)| *n).collect::<Vec<_>>(), vec![1, 2]);
        let mut cache = HeaderCache::default();
        for (n, t) in &pending {
            cache.source_headers.insert(*n, t.clone());
        }
        cache.translated_headers.insert(1, "Prologue".into());
        assert_eq!(copy_translations_to_duplicates(&mut cache), 1);
        assert_eq!(cache.translated_headers.get(&3).map(String::as_str), Some("Prologue"));
        assert!(!cache.translated_headers.contains_key(&2));
    }

    #[test]
    fn paragraph_fallback_titles() {
        let html = "<body><p>Chapter 3: The Road.</p><p>Text</p></body>";
        assert_eq!(first_paragraph_title(html).as_deref(), Some("The Road."));
        assert_eq!(first_paragraph_title("<p>Prologue</p>").as_deref(), Some("Prologue"));
        assert!(first_paragraph_title(&format!("<p>{}</p>", "word ".repeat(40))).is_none());
        let doc = "<p>Prologue</p>";
        assert_eq!(resolve_compile_chapter_title(None, doc, "Chapter 1", "", 0, false), "Chapter 1");
        assert_eq!(resolve_compile_chapter_title(None, doc, "Chapter 1", "", 0, true), "Prologue");
        assert_eq!(resolve_compile_chapter_title(Some("The Start"), doc, "Chapter 1", "", 0, true), "The Start");
    }

    fn row(key: &str, spine_index: i64, href: &str, output_file: &str) -> glossarion_core::progress::ChapterProgress {
        glossarion_core::progress::ChapterProgress {
            book_id: "b".into(),
            key: key.into(),
            spine_index,
            title: format!("Chapter {}", spine_index + 1),
            subtitle: String::new(),
            source_href: href.into(),
            output_file: output_file.into(),
            status: "completed".into(),
            previous_status: String::new(),
            model: String::new(),
            key_identifier: String::new(),
            chunks: 1,
            qa_failed: false,
            qa_issues: Vec::new(),
            qa_issue_previews: Vec::new(),
            content_hash: String::new(),
            refinement_status: String::new(),
            refinement_model: String::new(),
            refined_at: None,
            refinement_error: String::new(),
            unrefined_backup_file: String::new(),
            qa_ignored: false,
        }
    }

    /// A source EPUB whose spine is `docs` (file stem, first heading or none).
    fn header_epub(path: &Path, docs: &[(&str, Option<&str>)]) {
        use std::io::Write;
        let mut zw = zip::ZipWriter::new(std::fs::File::create(path).unwrap());
        let o = zip::write::SimpleFileOptions::default();
        zw.start_file("META-INF/container.xml", o).unwrap();
        zw.write_all(br#"<container><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>"#).unwrap();
        let mut manifest = String::new();
        let mut spine = String::new();
        for (stem, _) in docs {
            manifest.push_str(&format!(r#"<item id="{stem}" href="Text/{stem}.xhtml" media-type="application/xhtml+xml"/>"#));
            spine.push_str(&format!(r#"<itemref idref="{stem}"/>"#));
        }
        zw.start_file("OEBPS/content.opf", o).unwrap();
        zw.write_all(format!("<package><manifest>{manifest}</manifest><spine>{spine}</spine></package>").as_bytes()).unwrap();
        for (stem, heading) in docs {
            zw.start_file(format!("OEBPS/Text/{stem}.xhtml"), o).unwrap();
            let body = heading.map(|h| format!("<h1>{h}</h1>")).unwrap_or_default();
            zw.write_all(format!("<html><body>{body}<p>text</p></body></html>").as_bytes()).unwrap();
        }
        zw.finish().unwrap();
    }

    #[test]
    fn compile_rekeys_a_pyside6_numbered_file_and_never_takes_a_title_by_position() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        // the source EPUB gained a prologue before chapter one, and "insert" (no heading) in between
        let epub = tmp.path().join("book.epub");
        header_epub(
            &epub,
            &[("prologue", Some("서장")), ("ch1", Some("제1화 시작")), ("insert", None), ("ch2", Some("제2화 끝")), ("ch3", Some("제3화 새벽"))],
        );
        // translated_headers.txt as PySide6 wrote it for the old EPUB (ch1, ch2, ch3 numbered 1-3;
        // ch3's entry has no Output File and its old number 3 is ch2's place now)
        std::fs::write(
            out.join(TRANSLATED_HEADERS_FILE),
            "Chapter Header Translations\n==================================================\n\n\
             Chapter 1:\n  Original:   제1화 시작\n  Translated: Episode 1: The Start\n  Output File: response_ch1.html\n----------------------------------------\n\
             Chapter 2:\n  Original:   제2화 끝\n  Translated: Episode 2: The End\n  Output File: ch2\n----------------------------------------\n\
             Chapter 3:\n  Original:   제3화 새벽\n  Translated: Episode 3: Dawn\n----------------------------------------\n",
        )
        .unwrap();
        let rows = vec![
            row("1", 0, "OEBPS/Text/prologue.xhtml", "response_0001_prologue.html"),
            row("2", 1, "OEBPS/Text/ch1.xhtml", "response_0002_ch1.html"),
            row("3", 2, "OEBPS/Text/insert.xhtml", "response_0003_insert.html"),
            row("4", 3, "OEBPS/Text/ch2.xhtml", "response_0004_ch2.html"),
            row("5", 4, "OEBPS/Text/ch3.xhtml", "response_0005_ch3.html"),
        ];
        let spine = spine_header_infos(&epub, &out, &rows, false);
        // PySide6's numbers: only the documents with a heading, from 1
        let numbers: Vec<(String, usize)> = spine.iter().map(|i| (i.chapter_key.clone(), i.number)).collect();
        assert_eq!(&numbers[..2], &[("1".to_string(), 1), ("2".to_string(), 2)]);
        assert_eq!(numbers[3], ("4".to_string(), 3));
        assert_eq!(numbers[4], ("5".to_string(), 4));

        let titles = load_compile_headers(&out, &spine);
        assert_eq!(titles.get("2").map(String::as_str), Some("Episode 1: The Start"));
        assert_eq!(titles.get("4").map(String::as_str), Some("Episode 2: The End"));
        // ch3 has no Output File: matched by its one Original header, not by the old number 3
        assert_eq!(titles.get("5").map(String::as_str), Some("Episode 3: Dawn"));
        // the prologue has no cached entry and never borrows the old "Chapter 1"
        assert!(!titles.contains_key("1"));
        assert!(!titles.contains_key("3"));

        // compile writes the file back with this run's numbers, the source names as Output File
        assert!(rekey_header_file(&out, &spine).unwrap());
        let cache = load_header_cache(&out.join(TRANSLATED_HEADERS_FILE));
        assert_eq!(cache.translated_headers.get(&2).map(String::as_str), Some("Episode 1: The Start"));
        assert_eq!(cache.translated_headers.get(&3).map(String::as_str), Some("Episode 2: The End"));
        assert_eq!(cache.translated_headers.get(&4).map(String::as_str), Some("Episode 3: Dawn"));
        assert_eq!(cache.output_files.get(&2).map(String::as_str), Some("response_ch1.html"));
        assert_eq!(cache.output_files.get(&4).map(String::as_str), Some("ch3"));
        assert!(!rekey_header_file(&out, &spine).unwrap(), "a second compile has nothing to move");

        // a changed source header drops the entry instead of giving it to the chapter at that place
        header_epub(&epub, &[("prologue", Some("서장")), ("ch1", Some("제1화 다른 제목")), ("ch2", Some("제2화 끝")), ("ch3", Some("제3화 새벽"))]);
        let spine = spine_header_infos(&epub, &out, &rows, false);
        let titles = load_compile_headers(&out, &spine);
        assert!(!titles.contains_key("2"));
        assert_eq!(titles.get("4").map(String::as_str), Some("Episode 2: The End"));
    }

    #[test]
    fn only_existing_outputs_keeps_the_entries_of_chapters_without_output() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let epub = tmp.path().join("book.epub");
        header_epub(&epub, &[("ch1", Some("一")), ("ch2", Some("二"))]);
        std::fs::write(out.join("response_0001_ch1.html"), "<h1>One</h1>").unwrap();
        let rows = vec![
            row("1", 0, "OEBPS/Text/ch1.xhtml", "response_0001_ch1.html"),
            row("2", 1, "OEBPS/Text/ch2.xhtml", "response_0002_ch2.html"),
        ];
        let spine = spine_header_infos(&epub, &out, &rows, true);
        assert_eq!(spine.len(), 2, "every chapter is listed");
        assert!(spine[0].translate && !spine[1].translate);
        let mut cache = HeaderCache::default();
        cache.source_headers.insert(2, "二".into());
        cache.translated_headers.insert(2, "Two".into());
        cache.output_files.insert(2, "ch2".into());
        let aligned = rekey_header_cache(&cache, &spine);
        assert_eq!(aligned.translated_headers.get(&2).map(String::as_str), Some("Two"));
    }

    #[test]
    fn applies_over_a_heading_that_kept_the_chinese_number_and_counts_the_rest() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path();
        // the main translation kept the Chinese chapter number in 201 and 385; 197 already has the
        // translated header; 402 has no output file
        let docs = [
            (197usize, Some("<html><head><title>Chapter 197: Fates Intertwined</title></head><body><h1>Chapter 197: Fates Intertwined</h1><p>x</p></body></html>"), "Chapter 197: Fates Intertwined"),
            (201, Some("<html><head><title>第二百零一章 梦</title></head><body><h1>第二百零一章 Dream Cherry</h1><p>x</p></body></html>"), "Chapter 201: Dream Cherry"),
            (385, Some("<html><body><h2>第三百八十五章 \u{201c}Be Sure to Be Filial to Aunt Xin in the Future!\u{201d}</h2><p>x</p></body></html>"), "Chapter 385: \u{201c}Be Sure to Be Filial to Aunt Xin in the Future!\u{201d}"),
            (402, None, "Chapter 402: Night"),
        ];
        let mut spine = Vec::new();
        let mut tr = BTreeMap::new();
        for (n, html, t) in docs {
            let f = format!("response_{n:04}_ch{n}.html");
            if let Some(html) = html {
                std::fs::write(out.join(&f), html).unwrap();
            }
            spine.push(SpineHeaderInfo { number: n, chapter_key: n.to_string(), source_title: format!("第{n}章"), stem: f.clone(), output_file: f, translate: true, ..Default::default() });
            tr.insert(n, t.to_string());
        }
        let stats = apply_headers_to_html_dir(out, &spine, &tr, "");
        assert_eq!(stats, HeaderApplyStats { total: 4, updated: 2, up_to_date: 1, no_file: 1, failed: 0 });
        let read = |n: usize| std::fs::read_to_string(out.join(format!("response_{n:04}_ch{n}.html"))).unwrap();
        assert!(read(201).contains("<h1>Chapter 201: Dream Cherry</h1>"));
        assert!(read(201).contains("<title>Chapter 201: Dream Cherry</title>"));
        assert!(read(385).contains("<h2>Chapter 385: \u{201c}Be Sure to Be Filial to Aunt Xin in the Future!\u{201d}</h2>"));
        assert!(!read(385).contains("第三百八十五章"));
        assert_eq!(
            stats.log_line(),
            "📝 Applied translated headers to 2 of 4 chapter HTML file(s); 1 already had the translated header, 1 had no output file"
        );
        assert_eq!(
            HeaderApplyStats { total: 3, updated: 3, ..Default::default() }.log_line(),
            "📝 Applied translated headers to 3 of 3 chapter HTML file(s)"
        );
    }

    #[test]
    fn header_requests_list_the_titles_in_chapter_order_like_pyside6() {
        let batch: Vec<(usize, String)> = [1usize, 2, 10, 100].iter().map(|n| (*n, format!("第{n}章 \"梦\""))).collect();
        let json = header_batch_json(&batch);
        assert_eq!(
            json,
            "{\n  \"1\": \"第1章 \\\"梦\\\"\",\n  \"2\": \"第2章 \\\"梦\\\"\",\n  \"10\": \"第10章 \\\"梦\\\"\",\n  \"100\": \"第100章 \\\"梦\\\"\"\n}"
        );
        let parsed: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["10"], "第10章 \"梦\"");
    }

    #[test]
    fn parses_fenced_and_plain_json_batch_header_responses() {
        let raw = "```json\n{\"1\": \"Chapter 1: Awakening\", \"2\": \"Chapter 2: The Road\"}\n```";
        let parsed = parse_batch_header_response(raw);
        assert_eq!(parsed.get(&1).map(String::as_str), Some("Chapter 1: Awakening"));
        assert_eq!(parsed.get(&2).map(String::as_str), Some("Chapter 2: The Road"));
    }
}
