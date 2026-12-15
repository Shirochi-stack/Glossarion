//! Book review generator: a port of Glossarion's `src/review_generator.py` (`generate_review`,
//! `generate_chunked_review`, `run_all_reviews`) and of the run steps of `src/review_dialog.py`.
//!
//! The text of one or more books is extracted (EPUB spine order without special files, PDF text,
//! plain text / HTML), fitted into the input token limit (`token_limit`) and sent in one request with
//! the review prompt (`review_system_prompt`, PySide6's default when blank). "50/50 Split Mode"
//! (`review_spoiler_mode`) sends the beginning and the end of the book; "Full Review Mode"
//! (`review_chunk_mode`) reviews the whole book chunk by chunk and sends the chunk reviews with the
//! final prompt (`review_final_prompt`), each one wrapped in markers when "Wrap Chunks"
//! (`review_chunk_wrap`) is on; "Volume Mode" (`review_volume_mode`) reviews every selected book as
//! one continuous book and saves the review in each volume's `review/combined_review/` folder.
//! The two prompts are PySide6's own texts; nothing else is added to a request.
use anyhow::Result;
use futures::future::BoxFuture;
use futures::StreamExt;
use glossarion_core::config::ConfigStore;
use std::path::{Path, PathBuf};

use crate::tsettings::Settings;

/// PySide6's `DEFAULT_REVIEW_PROMPT` (also every chunk's prompt in Full Review Mode) and
/// `DEFAULT_FINAL_REVIEW_PROMPT` (the Full Review Mode synthesis prompt), copied verbatim.
pub const DEFAULT_REVIEW_PROMPT: &str = r#"You are a literary critic and book reviewer. You will be given the text content of a novel (or part of it).

Write a comprehensive review ENTIRELY in {target_lang} that includes:
1. **Summary** — A concise plot summary covering the main storyline
2. **Characters** — Key characters and their roles
3. **Themes** — Major themes explored in the work
4. **Writing Style** — Assessment of the author's writing style, pacing, and narrative technique
5. **Strengths & Weaknesses** — What the work does well and where it falls short
6. **Originality Score** — Create a markdown comparison table scoring how unique vs generic the novel is across these categories: Plot, Setting/World-Building, Characters, Power System/Magic, Themes, Prose Style, and Overall. Use a 1-10 scale (1 = completely generic/derivative, 10 = highly original/unique). Include a brief note for each score explaining your reasoning. Example format:

| Category | Score | Notes |
|----------|:-----:|-------|
| Plot | 6/10 | ... |

7. **Overall Assessment** — Your overall rating and recommendation

Use markdown ### headers for each section title (e.g. ### 1. Summary) to make them stand out. Use **bold** for emphasis within sections.

IMPORTANT: Your entire output must be in {target_lang}. Do NOT include any raw/untranslated text from the source language. All character names, place names, titles, and terms must be transliterated or translated into {target_lang}. Write in a professional but engaging tone. Be specific with examples from the text when possible."#;

pub const DEFAULT_FINAL_REVIEW_PROMPT: &str = r#"You are an expert literary critic and book reviewer. Below you will find multiple individual review segments, each covering a different section (chunk) of the same novel. These chunk reviews were generated independently by reviewing consecutive chapter ranges.

Your task is to synthesize ALL of the chunk reviews below into a single, comprehensive, cohesive, and polished final review. Follow these guidelines carefully:

1. **Merge and Deduplicate** — Combine overlapping information. If multiple chunks mention the same characters, themes, or plot points, merge them into unified descriptions rather than repeating.
2. **Resolve Contradictions** — If chunk reviews disagree on quality assessments or interpretations, weigh the evidence and provide a balanced final judgment. Note significant shifts in quality across the novel if relevant.
3. **Maintain Chronological Awareness** — Since chunks cover sequential portions of the novel, your summary should reflect the full narrative arc from beginning to end.
4. **Comprehensive Coverage** — Ensure no significant plot points, characters, or themes from any chunk review are lost in the synthesis.

Your final review MUST include these sections, using markdown ### headers:

### 1. Summary
A complete plot summary covering the entire novel's storyline from start to finish, synthesized from all chunk summaries.

### 2. Characters
All key characters mentioned across all chunks, with their roles and development throughout the story.

### 3. Themes
All major themes explored across the entire work, noting how they evolve or deepen across different sections.

### 4. Writing Style
A holistic assessment of the author's writing style, pacing, and narrative technique across the full novel. Note any changes in quality or style between early and later sections.

### 5. Strengths & Weaknesses
A consolidated list of what the work does well and where it falls short, drawn from all chunk assessments.

### 6. Originality Score
Create a markdown comparison table scoring how unique vs generic the novel is across these categories: Plot, Setting/World-Building, Characters, Power System/Magic, Themes, Prose Style, and Overall. Use a 1-10 scale (1 = completely generic/derivative, 10 = highly original/unique). Include a brief note for each score explaining your reasoning.

| Category | Score | Notes |
|----------|:-----:|-------|
| Plot | ?/10 | ... |
| Setting/World-Building | ?/10 | ... |
| Characters | ?/10 | ... |
| Power System/Magic | ?/10 | ... |
| Themes | ?/10 | ... |
| Prose Style | ?/10 | ... |
| **Overall** | ?/10 | ... |

### 7. Overall Assessment
Your final rating and recommendation for the novel as a whole, considering all sections reviewed.

IMPORTANT: Your entire output must be in {target_lang}. Do NOT include any raw/untranslated text. All names, places, and terms must be transliterated or translated into {target_lang}. Write in a professional but engaging tone. Be specific with examples from the text when possible."#;

/// `_DEFAULT_SPECIAL_PATTERNS`: the review's special-file keywords when `special_file_keywords` is blank.
const DEFAULT_SPECIAL_PATTERNS: &[&str] = &[
    "title", "toc", "copyright", "preface", "nav", "message", "notice", "colophon", "dedication", "epigraph",
    "foreword", "acknowledgment", "author", "appendix", "bibliography", "titlepage", "halftitle", "frontmatter",
    "backmatter",
];
/// `_DEFAULT_SPECIAL_EXACT`.
const DEFAULT_SPECIAL_EXACT: &[&str] = &["index", "glossary", "glossary_extension", "glossary_unified"];

/// File types the Review dialog offers (`refresh_epub_list`'s `_REVIEW_EXTS`).
pub const REVIEW_EXTS: &[&str] = &["epub", "pdf", "txt", "html", "htm", "xhtml", "md"];

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

/// Everything one review run reads from the settings (`review_run_params`, the dialog's checkboxes,
/// `single_review_batch_size` / `review_all_batch_size`).
#[derive(Debug, Clone)]
pub struct ReviewSettings {
    /// The review prompt with `{target_lang}` filled in (also every chunk's prompt).
    pub system_prompt: String,
    /// The Full Review Mode synthesis prompt with `{target_lang}` filled in.
    pub final_prompt: String,
    pub target_lang: String,
    /// The main window's input token limit (`token_limit`, 200,000 when unset).
    pub token_limit: usize,
    pub temperature: f64,
    pub spoiler_mode: bool,
    pub chunk_mode: bool,
    pub wrap_chunks: bool,
    pub volume_mode: bool,
    /// Batch size when Batch Translation is on, else 1.
    pub batch_size: usize,
}

// ---------------------------------------------------------------------------------------------
// Review prompt profiles (review_generator.py: review_prompt_profiles / active_review_prompt_profile)
// ---------------------------------------------------------------------------------------------

/// `REVIEW_PROMPT_DEFAULT_PROFILE`.
pub const REVIEW_PROMPT_DEFAULT_PROFILE: &str = "Default";
/// `REVIEW_PROMPT_ON_DEVICE_PROFILE`: the built-in profile for small on-device models.
pub const REVIEW_PROMPT_ON_DEVICE_PROFILE: &str = "On-device";
/// `review_prompt_profiles`: {name: {"system": str, "final": str}}.
pub const REVIEW_PROMPT_PROFILES_KEY: &str = "review_prompt_profiles";
/// `active_review_prompt_profile`: the selected profile's name.
pub const ACTIVE_REVIEW_PROMPT_PROFILE_KEY: &str = "active_review_prompt_profile";

/// PySide6's `ON_DEVICE_REVIEW_PROMPT` and `ON_DEVICE_FINAL_REVIEW_PROMPT`, copied verbatim.
pub const ON_DEVICE_REVIEW_PROMPT: &str = "Write a short review of this story in {target_lang}.\nSay what happens, who the main characters are, and if the story is good.\nWrite 3 short paragraphs. Write only in {target_lang}.";
pub const ON_DEVICE_FINAL_REVIEW_PROMPT: &str = "These are reviews of parts of one story.\nWrite one short review of the whole story in {target_lang}.\nSay what happens, who the main characters are, and if the story is good.\nWrite 3 short paragraphs. Write only in {target_lang}.";

/// `BUILTIN_REVIEW_PROMPT_PROFILES` in their order: (name, review prompt, final prompt).
pub const BUILTIN_REVIEW_PROMPT_PROFILES: [(&str, &str, &str); 2] = [
    (REVIEW_PROMPT_DEFAULT_PROFILE, DEFAULT_REVIEW_PROMPT, DEFAULT_FINAL_REVIEW_PROMPT),
    (REVIEW_PROMPT_ON_DEVICE_PROFILE, ON_DEVICE_REVIEW_PROMPT, ON_DEVICE_FINAL_REVIEW_PROMPT),
];

/// `active_review_prompts`: the (review prompt, final prompt) a run sends, from the active profile
/// (`review_prompt_profiles` / `active_review_prompt_profile`); an empty text falls back to the
/// shipped default. A config without profiles (never opened in a profile-aware build) runs with the
/// prompt mirrors `review_system_prompt` / `review_final_prompt`, which PySide6's one-time migration
/// turns into the selected profile with the same texts.
pub fn active_review_prompts(get: impl Fn(&str) -> Option<serde_json::Value>) -> (String, String) {
    use serde_json::Value;
    let text = |v: Option<&Value>| match v {
        Some(Value::String(t)) => t.trim().to_string(),
        _ => String::new(),
    };
    let (system, final_prompt) = match get(REVIEW_PROMPT_PROFILES_KEY) {
        Some(Value::Object(stored)) => {
            let active = match get(ACTIVE_REVIEW_PROMPT_PROFILE_KEY) {
                Some(Value::String(name)) => name,
                _ => String::new(),
            };
            // ensure_review_prompt_profiles: the built-ins always exist (their stored texts, else the
            // shipped ones); a user profile only when stored as an object; "Default" in any casing
            // is the built-in.
            let builtin = BUILTIN_REVIEW_PROMPT_PROFILES.iter().find(|(n, _, _)| *n == active);
            let user = if builtin.is_none() && !active.trim().eq_ignore_ascii_case(REVIEW_PROMPT_DEFAULT_PROFILE) {
                stored.get(&active).and_then(Value::as_object)
            } else {
                None
            };
            let (name, shipped_system, shipped_final) = match (builtin, user) {
                (Some(b), _) => *b,
                (None, Some(_)) => (active.as_str(), DEFAULT_REVIEW_PROMPT, DEFAULT_FINAL_REVIEW_PROMPT),
                (None, None) => BUILTIN_REVIEW_PROMPT_PROFILES[0],
            };
            // _review_texts: a missing field takes the fallback, a stored one (even empty) is kept
            match stored.get(name).and_then(Value::as_object) {
                Some(texts) => (
                    match texts.get("system") {
                        Some(v) => text(Some(v)),
                        None => shipped_system.trim().to_string(),
                    },
                    match texts.get("final") {
                        Some(v) => text(Some(v)),
                        None => shipped_final.trim().to_string(),
                    },
                ),
                None => (shipped_system.trim().to_string(), shipped_final.trim().to_string()),
            }
        }
        _ => (
            text(get("review_system_prompt").as_ref()),
            text(get("review_final_prompt").as_ref()),
        ),
    };
    (
        if system.is_empty() { DEFAULT_REVIEW_PROMPT.to_string() } else { system },
        if final_prompt.is_empty() { DEFAULT_FINAL_REVIEW_PROMPT.to_string() } else { final_prompt },
    )
}

impl ReviewSettings {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let s = Settings::new(cfg);
        // active_review_prompts: the active profile's texts; an empty prompt falls back to the shipped default
        let (system, final_prompt) = active_review_prompts(|key| s.value(key));
        let target_lang = s.string("output_language", "English");
        let target_lang = if target_lang.trim().is_empty() { "English".to_string() } else { target_lang };
        // `int(token_limit_entry.text())`, the entry showing `config.get('token_limit') or 200000`
        let limit = s.int("token_limit", 200_000);
        let batch_on = s.boolean("batch_translation", true);
        let batch_size = if batch_on { s.int("batch_size", 1).max(1) as usize } else { 1 };
        Self {
            system_prompt: system.replace("{target_lang}", &target_lang),
            final_prompt: final_prompt.replace("{target_lang}", &target_lang),
            target_lang,
            token_limit: if limit > 0 { limit as usize } else { 200_000 },
            temperature: s.float("translation_temperature", 0.3),
            spoiler_mode: s.boolean("review_spoiler_mode", false),
            chunk_mode: s.boolean("review_chunk_mode", false),
            wrap_chunks: s.boolean("review_chunk_wrap", true),
            volume_mode: s.boolean("review_volume_mode", false),
            batch_size,
        }
    }

    /// `single_review_batch_size`: parallel chunk workers of one review (batch size in chunk mode).
    pub fn chunk_workers(&self) -> usize {
        if self.chunk_mode {
            self.batch_size
        } else {
            1
        }
    }
}

/// Which spine files the review skips: `TRANSLATE_SPECIAL_FILES` (`translate_special_files`) and the
/// `SPECIAL_FILE_KEYWORDS` / `SPECIAL_FILE_EXACT` lists (`special_file_keywords` / `special_file_exact`).
#[derive(Debug, Clone)]
pub struct SpecialFileRules {
    pub include_special: bool,
    pub keywords: Vec<String>,
    pub exact: Vec<String>,
}

fn parse_list(raw: &str) -> Vec<String> {
    raw.split(',').map(|k| k.trim().to_lowercase()).filter(|k| !k.is_empty()).collect()
}

impl SpecialFileRules {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        let s = Settings::new(cfg);
        Self::new(
            s.boolean("translate_special_files", false),
            &s.string("special_file_keywords", ""),
            &s.string("special_file_exact", ""),
        )
    }

    /// `_get_special_keywords` / `_get_special_exact`: the lists, or the review's defaults when blank.
    pub fn new(include_special: bool, keywords: &str, exact: &str) -> Self {
        let mut kw = parse_list(keywords);
        if kw.is_empty() {
            kw = DEFAULT_SPECIAL_PATTERNS.iter().map(|s| s.to_string()).collect();
        }
        let mut ex = parse_list(exact);
        if ex.is_empty() {
            ex = DEFAULT_SPECIAL_EXACT.iter().map(|s| s.to_string()).collect();
        }
        Self { include_special, keywords: kw, exact: ex }
    }

    /// `_is_special_file`: a keyword inside the file name, an exact name, or a name without digits.
    pub fn is_special_file(&self, filename: &str) -> bool {
        let leaf = filename.rsplit(['/', '\\']).next().unwrap_or(filename);
        let base = match leaf.rfind('.') {
            Some(i) if i > 0 => &leaf[..i],
            _ => leaf,
        }
        .to_lowercase();
        if self.keywords.iter().any(|k| base.contains(k.as_str())) {
            return true;
        }
        if self.exact.iter().any(|e| *e == base) {
            return true;
        }
        !base.chars().any(|c| c.is_ascii_digit())
    }
}

// ---------------------------------------------------------------------------------------------
// Token counting
// ---------------------------------------------------------------------------------------------

/// `count_tokens`: cl100k_base like the Python review (tiktoken), else `max(1, len(text) // 4)`.
pub fn count_tokens(text: &str) -> usize {
    match crate::runtime_data::bpe(&crate::runtime_data::CL100K_BASE) {
        Some(bpe) => bpe.encode_ordinary(text).len(),
        None => (text.chars().count() / 4).max(1),
    }
}

/// Python's `f"{n:,}"`.
pub fn fmt_num(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Text extraction
// ---------------------------------------------------------------------------------------------

/// `_html_to_plaintext`: html2text without images and links (`ignore_images`, `ignore_links`).
pub fn html_to_plaintext(html: &str) -> String {
    use std::sync::OnceLock;
    static IMG: OnceLock<regex::Regex> = OnceLock::new();
    static LINK: OnceLock<regex::Regex> = OnceLock::new();
    let img = IMG.get_or_init(|| regex::Regex::new(r"(?is)<(?:img|image)\b[^>]*>(?:\s*</image>)?").unwrap());
    let link = LINK.get_or_init(|| regex::Regex::new(r"(?is)</?a\b[^>]*>").unwrap());
    let without_images = img.replace_all(html, "");
    let without_links = link.replace_all(&without_images, "");
    glossarion_core::sidecar::html_to_markdown(&without_links)
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn extension(path: &Path) -> String {
    path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default()
}

/// `_extract_epub_chapters`: the spine's documents as text, special files skipped.
fn extract_epub_chapters(path: &Path, rules: &SpecialFileRules, log: &mut dyn FnMut(String)) -> Vec<(String, String)> {
    let mut chapters = Vec::new();
    match glossarion_core::epub::inspect_epub(path) {
        Ok(meta) => {
            for item in &meta.spine {
                if !rules.include_special && rules.is_special_file(&item.href) {
                    log(format!("⏭️ Skipping special file: {}", item.href));
                    continue;
                }
                let Ok(html) = glossarion_core::epub::read_epub_chapter_html(path, &item.full_path) else {
                    continue;
                };
                let text = html_to_plaintext(&html).trim().to_string();
                if !text.is_empty() {
                    chapters.push((item.href.clone(), text));
                }
            }
        }
        Err(e) => log(format!("⚠️ Failed to read EPUB: {e}")),
    }
    log(format!("📖 Extracted {} chapters from EPUB", chapters.len()));
    chapters
}

/// `_extract_text_file`: the whole file as one section (HTML converted to text).
fn extract_text_file(path: &Path, log: &mut dyn FnMut(String)) -> Vec<(String, String)> {
    let content = match std::fs::read(path) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) => {
            log(format!("⚠️ Failed to read file: {e}"));
            return Vec::new();
        }
    };
    let lower = content.to_lowercase();
    let content = if content.trim().starts_with('<') && (lower.contains("<html") || lower.contains("<body")) {
        html_to_plaintext(&content)
    } else {
        content
    };
    if content.trim().is_empty() {
        return Vec::new();
    }
    log(format!("📄 Read text file: {}", file_name(path)));
    vec![(file_name(path), content.trim().to_string())]
}

/// `_extract_pdf_file`: every page's text, the pages joined by a blank line.
fn extract_pdf_file(path: &Path, log: &mut dyn FnMut(String)) -> Vec<(String, String)> {
    match glossarion_core::pdf_book::read_pdf(path) {
        Ok(book) => {
            let text = book.pages.iter().filter(|p| !p.trim().is_empty()).cloned().collect::<Vec<_>>().join("\n\n");
            if text.trim().is_empty() {
                return Vec::new();
            }
            log(format!("📄 Extracted text from PDF: {}", file_name(path)));
            vec![(file_name(path), text.trim().to_string())]
        }
        Err(e) => {
            log(format!("⚠️ Failed to extract PDF text: {e}"));
            Vec::new()
        }
    }
}

/// `extract_chapter_texts`: `(section name, text)` of one file.
pub fn extract_chapter_texts(path: &Path, rules: &SpecialFileRules, log: &mut dyn FnMut(String)) -> Vec<(String, String)> {
    match extension(path).as_str() {
        "epub" => extract_epub_chapters(path, rules, log),
        "pdf" => extract_pdf_file(path, log),
        _ => extract_text_file(path, log),
    }
}

/// `extract_review_chapters`: several files as one book, each section named after its volume.
pub fn extract_review_chapters(
    paths: &[PathBuf],
    rules: &SpecialFileRules,
    log: &mut dyn FnMut(String),
) -> Vec<(String, String)> {
    if paths.len() == 1 {
        return extract_chapter_texts(&paths[0], rules, log);
    }
    let total = paths.len();
    let mut chapters = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let basename = file_name(path);
        log(format!("Extracting volume {}/{total}: {basename}", i + 1));
        for (section, text) in extract_chapter_texts(path, rules, log) {
            chapters.push((format!("Volume {}/{total}: {basename} / {section}", i + 1), text));
        }
    }
    chapters
}

/// `count_review_tokens`: the token count the dialog shows for the input.
pub fn count_review_tokens(paths: &[PathBuf], rules: &SpecialFileRules) -> usize {
    extract_review_chapters(paths, rules, &mut |_| {}).iter().map(|(_, t)| count_tokens(t)).sum()
}

// ---------------------------------------------------------------------------------------------
// Fitting and chunking
// ---------------------------------------------------------------------------------------------

/// `_SENTENCE_SPLIT_RE.split(text)` (`(?<=[.!?])\s+`): split at whitespace that follows `.`, `!` or `?`.
pub fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    let mut prev: Option<char> = None;
    while let Some(c) = chars.next() {
        if c.is_whitespace() && matches!(prev, Some('.') | Some('!') | Some('?')) {
            while chars.peek().is_some_and(|n| n.is_whitespace()) {
                chars.next();
            }
            out.push(std::mem::take(&mut current));
            prev = None;
            continue;
        }
        current.push(c);
        prev = Some(c);
    }
    out.push(current);
    out
}

fn char_prefix(text: &str, chars: usize) -> String {
    text.chars().take(chars).collect()
}

/// The hard cut of an over-long sentence: `budget * 4` characters, then 90 % at a time until it fits.
fn hard_truncate(text: &str, budget: usize) -> String {
    let mut chunk = char_prefix(text, budget.saturating_mul(4));
    while count_tokens(&chunk) > budget && chunk.chars().count() > 10 {
        let keep = (chunk.chars().count() as f64 * 0.9) as usize;
        chunk = char_prefix(&chunk, keep);
    }
    chunk
}

/// `_chunk_chapter`: as many whole sentences of the chapter as fit `budget`, else a hard cut.
pub fn chunk_chapter(name: &str, text: &str, budget: usize) -> (String, String) {
    let mut accumulated: Vec<String> = Vec::new();
    let mut used = 0usize;
    for sent in split_sentences(text) {
        let t = count_tokens(&sent);
        if used + t > budget {
            break;
        }
        accumulated.push(sent);
        used += t;
    }
    if !accumulated.is_empty() {
        return (name.to_string(), accumulated.join(" "));
    }
    (name.to_string(), hard_truncate(text, budget))
}

/// `_fit_chapters`: the chapters one request can hold, and the log line saying what was chosen.
pub fn fit_chapters(chapters: &[(String, String)], token_budget: usize, spoiler_mode: bool) -> (Vec<(String, String)>, String) {
    let chapter_tokens: Vec<(&str, &str, usize)> =
        chapters.iter().map(|(n, t)| (n.as_str(), t.as_str(), count_tokens(t))).collect();
    let total_chapters = chapter_tokens.len();
    if total_chapters == 0 {
        return (Vec::new(), String::new());
    }
    if !spoiler_mode {
        let mut selected = Vec::new();
        let mut used = 0usize;
        for (name, text, tokens) in &chapter_tokens {
            if used + tokens > token_budget {
                break;
            }
            selected.push((name.to_string(), text.to_string()));
            used += tokens;
        }
        if selected.is_empty() {
            let (name, text, _) = chapter_tokens[0];
            let (cn, ct) = chunk_chapter(name, text, token_budget);
            let chunked_tokens = count_tokens(&ct);
            let info = format!(
                "📊 Budget too small for whole chapters — using partial first chapter ({} tokens, budget: {})",
                fmt_num(chunked_tokens),
                fmt_num(token_budget)
            );
            return (vec![(cn, ct)], info);
        }
        let info = format!(
            "📊 Fitted {}/{total_chapters} chapters ({} tokens, budget: {})",
            selected.len(),
            fmt_num(used),
            fmt_num(token_budget)
        );
        return (selected, info);
    }

    // Spoiler mode: the budget split 50/50 between the first and the last chapters
    let half_budget = token_budget / 2;
    if total_chapters == 1 {
        let (name, text, tokens) = chapter_tokens[0];
        if tokens <= token_budget {
            let info = format!(
                "📊 Spoiler mode: entire file included ({} tokens, budget: {})",
                fmt_num(tokens),
                fmt_num(token_budget)
            );
            return (vec![(name.to_string(), text.to_string())], info);
        }
        let mid = text.chars().count() / 2;
        let first_text: String = text.chars().take(mid).collect();
        let last_text: String = text.chars().skip(mid).collect();
        let (fname, ft) = chunk_chapter(&format!("{name} [first half]"), &first_text, half_budget);
        let (lname, lt) = chunk_chapter(&format!("{name} [last half]"), &last_text, half_budget);
        let (tok_first, tok_last) = (count_tokens(&ft), count_tokens(&lt));
        let info = format!(
            "📊 Spoiler mode (single file): first half ({}) + last half ({}) = {} tokens (budget: {})",
            fmt_num(tok_first),
            fmt_num(tok_last),
            fmt_num(tok_first + tok_last),
            fmt_num(token_budget)
        );
        return (vec![(fname, ft), (lname, lt)], info);
    }

    let mut first_half: Vec<(String, String)> = Vec::new();
    let mut used_first = 0usize;
    for (name, text, tokens) in &chapter_tokens {
        if used_first + tokens > half_budget {
            break;
        }
        first_half.push((name.to_string(), text.to_string()));
        used_first += tokens;
    }
    let first_count = first_half.len();
    let remaining = &chapter_tokens[first_count..];
    let mut last_half: Vec<(String, String)> = Vec::new();
    let mut used_last = 0usize;
    for (name, text, tokens) in remaining.iter().rev() {
        if used_last + tokens > half_budget {
            break;
        }
        last_half.insert(0, (name.to_string(), text.to_string()));
        used_last += tokens;
    }

    if first_half.is_empty() && last_half.is_empty() {
        let (n1, t1, _) = chapter_tokens[0];
        let (n2, t2, _) = chapter_tokens[total_chapters - 1];
        let (cn1, ct1) = chunk_chapter(n1, t1, half_budget);
        let (cn2, ct2) = chunk_chapter(n2, t2, half_budget);
        let tok = count_tokens(&ct1) + count_tokens(&ct2);
        let info = format!(
            "📊 Spoiler mode: partial first + partial last chapter ({} tokens, budget: {})",
            fmt_num(tok),
            fmt_num(token_budget)
        );
        return (vec![(cn1, ct1), (cn2, ct2)], info);
    } else if first_half.is_empty() {
        let (n, t, _) = chapter_tokens[0];
        let (cn, ct) = chunk_chapter(n, t, half_budget);
        used_first = count_tokens(&ct);
        first_half = vec![(cn, ct)];
    } else if last_half.is_empty() && !remaining.is_empty() {
        let (n, t, _) = chapter_tokens[total_chapters - 1];
        let (cn, ct) = chunk_chapter(n, t, half_budget);
        used_last = count_tokens(&ct);
        last_half = vec![(cn, ct)];
    }

    let skipped = total_chapters as i64 - (first_half.len() + last_half.len()) as i64;
    let info = format!(
        "📊 Spoiler mode: {} first + {} last chapters ({} tokens, {skipped} middle chapters skipped, budget: {})",
        first_half.len(),
        last_half.len(),
        fmt_num(used_first + used_last),
        fmt_num(token_budget)
    );
    let mut selected = first_half;
    selected.extend(last_half);
    (selected, info)
}

/// `_split_text_into_segments`: an over-long chapter cut into consecutive `[part N]` segments.
pub fn split_text_into_segments(name: &str, text: &str, token_budget: usize) -> Vec<(String, String)> {
    let mut segments: Vec<(String, String)> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut current_tokens = 0usize;
    for sent in split_sentences(text) {
        let t = count_tokens(&sent);
        if current_tokens + t > token_budget && !current.is_empty() {
            let idx = segments.len() + 1;
            segments.push((format!("{name} [part {idx}]"), current.join(" ")));
            current.clear();
            current_tokens = 0;
        }
        if t > token_budget && current.is_empty() {
            let idx = segments.len() + 1;
            segments.push((format!("{name} [part {idx}]"), hard_truncate(&sent, token_budget)));
            continue;
        }
        current.push(sent);
        current_tokens += t;
    }
    if !current.is_empty() {
        let idx = segments.len() + 1;
        segments.push((format!("{name} [part {idx}]"), current.join(" ")));
    }
    if segments.len() == 1 {
        let text = segments.remove(0).1;
        segments.push((name.to_string(), text));
    }
    segments
}

/// `_split_into_chunks`: the whole book in groups that each fit the budget (spoiler mode: each group
/// takes chapters from the front and the back of what is left).
pub fn split_into_chunks(chapters: &[(String, String)], token_budget: usize, spoiler_mode: bool) -> Vec<Vec<(String, String)>> {
    let mut remaining: std::collections::VecDeque<(String, String, usize)> =
        chapters.iter().map(|(n, t)| (n.clone(), t.clone(), count_tokens(t))).collect();
    let mut chunks = Vec::new();
    while !remaining.is_empty() {
        let mut current: Vec<(String, String)> = Vec::new();
        if !spoiler_mode {
            let mut used = 0usize;
            while let Some((name, text, tokens)) = remaining.front().cloned() {
                if used + tokens > token_budget && !current.is_empty() {
                    break;
                }
                if used + tokens > token_budget && current.is_empty() {
                    remaining.pop_front();
                    let mut segments = split_text_into_segments(&name, &text, token_budget);
                    if segments.is_empty() {
                        break;
                    }
                    let first = segments.remove(0);
                    current.push(first);
                    for (seg_name, seg_text) in segments.into_iter().rev() {
                        let seg_tokens = count_tokens(&seg_text);
                        remaining.push_front((seg_name, seg_text, seg_tokens));
                    }
                    break;
                }
                current.push((name, text));
                used += tokens;
                remaining.pop_front();
            }
        } else {
            let half_budget = token_budget / 2;
            let mut front: Vec<(String, String)> = Vec::new();
            let mut front_used = 0usize;
            while let Some((name, text, tokens)) = remaining.front().cloned() {
                if front_used + tokens > half_budget && !front.is_empty() {
                    break;
                }
                if front_used + tokens > half_budget && front.is_empty() {
                    front.push(chunk_chapter(&name, &text, half_budget));
                    remaining.pop_front();
                    break;
                }
                front.push((name, text));
                front_used += tokens;
                remaining.pop_front();
            }
            let mut back: Vec<(String, String)> = Vec::new();
            let mut back_used = 0usize;
            while let Some((name, text, tokens)) = remaining.back().cloned() {
                if back_used + tokens > half_budget && !back.is_empty() {
                    break;
                }
                if back_used + tokens > half_budget && back.is_empty() {
                    back.insert(0, chunk_chapter(&name, &text, half_budget));
                    remaining.pop_back();
                    break;
                }
                back.insert(0, (name, text));
                back_used += tokens;
                remaining.pop_back();
            }
            current = front;
            current.extend(back);
        }
        if !current.is_empty() {
            chunks.push(current);
        }
    }
    chunks
}

/// The user message of one request: `--- Chapter: <name> ---` before each chapter's text.
pub fn chapters_content(chapters: &[(String, String)]) -> String {
    chapters.iter().map(|(n, t)| format!("--- Chapter: {n} ---\n{t}")).collect::<Vec<_>>().join("\n\n")
}

/// A chunk's range label: `first → last`, or the one chapter's name.
pub fn range_label(chunk: &[(String, String)]) -> String {
    let first = chunk.first().map(|c| c.0.as_str()).unwrap_or("");
    let last = chunk.last().map(|c| c.0.as_str()).unwrap_or("");
    if first == last {
        first.to_string()
    } else {
        format!("{first} → {last}")
    }
}

/// "Wrap Chunks": the chunk review between its header and footer markers.
pub fn wrap_chunk_review(range_label: &str, review: &str) -> String {
    format!("=== CHUNK REVIEW: {range_label} ===\n\n{review}\n\n=== END CHUNK REVIEW: {range_label} ===")
}

// ---------------------------------------------------------------------------------------------
// Review files
// ---------------------------------------------------------------------------------------------

/// `review_paths_for`: `<output>/review/review.md`, or in Volume Mode
/// `<each volume's output>/review/combined_review/review.md`.
pub fn review_paths_for(output_folders: &[PathBuf], volume_mode: bool) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let folders: &[PathBuf] = if volume_mode { output_folders } else { &output_folders[..output_folders.len().min(1)] };
    for f in folders {
        let p = if volume_mode {
            f.join("review").join("combined_review").join("review.md")
        } else {
            f.join("review").join("review.md")
        };
        if !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// `_save_review_text`: the review (trimmed) into every path.
pub fn save_review_text(review: &str, paths: &[PathBuf], log: &(dyn Fn(String) + Sync)) -> Result<()> {
    for p in paths {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, review.trim())?;
    }
    if paths.len() == 1 {
        log(format!("💾 Review saved to: {}", paths[0].display()));
    } else {
        log(format!("💾 Combined review saved inside all {} volume folders", paths.len()));
    }
    Ok(())
}

/// 🗑️ Delete (`move_review_to_backups`): each existing review moved to `<its folder>/backups/review_<stamp>.md`.
pub fn move_review_to_backups(review_paths: &[PathBuf], timestamp: &str) -> Result<Option<String>> {
    let existing: Vec<&PathBuf> = review_paths.iter().filter(|p| p.is_file()).collect();
    if existing.is_empty() {
        return Ok(None);
    }
    let backup_name = format!("review_{timestamp}.md");
    for p in existing {
        let dir = p.parent().map(Path::to_path_buf).unwrap_or_default().join("backups");
        std::fs::create_dir_all(&dir)?;
        let target = dir.join(&backup_name);
        if std::fs::rename(p, &target).is_err() {
            std::fs::copy(p, &target)?;
            std::fs::remove_file(p)?;
        }
    }
    Ok(Some(backup_name))
}

/// `latest_review_backup`: the newest `.md` in the primary review's `backups` folder.
pub fn latest_review_backup(review_paths: &[PathBuf]) -> Option<PathBuf> {
    let dir = review_paths.first()?.parent()?.join("backups");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .ok()?
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".md"))
        .collect();
    names.sort();
    names.pop().map(|n| dir.join(n))
}

/// ↩️ Restore (`restore_review_backup`): the newest backup copied over every review path.
pub fn restore_review_backup(review_paths: &[PathBuf]) -> Result<Option<String>> {
    let Some(latest) = latest_review_backup(review_paths) else {
        return Ok(None);
    };
    for p in review_paths {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::copy(&latest, p)?;
    }
    Ok(Some(std::fs::read_to_string(&review_paths[0])?))
}

// ---------------------------------------------------------------------------------------------
// Running a review
// ---------------------------------------------------------------------------------------------

/// One answer of the model.
#[derive(Debug, Clone)]
pub struct ReviewReply {
    pub text: String,
    pub finish_reason: String,
    pub elapsed_secs: f64,
}

/// Sends `(system prompt, user message)` to the review model.
pub type SendFn<'a> = dyn Fn(String, String) -> BoxFuture<'static, Result<ReviewReply>> + Send + Sync + 'a;
pub type LogFn<'a> = dyn Fn(String) + Send + Sync + 'a;
pub type StopFn<'a> = dyn Fn() -> bool + Send + Sync + 'a;

/// What a run talks to: the model, the log and the Stop button.
pub struct ReviewIo<'a> {
    pub send: &'a SendFn<'a>,
    pub log: &'a LogFn<'a>,
    pub stopped: &'a StopFn<'a>,
    /// The model name for the log.
    pub model: String,
    /// Keys in the Translation key pool when one is in use (`None`: the main key).
    pub pool_keys: Option<usize>,
}

/// `review_log_fn`: every line of a message gets `[Review] ` (blank and separator lines stay as they are).
pub fn review_log_prefix(msg: &str) -> String {
    msg.split('\n')
        .map(|line| {
            let stripped = line.trim();
            if stripped.is_empty() || stripped.chars().all(|c| c == '─' || c == '═') {
                line.to_string()
            } else {
                format!("[Review] {line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_cancel_error(e: &anyhow::Error) -> bool {
    let s = e.to_string().to_lowercase();
    s.contains("cancelled") || s.contains("canceled") || s.contains("stopped by user")
}

fn log_extract_start(paths: &[PathBuf], io: &ReviewIo<'_>) {
    if paths.len() > 1 {
        (io.log)(format!("📚 Extracting one volume from {} ordered files...", paths.len()));
    } else {
        (io.log)(format!("📖 Extracting content from {}...", file_name(&paths[0])));
    }
}

fn extract_for_run(paths: &[PathBuf], rules: &SpecialFileRules, io: &ReviewIo<'_>) -> Vec<(String, String)> {
    extract_review_chapters(paths, rules, &mut |m| (io.log)(m))
}

/// `generate_review`: one request with as much of the book as fits. Returns the saved review.
pub async fn generate_review(
    paths: &[PathBuf],
    rules: &SpecialFileRules,
    settings: &ReviewSettings,
    output_paths: &[PathBuf],
    io: &ReviewIo<'_>,
) -> Option<String> {
    if (io.stopped)() {
        return None;
    }
    if paths.is_empty() {
        (io.log)("❌ No input files were provided".into());
        return None;
    }
    log_extract_start(paths, io);
    let chapters = extract_for_run(paths, rules, io);
    if chapters.is_empty() {
        (io.log)("❌ No text content found in file".into());
        return None;
    }
    let prompt_tokens = count_tokens(&settings.system_prompt);
    if prompt_tokens >= settings.token_limit {
        (io.log)(format!(
            "❌ System prompt ({} tokens) exceeds input token limit ({})",
            fmt_num(prompt_tokens),
            fmt_num(settings.token_limit)
        ));
        return None;
    }
    let available = settings.token_limit - prompt_tokens;
    (io.log)(format!(
        "📊 Input token limit: {} | System prompt: {} tokens | Available for content: {} tokens",
        fmt_num(settings.token_limit),
        fmt_num(prompt_tokens),
        fmt_num(available)
    ));
    let (selected, info) = fit_chapters(&chapters, available, settings.spoiler_mode);
    (io.log)(info);
    if selected.is_empty() {
        (io.log)("❌ No chapters fit within the token budget".into());
        return None;
    }
    if (io.stopped)() {
        (io.log)("🛑 Stopped by user".into());
        return None;
    }
    let content = chapters_content(&selected);
    let content_tokens = count_tokens(&content);
    match io.pool_keys {
        Some(n) => {
            (io.log)(format!(
                "🔑 Review key source: Translation Keys (Main Pool; {n} key{} available)",
                if n != 1 { "s" } else { "" }
            ));
            (io.log)(format!("📤 Sending {} tokens via Translation Keys...", fmt_num(content_tokens)));
        }
        None => {
            (io.log)(format!("🔑 Review key source: Main GUI key ({})", io.model));
            (io.log)(format!("📤 Sending {} tokens to {}...", fmt_num(content_tokens), io.model));
        }
    }
    (io.log)("🚀 Sending API request (single call)...".into());
    let reply = match (io.send)(settings.system_prompt.clone(), content).await {
        Ok(r) => r,
        Err(e) => {
            if (io.stopped)() || is_cancel_error(&e) {
                (io.log)("🛑 Review stopped by user".into());
            } else {
                (io.log)(format!("❌ API call failed: {e}"));
            }
            return None;
        }
    };
    if (io.stopped)() {
        (io.log)("🛑 Stopped by user — discarding API response".into());
        return None;
    }
    if reply.text.trim().is_empty() {
        (io.log)("❌ Empty response from API".into());
        return None;
    }
    (io.log)(format!(
        "✅ Review generated in {:.1}s (finish_reason: {})",
        reply.elapsed_secs, reply.finish_reason
    ));
    if let Err(e) = save_review_text(&reply.text, output_paths, io.log) {
        (io.log)(format!("❌ API call failed: {e}"));
        return None;
    }
    Some(reply.text.trim().to_string())
}

/// `generate_chunked_review` (Full Review Mode): every chunk reviewed (`workers` at a time), then one
/// synthesis request with the final prompt. One chunk falls back to [`generate_review`].
pub async fn generate_chunked_review(
    paths: &[PathBuf],
    rules: &SpecialFileRules,
    settings: &ReviewSettings,
    workers: usize,
    output_paths: &[PathBuf],
    io: &ReviewIo<'_>,
) -> Option<String> {
    if (io.stopped)() {
        return None;
    }
    if paths.is_empty() {
        (io.log)("❌ No input files were provided".into());
        return None;
    }
    log_extract_start(paths, io);
    let chapters = extract_for_run(paths, rules, io);
    if chapters.is_empty() {
        (io.log)("❌ No text content found in file".into());
        return None;
    }
    let prompt_tokens = count_tokens(&settings.system_prompt);
    if prompt_tokens >= settings.token_limit {
        (io.log)(format!(
            "❌ System prompt ({} tokens) exceeds input token limit ({})",
            fmt_num(prompt_tokens),
            fmt_num(settings.token_limit)
        ));
        return None;
    }
    let available = settings.token_limit - prompt_tokens;
    (io.log)(format!(
        "📊 Input token limit: {} | System prompt: {} tokens | Available per chunk: {} tokens",
        fmt_num(settings.token_limit),
        fmt_num(prompt_tokens),
        fmt_num(available)
    ));
    let groups = split_into_chunks(&chapters, available, settings.spoiler_mode);
    let total = groups.len();
    if total == 0 {
        (io.log)("❌ No chunks could be created from the content".into());
        return None;
    }
    if total == 1 {
        (io.log)("📦 Only 1 chunk needed — falling back to single-call review".into());
        return generate_review(paths, rules, settings, output_paths, io).await;
    }
    (io.log)(format!("📦 Chunk Mode: splitting into {total} chunks (batch_size={workers})"));
    if (io.stopped)() {
        (io.log)("🛑 Stopped by user".into());
        return None;
    }

    let sep = "─".repeat(40);
    let review_chunk = |ci: usize, chunk: Vec<(String, String)>| {
        let sep = sep.clone();
        async move {
            if (io.stopped)() {
                return (ci, ChunkOutcome::Skipped, 0.0);
            }
            let label = range_label(&chunk);
            (io.log)(format!("\n{sep}\n📄 Chunk {}/{total}: {label} ({} chapter(s))\n{sep}", ci + 1, chunk.len()));
            let content = chapters_content(&chunk);
            (io.log)(format!("📤 Chunk {}: Sending {} tokens...", ci + 1, fmt_num(count_tokens(&content))));
            match (io.send)(settings.system_prompt.clone(), content).await {
                Ok(reply) => {
                    if reply.text.trim().is_empty() {
                        (io.log)(format!("⚠️ Chunk {}: Empty response, skipping", ci + 1));
                        return (ci, ChunkOutcome::Skipped, reply.elapsed_secs);
                    }
                    (io.log)(format!(
                        "✅ Chunk {} done in {:.1}s (finish_reason: {})",
                        ci + 1,
                        reply.elapsed_secs,
                        reply.finish_reason
                    ));
                    let review = reply.text.trim().to_string();
                    let review = if settings.wrap_chunks { wrap_chunk_review(&label, &review) } else { review };
                    (ci, ChunkOutcome::Done(review), reply.elapsed_secs)
                }
                Err(e) => {
                    if (io.stopped)() || is_cancel_error(&e) {
                        return (ci, ChunkOutcome::Cancelled, 0.0);
                    }
                    (io.log)(format!("⚠️ Chunk {} failed: {e}", ci + 1));
                    (ci, ChunkOutcome::Skipped, 0.0)
                }
            }
        }
    };
    let mut results: Vec<Option<String>> = vec![None; total];
    let mut total_elapsed = 0.0f64;
    let mut cancelled = false;
    {
        let mut stream = futures::stream::iter(groups.into_iter().enumerate().map(|(ci, chunk)| review_chunk(ci, chunk)))
            .buffer_unordered(workers.max(1));
        while let Some((ci, outcome, elapsed)) = stream.next().await {
            total_elapsed += elapsed;
            match outcome {
                ChunkOutcome::Cancelled => {
                    (io.log)("🛑 Chunk review cancelled by user".into());
                    cancelled = true;
                    break;
                }
                ChunkOutcome::Done(text) => results[ci] = Some(text),
                ChunkOutcome::Skipped => {}
            }
            if (io.stopped)() {
                (io.log)("🛑 Stopped by user".into());
                cancelled = true;
                break;
            }
        }
    }
    if cancelled {
        return None;
    }
    let chunk_reviews: Vec<String> = results.into_iter().flatten().collect();
    if chunk_reviews.is_empty() {
        (io.log)("❌ No chunk reviews were generated".into());
        return None;
    }
    let eq = "═".repeat(40);
    (io.log)(format!(
        "\n{eq}\n📊 {}/{total} chunk reviews collected ({total_elapsed:.1}s total)\n{eq}",
        chunk_reviews.len()
    ));
    if (io.stopped)() {
        (io.log)("🛑 Stopped by user".into());
        return None;
    }
    (io.log)("\n🔄 Sending Final Review synthesis prompt...".into());
    let combined = chunk_reviews.join("\n\n");
    (io.log)(format!("📤 Sending {} tokens of chunk reviews for synthesis...", fmt_num(count_tokens(&combined))));
    let final_text = match (io.send)(settings.final_prompt.clone(), combined.clone()).await {
        Ok(reply) => {
            let text = if reply.text.trim().is_empty() {
                (io.log)("❌ Empty response from final synthesis".into());
                (io.log)("📝 Using concatenated chunk reviews as fallback".into());
                combined.clone()
            } else {
                reply.text
            };
            (io.log)(format!(
                "✅ Final review synthesized in {:.1}s (finish_reason: {})",
                reply.elapsed_secs, reply.finish_reason
            ));
            text
        }
        Err(e) => {
            if (io.stopped)() || is_cancel_error(&e) {
                (io.log)("🛑 Final review stopped by user".into());
                return None;
            }
            (io.log)(format!("⚠️ Final synthesis failed: {e}"));
            (io.log)("📝 Using concatenated chunk reviews as fallback".into());
            combined.clone()
        }
    };
    if let Err(e) = save_review_text(&final_text, output_paths, io.log) {
        (io.log)(format!("⚠️ Final synthesis failed: {e}"));
        return None;
    }
    Some(final_text.trim().to_string())
}

enum ChunkOutcome {
    Done(String),
    Skipped,
    Cancelled,
}

/// `run_review`: Full Review Mode or a single request.
pub async fn run_review(
    paths: &[PathBuf],
    rules: &SpecialFileRules,
    settings: &ReviewSettings,
    workers: usize,
    output_paths: &[PathBuf],
    io: &ReviewIo<'_>,
) -> Option<String> {
    if settings.chunk_mode {
        generate_chunked_review(paths, rules, settings, workers, output_paths, io).await
    } else {
        generate_review(paths, rules, settings, output_paths, io).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::json;
    use std::sync::Mutex;

    fn store(pairs: &[(&str, serde_json::Value)]) -> ((), ConfigStore) {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        ((), cfg)
    }

    #[test]
    fn prompts_are_pysides_texts() {
        assert!(DEFAULT_REVIEW_PROMPT.starts_with("You are a literary critic and book reviewer."));
        assert!(DEFAULT_REVIEW_PROMPT.contains("6. **Originality Score**"));
        assert!(DEFAULT_REVIEW_PROMPT.ends_with("Be specific with examples from the text when possible."));
        assert!(DEFAULT_FINAL_REVIEW_PROMPT.starts_with("You are an expert literary critic and book reviewer."));
        assert!(DEFAULT_FINAL_REVIEW_PROMPT.contains("| **Overall** | ?/10 | ... |"));
    }

    #[test]
    fn runs_use_the_active_review_prompt_profile() {
        // No profiles stored: the prompt mirrors (PySide6 migrates them into the selected profile).
        let (_d, cfg) = store(&[("review_system_prompt", json!("Mirror {target_lang}"))]);
        assert_eq!(ReviewSettings::from_config(&cfg).system_prompt, "Mirror English");
        // The built-in On-device profile, never edited: its shipped texts.
        let (_d, cfg) = store(&[
            (REVIEW_PROMPT_PROFILES_KEY, json!({ "Default": { "system": "", "final": "" } })),
            (ACTIVE_REVIEW_PROMPT_PROFILE_KEY, json!("On-device")),
            ("review_system_prompt", json!("stale mirror")),
        ]);
        let s = ReviewSettings::from_config(&cfg);
        assert_eq!(s.system_prompt, ON_DEVICE_REVIEW_PROMPT.replace("{target_lang}", "English"));
        assert_eq!(s.final_prompt, ON_DEVICE_FINAL_REVIEW_PROMPT.replace("{target_lang}", "English"));
        // A user profile; an empty text falls back to the shipped default.
        let (_d, cfg) = store(&[
            (REVIEW_PROMPT_PROFILES_KEY, json!({ "Mine": { "system": "  Short review.  ", "final": "" } })),
            (ACTIVE_REVIEW_PROMPT_PROFILE_KEY, json!("Mine")),
        ]);
        let s = ReviewSettings::from_config(&cfg);
        assert_eq!(s.system_prompt, "Short review.");
        assert_eq!(s.final_prompt, DEFAULT_FINAL_REVIEW_PROMPT.replace("{target_lang}", "English"));
        // An unknown active name is Default.
        let (_d, cfg) = store(&[
            (REVIEW_PROMPT_PROFILES_KEY, json!({ "Default": { "system": "Edited default" } })),
            (ACTIVE_REVIEW_PROMPT_PROFILE_KEY, json!("Gone")),
        ]);
        let s = ReviewSettings::from_config(&cfg);
        assert_eq!(s.system_prompt, "Edited default");
        assert_eq!(s.final_prompt, DEFAULT_FINAL_REVIEW_PROMPT.replace("{target_lang}", "English"));
    }

    #[test]
    fn settings_follow_pyside6() {
        let (_d, cfg) = store(&[]);
        let s = ReviewSettings::from_config(&cfg);
        assert_eq!(s.system_prompt, DEFAULT_REVIEW_PROMPT.replace("{target_lang}", "English"));
        assert_eq!(s.final_prompt, DEFAULT_FINAL_REVIEW_PROMPT.replace("{target_lang}", "English"));
        assert!(!s.spoiler_mode && !s.chunk_mode && s.wrap_chunks && !s.volume_mode);
        assert_eq!(s.token_limit, 200_000);

        let (_d2, cfg2) = store(&[
            ("review_system_prompt", json!("  Review in {target_lang}.  ")),
            ("review_final_prompt", json!("Merge in {target_lang}.")),
            ("output_language", json!("French")),
            ("review_spoiler_mode", json!(true)),
            ("review_chunk_mode", json!(true)),
            ("review_chunk_wrap", json!(false)),
            ("review_volume_mode", json!(true)),
            ("token_limit", json!(5000)),
            ("batch_translation", json!(true)),
            ("batch_size", json!(3)),
        ]);
        let s2 = ReviewSettings::from_config(&cfg2);
        assert_eq!(s2.system_prompt, "Review in French.");
        assert_eq!(s2.final_prompt, "Merge in French.");
        assert!(s2.spoiler_mode && s2.chunk_mode && !s2.wrap_chunks && s2.volume_mode);
        assert_eq!(s2.token_limit, 5000);
        assert_eq!(s2.chunk_workers(), 3);

        let (_d3, cfg3) = store(&[("batch_translation", json!(false)), ("review_chunk_mode", json!(true)), ("token_limit", json!(0))]);
        let s3 = ReviewSettings::from_config(&cfg3);
        assert_eq!(s3.chunk_workers(), 1);
        assert_eq!(s3.token_limit, 200_000);
    }

    #[test]
    fn special_files_like_the_review() {
        let rules = SpecialFileRules::new(false, "", "");
        assert!(rules.is_special_file("OEBPS/Text/titlepage.xhtml"));
        assert!(rules.is_special_file("nav.xhtml"));
        assert!(rules.is_special_file("info.xhtml"), "no digits");
        assert!(rules.is_special_file("index.html"));
        assert!(!rules.is_special_file("Text/chapter0004.xhtml"));
        let custom = SpecialFileRules::new(false, "afterword", "");
        assert!(custom.is_special_file("afterword01.xhtml"));
        assert!(!custom.is_special_file("toc01.xhtml"));
    }

    #[test]
    fn sentences_split_after_end_punctuation() {
        assert_eq!(split_sentences("One. Two!  Three? Four"), vec!["One.", "Two!", "Three?", "Four"]);
        assert_eq!(split_sentences("No split here"), vec!["No split here"]);
        assert_eq!(split_sentences("a.b c"), vec!["a.b c"]);
    }

    #[test]
    fn numbers_get_thousands_separators() {
        assert_eq!(fmt_num(0), "0");
        assert_eq!(fmt_num(999), "999");
        assert_eq!(fmt_num(200000), "200,000");
        assert_eq!(fmt_num(1234567), "1,234,567");
    }

    fn chapters(n: usize, words: usize) -> Vec<(String, String)> {
        (1..=n)
            .map(|i| (format!("ch{i}"), (0..words).map(|w| format!("word{w}.")).collect::<Vec<_>>().join(" ")))
            .collect()
    }

    #[test]
    fn fitting_takes_chapters_from_the_start() {
        let chs = chapters(6, 40);
        let one = count_tokens(&chs[0].1);
        let (sel, info) = fit_chapters(&chs, one * 3 + 1, false);
        assert_eq!(sel.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), vec!["ch1", "ch2", "ch3"]);
        assert!(info.starts_with("📊 Fitted 3/6 chapters"));
        // too small for a whole chapter: part of the first
        let (sel2, info2) = fit_chapters(&chs, one / 2, false);
        assert_eq!(sel2.len(), 1);
        assert!(sel2[0].1.len() < chs[0].1.len());
        assert!(info2.starts_with("📊 Budget too small for whole chapters"));
    }

    #[test]
    fn spoiler_mode_takes_the_start_and_the_end() {
        let chs = chapters(6, 40);
        let one = count_tokens(&chs[0].1);
        let (sel, info) = fit_chapters(&chs, (one * 2) * 2 + 2, true);
        assert_eq!(sel.iter().map(|c| c.0.as_str()).collect::<Vec<_>>(), vec!["ch1", "ch2", "ch5", "ch6"]);
        assert!(info.contains("2 first + 2 last chapters"));
        assert!(info.contains("2 middle chapters skipped"));
        // one file that does not fit: its first and last halves
        let single = vec![("book.txt".to_string(), chs.iter().map(|c| c.1.clone()).collect::<Vec<_>>().join(" "))];
        let (sel2, info2) = fit_chapters(&single, one * 2, true);
        assert_eq!(sel2[0].0, "book.txt [first half]");
        assert_eq!(sel2[1].0, "book.txt [last half]");
        assert!(info2.starts_with("📊 Spoiler mode (single file)"));
    }

    #[test]
    fn chunks_cover_the_whole_book() {
        let chs = chapters(5, 40);
        let one = count_tokens(&chs[0].1);
        let groups = split_into_chunks(&chs, one * 2 + 1, false);
        let names: Vec<Vec<&str>> = groups.iter().map(|g| g.iter().map(|c| c.0.as_str()).collect()).collect();
        assert_eq!(names, vec![vec!["ch1", "ch2"], vec!["ch3", "ch4"], vec!["ch5"]]);
        // a chapter bigger than the budget is cut into parts
        let big = split_into_chunks(&chs[..1], one / 2, false);
        assert!(big.len() >= 2);
        assert_eq!(big[0][0].0, "ch1 [part 1]");
        // spoiler mode: front and back of what is left
        let sp = split_into_chunks(&chs, one * 2 + 2, true);
        let sp_names: Vec<Vec<&str>> = sp.iter().map(|g| g.iter().map(|c| c.0.as_str()).collect()).collect();
        assert_eq!(sp_names, vec![vec!["ch1", "ch5"], vec!["ch2", "ch4"], vec!["ch3"]]);
    }

    #[test]
    fn content_labels_and_wrapping() {
        let chunk = vec![("a.xhtml".to_string(), "x".to_string()), ("b.xhtml".to_string(), "y".to_string())];
        assert_eq!(chapters_content(&chunk), "--- Chapter: a.xhtml ---\nx\n\n--- Chapter: b.xhtml ---\ny");
        assert_eq!(range_label(&chunk), "a.xhtml → b.xhtml");
        assert_eq!(range_label(&chunk[..1]), "a.xhtml");
        assert_eq!(
            wrap_chunk_review("a → b", "Good."),
            "=== CHUNK REVIEW: a → b ===\n\nGood.\n\n=== END CHUNK REVIEW: a → b ==="
        );
        assert_eq!(review_log_prefix("one\n\n────\ntwo"), "[Review] one\n\n────\n[Review] two");
    }

    #[test]
    fn review_paths_and_backups() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("BookA");
        let b = dir.path().join("BookB");
        assert_eq!(review_paths_for(&[a.clone(), b.clone()], false), vec![a.join("review").join("review.md")]);
        let vol = review_paths_for(&[a.clone(), b.clone()], true);
        assert_eq!(vol, vec![a.join("review/combined_review/review.md"), b.join("review/combined_review/review.md")]);

        let logs = Mutex::new(Vec::new());
        let log = |m: String| logs.lock().unwrap().push(m);
        save_review_text("  Review text \n", &vol, &log).unwrap();
        assert_eq!(std::fs::read_to_string(&vol[1]).unwrap(), "Review text");
        assert_eq!(logs.lock().unwrap()[0], "💾 Combined review saved inside all 2 volume folders");

        assert_eq!(move_review_to_backups(&vol, "20261214_120000_000000").unwrap().as_deref(), Some("review_20261214_120000_000000.md"));
        assert!(!vol[0].exists());
        assert_eq!(restore_review_backup(&vol).unwrap().as_deref(), Some("Review text"));
        assert!(vol[1].is_file());
    }

    #[test]
    fn text_files_and_html_become_one_section() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("story.html");
        std::fs::write(&p, "<html><body><p>Hello <a href=\"x.html\">there</a>.</p><img src=\"a.png\"/></body></html>").unwrap();
        let rules = SpecialFileRules::new(false, "", "");
        let out = extract_chapter_texts(&p, &rules, &mut |_| {});
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "story.html");
        assert!(out[0].1.contains("Hello there."), "{}", out[0].1);
        assert!(!out[0].1.contains("x.html") && !out[0].1.contains("a.png"), "{}", out[0].1);
        let p2 = dir.path().join("v2.txt");
        std::fs::write(&p2, "Second volume.").unwrap();
        let both = extract_review_chapters(&[p.clone(), p2.clone()], &rules, &mut |_| {});
        assert_eq!(both[1].0, "Volume 2/2: v2.txt / v2.txt");
    }

    fn io_for<'a>(
        send: &'a SendFn<'a>,
        log: &'a LogFn<'a>,
        stopped: &'a StopFn<'a>,
    ) -> ReviewIo<'a> {
        ReviewIo { send, log, stopped, model: "test-model".into(), pool_keys: None }
    }

    #[tokio::test]
    async fn single_and_chunked_runs_send_the_prompts() {
        let dir = tempfile::tempdir().unwrap();
        let book = dir.path().join("book.txt");
        let text = (0..400).map(|w| format!("Sentence {w}.")).collect::<Vec<_>>().join(" ");
        std::fs::write(&book, &text).unwrap();
        let out = vec![dir.path().join("out/review/review.md")];
        let rules = SpecialFileRules::new(false, "", "");
        let (_d, cfg) = store(&[("review_system_prompt", json!("Review it.")), ("review_final_prompt", json!("Merge them."))]);
        let mut settings = ReviewSettings::from_config(&cfg);

        let sent: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
        let send = |system: String, user: String| -> BoxFuture<'static, Result<ReviewReply>> {
            sent.lock().unwrap().push((system.clone(), user));
            Box::pin(async move {
                Ok(ReviewReply { text: format!("answer to {system}"), finish_reason: "stop".into(), elapsed_secs: 0.5 })
            })
        };
        let logs: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let log = |m: String| logs.lock().unwrap().push(m);
        let stopped = || false;
        let io = io_for(&send, &log, &stopped);

        let r = run_review(&[book.clone()], &rules, &settings, 1, &out, &io).await;
        assert_eq!(r.as_deref(), Some("answer to Review it."));
        assert_eq!(std::fs::read_to_string(&out[0]).unwrap(), "answer to Review it.");
        assert!(sent.lock().unwrap()[0].1.starts_with("--- Chapter: book.txt ---\nSentence 0."));

        // Full Review Mode with a small limit: several chunks, then the synthesis request
        sent.lock().unwrap().clear();
        settings.chunk_mode = true;
        settings.token_limit = count_tokens("Review it.") + count_tokens(&text) / 3;
        let r2 = run_review(&[book.clone()], &rules, &settings, 2, &out, &io).await;
        assert_eq!(r2.as_deref(), Some("answer to Merge them."));
        let sent = sent.lock().unwrap();
        let last = sent.last().unwrap();
        assert_eq!(last.0, "Merge them.");
        assert!(last.1.starts_with("=== CHUNK REVIEW: book.txt [part 1]"));
        assert!(sent.len() >= 4, "three or more chunks plus the synthesis");
        assert!(logs.lock().unwrap().iter().any(|l| l.starts_with("📦 Chunk Mode: splitting into")));
    }

    #[tokio::test]
    async fn stop_before_sending_saves_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let book = dir.path().join("book.txt");
        std::fs::write(&book, "One. Two.").unwrap();
        let out = vec![dir.path().join("review.md")];
        let (_d, cfg) = store(&[]);
        let settings = ReviewSettings::from_config(&cfg);
        let send = |_s: String, _u: String| -> BoxFuture<'static, Result<ReviewReply>> {
            Box::pin(async { Err(anyhow::anyhow!("should not be called")) })
        };
        let log = |_m: String| {};
        let stopped = || true;
        let io = io_for(&send, &log, &stopped);
        assert!(run_review(&[book], &SpecialFileRules::new(false, "", ""), &settings, 1, &out, &io).await.is_none());
        assert!(!out[0].exists());
    }
}
