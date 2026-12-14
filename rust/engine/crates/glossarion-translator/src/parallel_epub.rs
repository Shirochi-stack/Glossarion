//! The Parallel EPUB Glossary tool (PySide6 `parallel_epub_core.py`, `parallel_epub_glossary.py`):
//! a raw EPUB and its existing translated edition are paired HTML file by HTML file, each pair is
//! wrapped in the wrapper prompt, and the glossary extractor reads the pairs with the pair's system
//! prompt (the pair instructions, then the default glossary prompt), so the glossary takes the
//! translated edition's established spellings.
//!
//! Settings: `parallel_epub_glossary_profiles` / `parallel_epub_glossary_active_profile` (the system
//! prompt profiles), `parallel_epub_glossary_wrapper_prompt`, `parallel_epub_pair_selection` (the
//! last pair used, without chapter text) and `parallel_epub_glossary_last_raw_epub` /
//! `parallel_epub_glossary_last_translated_epub` (the files the dialog opens with).
use glossarion_core::config::ConfigStore;
use glossarion_core::epub;
use glossarion_core::glossary::strip_html_to_text;
use glossarion_core::glossary_files as gf;
use glossarion_core::profiles;
use glossarion_core::progress::ChapterProgress;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use crate::chapter_rules::special_file_flags;

pub const DEFAULT_PARALLEL_EPUB_PROFILE: &str = "Parallel EPUB Glossary";
pub const PARALLEL_EPUB_SELECTION_CONFIG_KEY: &str = "parallel_epub_pair_selection";

/// `DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT`, word for word.
pub const DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT: &str = "[RAW EPUB START — {raw_filename}]\n{raw_text}\n[RAW EPUB END]\n\n[TRANSLATED EPUB START — {translated_filename}]\n{translated_text}\n[TRANSLATED EPUB END]";

/// `PARALLEL_EPUB_SYSTEM_INSTRUCTIONS`, word for word.
pub const PARALLEL_EPUB_SYSTEM_INSTRUCTIONS: &str = "PAIR-SPECIFIC INSTRUCTIONS:\n- You are cross-checking aligned HTML chapters from a raw/source-language EPUB and an existing translated EPUB.\n- Every user input contains one or more mapped raw/translated chapter pairs. Treat each RAW EPUB section as the authority for raw_name and its matching TRANSLATED EPUB section as the authority for established translated_name spellings.\n- Cross-check both sections before creating each entry. Only output an entry when its matching established rendering is present in the translated section, and copy that rendering exactly. If the translated section does not provide a verifiable matching rendering, skip the entry entirely; never invent one yourself.\n- Use the paired context to recover entries that one edition makes implicit, but never invent an entry or translation unsupported by either section.\n- The pair-specific rules above take priority if the general glossary rules below would otherwise make you ignore the supplied translated edition.";

/// `default_parallel_epub_system_prompt`: the pair instructions, then the default glossary prompt.
pub fn default_system_prompt() -> String {
    format!(
        "{PARALLEL_EPUB_SYSTEM_INSTRUCTIONS}\n\n{}",
        profiles::default_glossary_prompt("balanced_full")
    )
}

/// One HTML document of an EPUB: its name in the book and its readable text.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Document {
    pub filename: String,
    pub text: String,
}

/// `load_parallel_epub_documents`: the documents with readable text, every document's name in reading
/// order (textless ones too, for the special-file boundaries) and the error the dialog shows.
pub fn load_documents(path: &Path) -> (Vec<Document>, Vec<String>, String) {
    let meta = match epub::inspect_epub(path) {
        Ok(m) => m,
        Err(e) => return (Vec::new(), Vec::new(), e.to_string()),
    };
    let mut docs = Vec::new();
    let mut order = Vec::new();
    for (i, ch) in meta.spine.iter().enumerate() {
        let filename = if ch.href.trim().is_empty() {
            format!("HTML {}", i + 1)
        } else {
            ch.href.clone()
        };
        order.push(filename.clone());
        let html = epub::read_epub_chapter_html(path, &ch.full_path).unwrap_or_default();
        let text = strip_html_to_text(&html);
        if text.trim().is_empty() {
            continue;
        }
        docs.push(Document { filename, text });
    }
    let error = if docs.is_empty() {
        "The EPUB has no eligible HTML files with readable text.".to_string()
    } else {
        String::new()
    };
    (docs, order, error)
}

// ---------------------------------------------------------------------------------------------
// Automatic mapping
// ---------------------------------------------------------------------------------------------

fn file_stem(filename: &str) -> String {
    let name = filename.replace('\\', "/");
    let base = name.rsplit('/').next().unwrap_or("").to_string();
    match base.rfind('.') {
        Some(i) if i > 0 => base[..i].to_string(),
        _ => base,
    }
}

/// `_normalized_member_stem`: the lower-cased stem without anything but a-z and 0-9.
pub fn normalized_member_stem(filename: &str) -> String {
    file_stem(filename)
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

/// `_member_number_signature`: the numbers in the stem, empty when none is above zero.
pub fn member_number_signature(filename: &str) -> Vec<u64> {
    let stem = file_stem(filename);
    let mut nums = Vec::new();
    let mut cur = String::new();
    for c in stem.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() {
            cur.push(c);
        } else if !cur.is_empty() {
            nums.push(cur.trim_start_matches('0').parse::<u64>().unwrap_or(0));
            cur.clear();
        }
    }
    if nums.iter().any(|n| *n > 0) {
        nums
    } else {
        Vec::new()
    }
}

fn has_positive_number(filename: &str) -> bool {
    !member_number_signature(filename).is_empty()
}

fn nonpositive_layout(docs: &[Document]) -> Vec<usize> {
    let mut seen = 0;
    let mut layout = Vec::new();
    for d in docs {
        if has_positive_number(&d.filename) {
            seen += 1;
        } else {
            layout.push(seen);
        }
    }
    layout
}

/// The extraction mode of a Parallel EPUB Glossary run: `full` stays Full, anything else (Minimal
/// included) is Balanced. PySide6 sends the pair prompt as GLOSSARY_SYSTEM_PROMPT through
/// `extract_glossary_from_epub.build_prompt`, the Balanced/Full builder; the Minimal builder and its
/// smart filter never touch the wrapped pair files.
pub fn extraction_mode(glossary_mode: Option<&str>) -> String {
    match glossary_mode.map(|m| m.trim().to_ascii_lowercase()) {
        Some(m) if m == "full" => "full".into(),
        _ => "balanced".into(),
    }
}

/// `_chapter_special_flags`: the flags of the readable documents, taken from the whole reading order.
pub fn chapter_special_flags(
    docs: &[Document],
    predicate: &dyn Fn(&str) -> bool,
    protect_interior: bool,
    reading_order: &[String],
) -> Vec<bool> {
    let names: Vec<String> = docs.iter().map(|d| d.filename.clone()).collect();
    if !protect_interior || reading_order.is_empty() {
        return special_file_flags(&names, predicate, protect_interior);
    }
    let ordered = special_file_flags(reading_order, predicate, true);
    let by_name: BTreeMap<&str, bool> = reading_order.iter().map(String::as_str).zip(ordered).collect();
    names
        .iter()
        .map(|n| by_name.get(n.as_str()).copied().unwrap_or_else(|| predicate(n)))
        .collect()
}

/// One raw row of the automatic mapping.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AutoMapping {
    pub raw_index: usize,
    pub translated_index: Option<usize>,
    pub strategy: String,
    pub auto_offset: i64,
}

/// `auto_map_epub_chapters`: exact names, chapter numbers and numbered reading order, then special
/// files unmapped (they stay available for manual pairing).
pub fn auto_map(
    raw: &[Document],
    translated: &[Document],
    enable_auto_offset: bool,
    raw_special: Option<&[bool]>,
    translated_special: Option<&[bool]>,
) -> Vec<AutoMapping> {
    let mut maps: Vec<AutoMapping> = (0..raw.len())
        .map(|i| AutoMapping {
            raw_index: i,
            translated_index: None,
            strategy: "Unmatched".into(),
            auto_offset: 0,
        })
        .collect();
    let mut available: std::collections::BTreeSet<usize> = (0..translated.len()).collect();

    fn assign_unique<K: Ord + Clone>(
        maps: &mut [AutoMapping],
        available: &mut std::collections::BTreeSet<usize>,
        raw: &[Document],
        translated: &[Document],
        key: &dyn Fn(&str) -> Option<K>,
        strategy: &str,
    ) {
        let mut raw_keys: BTreeMap<K, Vec<usize>> = BTreeMap::new();
        let mut tr_keys: BTreeMap<K, Vec<usize>> = BTreeMap::new();
        for (i, m) in maps.iter().enumerate() {
            if m.translated_index.is_some() {
                continue;
            }
            if let Some(k) = key(&raw[i].filename) {
                raw_keys.entry(k).or_default().push(i);
            }
        }
        for t in available.iter() {
            if let Some(k) = key(&translated[*t].filename) {
                tr_keys.entry(k).or_default().push(*t);
            }
        }
        for (k, ris) in raw_keys {
            let tis = tr_keys.get(&k).cloned().unwrap_or_default();
            if ris.len() != 1 || tis.len() != 1 {
                continue;
            }
            maps[ris[0]].translated_index = Some(tis[0]);
            maps[ris[0]].strategy = strategy.into();
            available.remove(&tis[0]);
        }
    }

    let stem_key = |f: &str| -> Option<String> {
        let s = normalized_member_stem(f);
        (!s.is_empty()).then_some(s)
    };
    let numbered_stem_key = |f: &str| -> Option<String> {
        if has_positive_number(f) {
            stem_key(f)
        } else {
            None
        }
    };
    let number_key = |f: &str| -> Option<Vec<u64>> {
        let s = member_number_signature(f);
        (!s.is_empty()).then_some(s)
    };

    if enable_auto_offset {
        assign_unique(&mut maps, &mut available, raw, translated, &numbered_stem_key, "Exact filename");
    } else {
        assign_unique(&mut maps, &mut available, raw, translated, &stem_key, "Exact filename");
    }

    let assign_reading_group =
        |maps: &mut Vec<AutoMapping>, available: &mut std::collections::BTreeSet<usize>, numbered: bool, strategy: &str| {
            let raw_idx: Vec<usize> = (0..maps.len())
                .filter(|i| maps[*i].translated_index.is_none() && has_positive_number(&raw[*i].filename) == numbered)
                .collect();
            let tr_idx: Vec<usize> = available
                .iter()
                .copied()
                .filter(|t| has_positive_number(&translated[*t].filename) == numbered)
                .collect();
            for (r, t) in raw_idx.into_iter().zip(tr_idx) {
                let off = if numbered { r as i64 - t as i64 } else { 0 };
                maps[r].translated_index = Some(t);
                maps[r].auto_offset = off;
                maps[r].strategy = if off != 0 { format!("Auto offset {off:+}") } else { strategy.to_string() };
                available.remove(&t);
            }
        };

    if enable_auto_offset {
        let has_offset = nonpositive_layout(raw) != nonpositive_layout(translated);
        if has_offset {
            assign_reading_group(&mut maps, &mut available, true, "Numbered order");
        }
        assign_unique(&mut maps, &mut available, raw, translated, &number_key, "Chapter number");
        if !has_offset {
            assign_reading_group(&mut maps, &mut available, true, "Numbered order");
        }
    } else {
        assign_unique(&mut maps, &mut available, raw, translated, &number_key, "Chapter number");
        let unmatched: Vec<usize> = (0..maps.len()).filter(|i| maps[*i].translated_index.is_none()).collect();
        let free: Vec<usize> = available.iter().copied().collect();
        for (r, t) in unmatched.into_iter().zip(free) {
            maps[r].translated_index = Some(t);
            maps[r].strategy = "Reading order".into();
            available.remove(&t);
        }
    }

    if let (Some(rs), Some(ts)) = (raw_special, translated_special) {
        for m in maps.iter_mut() {
            let tr_special = m.translated_index.map(|t| ts.get(t).copied().unwrap_or(false)).unwrap_or(false);
            if rs.get(m.raw_index).copied().unwrap_or(false) || tr_special {
                m.translated_index = None;
                m.strategy = "Special file — Unmapped".into();
                m.auto_offset = 0;
            }
        }
    }
    maps
}

// ---------------------------------------------------------------------------------------------
// Saved selections
// ---------------------------------------------------------------------------------------------

/// One saved pair (`compact_parallel_epub_selection`'s mapping entries).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SavedPair {
    pub raw_index: i64,
    pub translated_index: i64,
    pub raw_filename: String,
    pub translated_filename: String,
}

/// The persistent, text-free pair selection (`compact_parallel_epub_selection`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Selection {
    #[serde(default = "one")]
    pub version: u32,
    pub raw_path: String,
    pub translated_path: String,
    #[serde(default)]
    pub mapping: Vec<SavedPair>,
    #[serde(default)]
    pub wrapper_prompt: String,
    #[serde(default)]
    pub system_prompt: String,
    #[serde(default)]
    pub profile_name: String,
}

fn one() -> u32 {
    1
}

fn filename_key(s: &str) -> String {
    s.replace('\\', "/").to_lowercase()
}

/// `restore_parallel_epub_pairs`: `(raw index, translated index)` of each saved pair that still
/// exists (the saved index when its file name agrees, else by file name), and how many were skipped.
pub fn restore_pairs(raw: &[Document], translated: &[Document], saved: &[SavedPair]) -> (Vec<(usize, usize)>, usize) {
    let mut raw_used = HashSet::new();
    let mut tr_used = HashSet::new();
    let resolve = |docs: &[Document], idx: i64, name: &str, used: &HashSet<usize>| -> Option<usize> {
        let want = filename_key(name);
        if idx >= 0 && (idx as usize) < docs.len() && !used.contains(&(idx as usize)) && filename_key(&docs[idx as usize].filename) == want {
            return Some(idx as usize);
        }
        docs.iter()
            .enumerate()
            .find(|(i, d)| !used.contains(i) && filename_key(&d.filename) == want)
            .map(|(i, _)| i)
    };
    let mut out = Vec::new();
    let mut skipped = 0;
    for p in saved {
        let r = resolve(raw, p.raw_index, &p.raw_filename, &raw_used);
        let t = resolve(translated, p.translated_index, &p.translated_filename, &tr_used);
        match (r, t) {
            (Some(r), Some(t)) => {
                raw_used.insert(r);
                tr_used.insert(t);
                out.push((r, t));
            }
            _ => skipped += 1,
        }
    }
    (out, skipped)
}

/// `apply_parallel_epub_wrapper`: only the four placeholders are filled; other braces stay.
pub fn apply_wrapper(template: &str, raw_text: &str, translated_text: &str, raw_filename: &str, translated_filename: &str) -> String {
    // One pass, so a placeholder inside chapter text is not filled again.
    let mut out = String::with_capacity(template.len() + raw_text.len() + translated_text.len());
    let mut rest = template;
    let keys = [
        ("{raw_text}", raw_text),
        ("{translated_text}", translated_text),
        ("{raw_filename}", raw_filename),
        ("{translated_filename}", translated_filename),
    ];
    while let Some(pos) = rest.find('{') {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos..];
        if let Some((k, v)) = keys.iter().find(|(k, _)| tail.starts_with(*k)) {
            out.push_str(v);
            rest = &tail[k.len()..];
        } else {
            out.push('{');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

/// `parallel_epub_profiles`: the saved system-prompt profiles plus the built-in default.
pub fn profiles_from_config(cfg: &ConfigStore) -> BTreeMap<String, String> {
    let mut out: BTreeMap<String, String> = BTreeMap::new();
    let saved = match cfg.get("parallel_epub_glossary_profiles").ok().flatten() {
        Some(Value::String(s)) => serde_json::from_str::<Value>(&s).ok(),
        other => other,
    };
    if let Some(Value::Object(m)) = saved {
        for (k, v) in m {
            if let Some(s) = v.as_str() {
                out.insert(k, s.to_string());
            }
        }
    }
    out.entry(DEFAULT_PARALLEL_EPUB_PROFILE.to_string()).or_insert_with(default_system_prompt);
    out
}

/// `active_parallel_epub_profile`: the saved active profile while it still exists.
pub fn active_profile(cfg: &ConfigStore, profiles: &BTreeMap<String, String>) -> String {
    let active = cfg
        .get_str("parallel_epub_glossary_active_profile")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PARALLEL_EPUB_PROFILE.into());
    if profiles.contains_key(&active) {
        active
    } else {
        DEFAULT_PARALLEL_EPUB_PROFILE.into()
    }
}

/// The wrapper prompt: the saved one, else the default.
pub fn wrapper_prompt(cfg: &ConfigStore) -> String {
    cfg.get_str("parallel_epub_glossary_wrapper_prompt")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT.into())
}

/// `parallel_epub_mapping_sidecar_path`: `Glossary/<raw book>/<raw book>_parallel_epub_mapping.json`.
pub fn mapping_sidecar_path(cfg: &ConfigStore, raw_path: &str) -> Option<PathBuf> {
    let shared = gf::shared_glossary_dir(cfg)?;
    let stem = gf::source_stem(raw_path);
    if stem.is_empty() {
        return None;
    }
    let safe = gf::sanitize_glossary_folder_name(&stem);
    Some(gf::book_glossary_dir(&shared, &stem).join(format!("{safe}_parallel_epub_mapping.json")))
}

/// `read_parallel_epub_mapping_sidecar`: the saved selection for this raw EPUB, if any.
pub fn read_mapping_sidecar(cfg: &ConfigStore, raw_path: &str) -> Option<Selection> {
    let path = mapping_sidecar_path(cfg, raw_path)?;
    let sel: Selection = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    (crate::glossary_files::normalize_key(&sel.raw_path) == crate::glossary_files::normalize_key(raw_path)).then_some(sel)
}

/// `write_parallel_epub_mapping_sidecar`.
pub fn write_mapping_sidecar(cfg: &ConfigStore, sel: &Selection) -> anyhow::Result<PathBuf> {
    if sel.mapping.is_empty() {
        anyhow::bail!("The Parallel EPUB mapping is empty.");
    }
    let path = mapping_sidecar_path(cfg, &sel.raw_path)
        .ok_or_else(|| anyhow::anyhow!("The Parallel EPUB mapping path could not be resolved."))?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(sel)?)?;
    std::fs::rename(&tmp, &path)?;
    Ok(path)
}

/// `validate_parallel_epub_pair`'s checks after loading, in order: `(title, text)` of the first
/// that fails.
pub fn validate_pair(
    raw_path: &str,
    translated_path: &str,
    raw: &[Document],
    translated: &[Document],
    wrapper: &str,
    system_prompt: &str,
    mapping: &[(usize, usize)],
) -> Option<(&'static str, &'static str)> {
    if raw.is_empty() || translated.is_empty() {
        return Some(("EPUBs Required", "Load both the raw and translated EPUB."));
    }
    if crate::glossary_files::normalize_key(raw_path) == crate::glossary_files::normalize_key(translated_path) {
        return Some((
            "Two EPUBs Required",
            "Choose the source EPUB on the left and its translated edition on the right.",
        ));
    }
    if !wrapper.contains("{raw_text}") || !wrapper.contains("{translated_text}") {
        return Some((
            "Wrapper Placeholders Required",
            "The wrapper prompt must contain both {raw_text} and {translated_text}.",
        ));
    }
    if system_prompt.trim().is_empty() {
        return Some(("System Prompt Required", "The system prompt cannot be empty."));
    }
    if mapping.is_empty() {
        return Some(("Mapping Required", "Map at least one HTML file pair."));
    }
    let used: HashSet<usize> = mapping.iter().map(|(_, t)| *t).collect();
    if used.len() != mapping.len() {
        return Some(("Duplicate Mapping", "Each translated HTML file can only be assigned once."));
    }
    None
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

/// `write_parallel_epub`: each mapped pair wrapped and written as one HTML document (a preformatted
/// block, so the wrapper's lines survive) into `dir`, returned as the extractor's chapter list.
pub fn write_pair_documents(
    dir: &Path,
    book_id: &str,
    raw: &[Document],
    translated: &[Document],
    mapping: &[(usize, usize)],
    wrapper: &str,
) -> anyhow::Result<Vec<ChapterProgress>> {
    if mapping.is_empty() {
        anyhow::bail!("At least one mapped HTML pair is required.");
    }
    if !wrapper.contains("{raw_text}") || !wrapper.contains("{translated_text}") {
        anyhow::bail!("The wrapper prompt must contain {{raw_text}} and {{translated_text}}.");
    }
    if dir.is_dir() {
        let _ = std::fs::remove_dir_all(dir);
    }
    std::fs::create_dir_all(dir)?;
    let mut chapters = Vec::new();
    for (n, (r, t)) in mapping.iter().enumerate() {
        let index = n + 1;
        let rd = &raw[*r];
        let td = &translated[*t];
        let wrapped = apply_wrapper(wrapper, &rd.text, &td.text, &rd.filename, &td.filename);
        let html = format!(
            "<html xmlns=\"http://www.w3.org/1999/xhtml\"><head><title>Mapped pair {index}</title></head><body><pre style=\"white-space: pre-wrap\">{}</pre></body></html>",
            escape_html(&wrapped)
        );
        let name = format!("pair_{index:04}.xhtml");
        let path = dir.join(&name);
        std::fs::write(&path, html)?;
        let ch: ChapterProgress = serde_json::from_value(json!({
            "book_id": book_id,
            "key": format!("parallel_epub:{}", rd.filename),
            "spine_index": n as i64,
            "title": format!("Mapped pair {index}"),
            "subtitle": format!("{} ↔ {}", rd.filename, td.filename),
            "source_href": path.to_string_lossy(),
            "output_file": "",
            "status": "pending",
            "model": "",
            "chunks": 0,
            "qa_failed": false,
            "qa_issues": [],
        }))?;
        chapters.push(ch);
    }
    Ok(chapters)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn docs(names: &[&str]) -> Vec<Document> {
        names
            .iter()
            .map(|n| Document {
                filename: (*n).to_string(),
                text: format!("text of {n}"),
            })
            .collect()
    }

    #[test]
    fn prompts_are_pyside6s() {
        assert!(DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT.starts_with("[RAW EPUB START — {raw_filename}]\n{raw_text}\n"));
        let sys = default_system_prompt();
        assert!(sys.starts_with("PAIR-SPECIFIC INSTRUCTIONS:\n- You are cross-checking"));
        assert!(sys.contains("supplied translated edition.\n\n"));
        assert!(sys.ends_with(profiles::default_glossary_prompt("balanced_full")));
    }

    #[test]
    fn exact_names_and_numbers_map_first() {
        let raw = docs(&["Text/ch0001.xhtml", "Text/ch0002.xhtml", "Text/ch0003.xhtml"]);
        let tr = docs(&["Text/ch0001.xhtml", "Text/chapter-2.xhtml", "Text/chapter-3.xhtml"]);
        let m = auto_map(&raw, &tr, true, None, None);
        assert_eq!(m[0].translated_index, Some(0));
        assert_eq!(m[0].strategy, "Exact filename");
        assert_eq!(m[1].translated_index, Some(1));
        assert_eq!(m[1].strategy, "Chapter number");
        assert_eq!(m[2].translated_index, Some(2));
    }

    #[test]
    fn an_extra_front_matter_file_becomes_an_auto_offset() {
        let raw = docs(&["0000_info.xhtml", "p01.xhtml", "p02.xhtml"]);
        let tr = docs(&["a01.xhtml", "a02.xhtml"]);
        let m = auto_map(&raw, &tr, true, None, None);
        assert_eq!(m[0].translated_index, None);
        assert_eq!(m[0].strategy, "Unmatched");
        assert_eq!(m[1].translated_index, Some(0));
        assert_eq!(m[1].strategy, "Auto offset +1");
        assert_eq!(m[1].auto_offset, 1);
        assert_eq!(m[2].translated_index, Some(1));
    }

    #[test]
    fn without_auto_offset_leftovers_pair_in_reading_order() {
        let raw = docs(&["cover.xhtml", "x.xhtml"]);
        let tr = docs(&["front.xhtml", "y.xhtml"]);
        let m = auto_map(&raw, &tr, false, None, None);
        assert_eq!(m[0].translated_index, Some(0));
        assert_eq!(m[0].strategy, "Reading order");
        assert_eq!(m[1].translated_index, Some(1));
    }

    #[test]
    fn pair_runs_never_use_the_minimal_builder() {
        assert_eq!(extraction_mode(Some("minimal")), "balanced");
        assert_eq!(extraction_mode(Some("auto")), "balanced");
        assert_eq!(extraction_mode(Some("balanced")), "balanced");
        assert_eq!(extraction_mode(Some("Full")), "full");
        assert_eq!(extraction_mode(None), "balanced");
    }

    #[test]
    fn special_files_are_left_unmapped_and_interior_ones_protected() {
        let names: Vec<String> = ["cover.xhtml", "ch1.xhtml", "toc_note.xhtml", "ch2.xhtml", "copyright.xhtml"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let pred = |f: &str| f.contains("cover") || f.contains("toc") || f.contains("copyright");
        assert_eq!(special_file_flags(&names, &pred, true), vec![true, false, false, false, true]);
        assert_eq!(special_file_flags(&names, &pred, false), vec![true, false, true, false, true]);
        let raw = docs(&["cover1.xhtml", "c1.xhtml"]);
        let tr = docs(&["cover1.xhtml", "c1.xhtml"]);
        let m = auto_map(&raw, &tr, true, Some(&[true, false]), Some(&[true, false]));
        assert_eq!(m[0].strategy, "Special file — Unmapped");
        assert_eq!(m[1].translated_index, Some(1));
    }

    #[test]
    fn saved_pairs_restore_by_index_then_name() {
        let raw = docs(&["a.xhtml", "b.xhtml"]);
        let tr = docs(&["x.xhtml", "y.xhtml"]);
        let saved = vec![
            SavedPair { raw_index: 5, translated_index: 0, raw_filename: "B.xhtml".into(), translated_filename: "x.xhtml".into() },
            SavedPair { raw_index: 0, translated_index: 1, raw_filename: "gone.xhtml".into(), translated_filename: "y.xhtml".into() },
        ];
        let (pairs, skipped) = restore_pairs(&raw, &tr, &saved);
        assert_eq!(pairs, vec![(1, 0)]);
        assert_eq!(skipped, 1);
    }

    #[test]
    fn the_wrapper_fills_only_its_placeholders_once() {
        let out = apply_wrapper("{raw_filename}|{raw_text}|{x}|{translated_text}", "a {translated_text}", "b", "r.xhtml", "t.xhtml");
        assert_eq!(out, "r.xhtml|a {translated_text}|{x}|b");
    }

    #[test]
    fn validation_follows_the_dialog_order() {
        let raw = docs(&["a.xhtml"]);
        let tr = docs(&["b.xhtml"]);
        let w = DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT;
        assert_eq!(validate_pair("/a.epub", "/a.epub", &raw, &tr, w, "s", &[(0, 0)]).unwrap().0, "Two EPUBs Required");
        assert_eq!(validate_pair("/a.epub", "/b.epub", &raw, &tr, "{raw_text}", "s", &[(0, 0)]).unwrap().0, "Wrapper Placeholders Required");
        assert_eq!(validate_pair("/a.epub", "/b.epub", &raw, &tr, w, " ", &[(0, 0)]).unwrap().0, "System Prompt Required");
        assert_eq!(validate_pair("/a.epub", "/b.epub", &raw, &tr, w, "s", &[]).unwrap().0, "Mapping Required");
        assert!(validate_pair("/a.epub", "/b.epub", &raw, &tr, w, "s", &[(0, 0)]).is_none());
    }

    #[test]
    fn pair_documents_are_written_as_chapters() {
        let tmp = tempfile::tempdir().unwrap();
        let raw = docs(&["a.xhtml"]);
        let tr = docs(&["b.xhtml"]);
        let chapters = write_pair_documents(tmp.path(), "book", &raw, &tr, &[(0, 0)], DEFAULT_PARALLEL_EPUB_WRAPPER_PROMPT).unwrap();
        assert_eq!(chapters.len(), 1);
        assert_eq!(chapters[0].key, "parallel_epub:a.xhtml");
        let html = std::fs::read_to_string(&chapters[0].source_href).unwrap();
        assert!(html.contains("[RAW EPUB START — a.xhtml]\ntext of a.xhtml"));
    }
}
