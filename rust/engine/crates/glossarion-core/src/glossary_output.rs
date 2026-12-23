//! Glossary settings shared by the extractor, the editor and the file export, as PySide6 applies them
//! (`extract_glossary_from_epub.py`, `duplicate_detection_config.py`, `glossary_matching.py`):
//!
//! - the glossary file format: the token-efficient `=== SECTION ===` / `* raw = translated` text by
//!   default, the `type,raw_name,translated_name,gender` CSV with "Use legacy CSV format"
//!   (`glossary_use_legacy_csv`), and `glossary.json` only with "Output legacy JSON format"
//!   (`glossary_output_legacy_json`);
//! - the duplicate check's partial-ratio (substring) matcher: its weight
//!   (`glossary_partial_ratio_weight`) and "Limit substring matcher to gendered active types"
//!   (`glossary_partial_ratio_gender_only`);
//! - "Skip identical entries (translated = raw)" (`glossary_skip_identical_entries`).

use crate::config::ConfigStore;
use crate::gender_tracking::file_cells;
use crate::glossary::GlossaryTerm;
use serde_json::Value;

/// PySide6's `DEFAULT_CUSTOM_ENTRY_TYPES`: `(type, enabled, has_gender)`.
pub const DEFAULT_CUSTOM_ENTRY_TYPES: [(&str, bool, bool); 6] = [
    ("character", true, true),
    ("term", true, false),
    ("surnames", true, false),
    ("titles", true, true),
    ("locations", true, false),
    ("nicknames", true, true),
];

/// One entry type of the Entry Type Configuration (`custom_entry_types`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntryTypeConfig {
    pub name: String,
    pub enabled: bool,
    pub has_gender: bool,
}

/// `custom_entry_types` in its saved order; PySide6's defaults when it is missing or empty.
pub fn custom_entry_types(config: &ConfigStore) -> Vec<EntryTypeConfig> {
    let saved = config.get("custom_entry_types").ok().flatten();
    entry_types_from_value(saved.as_ref())
}

pub fn entry_types_from_value(value: Option<&Value>) -> Vec<EntryTypeConfig> {
    let parsed = match value {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).ok(),
        Some(v) => Some(v.clone()),
        None => None,
    };
    if let Some(Value::Object(map)) = parsed {
        if !map.is_empty() {
            return map
                .iter()
                .map(|(name, cfg)| EntryTypeConfig {
                    name: name.clone(),
                    enabled: cfg.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                    has_gender: cfg.get("has_gender").and_then(Value::as_bool).unwrap_or(false),
                })
                .collect();
        }
    }
    DEFAULT_CUSTOM_ENTRY_TYPES
        .iter()
        .map(|(n, e, g)| EntryTypeConfig {
            name: (*n).to_string(),
            enabled: *e,
            has_gender: *g,
        })
        .collect()
}

fn find_type<'a>(types: &'a [EntryTypeConfig], entry_type: &str) -> Option<&'a EntryTypeConfig> {
    let key = entry_type.trim();
    types
        .iter()
        .find(|t| t.name == key)
        .or_else(|| types.iter().find(|t| t.name.eq_ignore_ascii_case(key)))
}

/// `_entry_type_has_active_gender`: the type is active and has a gender column. A type the
/// configuration does not list is active only when it is character/term/terms, and has no gender.
pub fn entry_type_has_active_gender(types: &[EntryTypeConfig], entry_type: &str) -> bool {
    match find_type(types, entry_type) {
        Some(t) => t.enabled && t.has_gender,
        None => false,
    }
}

/// `glossary_matching.type_for_section`: the entry type a `=== SECTION ===` header stands for (a
/// configured type by its name or its plural header, else the section's own name, `ABILITYS` → ability).
pub fn type_for_section(section: &str, types: &[EntryTypeConfig]) -> String {
    let key = section.trim().trim_matches('=').trim().to_lowercase();
    if key.is_empty() {
        return "terms".into();
    }
    for t in types {
        let name = t.name.trim().to_lowercase();
        if name == key || (!name.ends_with('s') && format!("{name}s") == key) {
            return t.name.clone();
        }
    }
    let chars: Vec<char> = key.chars().collect();
    let n = chars.len();
    if n >= 3 && chars[n - 2] == 'y' && chars[n - 1] == 's' {
        let c = chars[n - 3];
        if c.is_alphabetic() && !"aeiou".contains(c) {
            return chars[..n - 1].iter().collect();
        }
    }
    key
}

// ---------------------------------------------------------------------------------------------
// Duplicate detection: the partial-ratio matcher
// ---------------------------------------------------------------------------------------------

/// The duplicate-check settings the glossary store applies on every merge.
#[derive(Debug, Clone)]
pub struct DedupOptions {
    /// `glossary_partial_ratio_weight` (0.45): the substring score is multiplied by it; 0 turns it off.
    pub partial_ratio_weight: f64,
    /// `glossary_partial_ratio_gender_only` (off): the substring matcher only compares two entries
    /// whose types are both active types with a gender column.
    pub partial_ratio_gender_only: bool,
    pub entry_types: Vec<EntryTypeConfig>,
}

impl Default for DedupOptions {
    fn default() -> Self {
        Self {
            partial_ratio_weight: 0.45,
            partial_ratio_gender_only: false,
            entry_types: entry_types_from_value(None),
        }
    }
}

impl DedupOptions {
    pub fn from_config(config: &ConfigStore) -> Self {
        Self {
            partial_ratio_weight: config
                .get_f64_any(&["glossary_partial_ratio_weight"], 0.45)
                .clamp(0.0, 1.0),
            partial_ratio_gender_only: config
                .get_bool_any(&["glossary_partial_ratio_gender_only"], false),
            entry_types: custom_entry_types(config),
        }
    }

    /// The weighted partial-ratio score of two (normalised) names, or 0 when the matcher does
    /// not apply to this pair (`calculate_similarity_with_config` with or without 'partial').
    pub fn partial_score(&self, a: &str, b: &str, type_a: &str, type_b: &str) -> f64 {
        if self.partial_ratio_weight <= 0.0 {
            return 0.0;
        }
        if self.partial_ratio_gender_only
            && !(entry_type_has_active_gender(&self.entry_types, type_a)
                && entry_type_has_active_gender(&self.entry_types, type_b))
        {
            return 0.0;
        }
        partial_ratio(a, b) * self.partial_ratio_weight
    }
}

/// RapidFuzz `fuzz.ratio` / 100: the Indel similarity `2 * LCS / (len_a + len_b)`.
pub fn indel_ratio(a: &[char], b: &[char]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let mut prev = vec![0usize; b.len() + 1];
    let mut cur = vec![0usize; b.len() + 1];
    for &ca in a {
        for (j, &cb) in b.iter().enumerate() {
            cur[j + 1] = if ca == cb {
                prev[j] + 1
            } else {
                cur[j].max(prev[j + 1])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    2.0 * prev[b.len()] as f64 / total as f64
}

fn partial_ratio_ordered(short: &[char], long: &[char]) -> f64 {
    let m = short.len();
    let n = long.len();
    let mut best: f64 = 0.0;
    // every window of the shorter name's length, plus the shorter windows at both ends
    for i in 0..=(n - m) {
        best = best.max(indel_ratio(short, &long[i..i + m]));
    }
    for k in 1..m.min(n + 1) {
        best = best.max(indel_ratio(short, &long[..k]));
        best = best.max(indel_ratio(short, &long[n - k..]));
    }
    best
}

/// RapidFuzz `fuzz.partial_ratio` / 100: the best match of the shorter name inside the longer one.
pub fn partial_ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.to_lowercase().chars().collect();
    let b: Vec<char> = b.to_lowercase().chars().collect();
    if a.is_empty() || b.is_empty() {
        return if a.is_empty() && b.is_empty() { 1.0 } else { 0.0 };
    }
    if a.len() < b.len() {
        partial_ratio_ordered(&a, &b)
    } else if b.len() < a.len() {
        partial_ratio_ordered(&b, &a)
    } else {
        partial_ratio_ordered(&a, &b).max(partial_ratio_ordered(&b, &a))
    }
}

/// "Skip identical entries (translated = raw)" (on by default).
pub fn skip_identical_entries(config: &ConfigStore) -> bool {
    config.get_bool_any(&["glossary_skip_identical_entries"], true)
}

/// The entry the AI returned unchanged (`raw_name == translated_name` after trimming).
pub fn is_identical_entry(source: &str, translation: &str) -> bool {
    source.trim() == translation.trim()
}

// ---------------------------------------------------------------------------------------------
// "Update output files on save"
// ---------------------------------------------------------------------------------------------

/// "Update output files on save" (`update_html_on_save`, on by default).
pub fn update_html_on_save(config: &ConfigStore) -> bool {
    config.get_bool_any(&["update_html_on_save"], true)
}

/// glossary_document.update_output_files: replace each changed translated name (`old` → `new`) in the
/// files of the book's output folder (not its subfolders; never the glossary / metadata files).
/// Returns `(files updated, replacements)`.
pub fn update_output_files(dir: &std::path::Path, changes: &[(String, String)]) -> (usize, usize) {
    let effective: Vec<&(String, String)> = changes
        .iter()
        .filter(|(old, new)| !old.is_empty() && !new.is_empty() && old != new)
        .collect();
    if effective.is_empty() {
        return (0, 0);
    }
    let Ok(read) = std::fs::read_dir(dir) else {
        return (0, 0);
    };
    let mut paths: Vec<std::path::PathBuf> = read
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            !(name.ends_with(".csv")
                || name.ends_with(".json")
                || name.ends_with(".opf")
                || matches!(
                    name.as_str(),
                    "metadata.json" | "metadata.opf" | "metadata.xml" | "content.opf" | "toc.ncx"
                ))
        })
        .collect();
    paths.sort();
    let (mut files, mut total) = (0usize, 0usize);
    for path in paths {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let content = String::from_utf8_lossy(&bytes).into_owned();
        let mut updated = content.clone();
        let mut count = 0usize;
        for (old, new) in &effective {
            let n = updated.matches(old.as_str()).count();
            if n > 0 {
                updated = updated.replace(old.as_str(), new);
                count += n;
            }
        }
        if updated != content && std::fs::write(&path, updated.as_bytes()).is_ok() {
            files += 1;
            total += count;
        }
    }
    (files, total)
}

// ---------------------------------------------------------------------------------------------
// Glossary file format
// ---------------------------------------------------------------------------------------------

/// How the glossary file of a book is written.
#[derive(Debug, Clone)]
pub struct ExportOptions {
    /// `glossary_use_legacy_csv` (off): the CSV table instead of the token-efficient text.
    pub legacy_csv: bool,
    /// `glossary_output_legacy_json` (off): also write `glossary.json`.
    pub legacy_json: bool,
    /// `custom_glossary_fields` (['description']): the extra columns; "description" (any casing) is the notes.
    pub custom_fields: Vec<String>,
    pub entry_types: Vec<EntryTypeConfig>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            legacy_csv: false,
            legacy_json: false,
            custom_fields: Vec::new(),
            entry_types: entry_types_from_value(None),
        }
    }
}

/// The custom columns written to the glossary and shown in the editor (`_persisted_custom_fields`): the
/// configured ones without the Relations Tracker's column while the tracker records it.
pub fn persisted_custom_fields(config: &ConfigStore) -> Vec<String> {
    let mut settings = crate::glossary_prompt::GlossaryPromptSettings::from_lookup(|key| {
        config.get(key).ok().flatten()
    });
    settings.custom_fields = configured_custom_fields(config);
    crate::glossary_prompt::persisted_custom_fields(&settings)
}

/// Whether a glossary file's text is the CSV table (or JSON), not the token-efficient text.
pub fn is_table(text: &str) -> bool {
    let first = text.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or_default().trim_start_matches('\u{feff}');
    !(first.is_empty()
        || first.to_lowercase().starts_with("glossary columns:")
        || first.starts_with("===")
        || first.starts_with("* "))
}

/// `custom_glossary_fields`, the glossary's extra columns. PySide6 start-up (_init_config_state) seeds
/// ['description'] while the list is empty, unless the user removed that column
/// (`custom_field_description_removed`).
pub fn configured_custom_fields(config: &ConfigStore) -> Vec<String> {
    let mut custom_fields: Vec<String> = match config.get("custom_glossary_fields").ok().flatten() {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.trim().is_empty())
            .collect(),
        Some(Value::String(s)) => serde_json::from_str::<Vec<String>>(&s).unwrap_or_default(),
        _ => Vec::new(),
    };
    if custom_fields.is_empty() && !config.get_bool_any(&["custom_field_description_removed"], false) {
        custom_fields.push("description".into());
    }
    custom_fields
}

impl ExportOptions {
    pub fn from_config(config: &ConfigStore) -> Self {
        Self {
            legacy_csv: config.get_bool_any(&["glossary_use_legacy_csv"], false),
            legacy_json: config.get_bool_any(&["glossary_output_legacy_json"], false),
            custom_fields: persisted_custom_fields(config),
            entry_types: custom_entry_types(config),
        }
    }

    fn description_field(&self) -> Option<&str> {
        self.custom_fields
            .iter()
            .find(|f| f.trim().eq_ignore_ascii_case("description"))
            .map(String::as_str)
    }

    fn type_order(&self, entry_type: &str) -> usize {
        let key = entry_type.trim();
        if key == "character" {
            return 0;
        }
        if key == "term" {
            return 1;
        }
        let mut others: Vec<&str> = self
            .entry_types
            .iter()
            .map(|t| t.name.as_str())
            .filter(|n| *n != "character" && *n != "term")
            .collect();
        others.sort();
        others
            .iter()
            .position(|n| *n == key)
            .map(|i| i + 2)
            .unwrap_or(999)
    }

    fn has_gender(&self, entry_type: &str) -> bool {
        find_type(&self.entry_types, entry_type)
            .map(|t| t.has_gender)
            .unwrap_or(false)
    }

    /// Where an entry stands in the glossary file (`save_glossary_csv`): the book title, then by type and
    /// raw name.
    pub(crate) fn sort_key(&self, term: &GlossaryTerm) -> (usize, String) {
        let order = match term.category.trim() {
            "book" if !self.entry_types.iter().any(|t| t.name == "book") => 0,
            kind => self.type_order(kind) + 1,
        };
        (order, term.source.to_lowercase())
    }

    /// The entries in the glossary file's order.
    pub fn sorted<'a>(&self, terms: &'a [GlossaryTerm]) -> Vec<&'a GlossaryTerm> {
        let mut out: Vec<&GlossaryTerm> = terms.iter().collect();
        out.sort_by_cached_key(|t| self.sort_key(t));
        out
    }

    /// `glossary_matching.section_name_for_type`.
    fn section_name(&self, entry_type: &str) -> String {
        let name = entry_type.trim();
        let upper = name.to_uppercase();
        let known = name.eq_ignore_ascii_case("book")
            || self
                .entry_types
                .iter()
                .any(|t| t.name.trim().eq_ignore_ascii_case(name));
        if known && !upper.ends_with('S') {
            format!("{upper}S")
        } else {
            upper
        }
    }

    /// The glossary file's text in the chosen format.
    pub fn render(&self, terms: &[GlossaryTerm]) -> anyhow::Result<String> {
        if self.legacy_csv {
            self.render_legacy_csv(terms)
        } else {
            Ok(self.render_token_efficient(terms))
        }
    }

    /// The text the editor saves over `file` (`write_token_csv`): the entries as they stand, the sections
    /// as `file` has them and new ones last, with the gender of every type. A table stays a table.
    pub fn render_edited(&self, terms: &[&GlossaryTerm], file: &str) -> anyhow::Result<String> {
        if is_table(file) {
            return self.csv_table(terms, true);
        }
        let extra: Vec<&String> =
            self.custom_fields.iter().filter(|f| !f.trim().eq_ignore_ascii_case("description")).collect();
        let columns = ["raw_name", "translated_name", "gender", "description"].into_iter();
        let columns: Vec<&str> = columns.chain(self.custom_fields.iter().map(String::as_str)).collect();
        let mut sections: Vec<(String, Vec<String>)> = file
            .lines()
            .filter(|l| l.trim_start().starts_with("==="))
            .map(|l| (l.trim().trim_matches('=').trim().to_string(), Vec::new()))
            .collect();
        for t in terms {
            let mut line = format!("* {} = {}", t.source, t.translation);
            let (gender, note) = file_cells(&t.gender, &t.note);
            if !gender.is_empty() {
                line.push_str(&format!(" [{gender}]"));
            }
            let tail: Vec<String> = extra
                .iter()
                .filter_map(|f| t.extra.get(*f).filter(|v| !v.is_empty()).map(|v| format!("{f}: {v}")))
                .collect();
            if !note.is_empty() {
                line.push_str(&format!(": {note}"));
            }
            if !tail.is_empty() {
                line.push_str(if note.is_empty() { ": " } else { " | " });
                line.push_str(&tail.join(" | "));
            }
            let own = self.section_name(&t.category);
            let here = |name: &str| name == own || type_for_section(name, &self.entry_types) == t.category;
            match sections.iter_mut().find(|(name, _)| here(name)) {
                Some((_, lines)) => lines.push(line),
                None => sections.push((own, vec![line])),
            }
        }
        let mut out = format!("Glossary Columns: {}\n\n", columns.join(", "));
        for (name, lines) in sections.iter().filter(|(_, lines)| !lines.is_empty()) {
            out.push_str(&format!("=== {name} ===\n{}\n\n", lines.join("\n")));
        }
        Ok(format!("{}\n", out.trim_end()))
    }

    /// The legacy CSV: `type,raw_name,translated_name,gender` and the custom fields.
    pub fn render_legacy_csv(&self, terms: &[GlossaryTerm]) -> anyhow::Result<String> {
        self.csv_table(&self.sorted(terms), false)
    }

    fn csv_table(&self, terms: &[&GlossaryTerm], every_gender: bool) -> anyhow::Result<String> {
        let desc = self.description_field();
        let mut header: Vec<String> = ["type", "raw_name", "translated_name", "gender"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        header.extend(self.custom_fields.iter().cloned());
        let mut buf = Vec::new();
        {
            let mut wtr = csv::WriterBuilder::new().flexible(true).from_writer(&mut buf);
            wtr.write_record(&header)?;
            for t in terms {
                let (gender, note) = file_cells(&t.gender, &t.note);
                let mut row: Vec<String> = vec![
                    t.category.clone(),
                    t.source.clone(),
                    t.translation.clone(),
                    if every_gender || self.has_gender(&t.category) {
                        gender
                    } else {
                        String::new()
                    },
                ];
                for f in &self.custom_fields {
                    if desc == Some(f.as_str()) {
                        row.push(note.clone());
                    } else {
                        row.push(t.extra.get(f).cloned().unwrap_or_default());
                    }
                }
                wtr.write_record(&row)?;
            }
            wtr.flush()?;
        }
        Ok(String::from_utf8(buf)?)
    }

    /// The token-efficient text: a `Glossary Columns:` line, then one `=== SECTION ===` per type
    /// with `* raw = translated [Gender]: description` lines.
    pub fn render_token_efficient(&self, terms: &[GlossaryTerm]) -> String {
        let desc = self.description_field();
        let mut columns: Vec<String> = vec!["raw_name".into(), "translated_name".into()];
        if self.entry_types.iter().any(|t| t.has_gender) {
            columns.push("gender".into());
        }
        if let Some(d) = desc {
            columns.push(d.to_string());
        }
        for f in &self.custom_fields {
            if !f.trim().eq_ignore_ascii_case("description") {
                columns.push(f.clone());
            }
        }
        let mut out = format!("Glossary Columns: {}\n\n", columns.join(", "));
        let sorted = self.sorted(terms);
        let mut groups: Vec<(String, Vec<&GlossaryTerm>)> = Vec::new();
        for t in sorted {
            if let Some(i) = groups.iter().position(|(k, _)| *k == t.category) {
                groups[i].1.push(t);
            } else {
                groups.push((t.category.clone(), vec![t]));
            }
        }
        for (entry_type, entries) in &groups {
            out.push_str(&format!("=== {} ===\n", self.section_name(entry_type)));
            let gendered = self.has_gender(entry_type);
            for t in entries {
                let mut line = format!("* {} = {}", t.source, t.translation);
                let (gender, note) = file_cells(&t.gender, &t.note);
                if gendered && !gender.is_empty() && gender != "Unknown" {
                    line.push_str(&format!(" [{gender}]"));
                }
                // The other custom columns follow in brackets: `: description (power: x, rank: y)`.
                let parts: Vec<String> = self
                    .custom_fields
                    .iter()
                    .filter(|f| !f.trim().eq_ignore_ascii_case("description"))
                    .filter_map(|f| {
                        let value = t.extra.get(f).map(|v| v.trim()).unwrap_or("");
                        (!value.is_empty()).then(|| format!("{f}: {value}"))
                    })
                    .collect();
                if desc.is_some() && !note.is_empty() {
                    line.push_str(&format!(": {note}"));
                    if !parts.is_empty() {
                        line.push_str(&format!(" ({})", parts.join(", ")));
                    }
                } else if !parts.is_empty() {
                    line.push_str(&format!(" ({})", parts.join(", ")));
                }
                out.push_str(&line);
                out.push('\n');
            }
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(cat: &str, src: &str, tr: &str, gender: &str, note: &str) -> GlossaryTerm {
        GlossaryTerm {
            id: 0,
            book_id: "b".into(),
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
    fn partial_ratio_matches_rapidfuzz_examples() {
        assert!((partial_ratio("this is a test", "this is a test!") - 1.0).abs() < 1e-9);
        assert!((partial_ratio("lin", "linfeng") - 1.0).abs() < 1e-9);
        assert!(partial_ratio("abc", "xyz") < 0.01);
        assert!((indel_ratio(&['a', 'b'], &['a', 'c']) - 0.5).abs() < 1e-9);
    }

    #[test]
    fn partial_score_uses_weight_and_gender_only() {
        let mut opts = DedupOptions::default();
        assert!((opts.partial_score("lin", "linfeng", "term", "term") - 0.45).abs() < 1e-9);
        opts.partial_ratio_weight = 0.0;
        assert_eq!(opts.partial_score("lin", "linfeng", "character", "character"), 0.0);
        opts.partial_ratio_weight = 1.0;
        opts.partial_ratio_gender_only = true;
        assert_eq!(opts.partial_score("lin", "linfeng", "term", "character"), 0.0);
        assert!((opts.partial_score("lin", "linfeng", "character", "titles") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn token_efficient_is_the_default_format() {
        let opts = ExportOptions::default();
        let text = opts
            .render(&[
                term("term", "검", "Sword", "", "a blade"),
                term("character", "린", "Lin", "Female", "hero"),
            ])
            .unwrap();
        assert_eq!(
            text,
            "Glossary Columns: raw_name, translated_name, gender\n\n=== CHARACTERS ===\n* 린 = Lin [Female]\n\n=== TERMS ===\n* 검 = Sword\n\n"
        );
    }

    #[test]
    fn token_efficient_writes_description_when_it_is_a_custom_field() {
        let opts = ExportOptions {
            custom_fields: vec!["Description".into()],
            ..ExportOptions::default()
        };
        let text = opts.render(&[term("character", "린", "Lin", "Unknown", "hero")]).unwrap();
        assert!(text.starts_with("Glossary Columns: raw_name, translated_name, gender, Description\n"));
        assert!(text.contains("* 린 = Lin: hero\n"));
    }

    #[test]
    fn custom_columns_are_written_in_both_formats() {
        let mut lin = term("character", "린", "Lin", "Female", "hero");
        lin.extra.insert("power".into(), "Fire".into());
        let mut sword = term("term", "검", "Sword", "", "");
        sword.extra.insert("rank".into(), "S".into());
        let token = ExportOptions {
            custom_fields: vec!["description".into(), "power".into(), "rank".into()],
            ..ExportOptions::default()
        };
        let text = token.render(&[lin.clone(), sword.clone()]).unwrap();
        assert!(text.starts_with("Glossary Columns: raw_name, translated_name, gender, description, power, rank\n"));
        assert!(text.contains("* 린 = Lin [Female]: hero (power: Fire)\n"));
        assert!(text.contains("* 검 = Sword (rank: S)\n"));
        let csv = ExportOptions {
            legacy_csv: true,
            ..token
        };
        assert_eq!(
            csv.render(&[lin, sword]).unwrap(),
            "type,raw_name,translated_name,gender,description,power,rank\ncharacter,린,Lin,Female,hero,Fire,\nterm,검,Sword,,,,S\n"
        );
    }

    #[test]
    fn legacy_csv_writes_the_table() {
        let opts = ExportOptions {
            legacy_csv: true,
            ..ExportOptions::default()
        };
        let text = opts
            .render(&[
                term("term", "검", "Sword", "Male", ""),
                term("character", "린", "Lin", "Female", ""),
            ])
            .unwrap();
        assert_eq!(
            text,
            "type,raw_name,translated_name,gender\ncharacter,린,Lin,Female\nterm,검,Sword,\n"
        );
    }

    #[test]
    fn sections_read_back_as_their_types() {
        let types = entry_types_from_value(None);
        assert_eq!(type_for_section("CHARACTERS", &types), "character");
        assert_eq!(type_for_section("=== TITLES ===", &types), "titles");
        assert_eq!(type_for_section("ABILITYS", &types), "ability");
        assert_eq!(type_for_section("CLASS", &types), "class");
    }

    #[test]
    fn changed_names_are_replaced_in_output_files() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ch1.html"), "<p>Lin met Lin.</p>").unwrap();
        std::fs::write(dir.path().join("glossary.csv"), "* 린 = Lin\n").unwrap();
        std::fs::create_dir(dir.path().join("images")).unwrap();
        let (files, repl) =
            update_output_files(dir.path(), &[("Lin".into(), "Rin".into()), ("x".into(), "x".into())]);
        assert_eq!((files, repl), (1, 2));
        assert_eq!(std::fs::read_to_string(dir.path().join("ch1.html")).unwrap(), "<p>Rin met Rin.</p>");
        assert_eq!(std::fs::read_to_string(dir.path().join("glossary.csv")).unwrap(), "* 린 = Lin\n");
    }

    #[test]
    fn identical_entries_are_detected() {
        assert!(is_identical_entry(" Amazon", "Amazon "));
        assert!(!is_identical_entry("아마존", "Amazon"));
    }
}
