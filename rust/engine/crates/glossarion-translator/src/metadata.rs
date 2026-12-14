//! Book title and metadata requests built the way Glossarion builds them.
//!
//! Ports of `translate_title` and the metadata phase of `src/TransateKRtoEN.py` and of
//! `MetadataTranslator._translate_single_field` (`src/metadata_batch_translator.py`). The texts sent
//! are the user's settings (`book_title_system_prompt`, `book_title_prompt`, `metadata_field_prompts`,
//! `metadata_system_prompt`); the fixed pieces are PySide6's own.
use crate::tsettings::Settings;
use glossarion_core::config::ConfigStore;
use serde_json::Value;
use std::path::Path;

/// `metadata_translation_mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetadataMode {
    /// One request with the title and every metadata field.
    Together,
    /// The title on its own (book title prompts), then one request with the other fields.
    MetadataSeparate,
    /// The title on its own, then one request per field (field prompts), in parallel.
    Parallel,
}

impl MetadataMode {
    pub fn from_config(cfg: &ConfigStore) -> Self {
        match Settings::new(cfg).string("metadata_translation_mode", "together").trim() {
            "parallel" => Self::Parallel,
            "metadata_separate" => Self::MetadataSeparate,
            _ => Self::Together,
        }
    }
}

/// Whether the title and metadata phase runs at all, and whether the title is part of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetadataPlan {
    /// `translate_book_title` ("Translate Book Title / Metadata").
    pub enabled: bool,
    /// False for `.txt` sources while `skip_txt_title_translation` is on.
    pub title_allowed: bool,
    pub mode: MetadataMode,
}

impl MetadataPlan {
    pub fn from_config(cfg: &ConfigStore, source_path: &Path) -> Self {
        let s = Settings::new(cfg);
        let is_txt = source_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("txt"))
            .unwrap_or(false);
        Self {
            enabled: s.boolean("translate_book_title", true),
            title_allowed: !(is_txt && s.boolean("skip_txt_title_translation", true)),
            mode: MetadataMode::from_config(cfg),
        }
    }
}

/// `translate_title`'s messages: `(system, user)`. The system prompt is `book_title_system_prompt`
/// (a saved blank stays blank); the user message is `book_title_prompt` and the title, or the title
/// alone when that prompt is blank.
pub fn title_request(cfg: &ConfigStore, target_lang: &str, title: &str) -> (String, String) {
    let s = Settings::new(cfg);
    let system = s
        .prompt_allow_blank("book_title_system_prompt", "")
        .replace("{target_lang}", target_lang);
    let user_prompt = s
        .prompt_allow_blank("book_title_prompt", "")
        .replace("{target_lang}", target_lang);
    let user = if user_prompt.trim().is_empty() {
        title.to_string()
    } else {
        format!("{user_prompt}\n\n{title}")
    };
    (system, user)
}

/// `translate_title`'s checks on the answer: quotes around it are removed; a multi-line, structured
/// or HTML answer is refused (`None`, the original title is kept and the request counts as failed).
pub fn clean_title_response(raw: &str) -> Option<String> {
    let mut t = raw.trim().to_string();
    if t.is_empty() {
        return None;
    }
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t = t[1..t.len() - 1].trim().to_string();
    }
    if t.contains('\n') {
        return None;
    }
    if t.contains('{')
        || t.contains('}')
        || t.contains("\"role\":")
        || t.contains("\"content\":")
        || (t.contains("[[") && t.contains("]]"))
    {
        return None;
    }
    let lc = t.to_lowercase();
    if ["<p>", "</p>", "<h1>", "</h1>", "<html"].iter().any(|tag| lc.contains(tag)) {
        return None;
    }
    Some(t)
}

/// `_translate_single_field`'s messages for one field: `(system, user)`. The prompt is the field's
/// entry in `metadata_field_prompts`, else its `_default` entry; a blank prompt falls back to
/// `metadata_system_prompt`. `field` uses PySide6's names (`description`, `subject`, ...).
pub fn field_request(cfg: &ConfigStore, target_lang: &str, field: &str, value: &Value) -> (String, String) {
    let s = Settings::new(cfg);
    let prompts = s.value("metadata_field_prompts");
    let lookup = |k: &str| {
        prompts
            .as_ref()
            .and_then(|p| p.get(k))
            .and_then(|v| v.as_str())
            .map(str::to_string)
    };
    let template = lookup(field)
        .or_else(|| lookup("_default"))
        .unwrap_or_else(|| "Translate this text to {target_lang}.".to_string());
    let is_list = value.is_array();
    let value_text = if is_list {
        serde_json::to_string(value).unwrap_or_default()
    } else {
        value.as_str().map(str::to_string).unwrap_or_else(|| value.to_string())
    };
    let mut prompt = template.replace("{target_lang}", target_lang);
    if is_list {
        prompt.push_str(
            " The input is a JSON array. Output only a JSON array with the same number of items in the same order, translating each item separately.",
        );
    }
    let prompt = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    let prompt = prompt.replace("{field_value}", &value_text);
    let system = if prompt.is_empty() {
        s.prompt_allow_blank("metadata_system_prompt", "")
            .replace("{target_lang}", target_lang)
    } else {
        prompt
    };
    (system, value_text)
}

/// `_parse_list_translation_response`: the JSON array in the answer, with as many non-empty items
/// as were sent.
pub fn parse_list_response(raw: &str, expected: usize) -> Option<Vec<String>> {
    let text = raw.trim();
    let (start, end) = (text.find('[')?, text.rfind(']')?);
    if end <= start {
        return None;
    }
    let parsed: Vec<Value> = serde_json::from_str(&text[start..=end]).ok()?;
    if parsed.len() != expected {
        return None;
    }
    let values: Vec<String> = parsed
        .iter()
        .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()).trim().to_string())
        .collect();
    values.iter().all(|v| !v.is_empty()).then_some(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use serde_json::json;

    fn store(pairs: &[(&str, Value)]) -> (tempfile::TempDir, ConfigStore) {
        let dir = tempfile::tempdir().unwrap();
        let cfg = ConfigStore::new(Db::open(&dir.path().join("t.db")).unwrap());
        let mut m = serde_json::Map::new();
        for (k, v) in pairs {
            m.insert((*k).to_string(), v.clone());
        }
        cfg.patch(&m).unwrap();
        (dir, cfg)
    }

    #[test]
    fn plan_follows_title_settings() {
        let (_d, cfg) = store(&[]);
        let plan = MetadataPlan::from_config(&cfg, Path::new("a.txt"));
        assert!(plan.enabled && !plan.title_allowed);
        assert_eq!(plan.mode, MetadataMode::Together);
        assert!(MetadataPlan::from_config(&cfg, Path::new("a.epub")).title_allowed);
        let (_d2, cfg2) = store(&[
            ("translate_book_title", json!(false)),
            ("skip_txt_title_translation", json!(false)),
            ("metadata_translation_mode", json!("parallel")),
        ]);
        let plan2 = MetadataPlan::from_config(&cfg2, Path::new("a.txt"));
        assert!(!plan2.enabled && plan2.title_allowed);
        assert_eq!(plan2.mode, MetadataMode::Parallel);
    }

    #[test]
    fn title_request_uses_both_prompts() {
        let (_d, cfg) = store(&[]);
        let (sys, user) = title_request(&cfg, "English", "책");
        assert_eq!(
            sys,
            "Translate this book title to English while retaining any acronyms. Do not output anything other than the translated text."
        );
        assert_eq!(user, "책");
        let (_d2, cfg2) = store(&[
            ("book_title_prompt", json!("Title in {target_lang}:")),
            ("book_title_system_prompt", json!("")),
        ]);
        let (sys2, user2) = title_request(&cfg2, "French", "책");
        assert_eq!(sys2, "");
        assert_eq!(user2, "Title in French:\n\n책");
    }

    #[test]
    fn title_answer_checks() {
        assert_eq!(clean_title_response(" \"The Book\" ").as_deref(), Some("The Book"));
        assert!(clean_title_response("Line one\nLine two").is_none());
        assert!(clean_title_response("{\"title\": \"x\"}").is_none());
        assert!(clean_title_response("<p>x</p>").is_none());
        assert_eq!(clean_title_response("Level [END]").as_deref(), Some("Level [END]"));
    }

    #[test]
    fn field_requests_use_field_prompts() {
        let (_d, cfg) = store(&[]);
        let (sys, user) = field_request(&cfg, "English", "description", &json!("설명"));
        assert_eq!(
            sys,
            "Translate this book description to English. Do not output anything other than the translated text."
        );
        assert_eq!(user, "설명");
        let (sys2, user2) = field_request(&cfg, "English", "subject", &json!(["로맨스", "판타지"]));
        assert!(sys2.starts_with("Translate this book genre/subject to English."));
        assert!(sys2.ends_with("translating each item separately."));
        assert_eq!(user2, "[\"로맨스\",\"판타지\"]");

        let (_d2, cfg2) = store(&[
            ("metadata_field_prompts", json!({"description": "", "_default": "x"})),
            ("metadata_system_prompt", json!("Into {target_lang} only.")),
        ]);
        let (sys3, _) = field_request(&cfg2, "German", "description", &json!("a"));
        assert_eq!(sys3, "Into German only.");
        let (sys4, _) = field_request(&cfg2, "German", "series", &json!("a"));
        assert_eq!(sys4, "x");
    }

    #[test]
    fn list_answers_keep_their_length() {
        assert_eq!(
            parse_list_response("```json\n[\"Romance\", \"Fantasy\"]\n```", 2),
            Some(vec!["Romance".to_string(), "Fantasy".to_string()])
        );
        assert!(parse_list_response("[\"Romance\"]", 2).is_none());
    }
}
