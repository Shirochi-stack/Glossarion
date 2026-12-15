use crate::adapter::{
    ChatMessage, CompletionRequest, CompletionResponse, ModelEntry, ModelProvider, StreamCallback,
    StreamDelta,
};
use crate::manifest::ProviderManifest;
use anyhow::{anyhow, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde_json::Value;
use std::time::{Duration, Instant};

pub struct GoogleTranslateFreeAdapter {
    pub(crate) manifest: ProviderManifest,
    pub(crate) client: Client,
}

pub(crate) fn target_language(system_prompt: &str) -> &str {
    let lower = system_prompt.to_ascii_lowercase();
    let Some(start) = lower.find(" into ") else {
        return "en";
    };
    let target = system_prompt[start + 6..].trim_start();
    let target = target
        .strip_prefix("natural ")
        .or_else(|| target.strip_prefix("Natural "))
        .unwrap_or(target);
    let end = target
        .find(|c: char| c == '.' || c == ',' || c == '\n')
        .unwrap_or(target.len());
    let target = target[..end]
        .split(" while ")
        .next()
        .unwrap_or_default()
        .trim();
    if target.is_empty() {
        "en"
    } else {
        target
    }
}

/// `google_free_translate.GOOGLE_TRANSLATE_LANGUAGE_CODES`.
const GOOGLE_TRANSLATE_LANGUAGE_CODES: &[(&str, &str)] = &[
    ("english", "en"),
    ("spanish", "es"),
    ("french", "fr"),
    ("german", "de"),
    ("italian", "it"),
    ("portuguese", "pt"),
    ("russian", "ru"),
    ("arabic", "ar"),
    ("hindi", "hi"),
    ("chinese", "zh-CN"),
    ("chinese simplified", "zh-CN"),
    ("chinese (simplified)", "zh-CN"),
    ("simplified chinese", "zh-CN"),
    ("chinese traditional", "zh-TW"),
    ("chinese (traditional)", "zh-TW"),
    ("traditional chinese", "zh-TW"),
    ("japanese", "ja"),
    ("korean", "ko"),
    ("turkish", "tr"),
    ("vietnamese", "vi"),
    ("auto", "auto"),
];

/// `google_free_translate.GOOGLE_TRANSLATE_CODE_ALIASES`.
const GOOGLE_TRANSLATE_CODE_ALIASES: &[(&str, &str)] = &[
    ("zh", "zh-CN"),
    ("zh-cn", "zh-CN"),
    ("zh-hans", "zh-CN"),
    ("zh-tw", "zh-TW"),
    ("zh-hant", "zh-TW"),
];

/// Port of `google_free_translate.google_translate_language_code(language, default)`: GUI
/// display names ("Chinese (Simplified)") or language codes ("zh_tw") to a Google code.
pub fn google_translate_language_code(language: &str, default: &str) -> String {
    let value = language.trim();
    if value.is_empty() {
        return default.to_string();
    }
    let normalized = value
        .to_lowercase()
        .replace('_', "-")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let normalized_name = normalized
        .replace('（', "(")
        .replace('）', ")")
        .replace('-', " ");
    if let Some((_, code)) = GOOGLE_TRANSLATE_LANGUAGE_CODES
        .iter()
        .find(|(name, _)| *name == normalized_name)
    {
        return (*code).to_string();
    }
    let normalized_code = normalized.replace(' ', "-");
    if let Some((_, code)) = GOOGLE_TRANSLATE_CODE_ALIASES
        .iter()
        .find(|(alias, _)| *alias == normalized_code)
    {
        return (*code).to_string();
    }
    let chars: Vec<char> = normalized_code.chars().collect();
    if (2..=3).contains(&chars.len()) && chars.iter().all(|c| c.is_alphabetic()) {
        return normalized_code;
    }
    if chars.len() == 5 && chars[2] == '-' {
        let lang: String = chars[..2].iter().collect();
        let region: String = chars[3..].iter().collect();
        if lang.chars().all(char::is_alphabetic) && region.chars().all(char::is_alphabetic) {
            return format!("{lang}-{}", region.to_uppercase());
        }
    }
    default.to_string()
}

/// Google code for a language name or code, English when it is not recognised.
pub fn google_language_code(language: &str) -> String {
    google_translate_language_code(language, "en")
}

/// The language Google Translate Free translates into: PySide6 reads the GUI's output language
/// (`OUTPUT_LANGUAGE`), then the glossary target language (`GLOSSARY_TARGET_LANGUAGE`), then
/// English (`unified_api_client._send_google_translate_free`).
pub fn free_output_language(req: &CompletionRequest) -> String {
    let output = req.setting("output_language", "OUTPUT_LANGUAGE", "");
    if !output.is_empty() {
        return output;
    }
    req.setting("glossary_target_language", "GLOSSARY_TARGET_LANGUAGE", "English")
}

/// The paid Google Cloud Translate target: `_send_google_translate` looks the lower-cased
/// `OUTPUT_LANGUAGE` up in its own `google_lang_map`, English when it is not there.
pub fn cloud_translate_target(req: &CompletionRequest) -> &'static str {
    let name = req.setting("output_language", "OUTPUT_LANGUAGE", "English").to_lowercase();
    match name.as_str() {
        "english" => "en",
        "spanish" => "es",
        "french" => "fr",
        "german" => "de",
        "italian" => "it",
        "portuguese" => "pt",
        "russian" => "ru",
        "arabic" => "ar",
        "hindi" => "hi",
        "chinese (simplified)" | "chinese" => "zh-CN",
        "chinese (traditional)" => "zh-TW",
        "japanese" => "ja",
        "korean" => "ko",
        "turkish" => "tr",
        "vietnamese" => "vi",
        _ => "en",
    }
}

/// `_send_google_translate`'s inline `fix_google_translate_html` (Glossarion has no
/// `translate_output_fix` module, so this fallback is what always runs): when Google put the
/// whole chapter into one header tag, split "Number. Title Name was ..." into the header and
/// `<p>` paragraphs.
pub fn fix_google_translate_html(html_content: &str) -> String {
    if html_content.is_empty() {
        return html_content.to_string();
    }
    let stripped = html_content.trim();
    // `^<(h[1-6])>(.*?)</\1>$` over the stripped text.
    let bytes = stripped.as_bytes();
    let single_header = bytes.len() >= 9
        && bytes[0] == b'<'
        && bytes[1] == b'h'
        && (b'1'..=b'6').contains(&bytes[2])
        && bytes[3] == b'>'
        && stripped.ends_with(&format!("</h{}>", bytes[2] as char));
    if single_header {
        let tag = &stripped[1..3];
        let content = stripped[4..stripped.len() - 5].trim();
        static CHAPTER: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
        let chapter = CHAPTER.get_or_init(|| {
            regex::Regex::new(
                r"(?s)^(\d+\.\s+[^A-Z]*[A-Z][^A-Z]*?)\s+([A-Z][a-z]+\s+(?:was|were|had|did|is|are)\s+.*)$",
            )
            .unwrap()
        });
        if let Some(caps) = chapter.captures(content) {
            let title = caps[1].trim();
            let body = caps[2].trim();
            static PARAGRAPHS: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
            let split = PARAGRAPHS.get_or_init(|| regex::Regex::new(r"\n\s*\n").unwrap());
            let formatted: Vec<String> = split
                .split(body)
                .filter(|p| !p.trim().is_empty())
                .map(|p| format!("<p>{}</p>", p.trim()))
                .collect();
            return format!("<{tag}>{title}</{tag}>\n\n{}", formatted.join("\n\n"));
        }
    }
    html_content.to_string()
}

/// `re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)`: split at whitespace between a sentence end and
/// a capital letter.
fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_whitespace() && i > 0 && matches!(chars[i - 1], '.' | '!' | '?') {
            let mut j = i;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && chars[j].is_ascii_uppercase() {
                out.push(std::mem::take(&mut current));
                i = j;
                continue;
            }
        }
        current.push(chars[i]);
        i += 1;
    }
    out.push(current);
    out
}

/// `_send_google_translate`'s Markdown repair for `format_='text'` results: Google drops the
/// line breaks of a Markdown chapter, so "#6. Title Name was ..." becomes the header line, a
/// blank line and one paragraph per sentence.
pub fn fix_google_translate_markdown(translated: &str) -> String {
    static MARKDOWN: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    static TITLE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let markdown =
        MARKDOWN.get_or_init(|| regex::Regex::new(r"(?s)^(#{1,6}[^\n]*?)([A-Z][^#]+)$").unwrap());
    let title = TITLE.get_or_init(|| {
        regex::Regex::new(r"(?s)^(.*?)([A-Z][a-z]+\s+(?:was|were|had|did|is|are)\s+.*)$").unwrap()
    });
    let Some(caps) = markdown.captures(translated.trim()) else {
        return translated.to_string();
    };
    let header_part = caps[1].trim();
    let content_part = caps[2].trim();
    if let Some(tc) = title.captures(content_part) {
        let title_end = tc[1].trim();
        let content_start = tc[2].trim();
        let formatted = split_sentences(content_start).join("\n\n");
        return format!("{header_part} {title_end}\n\n{formatted}");
    }
    let words: Vec<&str> = content_part.split_whitespace().collect();
    if words.len() > 3 {
        for i in 2..std::cmp::min(6, words.len() - 2) {
            if words[i].chars().next().is_some_and(char::is_uppercase) {
                let title_words = words[..i].join(" ");
                let content_words = words[i..].join(" ");
                let formatted = split_sentences(&content_words).join("\n\n");
                return format!("{header_part} {title_words}\n\n{formatted}");
            }
        }
    }
    translated.to_string()
}

pub(crate) fn first_user_message(messages: &[ChatMessage]) -> Option<&str> {
    messages
        .iter()
        .find(|message| message.role.eq_ignore_ascii_case("user"))
        .map(|message| message.content.as_str())
}

fn extract_translation(data: &Value) -> String {
    data.get(0)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|part| part.get(0).and_then(Value::as_str))
        .collect()
}

/// The free Google Translate endpoint (`translate_a/single`, `client=gtx`).
pub const GOOGLE_TRANSLATE_FREE_URL: &str = "https://translate.googleapis.com/translate_a/single";

/// Translate `text` with the free Google Translate endpoint (what deep_translator's
/// `GoogleTranslator` calls). `source` and `target` are language names or codes; "auto" detects
/// the source language. Used by the QA Scanner's silent truncation check.
pub async fn translate_text(client: &Client, text: &str, source: &str, target: &str) -> Result<String> {
    let sl = if source.trim().is_empty() || source.trim().eq_ignore_ascii_case("auto") {
        "auto".to_string()
    } else {
        google_language_code(source)
    };
    let tl = google_language_code(target);
    let response = client
        .get(GOOGLE_TRANSLATE_FREE_URL)
        .timeout(Duration::from_secs(30))
        .query(&[("client", "gtx"), ("sl", sl.as_str()), ("tl", tl.as_str()), ("dt", "t"), ("q", text)])
        .send()
        .await?;
    let status = response.status();
    let body = response.text().await?;
    if !status.is_success() {
        return Err(anyhow!("Google Translate request failed ({status}): {body}"));
    }
    let data: Value = serde_json::from_str(&body)
        .map_err(|error| anyhow!("Google Translate returned invalid JSON: {error}"))?;
    Ok(extract_translation(&data))
}

impl GoogleTranslateFreeAdapter {
    async fn complete_inner(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        let Some(text) = first_user_message(&req.messages) else {
            return Ok(CompletionResponse {
                model: req.model,
                finish_reason: Some("complete".into()),
                ..Default::default()
            });
        };
        if text.is_empty() {
            return Ok(CompletionResponse {
                model: req.model,
                finish_reason: Some("complete".into()),
                ..Default::default()
            });
        }

        // PySide6 takes the target from the output language setting, never from the prompt, and
        // names the source when the first 100 characters are Korean, Japanese or Chinese.
        let target = google_language_code(&free_output_language(&req));
        let source = crate::adapter_apis::detect_source_script(text)
            .map(|code| google_translate_language_code(code, code))
            .unwrap_or_else(|| "auto".to_string());
        let endpoint = req
            .base_url_override
            .as_deref()
            .filter(|url| !url.trim().is_empty())
            .unwrap_or(&self.manifest.base_url);
        let t0 = Instant::now();
        let response = self
            .client
            .get(endpoint)
            .timeout(Duration::from_secs(
                req.read_timeout_secs.unwrap_or(30).clamp(10, 120),
            ))
            .query(&[
                ("client", "gtx"),
                ("sl", source.as_str()),
                ("tl", target.as_str()),
                ("dt", "t"),
                ("q", text),
            ])
            .send()
            .await?;
        let header_wait = t0.elapsed().as_secs_f64();
        let status = response.status();
        if let Some(cb) = on_delta.as_ref() {
            cb(StreamDelta::Status(format!(
                "🌐 HTTP Request: GET {endpoint} \"HTTP/1.1 {} {}\" ({header_wait:.1}s, tl={target})",
                status.as_u16(),
                status.canonical_reason().unwrap_or("")
            )));
        }
        let body = response.text().await?;
        if !status.is_success() {
            return Err(anyhow!(
                "Google Translate Free request failed ({status}): {body}"
            ));
        }
        let data: Value = serde_json::from_str(&body)
            .map_err(|error| anyhow!("Google Translate Free returned invalid JSON: {error}"))?;
        let translated = extract_translation(&data);
        if translated.is_empty() {
            return Err(anyhow!("Google Translate Free returned no translated text"));
        }
        Ok(CompletionResponse {
            text: translated,
            raw_text: body,
            model: req.model,
            finish_reason: Some("complete".into()),
            ttft_ms: Some(t0.elapsed().as_millis() as u64),
            was_streamed: false,
            ..Default::default()
        })
    }
}

#[async_trait]
impl ModelProvider for GoogleTranslateFreeAdapter {
    async fn complete(&self, req: CompletionRequest) -> Result<CompletionResponse> {
        self.complete_inner(req, None).await
    }

    async fn complete_stream(
        &self,
        req: CompletionRequest,
        on_delta: Option<StreamCallback>,
    ) -> Result<CompletionResponse> {
        self.complete_inner(req, on_delta).await
    }

    async fn list_models(
        &self,
        _api_key: &str,
        _base_url_override: Option<&str>,
    ) -> Result<Vec<ModelEntry>> {
        Ok(self
            .manifest
            .default_models
            .iter()
            .map(|id| ModelEntry {
                id: id.clone(),
                provider: self.manifest.id.clone(),
                polled: false,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_language_is_taken_from_translation_prompt() {
        assert_eq!(
            target_language("Translate faithfully into natural Spanish while preserving HTML."),
            "Spanish"
        );
        assert_eq!(
            google_language_code(target_language("Translate into Japanese.")),
            "ja"
        );
        assert_eq!(google_language_code("zh-tw"), "zh-TW");
        assert_eq!(google_language_code("unknown language"), "en");
    }

    fn req_with(settings: &[(&str, &str)]) -> CompletionRequest {
        let mut req = CompletionRequest::default();
        for (k, v) in settings {
            req.provider_settings.insert(k.to_string(), v.to_string());
        }
        req
    }

    #[test]
    fn language_codes_follow_google_translate_language_code() {
        assert_eq!(google_translate_language_code("Chinese (Simplified)", "en"), "zh-CN");
        // No space before the parenthesis, so no table name matches (Python answers "en" too).
        assert_eq!(google_translate_language_code("Chinese（Traditional）", "en"), "en");
        assert_eq!(google_translate_language_code("Chinese (Traditional)", "en"), "zh-TW");
        assert_eq!(google_translate_language_code("zh_hant", "en"), "zh-TW");
        assert_eq!(google_translate_language_code("Vietnamese", "en"), "vi");
        assert_eq!(google_translate_language_code("pt_br", "en"), "pt-BR");
        assert_eq!(google_translate_language_code("  ", "en"), "en");
        assert_eq!(google_translate_language_code("Klingon", "xx"), "xx");
        assert_eq!(google_translate_language_code("zh", "zh"), "zh-CN");
    }

    #[test]
    fn free_target_comes_from_the_output_language_setting() {
        let req = req_with(&[("output_language", "Korean")]);
        assert_eq!(google_language_code(&free_output_language(&req)), "ko");
        let req = req_with(&[("glossary_target_language", "French")]);
        assert_eq!(google_language_code(&free_output_language(&req)), "fr");
        let mut req = req_with(&[("output_language", "Spanish")]);
        req.system_prompt = "Translate into Japanese.".into();
        assert_eq!(google_language_code(&free_output_language(&req)), "es");
        assert_eq!(cloud_translate_target(&req_with(&[("output_language", "Chinese (Traditional)")])), "zh-TW");
        assert_eq!(cloud_translate_target(&req_with(&[("output_language", "Danish")])), "en");
    }

    #[test]
    fn fixes_a_chapter_wrapped_in_one_header() {
        let html = "<h1>6. The duel Kim was tired.\n\nHe slept.</h1>";
        assert_eq!(
            fix_google_translate_html(html),
            "<h1>6. The duel</h1>\n\n<p>Kim was tired.</p>\n\n<p>He slept.</p>"
        );
        // Python's pattern allows one capital in the title: two leave the text as it is.
        let two_capitals = "<h1>6. The Duel Kim was tired.\n\nHe slept.</h1>";
        assert_eq!(fix_google_translate_html(two_capitals), two_capitals);
        let untouched = "<h1>Title</h1><p>Body</p>";
        assert_eq!(fix_google_translate_html(untouched), untouched);
        assert_eq!(fix_google_translate_html("<h2>No match here</h2>"), "<h2>No match here</h2>");
    }

    #[test]
    fn fixes_markdown_that_lost_its_line_breaks() {
        assert_eq!(
            fix_google_translate_markdown("#6. The duel Kim was tired. He slept."),
            "#6. The duel\n\nKim was tired.\n\nHe slept."
        );
        assert_eq!(fix_google_translate_markdown("plain text"), "plain text");
        assert_eq!(split_sentences("A. B! c d? E"), vec!["A.", "B! c d?", "E"]);
    }

    #[test]
    fn only_first_user_message_is_translated() {
        let messages = vec![
            ChatMessage {
                role: "system".into(),
                content: "ignore".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "first".into(),
            },
            ChatMessage {
                role: "user".into(),
                content: "second".into(),
            },
        ];
        assert_eq!(first_user_message(&messages), Some("first"));
    }

    #[test]
    fn joins_google_translation_segments() {
        let data = serde_json::json!([[["Hello", "Hola", null, null], [" world", " mundo"]]]);
        assert_eq!(extract_translation(&data), "Hello world");
    }
}
