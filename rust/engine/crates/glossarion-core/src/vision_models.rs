//! Which models can't read pictures: the Vision OCR pool refuses them. Port of `subtitle_ocr.vision_refusal`;
//! `tests/fixtures/subtitle_ocr_cases.json` checks both.

use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;

/// The pool that takes vision models only.
pub const VISION_POOL: &str = "vision_ocr";

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("a valid pattern"))
}

/// Why this model can't be in Vision OCR Keys; "" when it can. A model that isn't known here is allowed: its service
/// answers for itself.
pub fn vision_refusal(model: &str) -> String {
    static VISION: OnceLock<Regex> = OnceLock::new();
    static TEXT_ONLY: OnceLock<Regex> = OnceLock::new();
    let name = model.trim();
    if name.is_empty() {
        return String::new();
    }
    let lower = name.to_lowercase();
    let last = lower.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let vision = r"vision|(?:^|[^a-z])vl|vl(?:[^a-z]|$)|\dv(?:[^a-z]|$)|llava|ocr|pixtral|omni|multimodal|janus|moondream";
    let text_only = concat!(
        r"^(?:(?:open-?)?(?:mixtral|mistral-7b|mistral-nemo|codestral|devstral)|deepseek|gpt-3|gpt-oss",
        r"|gpt-4(?:-32k|-0314|-0613)?$|o1-(?:mini|preview)|o3-mini|davinci|babbage|claude-(?:2|instant)",
        r"|(?:meta-)?llama-?(?:2|3(?:[.-][123])?)(?:[^\d.]|$)|qwen-?(?:1\.5|2|2\.5|3)(?:[^\d.]|$)|qwq|codeqwen",
        r"|gemma-?(?:2|7b|2b|:|$)|gemma-?3[:-](?:270m|1b)|codegemma|codellama|phi-?[1-4]|glm-[45]|chatglm",
        r"|kimi-k2(?:[^.\d]|$)|minimax-(?:m|text)|command|c4ai|aya|granite|sakura|nllb|madlad|yi-|vicuna|tinyllama|falcon",
        r"|grok-(?:3|code)|grok-2)|whisper|voxtral|transcribe|(?:^|-)tts|embed|rerank|^dall-e|^deepl|google-translate",
    );
    if rx(&VISION, vision).is_match(last) || !rx(&TEXT_ONLY, text_only).is_match(last) {
        return String::new();
    }
    format!(
        "{name} can't read pictures. Vision OCR Keys takes vision models only, for example gemini-2.5-flash, gpt-4o or \
         ollamapull/qwen2.5vl."
    )
}

/// The entries of a pool a run uses: vision models, and with `model` only the entries of that one.
pub fn vision_entries(keys: &[Value], model: &str) -> Vec<Value> {
    let name = |key: &Value| key["model"].as_str().unwrap_or("").trim().to_string();
    keys.iter()
        .filter(|key| key.is_object() && vision_refusal(&name(key)).is_empty() && (model.is_empty() || name(key) == model))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_refused_models_match_python() {
        let cases: Value = serde_json::from_str(include_str!("../../../../../tests/fixtures/subtitle_ocr_cases.json")).unwrap();
        let words = |key: &str| cases[key].as_array().unwrap().iter().map(|m| m.as_str().unwrap()).collect::<Vec<_>>();
        for model in words("vision") {
            assert_eq!(vision_refusal(model), "", "{model}");
        }
        for model in words("not_vision") {
            assert_ne!(vision_refusal(model), "", "{model}");
        }
        for case in cases["refusal"].as_array().unwrap() {
            assert_eq!(vision_refusal(case[0].as_str().unwrap()), case[1]);
        }
        for case in cases["vision_entries"].as_array().unwrap() {
            assert_eq!(Value::Array(vision_entries(case[0].as_array().map(Vec::as_slice).unwrap_or_default(), case[1].as_str().unwrap())), case[2]);
        }
    }
}
