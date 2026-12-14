//! AI-assisted QA checks: the AI truncation detection prompt builder and verdict parser
//! (port of `run_ai_truncation_check` in `src/scan_html_folder.py`).
//!
//! The prompt text is never hard-coded here: the system prompt is the user's
//! `qa_scanner_settings.ai_truncation_prompt`, whose default is the Python text kept in the
//! settings taxonomy (`taxonomy_default`).

use serde_json::Value;

use crate::split_paragraphs;

/// Look up the default value of a setting in the embedded settings taxonomy.
pub fn taxonomy_default(key: &str) -> Option<Value> {
    fn find(v: &Value, key: &str) -> Option<Value> {
        match v {
            Value::Object(m) => {
                if m.get("key").and_then(|k| k.as_str()) == Some(key) {
                    if let Some(d) = m.get("default") {
                        return Some(d.clone());
                    }
                }
                m.values().find_map(|c| find(c, key))
            }
            Value::Array(a) => a.iter().find_map(|c| find(c, key)),
            _ => None,
        }
    }
    let tax: Value = serde_json::from_str(glossarion_core::taxonomy::TAXONOMY_JSON).ok()?;
    find(&tax, key)
}
/// The trailing paragraphs of a chapter, at least `target` characters (a soft floor; the
/// paragraph that crosses it is kept whole). A single huge paragraph keeps only its last
/// `target` characters.
pub fn tail_text(paras: &[String], target: usize) -> String {
    let mut tail: Vec<&String> = Vec::new();
    let mut len = 0usize;
    for p in paras.iter().rev() {
        tail.insert(0, p);
        len += p.chars().count() + 1;
        if len >= target {
            break;
        }
    }
    let text = tail.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("\n");
    let n = text.chars().count();
    if tail.len() == 1 && n > target * 3 {
        let cut = n - target;
        let chars: Vec<char> = text.chars().collect();
        let space = chars[cut..].iter().position(|c| *c == ' ').map(|p| p + cut);
        return match space {
            Some(s) if s + 50 < n => format!("...{}", chars[s..].iter().collect::<String>()),
            _ => format!("...{}", chars[cut..].iter().collect::<String>()),
        };
    }
    text
}

/// What to do for one chapter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TruncationPrep {
    /// No usable text on one side: nothing to ask.
    Skip,
    /// The translated tail is empty: flagged without asking the model.
    FlaggedEmpty,
    /// Ask the model. `system` is empty when the role is `user` (the prompt is folded into
    /// `user`).
    Ask { system: String, user: String },
}

/// Build the AI truncation request for a chapter. `system_prompt` is the setting text (the
/// taxonomy default when the user left it empty); `role_user` is `ai_truncation_prompt_role == "user"`.
pub fn prepare_truncation(
    source_html: &str,
    translated_html: &str,
    system_prompt: &str,
    tail_chars: usize,
    role_user: bool,
) -> TruncationPrep {
    let src = split_paragraphs(source_html);
    let tr = split_paragraphs(translated_html);
    if src.is_empty() || tr.is_empty() {
        return TruncationPrep::Skip;
    }
    let src_tail = tail_text(&src, tail_chars);
    let tr_tail = tail_text(&tr, tail_chars);
    if tr_tail.trim().is_empty() {
        return TruncationPrep::FlaggedEmpty;
    }
    // Data framing copied from the Python request.
    let user = format!(
        "=== SOURCE TEXT (last portion) ===\n{src_tail}\n\n=== TRANSLATED TEXT (last portion) ===\n{tr_tail}\n\nDoes the translated text appear to be truncated (missing content from the end of the source)? Answer YES or NO only."
    );
    let system = system_prompt.trim().to_string();
    if role_user {
        TruncationPrep::Ask { system: String::new(), user: format!("{system}\n\n{user}") }
    } else {
        TruncationPrep::Ask { system, user }
    }
}

/// `YES` (optionally followed by anything) means truncated.
pub fn is_truncation_yes(answer: &str) -> bool {
    answer.trim().to_uppercase().trim_end_matches('.').trim().starts_with("YES")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taxonomy_holds_the_python_truncation_prompt() {
        let p = taxonomy_default("qa_scanner_settings.ai_truncation_prompt")
            .and_then(|v| v.as_str().map(String::from))
            .unwrap_or_default();
        assert!(p.starts_with("You are a strict translation quality analyst."));
        assert!(taxonomy_default("qa_scanner_settings.ai_image_review_prompt").is_some());
        assert!(taxonomy_default("no.such.key").is_none());
    }

    #[test]
    fn builds_system_or_folded_user_prompt() {
        let src = "<p>One.</p><p>Two.</p><p>The end of the story.</p>";
        let tr = "<p>One.</p><p>Two.</p>";
        match prepare_truncation(src, tr, "SYS", 400, false) {
            TruncationPrep::Ask { system, user } => {
                assert_eq!(system, "SYS");
                assert!(user.contains("The end of the story."));
                assert!(user.contains("=== TRANSLATED TEXT (last portion) ==="));
            }
            other => panic!("unexpected {other:?}"),
        }
        match prepare_truncation(src, tr, "SYS", 400, true) {
            TruncationPrep::Ask { system, user } => {
                assert!(system.is_empty());
                assert!(user.starts_with("SYS\n\n"));
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(prepare_truncation("", tr, "SYS", 400, false), TruncationPrep::Skip);
    }

    #[test]
    fn parses_yes_no_verdicts() {
        assert!(is_truncation_yes("YES"));
        assert!(is_truncation_yes(" yes. "));
        assert!(is_truncation_yes("Yes, it is cut off"));
        assert!(!is_truncation_yes("NO"));
        assert!(!is_truncation_yes(""));
    }

    #[test]
    fn tail_is_a_soft_floor_and_trims_huge_single_paragraphs() {
        let paras: Vec<String> = vec!["a".repeat(300), "b".repeat(300)];
        assert_eq!(tail_text(&paras, 400).chars().count(), 601);
        let big = vec![format!("{} end", "word ".repeat(500))];
        let t = tail_text(&big, 100);
        assert!(t.starts_with("..."));
        assert!(t.chars().count() < 200);
    }
}
