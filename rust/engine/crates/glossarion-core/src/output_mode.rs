//! The Output mode and the flags that follow it (PySide6 `settings_rules.output_mode_flags`,
//! `run_env.RunEnvMixin._get_output_mode` / `_get_allowed_image_output_mode` /
//! `_get_allowed_video_output_mode`).
//!
//! Selecting a mode sets `enable_image_output_mode`, `enable_video_output_mode`,
//! `enable_audio_output_mode`, `enable_refinement_output_mode` and `enable_image_translation`
//! with it, as PySide6's `apply_output_mode` does. A run reads the flags the way PySide6's run
//! environment exports them (`ENABLE_IMAGE_OUTPUT_MODE` ...).

use crate::config::ConfigStore;
use serde_json::{Map, Value};

pub const MODES: [&str; 6] = ["text", "vision", "image", "video", "audio", "refinement"];

/// `normalize_output_mode`: lower case, `refine` = `refinement`, anything else = `text`.
pub fn normalize_output_mode(mode: &str) -> String {
    let m = mode.trim().to_ascii_lowercase();
    let m = if m == "refine" { "refinement".to_string() } else { m };
    if MODES.contains(&m.as_str()) {
        m
    } else {
        "text".into()
    }
}

/// The settings selecting `mode` writes (`output_mode_flags(mode).config_values`).
pub fn mode_flag_values(mode: &str) -> [(&'static str, Value); 6] {
    let mode = normalize_output_mode(mode);
    let m = mode.as_str();
    [
        ("enable_image_output_mode", Value::Bool(m == "image")),
        ("enable_video_output_mode", Value::Bool(m == "video")),
        ("enable_audio_output_mode", Value::Bool(m == "audio")),
        ("enable_refinement_output_mode", Value::Bool(m == "refinement")),
        ("enable_image_translation", Value::Bool(matches!(m, "vision" | "image" | "video"))),
        ("output_mode", Value::String(mode.clone())),
    ]
}

/// A settings update that sets `output_mode` also sets the flags that follow it (unless the same
/// update sets them itself).
pub fn mirror_output_mode(updates: &Map<String, Value>, expanded: &mut Map<String, Value>) {
    let Some(mode) = updates.get("output_mode").and_then(|v| v.as_str()) else {
        return;
    };
    for (key, value) in mode_flag_values(mode) {
        if key == "output_mode" || updates.contains_key(key) {
            continue;
        }
        expanded.insert(key.to_string(), value);
    }
}

/// The output mode a run uses (`_get_output_mode`): `output_mode`, where a `vision` value with one
/// of the older output flags still on means that flag's mode.
pub fn current_output_mode(cfg: &ConfigStore) -> String {
    let mode = normalize_output_mode(&cfg.get_str("output_mode").unwrap_or_else(|| "text".into()));
    if mode == "vision" {
        for (key, flag_mode) in [
            ("enable_image_output_mode", "image"),
            ("enable_video_output_mode", "video"),
            ("enable_audio_output_mode", "audio"),
            ("enable_refinement_output_mode", "refinement"),
        ] {
            if cfg.get_bool_any(&[key], false) {
                return flag_mode.into();
            }
        }
    }
    mode
}

/// `ENABLE_IMAGE_OUTPUT_MODE` (`_get_allowed_image_output_mode`): the image flag, never with the
/// video flag, and only with image translation on.
pub fn image_output_enabled(cfg: &ConfigStore) -> bool {
    !cfg.get_bool_any(&["enable_video_output_mode"], false)
        && cfg.get_bool_any(&["enable_image_output_mode"], false)
        && cfg.get_bool_any(&["enable_image_translation"], false)
}

/// `ENABLE_VIDEO_OUTPUT_MODE` (`_get_allowed_video_output_mode`): the video flag, never with the
/// image flag.
pub fn video_output_enabled(cfg: &ConfigStore) -> bool {
    !cfg.get_bool_any(&["enable_image_output_mode"], false)
        && cfg.get_bool_any(&["enable_video_output_mode"], false)
}

/// `NANOGPT_VIDEO_DURATION`: the Video duration setting with an `s` (`run_env`: `f"{value}s"`).
pub fn video_duration(cfg: &ConfigStore) -> String {
    let raw = cfg
        .get("nanogpt_video_duration")
        .ok()
        .flatten()
        .map(|v| match v {
            Value::String(s) => s.trim().to_string(),
            Value::Number(n) => n.to_string(),
            _ => String::new(),
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "60".into());
    if raw.to_ascii_lowercase().ends_with('s') {
        raw
    } else {
        format!("{raw}s")
    }
}

/// `NANOGPT_VIDEO_RESOLUTION`: the Video resolution setting (default 720p).
pub fn video_resolution(cfg: &ConfigStore) -> String {
    cfg.get_str("nanogpt_video_resolution")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "720p".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn modes_normalize_like_pyside6() {
        assert_eq!(normalize_output_mode("Refine"), "refinement");
        assert_eq!(normalize_output_mode(" IMAGE "), "image");
        assert_eq!(normalize_output_mode("bogus"), "text");
    }

    #[test]
    fn selecting_a_mode_sets_its_flags() {
        let updates = json!({ "output_mode": "video" });
        let updates = updates.as_object().unwrap();
        let mut expanded = updates.clone();
        mirror_output_mode(updates, &mut expanded);
        assert_eq!(expanded["enable_video_output_mode"], json!(true));
        assert_eq!(expanded["enable_image_output_mode"], json!(false));
        assert_eq!(expanded["enable_audio_output_mode"], json!(false));
        assert_eq!(expanded["enable_refinement_output_mode"], json!(false));
        assert_eq!(expanded["enable_image_translation"], json!(true));

        let text = json!({ "output_mode": "audio", "enable_image_translation": true });
        let text = text.as_object().unwrap();
        let mut expanded = text.clone();
        mirror_output_mode(text, &mut expanded);
        assert_eq!(expanded["enable_audio_output_mode"], json!(true));
        // a flag the same update sets is left alone
        assert_eq!(expanded["enable_image_translation"], json!(true));
    }

    #[test]
    fn flags_read_like_the_run_environment() {
        let db = crate::db::Db::open_in_memory().unwrap();
        let cfg = ConfigStore::new(db);
        cfg.patch(json!({ "output_mode": "image" }).as_object().unwrap()).unwrap();
        assert_eq!(current_output_mode(&cfg), "image");
        assert!(image_output_enabled(&cfg));
        assert!(!video_output_enabled(&cfg));
        // image output needs image translation on
        cfg.patch(json!({ "enable_image_translation": false }).as_object().unwrap()).unwrap();
        assert!(!image_output_enabled(&cfg));
        // an older config: Vision with the refinement flag on runs refinement
        cfg.patch(json!({ "output_mode": "vision", "enable_refinement_output_mode": true }).as_object().unwrap())
            .unwrap();
        assert_eq!(current_output_mode(&cfg), "refinement");
        // a stale flag does not change the Text mode
        cfg.patch(json!({ "output_mode": "text", "enable_refinement_output_mode": true }).as_object().unwrap())
            .unwrap();
        assert_eq!(current_output_mode(&cfg), "text");
        cfg.patch(json!({ "nanogpt_video_duration": "15" }).as_object().unwrap()).unwrap();
        assert_eq!(video_duration(&cfg), "15s");
        assert_eq!(video_resolution(&cfg), "720p");
    }
}
