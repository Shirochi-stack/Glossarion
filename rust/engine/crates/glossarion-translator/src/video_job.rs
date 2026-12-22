//! Video and audio inputs of a translation run: their subtitles (or their speech, transcribed) are translated into
//! every wanted language by normal subtitle runs, then added to a copy of the file or written beside each other.
//! Port of `src/video_subtitle_job.py` and `src/subtitle_settings.py`; `tests/fixtures/video_job_cases.json` checks
//! both.
//!
//! * **The run.** `JobEngine::submit_translation_with_options` sends every video and audio book here, whatever the
//!   output mode says. [`JobEngine::prepare_videos`] asks the two questions once and gets each file's source subtitle,
//!   [`JobEngine::run_video_book`] runs the subtitle pipeline once per language and then [`write_output`].
//! * **Languages.** Each output language is a book of its own (`db::LANGUAGE_BOOK_MARK`), so its batches resume, are
//!   checked and are retranslated like any subtitle's. The names' glossary is the video's; all languages share it.
//! * **Folders.** `<out>/<name>/source/<name>.srt` (what is translated), `<out>/<name>/<lang>/` (that language's
//!   workspace, with its result before the style and the output format are applied), `<out>/<name>/<name>.<lang>.srt`
//!   (or `.ass` / `.vtt`) and `<out>/<name>/<name>.translated.mkv`.
//! * **Picture subtitles** (PGS, VobSub, DVB) are taken out as pictures into `<out>/<name>/source/pictures/` and read
//!   one by one (`subtitle_ocr.rs`) into that same source subtitle.
//! * **video_job.json** beside them records the source, each transcription part, each picture, each language and the
//!   output. A run continues from it, and the Progress Manager shows it. The Python apps read and write the same file.

use crate::events::EventBus;
use crate::runner::{atomic_write, AnswerSlot, JobEngine, JobInfo, JobProgress, PipelineOptions};
use crate::subtitle_ocr::{self, OcrSettings, VisionReader};
use crate::subtitle_style;
use crate::transcription::{self, AudioRequest, Cue, Transcriber};
use crate::video_media::{self, language_code, FfmpegTools, MediaInfo, MuxTrack, Stream, SubtitleSource};
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use futures::future::BoxFuture;
use futures::StreamExt;
use glossarion_core::book_formats;
use glossarion_core::config::ConfigStore;
use glossarion_core::db::{language_book_parts, BookRecord, LANGUAGE_BOOK_MARK};
use glossarion_core::glossary::NewGlossaryTerm;
use glossarion_core::progress::ChapterProgress;
use glossarion_providers::local_models::{SttStop, STT_BACKEND_KEY};
use regex::Regex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

pub const RECORD_NAME: &str = "video_job.json";
pub const SOURCE_FOLDER: &str = "source";
const PICTURES_FOLDER: &str = "pictures";

const NO_RECORD: &str = "This video has not been translated yet.";
const NO_LANGUAGE_DONE: &str = "No language is finished yet.";
const CLOSED: &str = "⏹️ Translation not started: the video questions were closed.";
const STOPPED: &str = "⏹️ Stopped. The next run continues from here.";

/// `source.state` and what the Progress manager calls it.
const SOURCE_STATES: &[(&str, &str)] = &[
    ("copied", "Copied"),
    ("extracted", "Taken from the file"),
    ("transcribed", "Transcribed"),
    ("read", "Read with OCR"),
    ("pending", "Pending"),
    ("failed", "Failed"),
];
const STATUS_LABELS: &[(&str, &str)] = &[
    ("pending", "Pending"),
    ("in progress", "In progress"),
    ("done", "Done"),
    ("failed", "Failed"),
    ("muxed", "Video written"),
    ("files written", "Files written"),
];

fn label_of(table: &[(&str, &str)], key: &str) -> String {
    table.iter().find(|(k, _)| *k == key).map(|(_, l)| l.to_string()).unwrap_or_else(|| key.to_string())
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

fn stem_of(path: &Path) -> String {
    path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The extension in lower case with its dot.
fn extension_of(path: &Path) -> String {
    path.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase())).unwrap_or_default()
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

fn rows<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

/// A video or audio file, by its extension.
pub fn is_media(path: &Path) -> bool {
    let extension = extension_of(path);
    video_media::VIDEO_EXTENSIONS.iter().chain(video_media::AUDIO_EXTENSIONS).any(|e| *e == extension)
}

/// A book of one video or audio file (an old book of several pictures and videos is still the image job's).
pub fn is_video_book(book: &BookRecord, chapters: usize) -> bool {
    language_book_parts(&book.id).is_none() && chapters <= 1 && is_media(Path::new(&book.source_path))
}

/// The library row of a video: its one "chapter".
pub fn import_row(book_id: &str, path: &Path) -> ChapterProgress {
    row(book_id, 0, stem_of(path), name_of(path), path.to_string_lossy().into_owned(), String::new())
}

fn row(book_id: &str, index: usize, title: String, subtitle: String, source: String, output: String) -> ChapterProgress {
    ChapterProgress {
        book_id: book_id.to_string(),
        key: (index + 1).to_string(),
        spine_index: index as i64,
        title,
        subtitle,
        source_href: source,
        output_file: output,
        status: "pending".into(),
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

// ---------------------------------------------------------------------------------------------
// Settings and the two questions
// ---------------------------------------------------------------------------------------------

pub const SOURCES: &[(&str, &str)] =
    &[("ask", "Ask me"), ("existing", "Use the video's subtitles"), ("transcribe", "Transcribe the audio")];
pub const OUTPUT_MODES: &[(&str, &str)] =
    &[("mux", "Video with translated subtitles added (no re-encode)"), ("files", "Subtitle files only")];
pub const CONTAINERS: &[(&str, &str)] = &[("same", "Same as input"), ("mkv", "MKV")];

const STYLE_MODE_KEY: &str = "video_subtitle_style_mode";
const STYLE_KEY: &str = "video_subtitle_style";
const OVERRIDE_KEY: &str = "video_subtitle_override_styles";
const FONT_FILE_KEY: &str = "video_subtitle_font_file";

/// The languages every app offers (`language_options.TARGET_LANGUAGES`).
#[rustfmt::skip]
pub const TARGET_LANGUAGES: &[&str] = &[
    "English", "Spanish", "French", "German", "Italian", "Portuguese", "Russian", "Arabic", "Hindi", "Bengali",
    "Urdu", "Marathi", "Punjabi", "Gujarati", "Tamil", "Telugu", "Kannada", "Malayalam", "Nepali", "Sinhala",
    "Chinese", "Chinese (Simplified)", "Chinese (Traditional)", "Japanese", "Korean", "Turkish", "Azerbaijani",
    "Kazakh", "Uzbek", "Vietnamese", "Bahasa Indonesia", "Malay", "Filipino", "Thai", "Burmese", "Khmer", "Lao",
    "Dutch", "Polish", "Ukrainian", "Persian", "Hebrew", "Greek", "Romanian", "Swedish", "Czech", "Catalan",
    "Bulgarian", "Croatian", "Serbian", "Slovak", "Slovenian", "Hungarian", "Danish", "Finnish", "Norwegian",
    "Swahili", "Afrikaans", "Amharic", "Hausa", "Yoruba", "Zulu",
];

/// The video settings (`video_subtitle_*`, `video_output_*`). `source` / `backend` may be "ask" (nothing picked yet);
/// `languages` is never empty.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct VideoSettings {
    pub source: String,
    pub source_language: String,
    pub backend: String,
    pub output_mode: String,
    pub container: String,
    pub languages: Vec<String>,
    pub ask_again: bool,
    pub output_format: String,
    pub style_mode: String,
    pub style: String,
    pub override_styles: bool,
    pub font_file: String,
    /// What reads picture subtitles.
    #[serde(skip)]
    pub ocr: OcrSettings,
}

impl VideoSettings {
    /// What decides how the output is made, as `video_job.json` keeps it.
    fn output(&self) -> Map<String, Value> {
        let mut out = Map::new();
        for (key, value) in [
            ("mode", json!(self.output_mode)),
            ("container", json!(self.container)),
            ("format", json!(self.output_format)),
            ("style_mode", json!(self.style_mode)),
            ("style", json!(self.style)),
            ("override_styles", json!(self.override_styles)),
            ("font_file", json!(self.font_file)),
        ] {
            out.insert(key.into(), value);
        }
        out
    }

    /// The config keys the style editor changes, with their values now.
    fn style_values(&self) -> Value {
        json!({
            STYLE_MODE_KEY: self.style_mode, STYLE_KEY: self.style, OVERRIDE_KEY: self.override_styles,
            FONT_FILE_KEY: self.font_file,
        })
    }

    pub fn load(cfg: &ConfigStore) -> VideoSettings {
        let word = |key: &str| cfg.get_str(key).unwrap_or_default().trim().to_string();
        let choice = |key: &str, choices: &[&str], default: &str| {
            let value = word(key).to_lowercase();
            if choices.contains(&value.as_str()) { value } else { default.to_string() }
        };
        let keys = |table: &[(&'static str, &str)]| table.iter().map(|(k, _)| *k).collect::<Vec<_>>();
        let mut languages: Vec<String> = Vec::new();
        if let Ok(Some(Value::Array(names))) = cfg.get("video_output_languages") {
            for name in names.iter().filter_map(Value::as_str).map(str::trim).filter(|n| !n.is_empty()) {
                if !languages.iter().any(|l| l == name) {
                    languages.push(name.to_string());
                }
            }
        }
        if languages.is_empty() {
            let main = word("output_language");
            languages.push(if main.is_empty() { "English".into() } else { main });
        }
        let code = language_code(&word("video_subtitle_source_language"));
        VideoSettings {
            source: choice("video_subtitle_source", &keys(SOURCES), "ask"),
            source_language: if code.is_empty() { "auto" } else { code }.into(),
            backend: choice(STT_BACKEND_KEY, &["local", "api"], "ask"),
            output_mode: choice("video_output_mode", &keys(OUTPUT_MODES), "mux"),
            container: choice("video_output_container", &keys(CONTAINERS), "same"),
            languages,
            ask_again: cfg.get_bool_any(&["video_subtitle_ask_again"], true),
            output_format: choice("video_subtitle_output_format", &keys(subtitle_style::FORMATS), "same"),
            style_mode: choice(STYLE_MODE_KEY, &keys(subtitle_style::STYLE_MODES), "keep"),
            style: word(STYLE_KEY),
            override_styles: cfg.get_bool_any(&[OVERRIDE_KEY], false),
            font_file: word(FONT_FILE_KEY),
            ocr: OcrSettings::load(cfg),
        }
    }
}

/// What is translated. `kind`: `track` (`index`: the stream's number in the file), `ocr` (a picture track, `index` too),
/// `file` (`path`) or `transcribe`.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct SourceChoice {
    pub kind: String,
    pub index: i64,
    pub path: String,
}

impl SourceChoice {
    pub fn transcribe() -> Self {
        SourceChoice { kind: "transcribe".into(), index: -1, path: String::new() }
    }

    fn track(stream: &Stream) -> Self {
        let kind = if stream.can_ocr() { "ocr" } else { "track" };
        SourceChoice { kind: kind.into(), index: stream.index as i64, path: String::new() }
    }

    fn of(source: Option<&SubtitleSource>) -> Self {
        match source {
            None => Self::transcribe(),
            Some(s) => match (&s.stream, &s.path) {
                (Some(stream), _) => Self::track(stream),
                (None, path) => SourceChoice {
                    kind: "file".into(),
                    index: -1,
                    path: path.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
                },
            },
        }
    }

    fn from_record(value: &Value) -> Self {
        let kind = text(value, "kind");
        SourceChoice {
            kind: if kind.is_empty() { "transcribe" } else { kind }.into(),
            index: value.get("index").and_then(Value::as_i64).unwrap_or(-1),
            path: text(value, "path").into(),
        }
    }

    fn transcribes(&self) -> bool {
        self.kind == "transcribe"
    }
}

fn codec_name(codec: &str) -> String {
    let known = match codec {
        "subrip" | "srt" => "SRT",
        "ass" => "ASS",
        "ssa" => "SSA",
        "webvtt" => "VTT",
        "mov_text" => "MP4 text",
        "text" => "text",
        "hdmv_pgs_subtitle" => "PGS",
        "dvd_subtitle" => "VobSub",
        "dvb_subtitle" => "DVB",
        "xsub" => "XSUB",
        "" => "unknown format",
        other => return other.to_uppercase(),
    };
    known.into()
}

fn language_name(code: &str) -> &'static str {
    let code = language_code(code);
    video_media::LANGUAGES.iter().find(|l| !code.is_empty() && l.0 == code).map(|l| l.2).unwrap_or("")
}

/// `(label, choice)`; a track nothing here can read has no choice.
fn source_rows(info: &MediaInfo, sidecars: &[SubtitleSource]) -> Vec<(String, Option<SourceChoice>)> {
    let mut out = Vec::new();
    for stream in info.subtitles() {
        let name = language_name(&stream.language);
        let mut parts = vec![
            format!("Track {}", stream.index),
            if name.is_empty() { "unknown language" } else { name }.to_string(),
            codec_name(&stream.codec),
        ];
        if !stream.is_text() && !stream.can_ocr() {
            out.push((format!("{} (picture subtitles, can't be read as text)", parts.join(" · ")), None));
            continue;
        }
        if !stream.title.is_empty() {
            parts.push(format!("\"{}\"", stream.title));
        }
        let mut notes: Vec<&str> = ["default", "forced"].into_iter().filter(|f| stream.has(f)).collect();
        if stream.can_ocr() {
            parts.push("Read with OCR".into());
            notes.insert(0, "picture subtitles");
        }
        let notes = if notes.is_empty() { String::new() } else { format!(" ({})", notes.join(", ")) };
        out.push((parts.join(" · ") + &notes, Some(SourceChoice::track(stream))));
    }
    for source in sidecars {
        let name = source.path.as_deref().map(name_of).unwrap_or_default();
        out.push((format!("{name} (file next to the video)"), Some(SourceChoice::of(Some(source)))));
    }
    out
}

/// The choice when nobody is asked: the subtitles in the wanted language when there are any (a track without a
/// language counts as that language only when no other does), text before pictures, otherwise the audio.
fn automatic_choice(info: &MediaInfo, sidecars: &[SubtitleSource], source: &str, source_language: &str) -> SourceChoice {
    if source == "transcribe" {
        return SourceChoice::transcribe();
    }
    let mut kinds = [video_media::subtitle_sources(info, sidecars.to_vec()), video_media::picture_sources(info)];
    let want = language_code(source_language);
    if !want.is_empty() {
        for sources in &mut kinds {
            let known = sources.iter().any(|s| s.language == want);
            sources.retain(|s| s.language == if known { want } else { "" });
        }
    }
    let mut picked = kinds.iter().find_map(|sources| video_media::pick_subtitle(sources, want));
    if picked.is_none() && info.audio().is_empty() {
        picked = kinds.iter().flatten().next(); // nothing to transcribe: forced or signs subtitles are all there is
    }
    SourceChoice::of(picked)
}

type Video<'a> = (&'a MediaInfo, &'a [SubtitleSource]);

/// Everything that can be translated without the audio: text, then pictures.
fn usable_sources(info: &MediaInfo, sidecars: &[SubtitleSource]) -> Vec<SubtitleSource> {
    let mut sources = video_media::subtitle_sources(info, sidecars.to_vec());
    sources.extend(video_media::picture_sources(info));
    sources
}

/// "Subtitles found": which video it is about (the first one with usable subtitles) and the question for the app.
fn source_question(videos: &[Video], settings: &VideoSettings) -> Option<(usize, Value)> {
    let usable = |(info, sidecars): &Video| usable_sources(info, sidecars);
    let at = videos.iter().position(|v| !usable(v).is_empty())?;
    let (info, sidecars) = videos[at];
    let mut codes: Vec<String> = videos.iter().flat_map(usable).map(|s| s.language).filter(|l| !l.is_empty()).collect();
    if settings.source_language != "auto" {
        codes.push(settings.source_language.clone());
    }
    codes.sort_by_key(|c| language_name(c));
    codes.dedup();
    let mut languages = vec![json!(["auto", "any language"])];
    languages.extend(codes.iter().map(|c| json!([c, language_name(c)])));
    let name = name_of(&info.path);
    let rows: Vec<Value> =
        source_rows(info, sidecars).into_iter().map(|(label, choice)| json!({"label": label, "choice": choice})).collect();
    let question = json!({
        "kind": "video_source",
        "title": "Subtitles found",
        "name": name,
        "text": format!("{name} already has subtitles. What should Glossarion translate?"),
        "rows": rows,
        "transcribe": "Transcribe the audio instead",
        "selected": automatic_choice(info, sidecars, &settings.source, &settings.source_language),
        "others": videos.len() > 1,
        "others_before": "For the other videos: use the subtitle track in",
        "others_after": "when there is one, otherwise transcribe.",
        "other_languages": languages,
        "other_language": settings.source_language,
        "dont_ask": DONT_ASK,
    });
    Some((at, question))
}

const DONT_ASK: &str = "Don't ask again (change it in Settings > Subtitles)";

/// The first enabled API entry of the Transcription keys.
pub fn first_api_entry(cfg: &ConfigStore) -> String {
    let Ok(Some(Value::Array(keys))) = cfg.get(transcription::KEYS) else { return String::new() };
    keys.iter()
        .filter(|k| k.is_object() && !transcription::is_local_entry(k))
        .find(|k| k.get("enabled").and_then(Value::as_bool).unwrap_or(true))
        .map(|k| transcription::entry_model(text(k, "provider"), text(k, "model")))
        .unwrap_or_default()
}

/// The transcription choices of "Video translation".
pub fn backend_choices(cfg: &ConfigStore) -> Value {
    let entry = first_api_entry(cfg);
    let entry = if entry.is_empty() { "no API entry yet" } else { &entry };
    json!([
        ["local", "On this computer: free (KoboldCpp + Whisper)"],
        ["api", format!("With an API key (Transcription Keys): {entry}")],
    ])
}

/// "Video translation". `transcribe`: false hides its first part.
fn options_question(cfg: &ConfigStore, settings: &VideoSettings, transcribe: bool) -> Value {
    let main = cfg.get_str("output_language").unwrap_or_default().trim().to_string();
    let mut ticked = settings.languages.clone();
    if !main.is_empty() && !ticked.contains(&main) {
        ticked.insert(0, main);
    }
    let mut languages: Vec<Value> = ticked.iter().map(|n| json!([n, true])).collect();
    languages.extend(TARGET_LANGUAGES.iter().filter(|n| !ticked.iter().any(|t| t == *n)).map(|n| json!([n, false])));
    let mut spoken: Vec<_> = video_media::LANGUAGES.iter().map(|l| (l.0, l.2)).collect();
    spoken.sort_by_key(|l| l.1);
    let mut audio_languages = vec![json!(["auto", "Auto-detect"])];
    audio_languages.extend(spoken.iter().map(|(code, name)| json!([code, name])));
    json!({
        "kind": "video_options",
        "title": "Video translation",
        "transcribe": transcribe,
        "backend_text": "How should the audio be transcribed?",
        "backends": backend_choices(cfg),
        "api_entry": first_api_entry(cfg),
        "no_api_entry": transcription::NO_API_KEYS,
        "backend": if settings.backend == "api" { "api" } else { "local" },
        "keys": "🔑 Transcription Keys",
        "audio_language_text": "Audio language:",
        "audio_languages": audio_languages,
        "audio_language": settings.source_language,
        "output_text": "What should Glossarion make?",
        "output_modes": OUTPUT_MODES,
        "output_mode": settings.output_mode,
        "languages_text": "Translate into:",
        "languages_tip": "Drag to change the order. The first one is the default track.",
        "no_language": "Tick at least one language.",
        "languages": languages,
        "style": settings.style_values(),
        "output_format": settings.output_format,
        "dont_ask": DONT_ASK,
    })
}

struct SourceAnswer {
    choice: SourceChoice,
    other_language: String,
    dont_ask: bool,
}

struct OptionsAnswer {
    backend: String,
    audio_language: String,
    output_mode: String,
    languages: Vec<String>,
    dont_ask: bool,
    /// the config keys the style editor changed
    style: Map<String, Value>,
}

/// None when the question was closed.
fn source_answer(value: &Value) -> Option<SourceAnswer> {
    value.is_object().then(|| SourceAnswer {
        choice: SourceChoice::from_record(&value["choice"]),
        other_language: match language_code(text(value, "other_language")) {
            "" => "auto".into(),
            code => code.into(),
        },
        dont_ask: value["dont_ask"].as_bool().unwrap_or(false),
    })
}

fn options_answer(value: &Value) -> Option<OptionsAnswer> {
    let languages: Vec<String> = rows(value, "languages").iter().filter_map(Value::as_str).map(String::from).collect();
    (!languages.is_empty()).then(|| OptionsAnswer {
        backend: if text(value, "backend") == "api" { "api" } else { "local" }.into(),
        audio_language: match language_code(text(value, "audio_language")) {
            "" => "auto".into(),
            code => code.into(),
        },
        output_mode: if text(value, "output_mode") == "files" { "files" } else { "mux" }.into(),
        languages,
        dont_ask: value["dont_ask"].as_bool().unwrap_or(false),
        style: value["style"].as_object().map(style_answer).unwrap_or_default(),
    })
}

/// Only the keys of the style editor, with values of their kind.
fn style_answer(style: &Map<String, Value>) -> Map<String, Value> {
    style
        .iter()
        .filter(|(key, value)| match key.as_str() {
            STYLE_MODE_KEY | STYLE_KEY | FONT_FILE_KEY => value.is_string(),
            OVERRIDE_KEY => value.is_boolean(),
            _ => false,
        })
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// The run's settings after the questions, and the config keys that keep the answers for the next run.
fn answered(
    settings: &VideoSettings,
    source: Option<&SourceAnswer>,
    options: &OptionsAnswer,
    transcribe: bool,
) -> (VideoSettings, Map<String, Value>) {
    let mut result = settings.clone();
    let mut changed = Map::new();
    let mut keep = |key: &str, value: Value| changed.insert(key.to_string(), value);
    result.output_mode = options.output_mode.clone();
    result.languages = options.languages.clone();
    keep("video_output_mode", json!(options.output_mode));
    keep("video_output_languages", json!(options.languages));
    for (key, value) in &options.style {
        let words = || value.as_str().unwrap_or("").trim().to_string();
        match key.as_str() {
            STYLE_MODE_KEY => result.style_mode = if words() == "custom" { "custom" } else { "keep" }.into(),
            STYLE_KEY => result.style = words(),
            OVERRIDE_KEY => result.override_styles = value == true,
            _ => result.font_file = words(),
        }
        keep(key, value.clone());
    }
    if let Some(source) = source {
        result.source = if source.choice.transcribes() { "transcribe" } else { "existing" }.into();
        result.source_language = source.other_language.clone();
        keep("video_subtitle_source", json!(result.source));
    }
    if transcribe {
        result.backend = options.backend.clone();
        result.source_language = options.audio_language.clone();
        keep(STT_BACKEND_KEY, json!(options.backend));
    }
    if source.is_some() || transcribe {
        keep("video_subtitle_source_language", json!(result.source_language));
    }
    if options.dont_ask || source.is_some_and(|s| s.dont_ask) {
        result.ask_again = false;
        keep("video_subtitle_ask_again", json!(false));
    }
    (result, changed)
}

fn regex<'a>(cell: &'a OnceLock<Regex>, pattern: &str) -> &'a Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("a valid pattern"))
}

/// The language in file and folder names: `en`, `zh-Hans` for "Chinese (Simplified)", `pt-BR`.
pub fn language_tag(name: &str) -> String {
    static TAG: OnceLock<Regex> = OnceLock::new();
    static WORD: OnceLock<Regex> = OnceLock::new();
    let name = name.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = name.to_lowercase();
    let words: Vec<&str> = regex(&WORD, r"\w+").find_iter(&lower).map(|m| m.as_str()).collect();
    let code = language_code(&name);
    let Some(known) = video_media::LANGUAGES.iter().find(|l| !code.is_empty() && l.0 == code) else {
        return if words.is_empty() { "und".into() } else { words.join("-") };
    };
    if regex(&TAG, r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})+$").is_match(&name) {
        return name;
    }
    let plain = |word: &str| word == known.0 || word == known.1 || word == known.2.to_lowercase() || known.3.contains(&word);
    let mut tag = code.to_string();
    if !plain(&lower) {
        for word in words.into_iter().filter(|w| !plain(w)) {
            tag.push('-');
            tag.push_str(match word {
                "simplified" => "Hans",
                "traditional" => "Hant",
                "brazil" | "brazilian" => "BR",
                other => other,
            });
        }
    }
    tag
}

// ---------------------------------------------------------------------------------------------
// video_job.json
// ---------------------------------------------------------------------------------------------

pub fn record_path(folder: &Path) -> PathBuf {
    folder.join(RECORD_NAME)
}

pub fn load_record(folder: &Path) -> Option<Value> {
    let record: Value = serde_json::from_slice(&std::fs::read(record_path(folder)).ok()?).ok()?;
    record.get("source").is_some_and(Value::is_object).then_some(record)
}

/// Apply `change` to the record on disk and save it whole.
fn change_record(folder: &Path, change: impl FnOnce(&mut Value)) -> Result<Value> {
    static LOCK: Mutex<()> = Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let mut record = load_record(folder).unwrap_or_else(|| json!({}));
    change(&mut record);
    std::fs::create_dir_all(folder)?;
    atomic_write(&record_path(folder), serde_json::to_vec_pretty(&record)?)?;
    Ok(record)
}

/// The subtitle file that is translated, "" while there is none.
fn source_path(folder: &Path, record: &Value) -> Option<PathBuf> {
    let name = text(&record["source"], "file");
    (!name.is_empty()).then(|| folder.join(SOURCE_FOLDER).join(name))
}

fn language_entry<'a>(record: &'a Value, tag: &str) -> Option<&'a Value> {
    rows(record, "languages").iter().find(|e| text(e, "tag") == tag)
}

fn change_language(folder: &Path, tag: &str, values: Value) -> Result<Value> {
    change_record(folder, |record| {
        let entry = record["languages"].as_array_mut().and_then(|l| l.iter_mut().find(|e| text(e, "tag") == tag));
        if let (Some(Value::Object(entry)), Value::Object(values)) = (entry, values) {
            entry.extend(values);
        }
    })
}

fn languages_pending(record: &mut Value, tag: Option<&str>) {
    for entry in record["languages"].as_array_mut().into_iter().flatten() {
        if tag.map_or(true, |t| text(entry, "tag") == t) {
            entry["status"] = json!("pending");
        }
    }
    if record["output"].is_object() {
        record["output"]["status"] = json!("pending");
    }
}

/// Every subtitle picture is read again.
fn pictures_pending(record: &mut Value) {
    for picture in record["pictures"].as_array_mut().into_iter().flatten() {
        picture["status"] = json!("pending");
        picture["text"] = json!("");
        picture["error"] = json!("");
    }
    record["source"]["state"] = json!("pending");
}

fn file_identity(path: &Path) -> Result<Value> {
    let meta = std::fs::metadata(path).with_context(|| path.display().to_string())?;
    let modified = meta.modified()?.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    Ok(json!({"size": meta.len(), "modified": modified}))
}

/// The record a run starts with. The one of an earlier run is continued: its transcription and source are kept when
/// the file and what to translate of it are the same, a language's status when the language is still wanted, the output
/// when it would have the same tracks in the same order.
fn begin(folder: &Path, video: &Path, choice: &SourceChoice, settings: &VideoSettings) -> Result<Value> {
    let identity = file_identity(video)?;
    let choice_record = json!(choice);
    let reading = if choice.kind == "ocr" { settings.ocr.fingerprint(&settings.source_language) } else { String::new() };
    change_record(folder, |record| {
        let source = record["source"].clone();
        let same = record["file"] == identity
            && source["choice"] == choice_record
            && (!choice.transcribes() || text(&source, "asked_language") == settings.source_language)
            // it was copied as it is
            && (choice.kind != "file" || file_hash(Path::new(&choice.path)).is_ok_and(|h| h == text(&source, "hash")));
        if !same {
            record["source"] = json!({
                "state": "pending", "choice": choice_record, "language": "", "asked_language": settings.source_language,
                "file": text(&source, "file"), "hash": text(&source, "hash"), "ocr": reading,
            });
            record["parts"] = json!([]);
            record["pictures"] = json!([]);
        } else if choice.kind == "ocr" && text(&source, "ocr") != reading {
            pictures_pending(record);
            record["source"]["ocr"] = json!(reading);
        }
        let mut languages: Vec<Value> = Vec::new();
        for name in &settings.languages {
            let tag = language_tag(name);
            if languages.iter().all(|e| text(e, "tag") != tag) {
                let mut entry =
                    language_entry(record, &tag).cloned().unwrap_or_else(|| json!({"tag": tag, "status": "pending", "file": ""}));
                entry["name"] = json!(name);
                languages.push(entry);
            }
        }
        let tags = |languages: &[Value]| languages.iter().map(|e| text(e, "tag").to_string()).collect::<Vec<_>>();
        let same_tracks = tags(rows(record, "languages")) == tags(&languages);
        record["version"] = json!(1);
        record["video"] = json!(video.to_string_lossy());
        record["file"] = identity;
        record["languages"] = json!(languages);
        if !same_tracks {
            record["output"] = json!({"status": "pending", "file": text(&record["output"], "file")});
        }
        output_now(record, settings);
    })
}

/// The record's output with the settings of now; pending when they differ from those it was made with.
fn output_now(record: &mut Value, settings: &VideoSettings) {
    let wanted = settings.output();
    if wanted.iter().any(|(key, value)| record["output"][key] != *value) {
        record["output"] = json!({"status": "pending", "file": text(&record["output"], "file")});
    }
    if let Some(output) = record["output"].as_object_mut() {
        output.extend(wanted);
    }
}

fn file_hash(path: &Path) -> Result<String> {
    Ok(Sha256::digest(std::fs::read(path)?).iter().map(|b| format!("{b:02x}")).collect())
}

/// `path` (in the source folder) is what gets translated now; when its text changed, every language and the output
/// are pending again (the finished batches that still match are kept, see `language_book`).
fn keep_source(folder: &Path, path: PathBuf, state: &str, language: &str) -> Result<PathBuf> {
    let (digest, name) = (file_hash(&path)?, name_of(&path));
    for other in std::fs::read_dir(folder.join(SOURCE_FOLDER))?.flatten().map(|e| e.path()) {
        if name_of(&other) != name && video_media::SUBTITLE_EXTENSIONS.contains(&extension_of(&other).as_str()) {
            std::fs::remove_file(&other)?;
        }
    }
    change_record(folder, |record| {
        if text(&record["source"], "hash") != digest {
            languages_pending(record, None);
        }
        for (key, value) in [("state", state), ("file", &name), ("hash", &digest), ("language", language), ("error", "")] {
            record["source"][key] = json!(value);
        }
    })?;
    Ok(path)
}

/// The source subtitle of an earlier run, when it is still there unchanged.
fn ready_source(folder: &Path, record: &Value) -> Option<PathBuf> {
    let path = source_path(folder, record)?;
    let source = &record["source"];
    (matches!(text(source, "state"), "copied" | "extracted" | "transcribed" | "read")
        && path.is_file()
        && file_hash(&path).is_ok_and(|h| h == text(source, "hash")))
    .then_some(path)
}

fn chosen_track<'a>(info: &'a MediaInfo, choice: &SourceChoice) -> Result<&'a Stream> {
    info.of("subtitle")
        .find(|s| s.index as i64 == choice.index)
        .ok_or_else(|| anyhow!("{} has no track {} any more.", name_of(&info.path), choice.index))
}

/// Take the chosen text track or file (`copied` / `extracted`); pictures are read by [`read_pictures`], speech by
/// `JobEngine::transcribe_video`.
fn existing_source(
    folder: &Path,
    info: &MediaInfo,
    sidecars: &[SubtitleSource],
    choice: &SourceChoice,
    tools: &FfmpegTools,
    cancel: &CancellationToken,
) -> Result<PathBuf> {
    let target = folder.join(SOURCE_FOLDER).join(stem_of(&info.path));
    std::fs::create_dir_all(folder.join(SOURCE_FOLDER))?;
    if choice.kind == "track" {
        let stream = chosen_track(info, choice)?;
        let path = tools.extract_subtitle(info, stream, &target, Some(cancel))?;
        return keep_source(folder, path, "extracted", &stream.language);
    }
    let key = |p: &Path| crate::glossary_files::normalize_key(&p.to_string_lossy());
    let wanted = Path::new(&choice.path);
    let sidecar = sidecars
        .iter()
        .find(|s| s.path.as_deref().is_some_and(|p| key(p) == key(wanted)))
        .ok_or_else(|| anyhow!("{} is not beside the video any more.", name_of(wanted)))?;
    let from = sidecar.path.clone().unwrap_or_default();
    let path = PathBuf::from(format!("{}{}", target.to_string_lossy(), extension_of(&from)));
    std::fs::copy(&from, &path)?;
    keep_source(folder, path, "copied", &sidecar.language)
}

// ---------------------------------------------------------------------------------------------
// Picture subtitles
// ---------------------------------------------------------------------------------------------

/// Reads one picture.
type ReadPicture = Arc<dyn Fn(PathBuf) -> BoxFuture<'static, Result<String>> + Send + Sync>;

/// What reads the pictures of a video: `workers` of them at once; `language` of the subtitles.
struct PictureReader {
    read: ReadPicture,
    workers: usize,
    language: String,
}

fn save_pictures(folder: &Path, pictures: &[Value]) -> Result<()> {
    change_record(folder, |r| r["pictures"] = json!(pictures)).map(|_| ())
}

/// The record's pictures; taken out of the video when one that still has to be read is not there.
fn picture_list(
    folder: &Path,
    info: &MediaInfo,
    stream: &Stream,
    tools: &FfmpegTools,
    cancel: &CancellationToken,
    log: &dyn Fn(&str, String),
) -> Result<Vec<Value>> {
    let place = folder.join(SOURCE_FOLDER).join(PICTURES_FOLDER);
    let record = load_record(folder).unwrap_or_default();
    let done = |p: &Value| text(p, "status") == "done";
    let known = rows(&record, "pictures");
    if !known.is_empty() && known.iter().all(|p| done(p) || place.join(text(p, "file")).is_file()) {
        return Ok(known.to_vec());
    }
    let pictures: Vec<Value> = tools
        .extract_pictures(info, stream, &place, Some(cancel), log)?
        .into_iter()
        .map(|p| {
            let same = known.iter().find(|k| done(k) && k["start"] == p.start && k["end"] == p.end).cloned();
            same.unwrap_or_else(|| {
                json!({"start": p.start, "end": p.end, "file": name_of(&p.path), "status": "pending", "text": "", "error": ""})
            })
        })
        .collect();
    save_pictures(folder, &pictures)?;
    Ok(pictures)
}

/// The subtitles in the pictures' texts; the same text again within 100 ms is a fade.
fn picture_cues(pictures: &[Value]) -> Vec<Cue> {
    let mut cues: Vec<Cue> = Vec::new();
    for picture in pictures.iter().filter(|p| !text(p, "text").is_empty()) {
        let time = |key: &str| picture[key].as_i64().unwrap_or(0);
        let words = text(picture, "text");
        match cues.last_mut() {
            Some(last) if last.text == words && time("start") - last.end <= 100 => last.end = time("end"),
            _ => cues.push(Cue { start: time("start"), end: time("end"), text: words.into() }),
        }
    }
    cues
}

/// Read the pictures that are not read yet and write the source subtitle. `open(files)` gets the reader. Every picture's
/// text is saved, so a later run reads only those that are missing.
async fn read_pictures<F: std::future::Future<Output = Result<PictureReader>>>(
    folder: &Path,
    info: &MediaInfo,
    stream: &Stream,
    mut pictures: Vec<Value>,
    open: impl FnOnce(Vec<PathBuf>) -> F,
    cancel: &CancellationToken,
    log: &(impl Fn(&str, String) + Sync),
) -> Result<PathBuf> {
    let name = name_of(&info.path);
    let place = folder.join(SOURCE_FOLDER).join(PICTURES_FOLDER);
    let known = text(&load_record(folder).unwrap_or_default()["source"], "language").to_string();
    let mut language = if known.is_empty() { stream.language.clone() } else { known };
    let done = |p: &&Value| text(p, "status") == "done";
    if !pictures.iter().all(|p| done(&p)) {
        let reader = open(pictures.iter().map(|p| place.join(text(p, "file"))).collect()).await?;
        language = reader.language.clone();
        let read = read_all(folder, &place, &mut pictures, &reader, cancel, log).await;
        save_pictures(folder, &pictures)?;
        read?;
        if cancel.is_cancelled() {
            bail!("Cancelled");
        }
        let failed: Vec<&Value> = pictures.iter().filter(|p| !done(p)).collect();
        if !failed.is_empty() {
            let error = failed.iter().map(|p| text(p, "error")).find(|e| !e.is_empty()).unwrap_or("");
            let message = format!(
                "{} of {} subtitle pictures could not be read. Run again to read only those. {error}",
                failed.len(),
                pictures.len()
            );
            bail!(message.trim_end().to_string());
        }
    }
    let cues = picture_cues(&pictures);
    if cues.is_empty() {
        bail!("No text was found in the subtitle pictures of {name}.");
    }
    let path = folder.join(SOURCE_FOLDER).join(format!("{}.srt", stem_of(&info.path)));
    std::fs::write(&path, transcription::to_srt(&cues))?;
    log("info", format!("📝 {} subtitles read from {} pictures", cues.len(), pictures.len()));
    keep_source(folder, path, "read", &language)
}

async fn read_all(
    folder: &Path,
    place: &Path,
    pictures: &mut [Value],
    reader: &PictureReader,
    cancel: &CancellationToken,
    log: &(impl Fn(&str, String) + Sync),
) -> Result<()> {
    let total = pictures.len();
    let waiting: Vec<(usize, PathBuf)> = (0..total)
        .filter(|n| text(&pictures[*n], "status") != "done")
        .map(|n| (n, place.join(text(&pictures[n], "file"))))
        .collect();
    let count = waiting.len();
    log("info", format!("🔤 Reading {count} of {total} subtitle pictures"));
    let give_up = AtomicBool::new(false); // an answer every other picture would get too (no key)
    let state = Mutex::new((pictures, std::time::Instant::now(), 0usize));
    // hundreds of pictures a minute: the record is written once a second
    let note = |number: usize, status: &str, words: &str, error: &str| -> Result<()> {
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        let (pictures, saved, read) = &mut *state;
        pictures[number]["status"] = json!(status);
        pictures[number]["text"] = json!(words);
        pictures[number]["error"] = json!(error);
        if status == "done" {
            *read += 1;
            if *read % 50 == 0 {
                log("info", format!("🔤 {read}/{count} pictures read"));
            }
        }
        if saved.elapsed().as_secs() >= 1 {
            save_pictures(folder, pictures)?;
            *saved = std::time::Instant::now();
        }
        Ok(())
    };
    let (give_up, note) = (&give_up, &note);
    let work = |(number, path): (usize, PathBuf)| async move {
        if give_up.load(Ordering::SeqCst) || cancel.is_cancelled() {
            return Ok(());
        }
        note(number, "in progress", "", "")?;
        match (reader.read)(path).await {
            Ok(words) => note(number, "done", &words, ""),
            Err(_) if cancel.is_cancelled() => note(number, "pending", "", ""),
            Err(e) => {
                let error = e.to_string();
                if error == subtitle_ocr::ERR_NO_KEYS {
                    give_up.store(true, Ordering::SeqCst);
                }
                log("error", format!("❌ Subtitle picture {}/{total} could not be read: {error}", number + 1));
                note(number, "failed", "", &error)
            }
        }
    };
    let results: Vec<Result<()>> =
        futures::stream::iter(waiting.into_iter().map(work)).buffer_unordered(reader.workers.max(1)).collect().await;
    results.into_iter().collect()
}

// ---------------------------------------------------------------------------------------------
// Transcription
// ---------------------------------------------------------------------------------------------

fn seconds(part: &Value, key: &str) -> f64 {
    part.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

/// The record's parts, planned on the first run. An unfinished part that is too long for the service used now is cut
/// again; finished ones stay.
fn plan_parts(
    record: &Value,
    duration: f64,
    max_seconds: f64,
    silences: impl FnOnce() -> Result<Vec<(f64, f64)>>,
) -> Result<Vec<Value>> {
    let done = |p: &Value| text(p, "status") == "done";
    let mut old: Vec<Value> =
        rows(record, "parts").iter().filter(|p| seconds(p, "end") > seconds(p, "start")).cloned().collect();
    if !old.is_empty() && old.iter().all(|p| done(p) || seconds(p, "end") - seconds(p, "start") <= max_seconds + 0.001) {
        return Ok(old);
    }
    let silences = if duration > max_seconds { silences()? } else { Vec::new() };
    if old.is_empty() {
        old = vec![json!({"start": 0.0, "end": duration, "status": "pending"})];
    }
    let mut parts = Vec::new();
    for part in old {
        if done(&part) {
            parts.push(part);
            continue;
        }
        let (start, end) = (seconds(&part, "start"), seconds(&part, "end"));
        let inside: Vec<(f64, f64)> = silences
            .iter()
            .filter(|(a, b)| *b > start && *a < end)
            .map(|(a, b)| (a.max(start) - start, b.min(end) - start))
            .collect();
        parts.extend(
            video_media::plan_parts(end - start, &inside, max_seconds)
                .into_iter()
                .map(|cut| json!({"start": start + cut.start, "end": start + cut.end, "status": "pending"})),
        );
    }
    Ok(parts)
}

fn part_cues(part: &Value) -> Vec<Cue> {
    rows(part, "cues")
        .iter()
        .map(|c| Cue {
            start: c[0].as_i64().unwrap_or(0),
            end: c[1].as_i64().unwrap_or(0),
            text: c[2].as_str().unwrap_or("").to_string(),
        })
        .collect()
}

/// The transcript of the finished parts: the source subtitle, and a copy beside the results.
fn write_transcript(folder: &Path, info: &MediaInfo, language: &str, log: &dyn Fn(&str, String)) -> Result<PathBuf> {
    let record = load_record(folder).unwrap_or_default();
    let parts: Vec<_> = rows(&record, "parts")
        .iter()
        .map(|p| (seconds(p, "start"), Some(seconds(p, "end")), part_cues(p)))
        .collect();
    let cues = transcription::split_cues(transcription::merge_parts(&parts));
    if cues.is_empty() {
        bail!("No speech was found in {}.", name_of(&info.path));
    }
    let stem = stem_of(&info.path);
    let path = folder.join(SOURCE_FOLDER).join(format!("{stem}.srt"));
    std::fs::create_dir_all(folder.join(SOURCE_FOLDER))?;
    atomic_write(&path, transcription::to_srt(&cues))?;
    let asked = language_code(language);
    let spoken = if asked.is_empty() {
        video_media::pick_audio(info, language).map(|s| s.language.clone()).unwrap_or_default()
    } else {
        asked.to_string()
    };
    let own = !spoken.is_empty() && language_entry(&record, &spoken).is_none();
    let transcript = format!("{stem}.{}.srt", if own { &spoken } else { "original" });
    std::fs::copy(&path, folder.join(&transcript))?;
    log("info", format!("📝 Transcript: {} subtitles in {transcript}", cues.len()));
    keep_source(folder, path, "transcribed", &spoken)
}

// ---------------------------------------------------------------------------------------------
// The output
// ---------------------------------------------------------------------------------------------

fn clock(hours: &str, minutes: &str, seconds: &str, fraction: &str) -> i64 {
    let n = |s: &str| s.parse::<i64>().unwrap_or(0);
    let thousandths: String = format!("{fraction:0<3}").chars().take(3).collect();
    ((n(hours) * 60 + n(minutes)) * 60 + n(seconds)) * 1000 + n(&thousandths)
}

/// An `.lrc` or `.sbv` file as SRT: the formats a video can't hold. A lyric line lasts until the next one, at most
/// seven seconds.
pub fn lyrics_to_srt(content: &str, extension: &str) -> String {
    static SBV: OnceLock<Regex> = OnceLock::new();
    static OFFSET: OnceLock<Regex> = OnceLock::new();
    static LINE: OnceLock<Regex> = OnceLock::new();
    static STAMP: OnceLock<Regex> = OnceLock::new();
    static BLANK: OnceLock<Regex> = OnceLock::new();
    let mut cues = Vec::new();
    if extension == ".sbv" {
        let cue = regex(&SBV, r"^\s*(\d+):(\d+):(\d+)[.,](\d+)\s*,\s*(\d+):(\d+):(\d+)[.,](\d+)\s*$");
        for block in regex(&BLANK, r"\n\s*\n").split(&content.replace("\r\n", "\n")) {
            let lines: Vec<&str> = block.split('\n').filter(|l| !l.trim().is_empty()).collect();
            if let (Some(m), true) = (lines.first().and_then(|l| cue.captures(l)), lines.len() > 1) {
                cues.push(Cue {
                    start: clock(&m[1], &m[2], &m[3], &m[4]),
                    end: clock(&m[5], &m[6], &m[7], &m[8]),
                    text: lines[1..].join("\n"),
                });
            }
        }
        return transcription::to_srt(&cues);
    }
    let shift = regex(&OFFSET, r"(?im)^\[offset:\s*([+-]?\d+)\s*\]")
        .captures(content)
        .and_then(|m| m[1].trim_start_matches('+').parse::<i64>().ok())
        .unwrap_or(0);
    let mut timed: Vec<(i64, String)> = Vec::new();
    for line in content.lines() {
        let Some(m) = regex(&LINE, r"^((?:\[\d+:\d+(?:[.:]\d+)?\])+)(.*)$").captures(line.trim()) else { continue };
        for stamp in regex(&STAMP, r"\[(\d+):(\d+)(?:[.:](\d+))?\]").captures_iter(&m[1]) {
            let at = clock("0", &stamp[1], &stamp[2], stamp.get(3).map_or("", |f| f.as_str()));
            timed.push(((at - shift).max(0), m[2].trim().to_string()));
        }
    }
    timed.sort_by_key(|row| row.0);
    for (n, (start, words)) in timed.iter().enumerate() {
        let following = timed.get(n + 1).map_or(start + transcription::MAX_MS, |next| next.0);
        if !words.is_empty() && following > *start {
            cues.push(Cue { start: *start, end: following.min(start + transcription::MAX_MS), text: words.clone() });
        }
    }
    transcription::to_srt(&cues)
}

/// A language's own result, before the style and the output format.
fn base_file(folder: &Path, entry: &Value) -> Option<PathBuf> {
    let name = first_of(entry, ["base", "file"]);
    (!name.is_empty()).then(|| folder.join(name)).filter(|path| path.is_file())
}

/// Write a finished language beside the video's others, in the output format and with the style. Returns the file. One
/// that was already made from the same text and settings is left alone (it may have been edited).
fn publish_language(folder: &Path, tag: &str) -> Result<PathBuf> {
    let record = load_record(folder).ok_or_else(|| anyhow!(NO_RECORD))?;
    let entry = language_entry(&record, tag).ok_or_else(|| anyhow!(NO_LANGUAGE_DONE))?;
    let base = base_file(folder, entry).ok_or_else(|| anyhow!(NO_LANGUAGE_DONE))?;
    let output = &record["output"];
    let format = match text(output, "format") {
        "" => "same",
        other => other,
    };
    let override_styles = output["override_styles"] == true && matches!(extension_of(&base).as_str(), ".ass" | ".ssa");
    let style = subtitle_style::active_style(text(output, "style_mode"), text(output, "style"), override_styles);
    let made = serde_json::to_string(&json!([file_hash(&base)?, format, style, override_styles]))?;
    let made: String = Sha256::digest(made).iter().map(|b| format!("{b:02x}")).collect();
    let (own, old) = (!text(entry, "base").is_empty(), text(entry, "file"));
    if own && !old.is_empty() && text(entry, "made") == made && folder.join(old).is_file() {
        return Ok(folder.join(old));
    }
    let (before, _) = glossarion_core::subtitle_formats::decode_subtitle(&std::fs::read(&base)?);
    let (mut content, mut extension) = (before.clone(), extension_of(&base));
    if matches!(extension.as_str(), ".lrc" | ".sbv") && (!style.is_empty() || format != "same") {
        (content, extension) = (lyrics_to_srt(&content, &extension), ".srt".into());
    }
    (content, extension) = subtitle_style::convert(&content, &extension, format, &style, override_styles);
    let name = format!("{}{extension}", stem_of(&base));
    let path = folder.join(&name);
    if content != before {
        atomic_write(&path, content).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    } else if path != base {
        std::fs::copy(&base, &path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    }
    if own && !old.is_empty() && old != name {
        let _ = std::fs::remove_file(folder.join(old)); // the file in the other format
    }
    change_language(folder, tag, json!({"file": name, "made": made}))?;
    Ok(path)
}

/// The last step, from the record: the copy with the finished languages added as tracks, or only their files. With
/// `settings` ("Make the output again") the output settings of now are used. Returns what was written. The error is the
/// text to show.
pub fn write_output(
    folder: &Path,
    data_dir: &Path,
    info: Option<&MediaInfo>,
    settings: Option<&VideoSettings>,
    cancel: &CancellationToken,
    log: &dyn Fn(&str, String),
) -> Result<PathBuf> {
    let mut record = load_record(folder).ok_or_else(|| anyhow!(NO_RECORD))?;
    if let Some(settings) = settings {
        record = change_record(folder, |record| output_now(record, settings))?;
    }
    let mut converted = Vec::new();
    let result = make_output(folder, &record, data_dir, info, cancel, log, &mut converted);
    for path in converted {
        let _ = std::fs::remove_file(path);
    }
    if let Err(error) = &result {
        let error = error.to_string();
        change_record(folder, |record| {
            if cancel.is_cancelled() {
                record["output"]["status"] = json!("pending");
            } else {
                record["output"]["status"] = json!("failed");
                record["output"]["error"] = json!(error);
            }
        })?;
    }
    result
}

fn make_output(
    folder: &Path,
    record: &Value,
    data_dir: &Path,
    info: Option<&MediaInfo>,
    cancel: &CancellationToken,
    log: &dyn Fn(&str, String),
    converted: &mut Vec<PathBuf>,
) -> Result<PathBuf> {
    let done: Vec<&Value> = rows(record, "languages")
        .iter()
        .filter(|e| text(e, "status") == "done" && base_file(folder, e).is_some())
        .collect();
    if done.is_empty() {
        bail!(NO_LANGUAGE_DONE);
    }
    let files = done.iter().map(|entry| publish_language(folder, text(entry, "tag"))).collect::<Result<Vec<_>>>()?;
    let written = |status: &str, file: &str| {
        change_record(folder, |record| {
            for (key, value) in [("status", status), ("file", file), ("error", "")] {
                record["output"][key] = json!(value);
            }
        })
    };
    let output = &record["output"];
    if text(output, "mode") == "files" {
        written("files written", "")?;
        log("info", format!("✅ {} subtitle file(s) in {}", done.len(), folder.display()));
        return Ok(folder.to_path_buf());
    }
    let tools = FfmpegTools::find(data_dir)?;
    let probed;
    let info = match info {
        Some(info) => info,
        None => {
            probed = tools.probe(Path::new(text(record, "video")), Some(cancel))?;
            &probed
        }
    };
    let style = subtitle_style::active_style(text(output, "style_mode"), text(output, "style"), false);
    let mut tracks = Vec::new();
    for (entry, mut path) in done.into_iter().zip(files) {
        let extension = extension_of(&path);
        let styled_vtt = extension == ".vtt" && !style.is_empty();
        if styled_vtt || matches!(extension.as_str(), ".lrc" | ".sbv") {
            let (content, _) = glossarion_core::subtitle_formats::decode_subtitle(&std::fs::read(&path)?);
            let (content, kind) = match styled_vtt {
                true => (subtitle_style::video_track(&content, &style), "ass"),
                false => (lyrics_to_srt(&content, &extension), "srt"),
            };
            path = folder.join(SOURCE_FOLDER).join(format!("{}.track.{kind}.tmp.{kind}", text(entry, "tag")));
            std::fs::create_dir_all(folder.join(SOURCE_FOLDER))?;
            std::fs::write(&path, content)?;
            converted.push(path.clone());
        }
        tracks.push(MuxTrack { path, language: text(entry, "name").into(), title: String::new() });
    }
    let container = match text(output, "container") {
        "" => "same",
        other => other,
    };
    let styled = tracks.iter().any(|t| matches!(extension_of(&t.path).as_str(), ".ass" | ".ssa"));
    if let Some(warning) = video_media::style_warning(info, container).filter(|_| styled) {
        log("warn", format!("⚠️ {warning}"));
    }
    let mut fonts = Vec::new();
    let font = text(output, "font_file");
    if styled && text(output, "style_mode") == "custom" && !font.is_empty() {
        if Path::new(font).is_file() {
            fonts.push(PathBuf::from(font));
        } else {
            log("warn", format!("⚠️ The font file of the subtitle style is not there any more: {font}"));
        }
    }
    let name = video_media::output_name(info, container);
    let target = folder.join(&name);
    log("info", format!("🎬 Adding {} subtitle track(s) to {name}...", tracks.len()));
    for stream in tools.mux(info, &tracks, &target, container, &fonts, Some(cancel))? {
        let what = if stream.codec.is_empty() { &stream.kind } else { &stream.codec };
        let format = extension_of(&target).trim_start_matches('.').to_uppercase();
        log("warn", format!("Track {} ({what}) cannot be kept in {format}, so it is left out.", stream.index));
    }
    let old = text(output, "file").to_string();
    written("muxed", &name)?;
    if !old.is_empty() && old != name {
        let _ = std::fs::remove_file(folder.join(old)); // the copy of the other container choice
    }
    log("info", format!("✅ {}", target.display()));
    Ok(target)
}

// ---------------------------------------------------------------------------------------------
// The Progress manager
// ---------------------------------------------------------------------------------------------

fn time_text(seconds: f64) -> String {
    let s = seconds.max(0.0) as i64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

fn first_of<'a>(value: &'a Value, keys: [&str; 2]) -> &'a str {
    match text(value, keys[0]) {
        "" => text(value, keys[1]),
        found => found,
    }
}

/// The video's page of the Progress manager: `{kind, key, label, status, text, detail}` with `kind` source | pictures |
/// part | language | output, `status` a key of `STATUS_LABELS` or `SOURCE_STATES`.
pub fn stage_rows(record: &Value) -> Vec<Value> {
    let status_of = |value: &Value, key: &str| match text(value, key) {
        "" => "pending".to_string(),
        found => found.to_string(),
    };
    let source = &record["source"];
    let state = status_of(source, "state");
    let spoken = language_name(text(source, "language"));
    let mut out = vec![json!({
        "kind": "source", "key": "source", "status": state, "text": label_of(SOURCE_STATES, &state),
        "label": if spoken.is_empty() { "Subtitles".into() } else { format!("Subtitles ({spoken})") },
        "detail": first_of(source, ["error", "file"]),
    })];
    let pictures = if text(&source["choice"], "kind") == "ocr" { rows(record, "pictures") } else { &[] };
    if !pictures.is_empty() {
        let count = |status: &str| pictures.iter().filter(|p| text(p, "status") == status).count();
        let status = ["in progress", "failed"].into_iter().find(|s| count(s) > 0);
        let status = status.unwrap_or(if count("done") == pictures.len() { "done" } else { "pending" });
        let mut detail = format!("{} of {} read", count("done"), pictures.len());
        if count("failed") > 0 {
            let error = pictures.iter().map(|p| text(p, "error")).find(|e| !e.is_empty()).unwrap_or("");
            detail += &format!(", {} failed: {error}", count("failed"));
        }
        out.push(json!({
            "kind": "pictures", "key": "pictures", "status": status, "text": label_of(STATUS_LABELS, status),
            "label": "Subtitle pictures", "detail": detail,
        }));
    }
    if text(&source["choice"], "kind") == "transcribe" {
        for (number, part) in rows(record, "parts").iter().enumerate() {
            let status = status_of(part, "status");
            let lines = if status == "done" { format!("{} lines", rows(part, "cues").len()) } else { String::new() };
            let error = text(part, "error");
            out.push(json!({
                "kind": "part", "key": number, "status": status, "text": label_of(STATUS_LABELS, &status),
                "label": format!("Audio part {} · {} to {}", number + 1, time_text(seconds(part, "start")), time_text(seconds(part, "end"))),
                "detail": if error.is_empty() { &lines } else { error },
            }));
        }
    }
    for entry in rows(record, "languages") {
        let status = status_of(entry, "status");
        out.push(json!({
            "kind": "language", "key": text(entry, "tag"), "label": first_of(entry, ["name", "tag"]), "status": status,
            "text": label_of(STATUS_LABELS, &status), "detail": first_of(entry, ["error", "file"]),
        }));
    }
    let output = &record["output"];
    let status = status_of(output, "status");
    let mode = OUTPUT_MODES.iter().find(|(k, _)| *k == text(output, "mode")).map_or("video", |(_, l)| *l);
    out.push(json!({
        "kind": "output", "key": "output", "status": status, "text": label_of(STATUS_LABELS, &status),
        "label": format!("Output: {mode}"), "detail": first_of(output, ["error", "file"]),
    }));
    out
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

/// One video of a run, ready to translate.
pub(crate) struct VideoInput {
    folder: PathBuf,
    info: MediaInfo,
    sidecars: Vec<SubtitleSource>,
}

/// Stop for ffmpeg and the transcription: fires on Force stop and on the graceful stop of the run.
fn stop_token(cancel: &CancellationToken, soft_stop: &Arc<AtomicBool>) -> (CancellationToken, tokio_util::sync::DropGuard) {
    let token = cancel.child_token();
    let (watched, soft) = (token.clone(), soft_stop.clone());
    tokio::spawn(async move {
        while !watched.is_cancelled() {
            if soft.load(Ordering::SeqCst) {
                watched.cancel();
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    });
    (token.clone(), token.drop_guard())
}

fn logger(bus: &EventBus, job_id: &str, book_id: &str) -> impl Fn(&str, String) + Clone + Send + Sync + 'static {
    let (bus, job_id, book_id) = (bus.clone(), job_id.to_string(), book_id.to_string());
    move |level: &str, line: String| {
        bus.log_stage(&job_id, &book_id, "video", level, "video_job", line, None);
    }
}

async fn blocking<T: Send + 'static>(work: impl FnOnce() -> Result<T> + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(work).await.map_err(|e| anyhow!(e.to_string()))?
}

fn as_new_terms(terms: Vec<glossarion_core::glossary::GlossaryTerm>) -> Vec<NewGlossaryTerm> {
    terms
        .into_iter()
        .map(|t| NewGlossaryTerm {
            source: t.source,
            translation: t.translation,
            category: t.category,
            gender: t.gender,
            aliases: t.aliases,
            note: t.note,
            auto_inject: t.auto_inject,
            extra: t.extra,
        })
        .collect()
}

/// The settings one language of a video is translated with: this language, plain text output, and from the second
/// language on no names of its own (all languages share the glossary the first one, `first`, made).
fn language_values(cfg: &ConfigStore, name: &str, first: &str) -> Map<String, Value> {
    let mut values = Map::new();
    let mut set = |key: &str, value: Value| values.insert(key.to_string(), value);
    set("output_language", json!(name));
    set("glossary_target_language", json!(first));
    set("qa_scanner_settings.target_language", json!(name.to_lowercase()));
    if let Ok(Some(Value::Object(mut qa))) = cfg.get("qa_scanner_settings") {
        qa.insert("target_language".into(), json!(name.to_lowercase()));
        set("qa_scanner_settings", Value::Object(qa));
    }
    for (key, value) in glossarion_core::output_mode::mode_flag_values("text") {
        set(key, value);
    }
    // its title is the video's with the language after it: nothing to translate or to put into the glossary
    for key in ["interactive_images_auto_after_translation", "translate_book_title", "auto_inject_book_title"] {
        set(key, json!(false));
    }
    if name != first {
        set("enable_unified_glossary", json!(false)); // it is kept per output language
        if glossarion_core::glossary_rules::auto_glossary_mode(cfg).is_some_and(|m| m.trim().eq_ignore_ascii_case("single_pass")) {
            set("auto_glossary_mode", json!("balanced")); // it would extract the names once more
        }
    }
    values
}

impl JobEngine {
    /// This engine with the settings of `book`: those of its language when it is one language of a video.
    pub(crate) fn for_book(&self, book: &BookRecord) -> JobEngine {
        let Some((video_id, tag)) = language_book_parts(&book.id) else { return self.clone() };
        let record = self.db.get_book(video_id).ok().flatten().and_then(|v| load_record(Path::new(&v.output_folder)));
        let languages = record.as_ref().map(|r| rows(r, "languages")).unwrap_or(&[]);
        match languages.iter().position(|e| text(e, "tag") == tag) {
            Some(at) => self.for_language(languages, at),
            None => self.clone(),
        }
    }

    /// This engine with the settings of language `at` of a record's `languages`.
    fn for_language(&self, languages: &[Value], at: usize) -> JobEngine {
        let mut engine = self.clone();
        let (name, first) = (text(&languages[at], "name"), text(&languages[0], "name"));
        engine.config = self.config.with_values(language_values(&self.config, name, first));
        engine
    }

    /// Read every video of the run, ask the two questions and get each one's source subtitle. The videos that can't
    /// be translated are left out (`.1`: why); None: nothing is left to do (Stop, or a question was closed).
    pub(crate) async fn prepare_videos(
        &self,
        job_id: &str,
        books: &[BookRecord],
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
        answers: &AnswerSlot,
    ) -> Result<Option<(HashMap<String, VideoInput>, Vec<String>)>> {
        let mut videos = Vec::new();
        for book in books {
            if is_video_book(book, self.progress.list_chapters(&book.id)?.1.len()) {
                videos.push(book);
            }
        }
        if videos.is_empty() {
            return Ok(Some(Default::default()));
        }
        let (stop, _guard) = stop_token(cancel, soft_stop);
        self.update_job_phase(job_id, "Reading videos");
        let tools = match FfmpegTools::find(&self.data_dir) {
            Ok(tools) => tools,
            Err(e) => {
                logger(&self.bus, job_id, &videos[0].id)("error", format!("❌ {e}"));
                return Ok(Some((HashMap::new(), vec![e.to_string(); videos.len()]))); // the books go on
            }
        };
        let mut failed = Vec::new();
        let mut folders: HashMap<String, String> = HashMap::new();
        let mut found: Vec<(&BookRecord, VideoInput)> = Vec::new();
        for book in videos {
            let log = logger(&self.bus, job_id, &book.id);
            let path = std::path::absolute(&book.source_path)?;
            let name = name_of(&path);
            let same_folder = folders.insert(crate::glossary_files::normalize_key(&book.output_folder), name.clone());
            log("info", format!("🎬 Reading {name}..."));
            let read = async {
                if let Some(other) = same_folder {
                    bail!("{name} would use the same output folder as another selected file ({other}); it is left out.");
                }
                let (tools, stop, path) = (tools.clone(), stop.clone(), path.clone());
                let (info, sidecars) = blocking(move || {
                    let info = tools.probe(&path, Some(&stop))?;
                    let sidecars = video_media::find_sidecars(&path);
                    Ok((info, sidecars))
                })
                .await?;
                if info.audio().is_empty() && usable_sources(&info, &sidecars).is_empty() {
                    bail!("{name} has no audio track and no subtitles that can be read as text.");
                }
                Ok(VideoInput { folder: PathBuf::from(&book.output_folder), info, sidecars })
            };
            match read.await {
                _ if stop.is_cancelled() => return Ok(None),
                Ok(input) => found.push((book, input)),
                Err(e) => {
                    log("error", format!("❌ {e}"));
                    failed.push(e.to_string());
                }
            }
        }
        let mut ready = HashMap::new();
        if !found.is_empty() {
            let list: Vec<Video> = found.iter().map(|(_, v)| (&v.info, v.sidecars.as_slice())).collect();
            let answers = self.ask_about_videos(job_id, &found[0].0.id, &list, cancel, answers).await?;
            let Some((settings, choices)) = answers.filter(|_| !stop.is_cancelled()) else {
                logger(&self.bus, job_id, &found[0].0.id)("warn", CLOSED.into());
                soft_stop.store(true, Ordering::SeqCst);
                return Ok(None);
            };
            for ((book, input), choice) in found.into_iter().zip(choices) {
                let log = logger(&self.bus, job_id, &book.id);
                let name = name_of(&input.info.path);
                let done = self.prepare_source(job_id, book, &input, &choice, &settings, &tools, &stop).await;
                if stop.is_cancelled() {
                    log("warn", STOPPED.into());
                    return Ok(None);
                }
                match done {
                    Ok(record) => {
                        let wanted: Vec<&str> = rows(&record, "languages").iter().map(|e| text(e, "name")).collect();
                        let state = label_of(SOURCE_STATES, text(&record["source"], "state"));
                        let state = format!("{}{}", state[..1].to_lowercase(), &state[1..]);
                        log("info", format!("📝 {name}: {state}; translating into {}", wanted.join(", ")));
                        ready.insert(book.id.clone(), input);
                    }
                    Err(e) => {
                        log("error", format!("❌ {name}: {e}"));
                        self.note_video(book, "failed", "");
                        failed.push(format!("{name}: {e}"));
                    }
                }
            }
        }
        Ok(Some((ready, failed)))
    }

    /// The run's settings and what to translate of each video. Without a window to ask (a headless server), or with
    /// "Don't ask again", the saved answers are used. None: a question was closed.
    async fn ask_about_videos(
        &self,
        job_id: &str,
        book_id: &str,
        videos: &[Video<'_>],
        cancel: &CancellationToken,
        slot: &AnswerSlot,
    ) -> Result<Option<(VideoSettings, Vec<SourceChoice>)>> {
        let mut settings = VideoSettings::load(&self.config);
        if !settings.ask_again || !glossarion_providers::download_confirm::can_ask() {
            let choices =
                videos.iter().map(|(i, s)| automatic_choice(i, s, &settings.source, &settings.source_language)).collect();
            return Ok(Some((settings, choices)));
        }
        let mut choices = vec![SourceChoice::transcribe(); videos.len()];
        let mut source = None;
        if let Some((at, question)) = source_question(videos, &settings) {
            let Some(answer) = source_answer(&self.ask_question(job_id, book_id, "Subtitles found", question, slot, cancel).await)
            else {
                return Ok(None);
            };
            choices = videos.iter().map(|(i, s)| automatic_choice(i, s, "existing", &answer.other_language)).collect();
            choices[at] = answer.choice.clone();
            settings.source_language = answer.other_language.clone();
            source = Some(answer);
        }
        let transcribe = choices.iter().any(SourceChoice::transcribes);
        let question = options_question(&self.config, &settings, transcribe);
        let Some(options) = options_answer(&self.ask_question(job_id, book_id, "Video translation", question, slot, cancel).await)
        else {
            return Ok(None);
        };
        let (settings, changed) = answered(&settings, source.as_ref(), &options, transcribe);
        self.config.patch(&changed)?;
        Ok(Some((settings, choices)))
    }

    /// The source subtitle of one video, made when it is not there yet; returns the record.
    async fn prepare_source(
        &self,
        job_id: &str,
        book: &BookRecord,
        input: &VideoInput,
        choice: &SourceChoice,
        settings: &VideoSettings,
        tools: &FfmpegTools,
        stop: &CancellationToken,
    ) -> Result<Value> {
        let folder = input.folder.clone();
        let record = begin(&folder, &input.info.path, choice, settings)?;
        if ready_source(&folder, &record).is_some() {
            return Ok(record);
        }
        let made = if choice.kind == "ocr" {
            self.read_video_pictures(job_id, book, input, choice, settings, tools, stop).await
        } else if !choice.transcribes() {
            let (folder, info, sidecars) = (folder.clone(), input.info.clone(), input.sidecars.clone());
            let (choice, tools, stop) = (choice.clone(), tools.clone(), stop.clone());
            blocking(move || existing_source(&folder, &info, &sidecars, &choice, &tools, &stop)).await
        } else if input.info.audio().is_empty() {
            Err(anyhow!("{} has no audio track and no subtitles that can be read as text.", name_of(&input.info.path)))
        } else {
            self.transcribe_video(job_id, book, input, settings, tools, stop).await
        };
        if let Err(e) = &made {
            if !stop.is_cancelled() {
                let error = e.to_string();
                change_record(&folder, |r| {
                    r["source"]["state"] = json!("failed");
                    r["source"]["error"] = json!(error);
                })?;
            }
        }
        made?;
        load_record(&folder).ok_or_else(|| anyhow!(NO_RECORD))
    }

    /// [`read_pictures`] with the model chosen under Settings > Subtitles.
    #[allow(clippy::too_many_arguments)]
    async fn read_video_pictures(
        &self,
        job_id: &str,
        book: &BookRecord,
        input: &VideoInput,
        choice: &SourceChoice,
        settings: &VideoSettings,
        tools: &FfmpegTools,
        stop: &CancellationToken,
    ) -> Result<PathBuf> {
        let log = logger(&self.bus, job_id, &book.id);
        let stream = chosen_track(&input.info, choice)?.clone();
        let spoken = if stream.language.is_empty() { language_code(&settings.source_language) } else { &stream.language }.to_string();
        let ocr = settings.ocr.clone();
        self.update_job_phase(job_id, "Reading subtitle pictures");
        // before the pictures are taken out, so a missing key is said at once
        let vision = match ocr.uses_keys() {
            true => Some(Arc::new(VisionReader::new(&self.config, &self.providers, &ocr, &self.bus, job_id, &book.id)?)),
            false => None,
        };
        log("info", format!("🖼️ Taking the subtitle pictures out of {}...", name_of(&input.info.path)));
        let pictures = {
            let (folder, info, stream, tools, stop, log) =
                (input.folder.clone(), input.info.clone(), stream.clone(), tools.clone(), stop.clone(), log.clone());
            blocking(move || picture_list(&folder, &info, &stream, &tools, &stop, &log)).await?
        };
        let open = |files: Vec<PathBuf>| {
            let (ocr, stop, log, data_dir) = (ocr.clone(), stop.clone(), log.clone(), self.data_dir.clone());
            async move {
                if let Some(vision) = vision {
                    let workers = ocr.workers;
                    let read: ReadPicture = Arc::new(move |path| {
                        let (vision, ocr, stop) = (vision.clone(), ocr.clone(), stop.clone());
                        Box::pin(async move { Ok(ocr.clean(&vision.read(&path, &stop).await?)) })
                    });
                    return Ok(PictureReader { read, workers, language: spoken });
                }
                let (reader, language) = {
                    let ocr = ocr.clone();
                    blocking(move || subtitle_ocr::open_local(&data_dir, &ocr, &spoken, &files, &log, &stop)).await?
                };
                let read: ReadPicture = Arc::new(move |path| {
                    let (reader, ocr) = (reader.clone(), ocr.clone());
                    Box::pin(blocking(move || Ok(ocr.clean(&reader.read(&path)?))))
                });
                Ok(PictureReader { read, workers: 1, language })
            }
        };
        read_pictures(&input.folder, &input.info, &stream, pictures, open, stop, &log).await
    }

    /// Transcribe the audio in parts, as many at once as the batch size, and write the transcript. Every part's
    /// answer is saved, so a later run sends only the parts that are missing.
    async fn transcribe_video(
        &self,
        job_id: &str,
        book: &BookRecord,
        input: &VideoInput,
        settings: &VideoSettings,
        tools: &FfmpegTools,
        stop: &CancellationToken,
    ) -> Result<PathBuf> {
        let (folder, name) = (input.folder.clone(), name_of(&input.info.path));
        let log = logger(&self.bus, job_id, &book.id);
        let record = load_record(&folder).unwrap_or_default();
        let done = |p: &Value| text(p, "status") == "done";
        if rows(&record, "parts").is_empty() || !rows(&record, "parts").iter().all(done) {
            self.update_job_phase(job_id, "Transcribing");
            let transcriber = Transcriber::new(&self.config, &self.data_dir, Some(&settings.backend))?;
            let wav = folder.join(SOURCE_FOLDER).join("audio.wav");
            log("info", format!("🎧 Taking the audio out of {name}..."));
            let max_seconds = video_media::seconds_that_fit(transcriber.max_part_bytes());
            let parts = {
                let (tools, stop, wav, info) = (tools.clone(), stop.clone(), wav.clone(), input.info.clone());
                let language = settings.source_language.clone();
                blocking(move || {
                    std::fs::create_dir_all(wav.parent().unwrap_or(Path::new(".")))?;
                    tools.extract_audio(&info, &wav, video_media::pick_audio(&info, &language), Some(&stop))?;
                    let duration = video_media::wav_seconds(&wav)?;
                    let mut parts =
                        plan_parts(&record, duration, max_seconds, || tools.detect_silences(&wav, Some(&stop)))?;
                    for part in parts.iter_mut().filter(|p| text(p, "status") != "done") {
                        part["status"] = json!("pending");
                    }
                    Ok(parts)
                })
                .await?
            };
            change_record(&folder, |r| r["parts"] = json!(parts))?;
            self.send_parts(&folder, &wav, &parts, book, settings, &transcriber, stop, &log).await?;
            let _ = std::fs::remove_file(&wav);
            if stop.is_cancelled() {
                bail!("Cancelled");
            }
            let record = load_record(&folder).unwrap_or_default();
            let all = rows(&record, "parts");
            let failed: Vec<&Value> = all.iter().filter(|p| !done(p)).collect();
            if !failed.is_empty() {
                let mut message = format!(
                    "{} of {} audio parts could not be transcribed. Run again to send only those.",
                    failed.len(),
                    all.len()
                );
                if let Some(error) = failed.iter().map(|p| text(p, "error")).find(|e| !e.is_empty()) {
                    message = format!("{message} {error}");
                }
                bail!(message);
            }
        }
        write_transcript(&folder, &input.info, &settings.source_language, &log)
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_parts(
        &self,
        folder: &Path,
        wav: &Path,
        parts: &[Value],
        book: &BookRecord,
        settings: &VideoSettings,
        transcriber: &Transcriber,
        stop: &CancellationToken,
        log: &(impl Fn(&str, String) + Clone + Send + Sync + 'static),
    ) -> Result<()> {
        let batch = crate::tsettings::TranslateSettings::load(&self.config);
        let workers = if batch.batch_enabled { batch.batch_size.max(1) } else { 1 };
        let mode = glossarion_core::glossary_rules::auto_glossary_mode(&self.config).unwrap_or_default();
        let terms: Vec<String> = if mode.trim().eq_ignore_ascii_case("no_glossary") {
            Vec::new()
        } else {
            // the glossary the user loaded for the file; its names help the transcription
            crate::glossary_files::apply_run_glossary(&self.config, &self.glossary, &self.bus, "", book, &mode);
            self.glossary.list(&book.id)?.into_iter().map(|t| t.source).collect()
        };
        let prompt = transcription::profile_prompt(&self.config);
        let lines: Arc<dyn Fn(String) + Send + Sync> = {
            let log = log.clone();
            Arc::new(move |line| log("info", line))
        };
        let waiting: Vec<usize> = (0..parts.len()).filter(|n| text(&parts[*n], "status") != "done").collect();
        log("info", format!("🎙️ Transcribing {} of {} audio part(s)", waiting.len(), parts.len()));
        let give_up = AtomicBool::new(false); // an answer every other part would get too (no key, declined download)
        let note = |number: usize, values: Value| {
            change_record(folder, |record| {
                if let (Some(part), Value::Object(values)) = (record["parts"][number].as_object_mut(), values) {
                    part.extend(values);
                }
            })
        };
        let (terms, prompt, lines, give_up, note) = (&terms, &prompt, &lines, &give_up, &note);
        let work = |number: usize| async move {
            if give_up.load(Ordering::SeqCst) || stop.is_cancelled() {
                return Ok(());
            }
            let mut path = wav.to_path_buf();
            if parts.len() > 1 {
                path = wav.with_file_name(format!("part_{:03}.wav", number + 1));
                let (from, to) = (wav.to_path_buf(), path.clone());
                let part = video_media::AudioPart {
                    index: number,
                    start: seconds(&parts[number], "start"),
                    end: seconds(&parts[number], "end"),
                };
                blocking(move || video_media::cut_wav(&from, &part, &to)).await?;
            }
            note(number, json!({"status": "in progress", "error": ""}))?;
            let request =
                AudioRequest { path: &path, language: &settings.source_language, prompt, glossary_terms: terms };
            let answer = transcriber.transcribe(request, stop, lines).await;
            if path != wav {
                let _ = std::fs::remove_file(&path);
            }
            match answer {
                Ok(cues) => {
                    let saved: Vec<Value> = cues.iter().map(|c| json!([c.start, c.end, c.text])).collect();
                    note(number, json!({"status": "done", "cues": saved}))?;
                    log("info", format!("🎙️ Part {}/{} transcribed ({} lines)", number + 1, parts.len(), cues.len()));
                }
                Err(_) if stop.is_cancelled() => {
                    note(number, json!({"status": "pending"}))?;
                }
                Err(e) => {
                    let message = e.to_string();
                    let everyone = [transcription::NO_API_KEYS, transcription::NO_LOCAL].contains(&message.as_str());
                    if everyone || e.downcast_ref::<SttStop>().is_some() {
                        give_up.store(true, Ordering::SeqCst);
                    }
                    log("error", format!("❌ Part {}/{} could not be transcribed: {message}", number + 1, parts.len()));
                    note(number, json!({"status": "failed", "error": message}))?;
                }
            }
            Ok::<(), anyhow::Error>(())
        };
        let results: Vec<Result<()>> =
            futures::stream::iter(waiting.into_iter().map(work)).buffer_unordered(workers).collect().await;
        results.into_iter().collect()
    }

    /// The video's one row in the library: `status` and the file to open.
    fn note_video(&self, book: &BookRecord, status: &str, file: &str) {
        if let Ok((_, chapters)) = self.progress.list_chapters(&book.id) {
            let mut row = chapters.into_iter().next().unwrap_or_else(|| import_row(&book.id, Path::new(&book.source_path)));
            row.output_file = file.to_string();
            let _ = self.progress.upsert_chapter(&row);
            let _ = self.progress.mark_status(&book.id, &row.key, status, "");
        }
    }

    /// The book of one language of a video, its batches following the source subtitle: a batch whose text changed is
    /// pending again, the others keep their translation.
    fn language_book(&self, video: &BookRecord, folder: &Path, source: &Path, tag: &str, name: &str) -> Result<BookRecord> {
        let id = format!("{}{LANGUAGE_BOOK_MARK}{tag}", video.id);
        let work = folder.join(tag);
        let cache = work.join(".source_chapters");
        std::fs::create_dir_all(&cache)?;
        let batches = book_formats::cue_batches(source)?;
        let (_, old) = self.progress.list_chapters(&id)?;
        let now = Utc::now().timestamp();
        let known = self.db.get_book(&id)?;
        let book = BookRecord {
            id: id.clone(),
            title: format!("{} · {name}", video.title),
            translated_title: None,
            author: String::new(),
            source_path: source.to_string_lossy().into_owned(),
            output_folder: work.to_string_lossy().into_owned(),
            cover_href: None,
            accent: video.accent.clone(),
            total_chapters: batches.len() as i64,
            completed_chapters: known.as_ref().map_or(0, |b| b.completed_chapters),
            status: known.as_ref().map_or_else(|| "ready".into(), |b| b.status.clone()),
            created_at: known.as_ref().map_or(now, |b| b.created_at),
            updated_at: now,
        };
        self.db.upsert_book(&book)?;
        for batch in &batches {
            let key = (batch.index + 1).to_string();
            let page = format!("sub_{:04}.html", batch.index + 1);
            let from = cache.join(&page);
            let exists = old.iter().any(|c| c.key == key);
            if exists && std::fs::read_to_string(&from).is_ok_and(|text| text == batch.html) {
                continue;
            }
            std::fs::write(&from, &batch.html)?;
            if exists {
                self.progress.reset_chapters_and_files(&id, &work, &[key], true)?;
            } else {
                let from = from.to_string_lossy().into_owned();
                self.progress.upsert_chapter(&row(&id, batch.index, batch.title.clone(), page.clone(), from, page))?;
            }
        }
        let gone: Vec<String> =
            old.into_iter().map(|c| c.key).filter(|k| k.parse::<usize>().map_or(true, |n| n > batches.len())).collect();
        if !gone.is_empty() {
            self.progress.reset_chapters_and_files(&id, &work, &gone, true)?;
            for key in &gone {
                self.db.delete_chapter_row(&id, key)?;
            }
        }
        crate::script_ban::note_inputs([(book.id.as_str(), book.source_path.as_str())]);
        Ok(book)
    }

    /// Nothing is left to do for the language: its file is there and no batch waits for a translation.
    fn language_finished(&self, book_id: &str, folder: &Path, entry: &Value) -> bool {
        text(entry, "status") == "done"
            && base_file(folder, entry).is_some()
            && self.progress.list_chapters(book_id).is_ok_and(|(_, rows)| !rows.is_empty() && rows.iter().all(|c| c.is_done()))
    }

    /// Translate one prepared video into every wanted language, then write the output. A language that fails does not
    /// stop the others; its error is returned at the end. False: something is missing.
    pub(crate) async fn run_video_book(
        &self,
        job_id: &str,
        video: &BookRecord,
        input: &VideoInput,
        options: &PipelineOptions,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
        answers: &AnswerSlot,
    ) -> Result<bool> {
        let folder = &input.folder;
        let log = logger(&self.bus, job_id, &video.id);
        let stopped = || cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst);
        let mode = glossarion_core::glossary_rules::auto_glossary_mode(&self.config).unwrap_or_else(|| "off".into());
        crate::glossary_files::apply_run_glossary(&self.config, &self.glossary, &self.bus, job_id, video, mode.trim());
        self.note_video(video, "in_progress", "");
        let record = load_record(folder).ok_or_else(|| anyhow!(NO_RECORD))?;
        let languages = rows(&record, "languages");
        let (mut complete, mut translated, mut error) = (true, false, None);
        for (number, entry) in languages.iter().enumerate() {
            if stopped() {
                break;
            }
            let (tag, name) = (text(entry, "tag"), text(entry, "name"));
            if languages.len() > 1 {
                log("info", format!("🌐 Language {}/{}: {name}", number + 1, languages.len()));
            }
            let source = source_path(folder, &record).ok_or_else(|| anyhow!(NO_RECORD))?;
            let book = self.language_book(video, folder, &source, tag, name)?;
            if self.language_finished(&book.id, folder, entry) {
                log("info", format!("⏭️ {name} is already translated: {}", text(entry, "file")));
                continue;
            }
            translated = true;
            match self.run_language(job_id, video, &book, options, cancel, soft_stop, answers).await {
                Ok(done) => complete &= done,
                Err(e) => {
                    log("error", format!("❌ {name}: {e}"));
                    error = error.or(Some(e));
                }
            }
        }
        if stopped() {
            self.note_video(video, "pending", "");
            return Ok(false);
        }
        let record = load_record(folder).unwrap_or_default();
        let output = &record["output"];
        let there = match text(output, "status") {
            "files written" => true,
            "muxed" => folder.join(text(output, "file")).is_file(),
            _ => false,
        };
        let files = rows(&record, "languages").iter().all(|e| folder.join(first_of(e, ["file", "tag"])).is_file());
        if !translated && there && files {
            log("info", format!("⏭️ The output is already there: {}", folder.join(text(output, "file")).display()));
            self.note_output(job_id, video, &record);
            return Ok(true);
        }
        let written = self.finish_video(job_id, video, folder, Some(input.info.clone()), None, cancel, soft_stop).await;
        match error {
            Some(e) => Err(e),
            None => Ok(written? && complete),
        }
    }

    /// One language: the normal subtitle run with the video's glossary, then its file beside the video's others. An
    /// error is in the record too.
    #[allow(clippy::too_many_arguments)]
    async fn run_language(
        &self,
        job_id: &str,
        video: &BookRecord,
        book: &BookRecord,
        options: &PipelineOptions,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
        answers: &AnswerSlot,
    ) -> Result<bool> {
        let folder = PathBuf::from(&video.output_folder);
        let (_, tag) = language_book_parts(&book.id).ok_or_else(|| anyhow!(NO_RECORD))?;
        let record = change_language(&folder, tag, json!({"status": "in progress", "error": ""}))?;
        let languages = rows(&record, "languages");
        let at = languages.iter().position(|e| text(e, "tag") == tag).ok_or_else(|| anyhow!(NO_RECORD))?;
        let first = at == 0;
        let base = format!("{tag}/{}.{tag}{}", stem_of(Path::new(&video.source_path)), extension_of(Path::new(&book.source_path)));
        let engine = self.for_language(languages, at);
        let terms = as_new_terms(self.glossary.list(&video.id)?);
        if !terms.is_empty() {
            self.glossary.replace_all(&book.id, &terms)?;
            let _ = self.glossary.export_book_files(&book.id, Path::new(&book.output_folder));
        }
        let mut options = PipelineOptions { auto_compile: Some(false), ..options.clone() };
        options.skip_glossary_extract |= !first;
        let mut result = engine.run_pipeline_for_book(job_id, &book.id, &options, cancel, soft_stop, answers).await;
        if cancel.is_cancelled() {
            let _ = self.progress.restore_in_progress_to_previous(&book.id);
        }
        if first {
            let made = as_new_terms(self.glossary.list(&book.id)?);
            if !made.is_empty() {
                self.glossary.replace_all(&video.id, &made)?;
                let _ = self.glossary.export_book_files(&video.id, &folder);
            }
        }
        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            change_language(&folder, tag, json!({"status": "pending"}))?;
            return Ok(false);
        }
        let missing = self.missing_batches(book)?;
        if result.is_ok() && missing == 0 {
            result = engine.make_language_file(job_id, book, &folder.join(&base), cancel).await;
            if result.is_err() && cancel.is_cancelled() {
                change_language(&folder, tag, json!({"status": "pending"}))?;
                return Ok(false);
            }
            if result.is_ok() {
                change_language(&folder, tag, json!({"base": base}))?;
                result = publish_language(&folder, tag).map(|path| {
                    let file = path.to_string_lossy().into_owned();
                    logger(&self.bus, job_id, &video.id)("info", format!("📝 {}: {file}", text(&languages[at], "name")));
                    self.push_job_output(job_id, file);
                });
            }
        }
        let error = match &result {
            Err(e) => e.to_string(),
            Ok(()) if missing > 0 => format!("{missing} batch(es) could not be translated. Run again to send only those."),
            Ok(()) => String::new(),
        };
        if error.is_empty() {
            change_language(&folder, tag, json!({"status": "done"}))?;
        } else {
            change_language(&folder, tag, json!({"status": "failed", "error": error}))?;
            self.note_video(video, "failed", "");
        }
        result.map(|_| error.is_empty())
    }

    /// The batches of a language without a translation.
    fn missing_batches(&self, book: &BookRecord) -> Result<usize> {
        let work = Path::new(&book.output_folder);
        let (_, chapters) = self.progress.list_chapters(&book.id)?;
        let translated = |c: &ChapterProgress| (c.is_completed() || c.status == "qa_failed") && work.join(&c.output_file).is_file();
        Ok(chapters.iter().filter(|c| !translated(c)).count())
    }

    /// Build the language's subtitle file from its batches (`self` has the language's settings).
    async fn make_language_file(&self, job_id: &str, book: &BookRecord, target: &Path, cancel: &CancellationToken) -> Result<()> {
        let made = self.compile_book_output_inline(job_id, book, cancel, false).await?;
        std::fs::rename(&made, target).map_err(|e| anyhow!("{}: {e}", target.display()))
    }

    /// The last step ([`write_output`]) and the video's row in the library.
    async fn finish_video(
        &self,
        job_id: &str,
        video: &BookRecord,
        folder: &Path,
        info: Option<MediaInfo>,
        settings: Option<VideoSettings>,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
    ) -> Result<bool> {
        self.update_job_phase(job_id, "Writing the output");
        let (stop, _guard) = stop_token(cancel, soft_stop);
        let log = logger(&self.bus, job_id, &video.id);
        let (to, data_dir, token, lines) = (folder.to_path_buf(), self.data_dir.clone(), stop.clone(), log.clone());
        let written = blocking(move || write_output(&to, &data_dir, info.as_ref(), settings.as_ref(), &token, &lines)).await;
        let record = load_record(folder).unwrap_or_default();
        self.note_output(job_id, video, &record);
        match written {
            Ok(_) => Ok(true),
            Err(_) if stop.is_cancelled() => Ok(false),
            Err(e) => {
                log("error", format!("❌ {e}"));
                Err(e)
            }
        }
    }

    fn note_output(&self, job_id: &str, video: &BookRecord, record: &Value) {
        let output = &record["output"];
        let all_done = rows(record, "languages").iter().all(|e| text(e, "status") == "done");
        let file = match text(output, "status") {
            "muxed" => text(output, "file"),
            "files written" => rows(record, "languages").iter().map(|e| text(e, "file")).find(|f| !f.is_empty()).unwrap_or(""),
            _ => "",
        };
        if !file.is_empty() {
            self.push_job_output(job_id, Path::new(&video.output_folder).join(file).to_string_lossy().into_owned());
        }
        let status = match (file.is_empty(), all_done) {
            (false, true) => "completed",
            _ if text(output, "status") == "failed" => "failed",
            _ => "pending",
        };
        self.note_video(video, status, file);
    }

    /// A run of one language's book (its batches were picked in its own progress): that language, then the output.
    pub(crate) async fn run_language_book(
        &self,
        job_id: &str,
        book: &BookRecord,
        options: &PipelineOptions,
        cancel: &CancellationToken,
        soft_stop: &Arc<AtomicBool>,
        answers: &AnswerSlot,
    ) -> Result<bool> {
        let (video, folder, _) = self.video_of(&book.id)?;
        let done = self.run_language(job_id, &video, book, options, cancel, soft_stop, answers).await?;
        if cancel.is_cancelled() || soft_stop.load(Ordering::SeqCst) {
            return Ok(false);
        }
        Ok(self.finish_video(job_id, &video, &folder, None, None, cancel, soft_stop).await? && done)
    }

    // ---- the Progress manager -------------------------------------------------------------------

    /// `(the video's book, its folder, its record)` for a video or one of its languages.
    fn video_of(&self, book_ref: &str) -> Result<(BookRecord, PathBuf, Option<Value>)> {
        let id = language_book_parts(book_ref).map_or(book_ref, |(video, _)| video);
        let book = self.db.get_book(id)?.ok_or_else(|| anyhow!("Book not found: {book_ref}"))?;
        let folder = PathBuf::from(&book.output_folder);
        let record = load_record(&folder);
        Ok((book, folder, record))
    }

    /// The books of a video's languages, in the record's order; None: `book` is not a video.
    pub(crate) fn video_language_books(&self, book: &BookRecord) -> Result<Option<Vec<BookRecord>>> {
        if !is_video_book(book, self.progress.list_chapters(&book.id)?.1.len()) {
            return Ok(None);
        }
        let record = load_record(Path::new(&book.output_folder)).unwrap_or_default();
        let mut books = Vec::new();
        for entry in rows(&record, "languages") {
            books.extend(self.db.get_book(&format!("{}{LANGUAGE_BOOK_MARK}{}", book.id, text(entry, "tag")))?);
        }
        Ok(Some(books))
    }

    /// The video's page: its [`stage_rows`]; a language that has been started names its book.
    pub fn video_progress(&self, book_ref: &str) -> Result<Value> {
        let (book, folder, record) = self.video_of(book_ref)?;
        let mut stages = record.as_ref().map(stage_rows).unwrap_or_default();
        for stage in stages.iter_mut() {
            let detail = text(stage, "detail").to_string();
            let file = match text(stage, "kind") {
                "source" => folder.join(SOURCE_FOLDER).join(&detail),
                "language" => {
                    let id = format!("{}{LANGUAGE_BOOK_MARK}{}", book.id, text(stage, "key"));
                    if self.db.get_book(&id)?.is_some() {
                        stage["book_id"] = json!(id);
                    }
                    folder.join(&detail)
                }
                _ => folder.join(&detail),
            };
            if !detail.is_empty() && file.is_file() {
                stage["path"] = json!(file.to_string_lossy());
            }
        }
        Ok(json!({"book_id": book.id, "title": book.title, "folder": book.output_folder, "stages": stages}))
    }

    fn change_allowed(&self) -> Result<()> {
        if !self.is_idle() {
            bail!("A job is already running");
        }
        Ok(())
    }

    /// "Retranslate language": the next run translates all of it again. None: every language.
    pub fn retranslate_video(&self, book_ref: &str, tag: Option<&str>) -> Result<()> {
        self.change_allowed()?;
        let (video, folder, record) = self.video_of(book_ref)?;
        let record = record.ok_or_else(|| anyhow!(NO_RECORD))?;
        let tags: Vec<&str> =
            rows(&record, "languages").iter().map(|e| text(e, "tag")).filter(|t| tag.map_or(true, |wanted| wanted == *t)).collect();
        if tags.is_empty() {
            bail!(NO_RECORD);
        }
        for tag in &tags {
            let id = format!("{}{LANGUAGE_BOOK_MARK}{tag}", video.id);
            self.progress.reset_chapters_and_files(&id, &folder.join(tag), &[], true)?;
        }
        change_record(&folder, |r| {
            for tag in &tags {
                languages_pending(r, Some(tag));
            }
        })?;
        self.note_video(&video, "pending", "");
        Ok(())
    }

    /// Batches of one language were set back to pending in its own progress: the video's page says so too.
    pub fn language_batches_reset(&self, book_ref: &str) -> Result<()> {
        if let (Some((_, tag)), (video, folder, Some(_))) = (language_book_parts(book_ref), self.video_of(book_ref)?) {
            change_record(&folder, |r| languages_pending(r, Some(tag)))?;
            self.note_video(&video, "pending", "");
        }
        Ok(())
    }

    /// "Transcribe again": the next run sends these parts, rebuilds the transcript and translates the batches that
    /// cover them.
    pub fn retranscribe_video(&self, book_ref: &str, numbers: &[usize]) -> Result<()> {
        self.change_allowed()?;
        let (video, folder, record) = self.video_of(book_ref)?;
        let record = record.ok_or_else(|| anyhow!(NO_RECORD))?;
        let parts = rows(&record, "parts");
        let numbers: Vec<usize> = numbers.iter().copied().filter(|n| *n < parts.len()).collect();
        if numbers.is_empty() {
            bail!(NO_RECORD);
        }
        let spans: Vec<(f64, f64)> = numbers.iter().map(|n| (seconds(&parts[*n], "start"), seconds(&parts[*n], "end"))).collect();
        let keys = source_path(&folder, &record).map(|p| batches_between(&p, &spans)).unwrap_or_default();
        if !keys.is_empty() {
            for entry in rows(&record, "languages") {
                let tag = text(entry, "tag");
                let id = format!("{}{LANGUAGE_BOOK_MARK}{tag}", video.id);
                self.progress.reset_chapters_and_files(&id, &folder.join(tag), &keys, true)?;
            }
        }
        change_record(&folder, |r| {
            for (number, (start, end)) in numbers.iter().zip(&spans) {
                r["parts"][*number] = json!({"start": start, "end": end, "status": "pending"});
            }
            r["source"]["state"] = json!("pending");
            languages_pending(r, None);
        })?;
        self.note_video(&video, "pending", "");
        Ok(())
    }

    /// "Read the pictures again": the next run reads every picture and translates the lines that changed.
    pub fn reread_video(&self, book_ref: &str) -> Result<()> {
        self.change_allowed()?;
        let (video, folder, record) = self.video_of(book_ref)?;
        if record.as_ref().map_or(true, |r| rows(r, "pictures").is_empty()) {
            bail!(NO_RECORD);
        }
        change_record(&folder, |r| {
            pictures_pending(r);
            languages_pending(r, None);
        })?;
        self.note_video(&video, "pending", "");
        Ok(())
    }

    /// "Make the output again": the files of the finished languages from their batches, then the output with the
    /// settings of now, as a job.
    pub fn submit_video_output(&self, book_ref: &str) -> Result<JobInfo> {
        let (video, folder, record) = self.video_of(book_ref)?;
        let record = record.ok_or_else(|| anyhow!(NO_RECORD))?;
        let job_id = uuid::Uuid::new_v4().to_string();
        let info = JobInfo {
            id: job_id.clone(),
            kind: "compile".into(),
            state: "running".into(),
            phase: "Writing the output".into(),
            inputs: vec![video.source_path.clone()],
            progress: JobProgress::default(),
            started: Utc::now().timestamp_millis() as f64 / 1000.0,
            finished: None,
            error: None,
            outputs: Vec::new(),
            question: None,
        };
        let (cancel, soft_stop, _) = self.register_run(info.clone())?;
        let (engine, settings) = (self.clone(), VideoSettings::load(&self.config));
        tokio::spawn(async move {
            let work = async {
                for (number, entry) in rows(&record, "languages").iter().enumerate() {
                    let id = format!("{}{LANGUAGE_BOOK_MARK}{}", video.id, text(entry, "tag"));
                    let file = first_of(entry, ["base", "file"]);
                    let Some(book) = engine.db.get_book(&id)?.filter(|_| text(entry, "status") == "done" && !file.is_empty()) else {
                        continue;
                    };
                    if engine.missing_batches(&book)? == 0 {
                        let language = engine.for_language(rows(&record, "languages"), number);
                        language.make_language_file(&job_id, &book, &folder.join(file), &cancel).await?;
                    }
                }
                engine.finish_video(&job_id, &video, &folder, None, Some(settings), &cancel, &soft_stop).await.map(|_| ())
            };
            let result = work.await;
            engine.finish_job(&job_id, result);
        });
        Ok(info)
    }
}

/// The keys of the batches of a source subtitle whose lines are shown inside one of `spans` (seconds).
fn batches_between(source: &Path, spans: &[(f64, f64)]) -> Vec<String> {
    static TIMING: OnceLock<Regex> = OnceLock::new();
    let Ok(bytes) = std::fs::read(source) else { return Vec::new() };
    let (content, _) = glossarion_core::subtitle_formats::decode_subtitle(&bytes);
    let timing = regex(&TIMING, r"(\d+):(\d+):(\d+)[,.](\d+) --> (\d+):(\d+):(\d+)[,.](\d+)");
    let mut batches: BTreeMap<usize, bool> = BTreeMap::new();
    for (n, cue) in glossarion_core::srt::parse_subtitles(&content).cues.iter().enumerate() {
        let Some(m) = timing.captures(&cue.timing) else { continue };
        let start = clock(&m[1], &m[2], &m[3], &m[4]) as f64 / 1000.0;
        let end = clock(&m[5], &m[6], &m[7], &m[8]) as f64 / 1000.0;
        *batches.entry(n / book_formats::CUES_PER_BATCH).or_default() |= spans.iter().any(|(a, b)| start < *b && end > *a);
    }
    batches.into_iter().filter(|(_, inside)| *inside).map(|(n, _)| (n + 1).to_string()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::video_media::Stream;
    use glossarion_core::db::Db;

    fn cases() -> Value {
        serde_json::from_str(include_str!("../../../../../tests/fixtures/video_job_cases.json")).unwrap()
    }

    fn config(values: &Value) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        cfg.with_values(values.as_object().unwrap().clone())
    }

    fn info_of(case: &Value) -> MediaInfo {
        let streams = rows(case, "streams")
            .iter()
            .map(|s| Stream {
                index: s["index"].as_u64().unwrap() as u32,
                kind: text(s, "kind").into(),
                codec: text(s, "codec").into(),
                position: 0,
                language: text(s, "language").into(),
                title: text(s, "title").into(),
                flags: rows(s, "flags").iter().map(|f| f.as_str().unwrap().into()).collect(),
                ..Default::default()
            })
            .collect();
        MediaInfo { path: text(case, "path").into(), streams, ..Default::default() }
    }

    fn sidecars_of(case: &Value) -> Vec<SubtitleSource> {
        rows(case, "sidecars")
            .iter()
            .map(|s| SubtitleSource {
                codec: text(s, "codec").into(),
                language: text(s, "language").into(),
                title: String::new(),
                default: s["default"].as_bool().unwrap_or(false),
                forced: false,
                stream: None,
                path: Some(text(s, "path").into()),
            })
            .collect()
    }

    #[test]
    fn names_settings_and_lyrics_match_python() {
        let c = cases();
        for case in rows(&c, "tags") {
            assert_eq!(language_tag(text(case, "name")), text(case, "tag"));
        }
        for case in rows(&c, "settings") {
            assert_eq!(json!(VideoSettings::load(&config(&case["config"]))), case["settings"]);
        }
        for case in rows(&c, "lyrics") {
            assert_eq!(lyrics_to_srt(text(case, "text"), text(case, "extension")), text(case, "srt"));
        }
        let python = include_str!("../../../../../src/language_options.py");
        let names: Vec<&str> = python.lines().filter_map(|l| l.trim().strip_prefix('"')?.strip_suffix("\",")).collect();
        assert_eq!(names, TARGET_LANGUAGES);
    }

    #[test]
    fn the_questions_and_answers_match_python() {
        let c = cases();
        for case in rows(&c, "sources") {
            let settings = VideoSettings::load(&config(&case["config"]));
            let videos: Vec<_> = rows(case, "videos").iter().map(|v| (info_of(v), sidecars_of(v))).collect();
            let list: Vec<Video> = videos.iter().map(|(i, s)| (i, s.as_slice())).collect();
            let automatic: Vec<_> =
                list.iter().map(|(i, s)| automatic_choice(i, s, &settings.source, &settings.source_language)).collect();
            assert_eq!(json!(automatic), case["automatic"]);
            let question = source_question(&list, &settings);
            assert_eq!(question.as_ref().map_or(-1, |(at, _)| *at as i64), case["at"].as_i64().unwrap());
            if let Some((_, question)) = question {
                for (key, value) in case["question"].as_object().unwrap() {
                    assert_eq!(&question[key], value, "{key}");
                }
            }
        }
        for case in rows(&c, "options") {
            let cfg = config(&case["config"]);
            let transcribe = case["transcribe"].as_bool().unwrap();
            let question = options_question(&cfg, &VideoSettings::load(&cfg), transcribe);
            for key in ["transcribe", "backend", "backends", "api_entry", "audio_language", "output_mode"] {
                assert_eq!(question[key], case[key], "{key}");
            }
            let languages = rows(&question, "languages");
            assert_eq!(json!(languages.len()), case["count"]);
            assert_eq!(json!(languages.iter().take(4).map(|l| &l[0]).collect::<Vec<_>>()), case["first"]);
            assert_eq!(json!(languages.iter().filter(|l| l[1] == true).map(|l| &l[0]).collect::<Vec<_>>()), case["ticked"]);
        }
        for case in rows(&c, "answers") {
            let (source, options) = (source_answer(&case["source"]), options_answer(&case["options"]).unwrap());
            let settings = VideoSettings::load(&config(&json!({})));
            let (result, changed) = answered(&settings, source.as_ref(), &options, case["transcribe"].as_bool().unwrap());
            assert_eq!(Value::Object(changed.clone()), case["changed"]);
            let loaded = VideoSettings::load(&config(&Value::Object(changed)));
            assert_eq!(loaded, VideoSettings { backend: loaded.backend.clone(), ..result });
        }
        assert!(source_answer(&Value::Null).is_none() && options_answer(&json!(false)).is_none());
    }

    #[test]
    fn other_tracks_or_another_order_is_another_output() {
        for case in rows(&cases(), "output_again") {
            let tmp = tempfile::tempdir().unwrap();
            let (video, folder) = (tmp.path().join("ep01.mkv"), tmp.path().join("out"));
            std::fs::write(&video, "video").unwrap();
            let start = |key: &str| {
                let settings = VideoSettings::load(&config(&json!({"video_output_languages": case[key]})));
                begin(&folder, &video, &SourceChoice::transcribe(), &settings).unwrap()
            };
            start("before");
            change_record(&folder, |r| {
                r["output"]["status"] = json!("muxed");
                r["output"]["file"] = json!("ep01.translated.mkv");
            })
            .unwrap();
            let output = &start("after")["output"];
            assert_eq!((text(output, "status"), text(output, "file")), (text(case, "status"), "ep01.translated.mkv"), "{case}");
        }
    }

    #[test]
    fn another_output_setting_is_another_output() {
        for case in rows(&cases(), "output_settings") {
            let tmp = tempfile::tempdir().unwrap();
            let (video, folder) = (tmp.path().join("ep01.mkv"), tmp.path().join("out"));
            std::fs::write(&video, "video").unwrap();
            let start = |values: &Value| {
                let settings = VideoSettings::load(&config(values));
                begin(&folder, &video, &SourceChoice::transcribe(), &settings).unwrap()
            };
            start(&json!({}));
            change_record(&folder, |r| r["output"]["status"] = json!("muxed")).unwrap();
            assert_eq!(text(&start(&case["config"])["output"], "status"), text(case, "status"), "{case}");
        }
    }

    #[test]
    fn a_language_is_published_with_its_style() {
        let tmp = tempfile::tempdir().unwrap();
        let (video, folder) = (tmp.path().join("ep01.mkv"), tmp.path().join("out"));
        std::fs::write(&video, "video").unwrap();
        let settings = |values: Value| VideoSettings::load(&config(&values));
        let plain = settings(json!({"video_output_mode": "files"}));
        begin(&folder, &video, &SourceChoice::transcribe(), &plain).unwrap();
        std::fs::create_dir_all(folder.join("en")).unwrap();
        std::fs::write(folder.join("en/ep01.en.srt"), "1\n00:00:01,000 --> 00:00:03,000\nHello\n").unwrap();
        change_language(&folder, "en", json!({"status": "done", "base": "en/ep01.en.srt"})).unwrap();
        let file = || text(&load_record(&folder).unwrap()["languages"][0], "file").to_string();
        let write = |settings: Option<&VideoSettings>| {
            write_output(&folder, tmp.path(), None, settings, &CancellationToken::new(), &|_, _| {}).unwrap();
            std::fs::read_to_string(folder.join(file())).unwrap()
        };
        assert!(write(None).contains("Hello") && file() == "ep01.en.srt");
        std::fs::write(folder.join("ep01.en.srt"), "edited").unwrap();
        assert_eq!(write(None), "edited", "the same settings: a file edited by hand stays");
        let style = "Style: Mine,Arial,70,&H0000FFFF";
        let styled = settings(json!({
            "video_output_mode": "files", "video_subtitle_style_mode": "custom", "video_subtitle_style": style,
        }));
        assert!(write(Some(&styled)).contains("Style: Default,Arial,70,&H0000FFFF"));
        assert!(file() == "ep01.en.ass" && !folder.join("ep01.en.srt").exists());
        let vtt = settings(json!({"video_output_mode": "files", "video_subtitle_output_format": "vtt"}));
        assert!(write(Some(&vtt)).starts_with("WEBVTT") && folder.join("en/ep01.en.srt").is_file());
        // "Override styles" puts the plain style on an ASS file too, and leaves the others alone
        let flat = settings(json!({
            "video_output_mode": "files", "video_subtitle_style_mode": "custom", "video_subtitle_override_styles": true,
        }));
        assert!(write(Some(&flat)).starts_with("1\n") && file() == "ep01.en.srt");
        let cases: Value =
            serde_json::from_str(include_str!("../../../../../tests/fixtures/subtitle_style_cases.json")).unwrap();
        std::fs::write(folder.join("en/ep01.en.ass"), text(&cases["texts"], "ass")).unwrap();
        change_language(&folder, "en", json!({"base": "en/ep01.en.ass"})).unwrap();
        let made = write(Some(&flat));
        assert!(made.contains("Style: Sign,Arial,40") && !made.contains("Impact"), "{made}");
    }

    #[test]
    fn an_edited_file_beside_the_video_is_a_new_source() {
        let tmp = tempfile::tempdir().unwrap();
        let (video, folder, beside) = (tmp.path().join("ep01.mkv"), tmp.path().join("out"), tmp.path().join("ep01.ja.srt"));
        std::fs::write(&video, "video").unwrap();
        let info = MediaInfo { path: video.clone(), duration: 20.0, ..Default::default() };
        let settings = VideoSettings::load(&config(&json!({})));
        let choice = SourceChoice { kind: "file".into(), index: -1, path: beside.to_string_lossy().into_owned() };
        let tools = FfmpegTools { ffmpeg: "ffmpeg".into(), ffprobe: "ffprobe".into() }; // not used for a file
        let prepare = |words: &str| {
            std::fs::write(&beside, format!("1\n00:00:01,000 --> 00:00:03,000\n{words}\n")).unwrap();
            let record = begin(&folder, &video, &choice, &settings).unwrap();
            let ready = ready_source(&folder, &record);
            let made = ready.is_none();
            let path = ready.unwrap_or_else(|| {
                existing_source(&folder, &info, &video_media::find_sidecars(&video), &choice, &tools, &CancellationToken::new()).unwrap()
            });
            assert!(std::fs::read_to_string(path).unwrap().contains(words));
            (made, text(&load_record(&folder).unwrap()["languages"][0], "status").to_string())
        };
        assert_eq!(prepare("old"), (true, "pending".into()));
        change_language(&folder, "en", json!({"status": "done"})).unwrap();
        assert_eq!(prepare("old"), (false, "done".into()));
        assert_eq!(prepare("new"), (true, "pending".into()));
    }

    /// A picture track of the record in `tmp`, its pictures already taken out.
    fn picture_track(tmp: &Path, settings: &VideoSettings) -> (PathBuf, MediaInfo, Stream) {
        let (video, folder) = (tmp.join("ep01.mkv"), tmp.join("out"));
        std::fs::write(&video, "video").unwrap();
        let stream = Stream { index: 2, kind: "subtitle".into(), codec: "hdmv_pgs_subtitle".into(), ..Default::default() };
        begin(&folder, &video, &SourceChoice::track(&stream), settings).unwrap();
        let place = folder.join(SOURCE_FOLDER).join(PICTURES_FOLDER);
        std::fs::create_dir_all(&place).unwrap();
        let pictures: Vec<Value> = [(1000, 2000), (2050, 3000), (4000, 5000), (6000, 7000)]
            .map(|(start, end)| {
                std::fs::write(place.join(format!("{start}.png")), "png").unwrap();
                json!({"start": start, "end": end, "file": format!("{start}.png"), "status": "pending", "text": "", "error": ""})
            })
            .to_vec();
        save_pictures(&folder, &pictures).unwrap();
        (folder, MediaInfo { path: video, streams: vec![stream.clone()], ..Default::default() }, stream)
    }

    #[tokio::test]
    async fn pictures_become_the_source_subtitle_and_only_the_missing_ones_are_read_again() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = VideoSettings::load(&config(&json!({})));
        let (folder, info, stream) = picture_track(tmp.path(), &settings);
        let tools = FfmpegTools { ffmpeg: "ffmpeg".into(), ffprobe: "ffprobe".into() }; // the pictures are there
        let token = CancellationToken::new();
        let asked = Arc::new(Mutex::new(Vec::<String>::new()));
        let run = |failing: &'static str| {
            let (asked, folder, info, stream) = (asked.clone(), folder.clone(), info.clone(), stream.clone());
            let pictures = picture_list(&folder, &info, &stream, &tools, &token, &|_, line| println!("{line}")).unwrap();
            let token = token.clone();
            async move {
                asked.lock().unwrap().clear();
                let read: ReadPicture = Arc::new(move |path| {
                    let name = stem_of(&path);
                    asked.lock().unwrap().push(name.clone());
                    Box::pin(async move {
                        match name.as_str() {
                            n if n == failing => bail!("the service is down"),
                            "1000" | "2050" => Ok("안녕".into()),
                            "4000" => Ok(String::new()),
                            _ => Ok("잘 가".to_string()),
                        }
                    })
                });
                let open = |_| async { Ok(PictureReader { read, workers: 3, language: "ko".into() }) };
                read_pictures(&folder, &info, &stream, pictures, open, &token, &|_, _| {}).await
            }
        };
        let error = run("6000").await.unwrap_err().to_string();
        assert_eq!(error, "1 of 4 subtitle pictures could not be read. Run again to read only those. the service is down");
        let row = |record: &Value| stage_rows(record)[1].clone();
        let failed = row(&load_record(&folder).unwrap());
        assert_eq!((text(&failed, "kind"), text(&failed, "status")), ("pictures", "failed"));
        assert_eq!(text(&failed, "detail"), "3 of 4 read, 1 failed: the service is down");

        let path = run("").await.unwrap();
        assert_eq!(*asked.lock().unwrap(), ["6000"]);
        let srt = std::fs::read_to_string(&path).unwrap();
        assert_eq!(srt.trim(), "1\n00:00:01,000 --> 00:00:03,000\n안녕\n\n2\n00:00:06,000 --> 00:00:07,000\n잘 가");
        let record = load_record(&folder).unwrap();
        assert_eq!((text(&record["source"], "state"), text(&record["source"], "language")), ("read", "ko"));
        assert_eq!(text(&row(&record), "detail"), "4 of 4 read");
        assert_eq!(ready_source(&folder, &record), Some(path));

        // another way to read them is another subtitle; another output setting is not
        let start = |values: Value| {
            begin(&folder, &info.path, &SourceChoice::track(&stream), &VideoSettings::load(&config(&values))).unwrap()
        };
        assert!(ready_source(&folder, &start(json!({"video_output_mode": "files", "video_ocr_workers": 9}))).is_some());
        let record = start(json!({"video_ocr_model": "qota"}));
        assert!(ready_source(&folder, &record).is_none());
        assert!(rows(&record, "pictures").iter().all(|p| text(p, "status") == "pending" && text(p, "text").is_empty()));
        assert_eq!(rows(&record, "pictures").len(), 4, "the pictures stay");
    }

    #[test]
    fn the_glossary_is_in_the_first_language() {
        let cfg = config(&json!({"output_language": "English", "glossary_target_language": "English"}));
        for name in ["French", "Korean"] {
            let values = language_values(&cfg, name, "French");
            assert_eq!((&values["output_language"], &values["glossary_target_language"]), (&json!(name), &json!("French")));
            assert_eq!(values.contains_key("enable_unified_glossary"), name == "Korean");
        }
    }

    #[test]
    fn the_record_continues_an_earlier_run() {
        let tmp = tempfile::tempdir().unwrap();
        let (video, folder) = (tmp.path().join("ep01.mkv"), tmp.path().join("out"));
        std::fs::write(&video, "video").unwrap();
        let mut settings = VideoSettings { languages: vec!["English".into(), "Korean".into()], ..VideoSettings::load(&config(&json!({}))) };
        settings.source_language = "ko".into();
        let start = |settings: &VideoSettings| begin(&folder, &video, &SourceChoice::transcribe(), settings).unwrap();
        start(&settings);
        let silences = || Ok(vec![(8.0, 9.0)]);
        let parts = plan_parts(&load_record(&folder).unwrap(), 20.0, 12.0, silences).unwrap();
        assert_eq!(parts.iter().map(|p| seconds(p, "end")).collect::<Vec<_>>(), [8.5, 20.0]);
        change_record(&folder, |r| {
            r["parts"] = json!(parts);
            r["parts"][0]["status"] = json!("done");
            r["parts"][0]["cues"] = json!([[1000, 2000, "하나"], [3000, 4000, "둘"]]);
        })
        .unwrap();
        let record = start(&settings);
        // a service that takes shorter parts: only the unfinished part is cut again
        let again = plan_parts(&record, 20.0, 8.0, silences).unwrap();
        assert_eq!((again.len(), text(&again[0], "status"), seconds(&again[1], "start")), (3, "done", 8.5));
        assert_eq!(text(&stage_rows(&record)[1], "label"), "Audio part 1 · 0:00 to 0:08");
        change_record(&folder, |r| r["parts"] = json!([again[0]])).unwrap();
        let info = MediaInfo { path: video.clone(), duration: 20.0, ..Default::default() };
        let path = write_transcript(&folder, &info, "ko", &|_, _| {}).unwrap();
        assert!(std::fs::read_to_string(&path).unwrap().contains("00:00:03,000 --> 00:00:04,000\n둘"));
        assert!(folder.join("ep01.original.srt").is_file(), "ep01.ko.srt is the Korean translation");
        assert_eq!(ready_source(&folder, &load_record(&folder).unwrap()), Some(path.clone()));
        assert_eq!(batches_between(&path, &[(0.0, 1.5)]), ["1"]);
        assert!(batches_between(&path, &[(4.5, 9.0)]).is_empty());

        // without ffmpeg only the files can be written
        let no_log = |_: &str, _: String| {};
        let token = CancellationToken::new();
        let write = || write_output(&folder, tmp.path(), None, None, &token, &no_log);
        assert_eq!(write().unwrap_err().to_string(), NO_LANGUAGE_DONE);
        std::fs::write(folder.join("ep01.en.srt"), "1\n").unwrap();
        change_language(&folder, "en", json!({"status": "done", "file": "ep01.en.srt"})).unwrap();
        settings.output_mode = "files".into();
        assert_eq!(text(&start(&settings)["output"], "status"), "pending");
        assert_eq!(write().unwrap(), folder);
        let record = load_record(&folder).unwrap();
        assert_eq!(text(stage_rows(&record).last().unwrap(), "text"), "Files written");

        // another language of the audio is another transcript
        settings.source_language = "ja".into();
        let record = start(&settings);
        assert_eq!((rows(&record, "parts").len(), text(&record["source"], "state")), (0, "pending"));
        assert_eq!(text(&record["languages"][0], "status"), "done", "until the new transcript is there and differs");
    }
}
