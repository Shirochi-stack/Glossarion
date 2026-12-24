//! Video and audio files for the subtitle feature: read their tracks, find subtitle files beside them, take
//! text tracks, subtitle pictures and audio out, cut audio at silences, and write a copy with subtitle tracks added (no
//! re-encode). Port of `src/video_media.py`; `tests/fixtures/video_media_cases.json` checks both.
//!
//! [`FfmpegTools`] runs the downloaded ffmpeg and ffprobe (`ffmpeg_deps.rs`), else the ones on PATH. Every
//! run is killed when `cancel` fires, and outputs are written beside the target and renamed when whole, so an
//! error or Stop leaves nothing half-written. The rest is plain functions over [`MediaInfo`].

use crate::ffmpeg_deps;
use anyhow::{anyhow, bail, Context, Result};
use regex::Regex;
use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tokio_util::sync::CancellationToken;

pub const VIDEO_EXTENSIONS: &[&str] = &[
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".flv", ".ogv", ".3gp",
];
pub const AUDIO_EXTENSIONS: &[&str] = &[".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mka", ".wma"];
/// `subtitle_processor.SUBTITLE_EXTENSIONS`.
pub const SUBTITLE_EXTENSIONS: &[&str] = &[".srt", ".ass", ".ssa", ".vtt", ".sbv", ".lrc"];

pub const NOT_INSTALLED: &str = "ffmpeg is not installed. Install \"Video subtitles (ffmpeg)\" under Packages in Settings.";
/// Shown beside the "Same as input" container choice and in the run log when the output is an MP4 / MOV / M4V or WebM.
pub const STYLE_WARNING: &str =
    "MP4 and WebM keep plain text only: fonts, colours, outlines and positions from the style are ignored. Choose MKV to keep them.";

// ---------------------------------------------------------------------------------------------
// Languages
// ---------------------------------------------------------------------------------------------

/// (code used in file names, ISO 639-2 code containers store, name, other codes and names)
type Language = (&'static str, &'static str, &'static str, &'static [&'static str]);

pub const LANGUAGES: &[Language] = &[
    ("en", "eng", "English", &[]),
    ("es", "spa", "Spanish", &[]),
    ("fr", "fra", "French", &["fre"]),
    ("de", "deu", "German", &["ger"]),
    ("it", "ita", "Italian", &[]),
    ("pt", "por", "Portuguese", &[]),
    ("ru", "rus", "Russian", &[]),
    ("ar", "ara", "Arabic", &[]),
    ("hi", "hin", "Hindi", &[]),
    ("bn", "ben", "Bengali", &[]),
    ("ur", "urd", "Urdu", &[]),
    ("mr", "mar", "Marathi", &[]),
    ("pa", "pan", "Punjabi", &[]),
    ("gu", "guj", "Gujarati", &[]),
    ("ta", "tam", "Tamil", &[]),
    ("te", "tel", "Telugu", &[]),
    ("kn", "kan", "Kannada", &[]),
    ("ml", "mal", "Malayalam", &[]),
    ("ne", "nep", "Nepali", &[]),
    ("si", "sin", "Sinhala", &[]),
    ("zh", "zho", "Chinese", &["chi", "cmn", "cn", "tw", "chs", "cht", "sc", "tc", "mandarin"]),
    ("ja", "jpn", "Japanese", &["jp"]),
    ("ko", "kor", "Korean", &["kr"]),
    ("tr", "tur", "Turkish", &[]),
    ("az", "aze", "Azerbaijani", &[]),
    ("kk", "kaz", "Kazakh", &[]),
    ("uz", "uzb", "Uzbek", &[]),
    ("vi", "vie", "Vietnamese", &[]),
    ("id", "ind", "Indonesian", &["bahasa indonesia"]),
    ("ms", "msa", "Malay", &["may"]),
    ("fil", "fil", "Filipino", &["tl", "tgl", "tagalog"]),
    ("th", "tha", "Thai", &[]),
    ("my", "mya", "Burmese", &["bur"]),
    ("km", "khm", "Khmer", &[]),
    ("lo", "lao", "Lao", &[]),
    ("nl", "nld", "Dutch", &["dut"]),
    ("pl", "pol", "Polish", &[]),
    ("uk", "ukr", "Ukrainian", &[]),
    ("fa", "fas", "Persian", &["per", "farsi"]),
    ("he", "heb", "Hebrew", &["iw"]),
    ("el", "ell", "Greek", &["gre"]),
    ("ro", "ron", "Romanian", &["rum"]),
    ("sv", "swe", "Swedish", &[]),
    ("cs", "ces", "Czech", &["cze"]),
    ("ca", "cat", "Catalan", &[]),
    ("bg", "bul", "Bulgarian", &[]),
    ("hr", "hrv", "Croatian", &[]),
    ("sr", "srp", "Serbian", &[]),
    ("sk", "slk", "Slovak", &["slo"]),
    ("sl", "slv", "Slovenian", &[]),
    ("hu", "hun", "Hungarian", &[]),
    ("da", "dan", "Danish", &[]),
    ("fi", "fin", "Finnish", &[]),
    ("no", "nor", "Norwegian", &["nb", "nob", "nn", "nno"]),
    ("sw", "swa", "Swahili", &[]),
    ("af", "afr", "Afrikaans", &[]),
    ("am", "amh", "Amharic", &[]),
    ("ha", "hau", "Hausa", &[]),
    ("yo", "yor", "Yoruba", &[]),
    ("zu", "zul", "Zulu", &[]),
    ("is", "isl", "Icelandic", &["ice"]),
    ("et", "est", "Estonian", &[]),
    ("lv", "lav", "Latvian", &[]),
    ("lt", "lit", "Lithuanian", &[]),
    ("ka", "kat", "Georgian", &["geo"]),
    ("hy", "hye", "Armenian", &["arm"]),
    ("mn", "mon", "Mongolian", &[]),
    ("mk", "mkd", "Macedonian", &["mac"]),
    ("sq", "sqi", "Albanian", &["alb"]),
    ("bs", "bos", "Bosnian", &[]),
    ("ga", "gle", "Irish", &[]),
    ("cy", "cym", "Welsh", &["wel"]),
    ("eu", "eus", "Basque", &["baq"]),
    ("gl", "glg", "Galician", &[]),
    ("la", "lat", "Latin", &[]),
];

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid built-in regex"))
}

fn by_name(text: &str) -> Option<&'static str> {
    LANGUAGES
        .iter()
        .find(|l| l.2.eq_ignore_ascii_case(text) || l.3.iter().any(|a| a.len() > 3 && *a == text))
        .map(|l| l.0)
}

fn by_code(text: &str) -> Option<&'static str> {
    if text.is_empty() || text.len() > 3 {
        return None;
    }
    LANGUAGES.iter().find(|l| l.0 == text || l.1 == text || l.3.contains(&text)).map(|l| l.0)
}

fn language_text(value: &str) -> String {
    value.to_lowercase().replace('_', "-").split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `"ja"` for `"jpn"`, `"ja-JP"`, `"Japanese"`...; `"zh"` for `"Chinese (Simplified)"`; `""` for an unknown
/// language (`und`, `auto`, a title).
pub fn language_code(value: &str) -> &'static str {
    static TAG: OnceLock<Regex> = OnceLock::new();
    static WORD: OnceLock<Regex> = OnceLock::new();
    let text = language_text(value);
    if let Some(code) = by_name(&text).or_else(|| by_code(&text)) {
        return code;
    }
    if let Some(tag) = rx(&TAG, r"^([a-z]{2,3})(?:-[a-z0-9]{2,8})+$").captures(&text) {
        return by_code(&tag[1]).unwrap_or("");
    }
    // "Chinese (Simplified)", "Brazilian Portuguese"
    let words: Vec<&str> = rx(&WORD, "[a-z]+").find_iter(&text).map(|m| m.as_str()).collect();
    words.first().into_iter().chain(words.last()).find_map(|w| by_name(w)).unwrap_or("")
}

/// A language and nothing more: `ja`, `Japanese`, `pt-BR`, `zh-Hans`; not `English Signs` or `en-forced`.
fn only_language(value: &str) -> bool {
    static TAG: OnceLock<Regex> = OnceLock::new();
    let text = language_text(value);
    by_name(&text).is_some()
        || rx(&TAG, r"^[a-z]{2,3}(-([a-z]{2}|[0-9]{3}|hans|hant|latn|cyrl))*$").is_match(&text)
}

/// The three-letter code a container stores (`"jpn"`), `"und"` for an unknown language.
pub fn iso639_2(value: &str) -> &'static str {
    let code = language_code(value);
    LANGUAGES.iter().find(|l| l.0 == code).map(|l| l.1).unwrap_or("und")
}

// ---------------------------------------------------------------------------------------------
// What is in a file
// ---------------------------------------------------------------------------------------------

/// Subtitle codecs ffmpeg can turn into text files / codecs that are pictures.
pub const TEXT_CODECS: &[&str] = &["subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"];
pub const PICTURE_CODECS: &[&str] = &["hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle", "xsub"];
/// Pictures that can be taken out and read with OCR (Matroska, which holds the track on the way, has no xsub).
pub const OCR_CODECS: &[&str] = &["hdmv_pgs_subtitle", "dvd_subtitle", "dvb_subtitle"];

fn is_ass(codec: &str) -> bool {
    matches!(codec, "ass" | "ssa")
}

/// One track. `index`: its number in the file; `position`: its number among the tracks of its `kind` ("video",
/// "audio", "subtitle", "attachment", "data"). `language`: [`language_code`] of its tag. `flags`: its
/// dispositions that are set ("default", "forced", "attached_pic"...). `sample_format`: what an audio track
/// decodes to ("s16", "s32", "fltp"...). `width` / `height`: of a picture (0: the file doesn't say).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Stream {
    pub index: u32,
    pub kind: String,
    pub codec: String,
    pub position: u32,
    pub language: String,
    pub title: String,
    pub flags: Vec<String>,
    pub filename: String,
    pub mimetype: String,
    pub sample_format: String,
    #[serde(skip)]
    pub width: u32,
    #[serde(skip)]
    pub height: u32,
}

impl Stream {
    pub fn has(&self, flag: &str) -> bool {
        self.flags.iter().any(|f| f == flag)
    }
    pub fn is_text(&self) -> bool {
        self.kind == "subtitle" && TEXT_CODECS.contains(&self.codec.as_str())
    }
    pub fn is_picture(&self) -> bool {
        self.kind == "subtitle" && PICTURE_CODECS.contains(&self.codec.as_str())
    }
    pub fn can_ocr(&self) -> bool {
        self.kind == "subtitle" && OCR_CODECS.contains(&self.codec.as_str())
    }
    pub fn is_cover(&self) -> bool {
        self.kind == "video" && self.has("attached_pic")
    }
}

/// `duration` in seconds (0 when the file does not say); `start`: the timestamp the file begins with (a TV recording's
/// isn't 0; players and ffmpeg count from it).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct MediaInfo {
    pub path: PathBuf,
    pub duration: f64,
    pub streams: Vec<Stream>,
    pub start: f64,
}

impl MediaInfo {
    pub fn of<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a Stream> + 'a {
        self.streams.iter().filter(move |s| s.kind == kind && !s.is_cover())
    }
    pub fn subtitles(&self) -> Vec<&Stream> {
        self.of("subtitle").collect()
    }
    pub fn audio(&self) -> Vec<&Stream> {
        self.of("audio").collect()
    }
    pub fn has_video(&self) -> bool {
        self.of("video").next().is_some()
    }
    fn name(&self) -> String {
        name_of(&self.path)
    }
}

fn name_of(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The file name without its last extension, and the extension in lower case with its dot.
fn split_name(name: &str) -> (&str, String) {
    match name.rfind('.') {
        Some(dot) if dot > 0 => (&name[..dot], name[dot..].to_lowercase()),
        _ => (name, String::new()),
    }
}

fn extension_of(path: &Path) -> String {
    split_name(&name_of(path)).1
}

/// ffprobe writes most numbers as text.
fn number(value: &Value) -> f64 {
    value.as_f64().or_else(|| value.as_str().and_then(|v| v.trim().parse().ok())).unwrap_or(0.0)
}

/// A [`MediaInfo`] from ffprobe's `-show_format -show_streams` JSON.
pub fn parse_probe(data: &Value, path: &Path) -> MediaInfo {
    static MUXER: OnceLock<Regex> = OnceLock::new();
    let mut streams: Vec<Stream> = Vec::new();
    for raw in data["streams"].as_array().map(Vec::as_slice).unwrap_or_default() {
        let kind = raw["codec_type"].as_str().filter(|k| !k.is_empty()).unwrap_or("data").to_string();
        let tag = |name: &str| -> String {
            raw["tags"]
                .as_object()
                .and_then(|t| t.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)))
                .and_then(|(_, v)| v.as_str())
                .unwrap_or("")
                .to_string()
        };
        let mut title = tag("title").trim().to_string();
        if title.is_empty() {
            // MP4 keeps the name in handler_name, where muxers write their own names too
            let handler = tag("handler_name").trim().to_string();
            if !rx(&MUXER, r"(?i)handler|media|gpac|^\W*$").is_match(&handler) {
                title = handler;
            }
        }
        streams.push(Stream {
            index: raw["index"].as_u64().unwrap_or(streams.len() as u64) as u32,
            codec: raw["codec_name"].as_str().unwrap_or("").to_lowercase(),
            position: streams.iter().filter(|s| s.kind == kind).count() as u32,
            kind,
            language: language_code(&tag("language")).to_string(),
            title,
            flags: raw["disposition"]
                .as_object()
                .map(|d| d.iter().filter(|(_, v)| v.as_i64().unwrap_or(0) != 0).map(|(k, _)| k.clone()).collect())
                .unwrap_or_default(),
            filename: tag("filename"),
            mimetype: tag("mimetype"),
            sample_format: raw["sample_fmt"].as_str().unwrap_or("").to_string(),
            width: number(&raw["width"]) as u32,
            height: number(&raw["height"]) as u32,
        });
    }
    let duration = number(&data["format"]["duration"]).max(0.0);
    MediaInfo { path: path.to_path_buf(), duration, streams, start: number(&data["format"]["start_time"]) }
}

/// The audio track to transcribe: the one in the source language, then the default one, then the first;
/// commentary only when there is nothing else.
pub fn pick_audio<'a>(info: &'a MediaInfo, language: &str) -> Option<&'a Stream> {
    let want = language_code(language);
    info.of("audio").min_by_key(|s| {
        (
            s.has("comment") || s.title.to_lowercase().contains("commentary"),
            want.is_empty() || s.language != want,
            !s.has("default"),
            s.position,
        )
    })
}

// ---------------------------------------------------------------------------------------------
// Subtitle files beside the video
// ---------------------------------------------------------------------------------------------

/// Subtitles that can be translated as they are: a text track of the file (`stream`) or a file beside it (`path`).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct SubtitleSource {
    pub codec: String,
    pub language: String,
    pub title: String,
    pub default: bool,
    pub forced: bool,
    pub stream: Option<Stream>,
    pub path: Option<PathBuf>,
}

impl SubtitleSource {
    /// Only part of the dialogue: forced lines, or signs and songs.
    pub fn partial(&self) -> bool {
        static WORD: OnceLock<Regex> = OnceLock::new();
        if self.forced {
            return true;
        }
        let title = self.title.to_lowercase();
        let has = |list: &[&str]| rx(&WORD, "[a-z]+").find_iter(&title).any(|w| list.contains(&w.as_str()));
        has(&["sign", "signs", "song", "songs", "karaoke", "forced"])
            && !has(&["full", "dialog", "dialogs", "dialogue", "dialogues"])
    }
}

/// The subtitle files in the video's folder that carry its name, alone or with more parts between dots:
/// `ep01.srt`, `ep01.ja.ass`, `ep01.Japanese.vtt`, `ep01.Signs.en.forced.srt`. A part that says more than the
/// language (`ep01.English Signs.ass`) is also the title. A file that belongs to another video with a longer name
/// (`ep01.5.srt` beside `ep01.5.mkv`) is left to that one.
pub fn find_sidecars(video: &Path) -> Vec<SubtitleSource> {
    static WORD: OnceLock<Regex> = OnceLock::new();
    let folder = match video.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let Ok(entries) = std::fs::read_dir(&folder) else { return Vec::new() };
    let mut names: Vec<String> = entries.flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
    names.sort_by_key(|n| (n.to_lowercase(), n.clone()));
    let stem = split_name(&name_of(video)).0.to_lowercase();
    let prefix = format!("{stem}.");
    let longer: Vec<String> = names
        .iter()
        .map(|n| split_name(n))
        .filter(|(_, e)| VIDEO_EXTENSIONS.contains(&e.as_str()) || AUDIO_EXTENSIONS.contains(&e.as_str()))
        .map(|(s, _)| s.to_lowercase())
        .filter(|s| s.starts_with(&prefix))
        .collect();
    let mut found = Vec::new();
    for entry in &names {
        let (base, extension) = split_name(entry);
        let lower = base.to_lowercase();
        if !SUBTITLE_EXTENSIONS.contains(&extension.as_str()) || !(lower == stem || lower.starts_with(&prefix)) {
            continue;
        }
        if longer.iter().any(|s| lower == *s || lower.starts_with(&format!("{s}."))) || !folder.join(entry).is_file() {
            continue;
        }
        let mut source =
            SubtitleSource { codec: extension[1..].to_string(), default: lower == stem, path: Some(folder.join(entry)), ..Default::default() };
        let mut title = Vec::new();
        // the parts after the video's name (as many as it has itself come first)
        for part in base.split('.').skip(stem.split('.').count()).filter(|p| !p.trim().is_empty()) {
            source.forced |= rx(&WORD, "[a-z]+").find_iter(&part.to_lowercase()).any(|w| w.as_str() == "forced");
            if part.eq_ignore_ascii_case("forced") {
                continue;
            }
            let code = if source.language.is_empty() { language_code(part) } else { "" };
            if !code.is_empty() {
                source.language = code.to_string();
            }
            if code.is_empty() || !only_language(part) {
                title.push(part);
            }
        }
        source.title = title.join(" ");
        found.push(source);
    }
    found
}

/// What can be translated without transcribing: the file's text tracks, then the files beside it.
pub fn subtitle_sources(info: &MediaInfo, sidecars: Vec<SubtitleSource>) -> Vec<SubtitleSource> {
    info.of("subtitle").filter(|s| s.is_text()).map(track_source).chain(sidecars).collect()
}

/// The tracks that are pictures and can be read with OCR.
pub fn picture_sources(info: &MediaInfo) -> Vec<SubtitleSource> {
    info.of("subtitle").filter(|s| s.can_ocr()).map(track_source).collect()
}

fn track_source(stream: &Stream) -> SubtitleSource {
    SubtitleSource {
        codec: stream.codec.clone(),
        language: stream.language.clone(),
        title: stream.title.clone(),
        default: stream.has("default"),
        forced: stream.has("forced"),
        stream: Some(stream.clone()),
        path: None,
    }
}

/// The pre-selected choice: the source language first, then the default one, then the first; never forced or
/// signs-and-songs subtitles. Of the same language, ASS before the others (it keeps the styling). `None` when
/// nothing covers the whole dialogue.
pub fn pick_subtitle<'a>(sources: &'a [SubtitleSource], language: &str) -> Option<&'a SubtitleSource> {
    let want = language_code(language);
    let whole: Vec<&SubtitleSource> = sources.iter().filter(|s| !s.partial()).collect();
    let best = whole.iter().copied().min_by_key(|s| (want.is_empty() || s.language != want, !s.default))?;
    if is_ass(&best.codec) {
        return Some(best);
    }
    whole.iter().copied().find(|s| is_ass(&s.codec) && s.language == best.language).or(Some(best))
}

// ---------------------------------------------------------------------------------------------
// Picture subtitles
// ---------------------------------------------------------------------------------------------

/// A picture nothing takes away again is shown this long at most.
const PICTURE_MS: i64 = 7000;
const FOREVER: i64 = 0xFFFF_FFFF;

/// One picture of a subtitle track, shown from `start` to `end` (milliseconds from the start of the file).
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub start: i64,
    pub end: i64,
    pub path: PathBuf,
}

/// `(start, end, timestamp)` in milliseconds of every picture, from ffprobe's `-show_frames` of the track. `start`:
/// [`MediaInfo::start`]; `timestamp` still counts it: ffmpeg names the picture's file after it. A picture stays until
/// its own end or the next event, whichever is first.
pub fn picture_times(frames: &[Value], start: f64, duration: f64) -> Vec<(i64, i64, i64)> {
    let ms = |seconds: f64| if seconds > 0.0 { (seconds * 1000.0 + 0.5) as i64 } else { 0 };
    let at_of = |frame: &Value| {
        let at = &frame["pts_time"];
        at.as_f64().or_else(|| at.as_str().and_then(|v| v.trim().parse::<f64>().ok())).map(ms)
    };
    // of two at the same time the later one counts
    let events: std::collections::BTreeMap<i64, &Value> = frames.iter().filter_map(|f| Some((at_of(f)?, f))).collect();
    let times: Vec<i64> = events.keys().copied().collect();
    let offset = ms(start);
    let mut pictures = Vec::new();
    for (n, (&at, frame)) in events.iter().enumerate() {
        let field = |name: &str| number(&frame[name]) as i64;
        if field("num_rects") == 0 {
            continue;
        }
        let (shown, hidden) = (field("start_display_time"), field("end_display_time"));
        let own = (shown < hidden && hidden < FOREVER).then_some(at + hidden);
        let end = match (own, times.get(n + 1)) {
            (Some(own), Some(&next)) => own.min(next),
            (Some(own), None) => own,
            (None, Some(&next)) => next,
            (None, None) if duration > 0.0 => (at + PICTURE_MS).min((at + 1).max(offset + (duration * 1000.0) as i64)),
            (None, None) => at + PICTURE_MS,
        };
        let drawn = at + if shown < FOREVER { shown } else { 0 }; // a VobSub picture can start later than its packet
        let begin = (drawn - offset).max(0);
        if end - offset > begin {
            pictures.push((begin, end - offset, drawn));
        }
    }
    pictures
}

/// The size pictures are drawn on: a cropped video can carry the disc's full-height pictures, which would be cut off at
/// the video's size.
fn picture_canvas(info: &MediaInfo, stream: &Stream) -> (u32, u32) {
    info.of("video").chain([stream]).fold((1920, 1080), |(w, h), s| (w.max(s.width), h.max(s.height)))
}

/// Every picture of a track as `<timestamp in milliseconds>.png`.
fn picture_args(track: &Path, canvas: (u32, u32), out: &Path) -> Vec<String> {
    let mut args = strings(&["-copyts", "-canvas_size", &format!("{}x{}", canvas.0, canvas.1), "-i", &text(track)]);
    args.extend(strings(&["-filter_complex", "[0:s:0]format=rgba,settb=1/1000", "-fps_mode", "passthrough"]));
    args.extend(strings(&["-enc_time_base", "1:1000", "-c:v", "png", "-compression_level", "1", "-f", "image2"]));
    args.extend(strings(&["-frame_pts", "1", &text(out)]));
    args
}

/// Cut a picture to what is drawn and save it as `out`; its fingerprint, None when nothing is drawn.
fn cut_picture(path: &Path, out: &Path) -> Result<Option<String>> {
    if !path.is_file() {
        return Ok(None);
    }
    let image = image::open(path)?.into_rgba8();
    let (mut left, mut top, mut right, mut bottom) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, _) in image.enumerate_pixels().filter(|(_, _, p)| p[3] != 0) {
        (left, top, right, bottom) = (left.min(x), top.min(y), right.max(x + 1), bottom.max(y + 1));
    }
    if right == 0 {
        return Ok(None);
    }
    let cut = image::imageops::crop_imm(&image, left, top, right - left, bottom - top).to_image();
    cut.save_with_format(out, image::ImageFormat::Png)?;
    let mut mark = Sha256::new();
    mark.update(format!("{left},{top},{right},{bottom}"));
    mark.update(cut.as_raw());
    Ok(Some(format!("{:x}", mark.finalize())))
}

// ---------------------------------------------------------------------------------------------
// Cutting audio
// ---------------------------------------------------------------------------------------------

/// The audio sent to a transcription service: 16 kHz mono 16-bit WAV.
pub const SAMPLE_RATE: u32 = 16_000;
pub const BYTES_PER_SECOND: u64 = SAMPLE_RATE as u64 * 2;
pub const WAV_HEADER: u64 = 44;
pub const SILENCE_DB: f64 = -35.0;
pub const SILENCE_SECONDS: f64 = 0.3;

/// `start` / `end` in seconds of the whole audio: what is added to the part's own times.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AudioPart {
    pub index: usize,
    pub start: f64,
    pub end: f64,
}

/// How long a part may be for an upload limit.
pub fn seconds_that_fit(max_bytes: u64) -> f64 {
    f64::max(1.0, (max_bytes as f64 - WAV_HEADER as f64) / BYTES_PER_SECOND as f64)
}

/// `(start, end)` pairs from ffmpeg's `silencedetect` report; a silence still running at the end of the file ends
/// with it. ffmpeg writes a start in the first samples as `6.25e-05`.
pub fn parse_silences(text: &str, duration: f64) -> Vec<(f64, f64)> {
    static MARK: OnceLock<Regex> = OnceLock::new();
    let mut silences = Vec::new();
    let mut start: Option<f64> = None;
    for c in rx(&MARK, r"silence_(start|end):\s*(-?[\d.]+(?:e[-+]?\d+)?)").captures_iter(text) {
        let Ok(value) = c[2].parse::<f64>() else { continue };
        if &c[1] == "start" {
            start = Some(value.max(0.0));
        } else if let Some(s) = start.take().filter(|s| value > *s) {
            silences.push((s, value));
        }
    }
    if let Some(s) = start.filter(|s| duration > *s) {
        silences.push((s, duration));
    }
    silences
}

/// Cut `duration` into parts of at most `max_seconds`, each cut in the middle of the last silence that keeps the
/// part within the limit; without a silence there, at the limit.
pub fn plan_parts(duration: f64, silences: &[(f64, f64)], max_seconds: f64) -> Vec<AudioPart> {
    let mut middles: Vec<f64> = silences.iter().map(|(a, b)| (a + b) / 2.0).collect();
    middles.sort_by(f64::total_cmp);
    let mut parts: Vec<AudioPart> = Vec::new();
    let mut start = 0.0;
    while duration - start > max_seconds {
        let limit = start + max_seconds;
        // not right after the last cut: a run of short silences would give a run of tiny parts
        let cut = middles.iter().rev().copied().find(|m| start + max_seconds * 0.1 < *m && *m <= limit).unwrap_or(limit);
        let cut = (cut * 1000.0).floor() / 1000.0; // down: rounded up, the part is over the limit
        parts.push(AudioPart { index: parts.len(), start, end: cut });
        start = cut;
    }
    if duration > start {
        parts.push(AudioPart { index: parts.len(), start, end: duration });
    }
    parts
}

/// Where the samples of a 16-bit mono WAV are: (offset, length, sample rate).
fn wav_data(file: &mut std::fs::File) -> Result<(u64, u64, u32)> {
    let size = file.metadata()?.len();
    let mut head = [0u8; 12];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut head)?;
    if &head[..4] != b"RIFF" || &head[8..] != b"WAVE" {
        bail!("not a WAV file");
    }
    let (mut pos, mut rate) = (12u64, None);
    while pos + 8 <= size {
        let mut chunk = [0u8; 8];
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut chunk)?;
        let length = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as u64;
        if &chunk[..4] == b"fmt " {
            let mut fmt = [0u8; 16];
            file.read_exact(&mut fmt)?;
            if (fmt[2], fmt[14]) != (1, 16) {
                bail!("not a 16-bit mono WAV file");
            }
            rate = Some(u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]));
        } else if &chunk[..4] == b"data" {
            let rate = rate.filter(|r| *r > 0).ok_or_else(|| anyhow!("the WAV file has no format"))?;
            return Ok((pos + 8, length.min(size - pos - 8), rate));
        }
        pos += 8 + length + (length & 1);
    }
    bail!("the WAV file has no audio")
}

pub fn wav_seconds(path: &Path) -> Result<f64> {
    let (_, length, rate) = wav_data(&mut std::fs::File::open(path)?).with_context(|| name_of(path))?;
    Ok((length / 2) as f64 / rate as f64)
}

/// Write one part of an extracted WAV as its own file.
pub fn cut_wav(path: &Path, part: &AudioPart, out: &Path) -> Result<()> {
    let mut file = std::fs::File::open(path)?;
    let (offset, length, rate) = wav_data(&mut file).with_context(|| name_of(path))?;
    let at = |seconds: f64| ((seconds * rate as f64).round() as u64).min(length / 2) * 2;
    let (first, last) = (at(part.start), at(part.end));
    file.seek(SeekFrom::Start(offset + first))?;
    let mut pcm = vec![0u8; last.saturating_sub(first) as usize];
    file.read_exact(&mut pcm)?;
    whole_file(out, |partial| Ok(std::fs::write(partial, glossarion_extras::tts::wav_from_pcm(&pcm, rate))?))
}

/// A long part goes to Whisper on this computer in pieces of this many seconds while its lines are shown live.
const PIECE_SECONDS: (usize, usize) = (30, 60);
/// Loudness is compared in frames of 1/50 second, this many (0.4 seconds) together.
const FRAMES: usize = 50;
const QUIET_FRAMES: usize = 20;

/// `(first, last)` sample of each piece: cut at the quietest 0.4 seconds between its 30th and 60th second.
pub fn quiet_pieces(samples: &[i16], rate: usize) -> Vec<(usize, usize)> {
    let frame = rate / FRAMES;
    let (mut start, mut pieces) = (0, Vec::new());
    while samples.len() - start > PIECE_SECONDS.1 * rate {
        let first = start + PIECE_SECONDS.0 * rate;
        let levels: Vec<i64> = samples[first..start + PIECE_SECONDS.1 * rate]
            .chunks_exact(frame)
            .map(|f| f.iter().step_by(8).map(|s| i64::from(*s).abs()).sum())
            .collect();
        let (mut lowest, mut quiet) = (i64::MAX, 0);
        for (number, window) in levels.windows(QUIET_FRAMES).enumerate() {
            let level = window.iter().sum();
            if level <= lowest {
                (lowest, quiet) = (level, number);
            }
        }
        let cut = first + (quiet + QUIET_FRAMES / 2) * frame;
        pieces.push((start, cut));
        start = cut;
    }
    pieces.push((start, samples.len()));
    pieces
}

/// The extracted WAV as `(start, end, WAV file)` pieces ([`quiet_pieces`]); a short one is one piece.
pub fn wav_pieces(path: &Path) -> Result<Vec<(f64, f64, Vec<u8>)>> {
    let mut file = std::fs::File::open(path)?;
    let (offset, length, rate) = wav_data(&mut file).with_context(|| name_of(path))?;
    file.seek(SeekFrom::Start(offset))?;
    let mut pcm = vec![0u8; (length / 2 * 2) as usize];
    file.read_exact(&mut pcm)?;
    let samples: Vec<i16> = pcm.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
    let at = |sample: usize| sample as f64 / rate as f64;
    Ok(quiet_pieces(&samples, rate as usize)
        .into_iter()
        .map(|(a, b)| (at(a), at(b), glossarion_extras::tts::wav_from_pcm(&pcm[a * 2..b * 2], rate)))
        .collect())
}

// ---------------------------------------------------------------------------------------------
// The copy with subtitles
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Matroska,
    Mp4,
    Mov,
    Webm,
}

impl Format {
    fn of(extension: &str) -> Format {
        match extension {
            ".mp4" | ".m4v" => Format::Mp4,
            ".mov" => Format::Mov,
            ".webm" => Format::Webm,
            _ => Format::Matroska,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Format::Matroska => "matroska",
            Format::Mp4 => "mp4",
            Format::Mov => "mov",
            Format::Webm => "webm",
        }
    }
    /// The original subtitle tracks it keeps unchanged.
    fn keeps(self, codec: &str) -> bool {
        match self {
            Format::Matroska => {
                matches!(codec, "subrip" | "ass" | "ssa" | "webvtt" | "hdmv_pgs_subtitle" | "dvd_subtitle" | "dvb_subtitle")
            }
            Format::Mp4 => matches!(codec, "mov_text" | "dvd_subtitle"),
            Format::Mov => matches!(codec, "mov_text" | "eia_608"),
            Format::Webm => codec == "webvtt",
        }
    }
    /// The encoder for an audio track it has no place for (Blu-ray, DVD and broadcast PCM, old QuickTime, Flash and
    /// phone sound): the plain PCM that holds every bit of what the track decodes to ("s32" is 20 or 24 bits in
    /// these). `None`: copied.
    fn audio_encoder(self, stream: &Stream) -> Option<&'static str> {
        let refused: &[&str] = match self {
            Format::Matroska => &[
                "pcm_bluray", "pcm_dvd", "s302m", "pcm_s8", "pcm_f32be", "pcm_f64be", "adpcm_ima_qt", "adpcm_swf", "nellymoser",
            ],
            Format::Mp4 => &[
                "pcm_s8", "pcm_u8", "pcm_alaw", "pcm_mulaw", "adpcm_ima_qt", "adpcm_ima_wav", "adpcm_ms", "amr_nb", "amr_wb",
            ],
            Format::Mov | Format::Webm => &[],
        };
        refused.contains(&stream.codec.as_str()).then(|| match stream.sample_format.trim_end_matches('p') {
            "s32" => "pcm_s24le",
            "flt" => "pcm_f32le",
            "dbl" => "pcm_f64le",
            _ => "pcm_s16le",
        })
    }
    /// What a text track becomes where it cannot be kept as it is.
    fn text_encoder(self) -> &'static str {
        match self {
            Format::Matroska => "srt",
            Format::Mp4 | Format::Mov => "mov_text",
            Format::Webm => "webvtt",
        }
    }
}

/// A subtitle file to add. `language`: a name or a code; `title`: the track's name in the player.
#[derive(Debug, Clone, Default)]
pub struct MuxTrack {
    pub path: PathBuf,
    pub language: String,
    pub title: String,
}

/// ffmpeg's arguments, the pictures (embedded covers) that must be taken out first with their file names, and the
/// tracks the output format cannot hold (for the run log).
#[derive(Debug, Clone, Default)]
pub struct MuxCommand {
    pub args: Vec<String>,
    pub covers: Vec<(Stream, String)>,
    pub dropped: Vec<Stream>,
}

/// The copy's file extension: MKV when chosen (`container` "mkv", else "same"), or when the input's format cannot
/// hold subtitles (AVI, TS...); `.mka` for audio.
pub fn output_extension(info: &MediaInfo, container: &str) -> String {
    if !info.has_video() {
        return ".mka".into();
    }
    let extension = extension_of(&info.path);
    if container == "same" && Format::of(&extension) != Format::Matroska {
        return extension;
    }
    ".mkv".into()
}

/// `ep01.translated.mkv`.
pub fn output_name(info: &MediaInfo, container: &str) -> String {
    format!("{}.translated{}", split_name(&info.name()).0, output_extension(info, container))
}

/// [`STYLE_WARNING`] when the output drops the subtitles' styling.
pub fn style_warning(info: &MediaInfo, container: &str) -> Option<&'static str> {
    (Format::of(&output_extension(info, container)) != Format::Matroska).then_some(STYLE_WARNING)
}

fn text(path: &Path) -> String {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()).to_string_lossy().into_owned()
}

/// ffmpeg's arguments for a copy of `info` with `tracks` added, written to `out`.
///
/// Nothing is re-encoded; only audio the output cannot hold becomes plain PCM. The new tracks come before the original
/// subtitle tracks, the first one is the default track and the originals keep their other flags. Tracks are mapped
/// one by one: a plain `-map 0` fails on the timecode and chapter data tracks of MP4 files. `fonts` and the covers
/// are attached (MKV / MKA only; the caller first writes `covers` into `cover_folder`). MP4 keeps covers as tracks,
/// WebM and MOV cannot hold them.
pub fn mux_command(
    info: &MediaInfo,
    tracks: &[MuxTrack],
    out: &Path,
    container: &str,
    fonts: &[PathBuf],
    cover_folder: &Path,
) -> MuxCommand {
    let format = Format::of(&output_extension(info, container));
    let matroska = format == Format::Matroska;
    let mut command = MuxCommand::default();
    let mut args: Vec<String> = Vec::new();
    let mut add = |items: &[&str]| args.extend(items.iter().map(|s| s.to_string()));
    if matroska && !matches!(extension_of(&info.path).as_str(), ".mkv" | ".mka") {
        add(&["-fflags", "+genpts"]); // AVI stores no timestamps; MKV refuses packets without one
    }
    for path in std::iter::once(&info.path).chain(tracks.iter().map(|t| &t.path)) {
        add(&["-i", &text(path)]);
    }

    let covers: Vec<&Stream> = info.streams.iter().filter(|s| s.is_cover()).collect();
    let mut originals: Vec<(&Stream, &str)> = Vec::new();
    let mut audio: Vec<&Stream> = Vec::new();
    for stream in info.of("subtitle") {
        if format.keeps(&stream.codec) {
            originals.push((stream, "copy"));
        } else if stream.is_text() {
            originals.push((stream, format.text_encoder()));
        } else {
            command.dropped.push(stream.clone());
        }
    }
    for stream in info.streams.iter().filter(|s| matches!(s.kind.as_str(), "video" | "audio") && !s.is_cover()) {
        if stream.codec.is_empty() {
            command.dropped.push(stream.clone());
        } else {
            add(&["-map", &format!("0:{}", stream.index)]);
            audio.extend(Some(stream).filter(|s| s.kind == "audio"));
        }
    }
    for number in 0..tracks.len() {
        add(&["-map", &format!("{}:0", number + 1)]);
    }
    for (stream, _) in &originals {
        add(&["-map", &format!("0:{}", stream.index)]);
    }
    if format == Format::Mp4 {
        for stream in &covers {
            add(&["-map", &format!("0:{}", stream.index)]);
        }
    } else if !matroska {
        command.dropped.extend(covers.iter().map(|s| (*s).clone()));
    }
    let mut attachments = 0;
    for stream in info.of("attachment") {
        if matroska && !stream.filename.is_empty() && !stream.mimetype.is_empty() {
            add(&["-map", &format!("0:{}", stream.index)]);
            attachments += 1;
        } else {
            command.dropped.push(stream.clone());
        }
    }

    add(&["-c", "copy"]);
    for (number, stream) in audio.iter().enumerate() {
        if let Some(encoder) = format.audio_encoder(stream) {
            add(&[&format!("-c:a:{number}"), encoder]);
        }
    }
    for (number, track) in tracks.iter().enumerate() {
        if !matroska {
            add(&[&format!("-c:s:{number}"), format.text_encoder()]);
        }
        let title = match (track.title.is_empty(), track.language.is_empty()) {
            (false, _) => track.title.clone(),
            (true, false) => format!("{} (Glossarion)", track.language),
            (true, true) => "Glossarion".to_string(),
        };
        let metadata = format!("-metadata:s:s:{number}");
        add(&[&metadata, &format!("language={}", iso639_2(&track.language)), &metadata, &format!("title={title}")]);
        if matches!(format, Format::Mp4 | Format::Mov) {
            add(&[&metadata, &format!("handler_name={title}")]); // MP4 players show this one
        }
        add(&[&format!("-disposition:s:{number}"), if number == 0 { "default" } else { "0" }]);
    }
    for (number, (stream, encoder)) in originals.iter().enumerate().map(|(n, o)| (n + tracks.len(), o)) {
        if *encoder != "copy" {
            add(&[&format!("-c:s:{number}"), encoder]);
        }
        let flags: Vec<&str> =
            stream.flags.iter().map(String::as_str).filter(|f| tracks.is_empty() || *f != "default").collect();
        add(&[&format!("-disposition:s:{number}"), &if flags.is_empty() { "0".to_string() } else { flags.join("+") }]);
    }

    if matroska {
        let mut attached: Vec<(PathBuf, &str)> = Vec::new();
        for stream in covers {
            let (extension, mimetype) = match stream.codec.as_str() {
                "mjpeg" => (".jpg", "image/jpeg"),
                "png" => (".png", "image/png"),
                _ => {
                    command.dropped.push(stream.clone());
                    continue;
                }
            };
            let number = command.covers.len();
            let name = if number == 0 { format!("cover{extension}") } else { format!("cover{}{extension}", number + 1) };
            attached.push((cover_folder.join(&name), mimetype));
            command.covers.push((stream.clone(), name));
        }
        for font in fonts {
            let mimetype =
                if extension_of(font) == ".otf" { "application/vnd.ms-opentype" } else { "application/x-truetype-font" };
            attached.push((PathBuf::from(text(font)), mimetype));
        }
        for (number, (path, mimetype)) in attached.iter().enumerate() {
            // without a name of its own the attachment gets the whole path, the user's folder names included
            let metadata = format!("-metadata:s:t:{}", number + attachments);
            add(&["-attach", &path.to_string_lossy(), &metadata, &format!("mimetype={mimetype}")]);
            add(&[&metadata, &format!("filename={}", name_of(path))]);
        }
    } else {
        add(&["-strict", "experimental"]); // an MP4 may already hold tracks ffmpeg calls experimental (TrueHD)
    }
    add(&["-f", format.name(), &out.to_string_lossy()]);
    command.args = args;
    command
}

// ---------------------------------------------------------------------------------------------
// Running ffmpeg
// ---------------------------------------------------------------------------------------------

/// Runs `write` on a temporary name beside `out`; it becomes `out` when that worked, and is removed when not (an
/// error or Stop).
fn whole_file<T>(out: &Path, write: impl FnOnce(&Path) -> Result<T>) -> Result<T> {
    if let Some(folder) = out.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let partial = out.with_file_name(format!("{}.partial", name_of(out)));
    let result = write(&partial).and_then(|v| Ok(std::fs::rename(&partial, out).map(|_| v)?));
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    result
}

/// A temporary track starts at this second: its format has no times below 0, where an encoder's first samples can be.
const TRACK_START: u32 = 10;

/// The audio in one format, each piece with its time. ffmpeg starts its filters again when the format changes (stereo to
/// 5.1, or a damaged packet that looks like another format), so `aresample=async` can't run here: it would put the time so
/// far into the track as silence, at every change.
fn track_args(path: &Path, stream: &Stream, track: &Path) -> Vec<String> {
    let mut args = vec!["-i".to_string(), text(path)];
    args.extend(strings(&["-map", &format!("0:{}", stream.index), "-ac", "1", "-ar", &SAMPLE_RATE.to_string()]));
    args.extend(strings(&["-c:a", "pcm_s16le", "-output_ts_offset", &TRACK_START.to_string(), "-f", "nut", &text(track)]));
    args
}

/// The WAV of such a track: silence before a late start and in gaps.
fn audio_args(track: &Path, out: &Path) -> Vec<String> {
    let resample = format!("aresample=async=1:first_pts={}", TRACK_START * SAMPLE_RATE);
    let mut args = strings(&["-copyts", "-i", &text(track), "-af", &resample, "-c:a", "pcm_s16le", "-bitexact", "-f", "wav"]);
    args.push(text(out));
    args
}

fn last_line(text: &str) -> &str {
    text.lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or("unknown error")
}

/// The file a text track is extracted to: `.ass` and `.vtt` as they are, everything else as `.srt`.
pub fn subtitle_extension(codec: &str) -> &'static str {
    match codec {
        "ass" | "ssa" => ".ass",
        "webvtt" => ".vtt",
        _ => ".srt",
    }
}

/// The ffmpeg and ffprobe programs.
#[derive(Debug, Clone)]
pub struct FfmpegTools {
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
}

type Cancel<'a> = Option<&'a CancellationToken>;

impl FfmpegTools {
    /// The downloaded programs, else the ones on PATH. The error is the text to show.
    pub fn find(data_dir: &Path) -> Result<FfmpegTools> {
        let tool = |name: &str| ffmpeg_deps::tool_path(data_dir, name).or_else(|| on_path(name)).ok_or_else(|| anyhow!(NOT_INSTALLED));
        Ok(FfmpegTools { ffmpeg: tool("ffmpeg")?, ffprobe: tool("ffprobe")? })
    }

    /// [`Self::find`], installing them when they are not here.
    pub async fn find_or_install(data_dir: &Path, cancel: &CancellationToken, log: &impl Fn(String)) -> Result<FfmpegTools> {
        if let Ok(tools) = Self::find(data_dir) {
            return Ok(tools);
        }
        ffmpeg_deps::install_and_wait(data_dir, cancel, log).await?;
        Self::find(data_dir)
    }

    fn run(&self, args: Vec<String>, about: &Path, loglevel: &str, cancel: Cancel) -> Result<String> {
        if cancel.is_some_and(|c| c.is_cancelled()) {
            bail!("Cancelled");
        }
        let mut all: Vec<String> = ["-hide_banner", "-nostdin", "-nostats", "-y", "-loglevel", loglevel].map(String::from).to_vec();
        all.extend(args);
        let (ok, stderr) = ffmpeg_deps::run(&self.ffmpeg, &all, cancel)?;
        if !ok {
            bail!("{}: {}", name_of(about), last_line(&stderr));
        }
        Ok(stderr)
    }

    /// The file's tracks.
    pub fn probe(&self, path: &Path, cancel: Cancel) -> Result<MediaInfo> {
        let mut args = strings(&["-v", "error", "-show_format", "-show_streams", "-of", "json"]);
        args.push(text(path));
        let (ok, stdout, stderr) = ffmpeg_deps::run_output(&self.ffprobe, &args, cancel)?;
        let data: Value = serde_json::from_str(&String::from_utf8_lossy(&stdout)).unwrap_or_default();
        if !ok || data["streams"].as_array().map_or(true, Vec::is_empty) {
            bail!("{} could not be read: {}", name_of(path), last_line(&stderr));
        }
        Ok(parse_probe(&data, &PathBuf::from(text(path))))
    }

    /// Write a text track to `out_stem` + its extension and return that path.
    pub fn extract_subtitle(&self, info: &MediaInfo, stream: &Stream, out_stem: &Path, cancel: Cancel) -> Result<PathBuf> {
        if !stream.is_text() {
            let codec = if stream.codec.is_empty() { "unknown" } else { &stream.codec };
            bail!("Track {} of {} has no text to extract ({codec}).", stream.index, info.name());
        }
        let extension = subtitle_extension(&stream.codec);
        let out = out_stem.with_file_name(format!("{}{extension}", name_of(out_stem)));
        let encoder = if matches!(stream.codec.as_str(), "subrip" | "srt" | "webvtt" | "ass" | "ssa") { "copy" } else { "srt" };
        let format = match extension {
            ".ass" => "ass",
            ".vtt" => "webvtt",
            _ => "srt",
        };
        whole_file(&out, |partial| {
            let mut args = vec!["-i".to_string(), text(&info.path)];
            args.extend(strings(&["-map", &format!("0:{}", stream.index), "-c:s", encoder, "-f", format]));
            args.push(partial.to_string_lossy().into_owned());
            self.run(args, &info.path, "error", cancel)
        })?;
        Ok(out)
    }

    /// Write a picture track's pictures into `folder` (emptied first), each cut to what is drawn. Empty ones are left
    /// out, and one shown twice in a row is one. `log` is told of a picture that did not come out.
    pub fn extract_pictures(
        &self,
        info: &MediaInfo,
        stream: &Stream,
        folder: &Path,
        cancel: Cancel,
        log: &dyn Fn(&str, String),
    ) -> Result<Vec<Picture>> {
        if !stream.can_ocr() {
            let codec = if stream.codec.is_empty() { "unknown" } else { &stream.codec };
            bail!("Track {} of {} has no pictures to read ({codec}).", stream.index, info.name());
        }
        let work = folder.with_file_name(format!("{}.partial", name_of(folder)));
        let _ = std::fs::remove_dir_all(&work);
        std::fs::create_dir_all(&work)?;
        let made = self.pictures_into(info, stream, &work, folder, cancel, log);
        let _ = std::fs::remove_dir_all(&work);
        made
    }

    fn pictures_into(
        &self,
        info: &MediaInfo,
        stream: &Stream,
        work: &Path,
        folder: &Path,
        cancel: Cancel,
        log: &dyn Fn(&str, String),
    ) -> Result<Vec<Picture>> {
        let track = work.join("track.mks"); // read the big file once, for the track alone
        let mut args = strings(&["-copyts", "-i", &text(&info.path), "-map", &format!("0:{}", stream.index), "-c", "copy"]);
        args.extend(strings(&["-f", "matroska", &text(&track)]));
        self.run(args, &info.path, "error", cancel)?;
        let args = strings(&["-v", "error", "-show_frames", "-of", "json", &text(&track)]);
        let (ok, stdout, stderr) = ffmpeg_deps::run_output(&self.ffprobe, &args, cancel)?;
        let data: Value = serde_json::from_slice(&stdout).unwrap_or_default();
        let Some(frames) = data["frames"].as_array().filter(|_| ok) else {
            bail!("{}: {}", info.name(), last_line(&stderr));
        };
        let times = picture_times(frames, info.start, info.duration);
        if !times.is_empty() {
            self.run(picture_args(&track, picture_canvas(info, stream), &work.join("%d.png")), &info.path, "error", cancel)?;
        }
        let missing = times.iter().filter(|(_, _, at)| !work.join(format!("{at}.png")).is_file()).count();
        if missing > 0 {
            let (total, name) = (times.len(), info.name());
            log("warn", format!("⚠️ {missing} of {total} subtitle pictures did not come out of {name}; their lines are missing."));
        }
        let cut = |at: i64| match cancel.is_some_and(|c| c.is_cancelled()) {
            true => Err(anyhow!("Cancelled")),
            false => cut_picture(&work.join(format!("{at}.png")), &work.join(format!("cut{at}.png"))),
        };
        let share = times.len().div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get().min(4))).max(1);
        let marks: Result<Vec<Option<String>>> = std::thread::scope(|scope| {
            let threads: Vec<_> = times
                .chunks(share)
                .map(|some| scope.spawn(move || some.iter().map(|row| cut(row.2)).collect::<Result<Vec<_>>>()))
                .collect();
            let mut all = Vec::new();
            for thread in threads {
                all.extend(thread.join().map_err(|_| anyhow!("a subtitle picture could not be cut"))??);
            }
            Ok(all)
        });
        let mut pictures: Vec<Picture> = Vec::new();
        let mut last = None;
        for ((start, end, at), mark) in times.into_iter().zip(marks?) {
            match pictures.last_mut() {
                Some(before) if mark.is_some() && mark == last && start - before.end <= 100 => before.end = end,
                _ if mark.is_some() => pictures.push(Picture { start, end, path: folder.join(format!("{at}.png")) }),
                _ => {}
            }
            last = mark;
        }
        let _ = std::fs::remove_dir_all(folder);
        std::fs::create_dir_all(folder)?;
        for picture in &pictures {
            std::fs::rename(work.join(format!("cut{}", name_of(&picture.path))), &picture.path)?;
        }
        Ok(pictures)
    }

    /// Write `stream` (default: [`pick_audio`]) as 16 kHz mono 16-bit WAV. A track that starts later than the file,
    /// or has gaps, is filled with silence, so a time in the WAV is the time in the file.
    pub fn extract_audio(&self, info: &MediaInfo, out: &Path, stream: Option<&Stream>, cancel: Cancel) -> Result<()> {
        let stream = stream.or_else(|| pick_audio(info, "")).ok_or_else(|| anyhow!("{} has no audio track.", info.name()))?;
        whole_file(out, |partial| {
            let track = partial.with_file_name(format!("{}.nut", name_of(partial)));
            let made = self
                .run(track_args(&info.path, stream, &track), &info.path, "error", cancel)
                .and_then(|_| self.run(audio_args(&track, partial), &info.path, "error", cancel));
            let _ = std::fs::remove_file(&track);
            made
        })?;
        Ok(())
    }

    /// The silences of an extracted WAV, in seconds.
    pub fn detect_silences(&self, wav: &Path, cancel: Cancel) -> Result<Vec<(f64, f64)>> {
        let mut args = vec!["-i".to_string(), text(wav)];
        args.extend(strings(&["-af", &format!("silencedetect=noise={SILENCE_DB}dB:d={SILENCE_SECONDS}"), "-f", "null", "-"]));
        let report = self.run(args, wav, "info", cancel)?;
        Ok(parse_silences(&report, wav_seconds(wav)?))
    }

    /// Cut an extracted WAV into parts under `max_bytes` in `folder`; one that fits is used as it is.
    pub fn split_audio(&self, wav: &Path, folder: &Path, max_bytes: u64, cancel: Cancel) -> Result<Vec<(AudioPart, PathBuf)>> {
        let (duration, limit) = (wav_seconds(wav)?, seconds_that_fit(max_bytes));
        if duration <= limit {
            return Ok(vec![(AudioPart { index: 0, start: 0.0, end: duration }, wav.to_path_buf())]);
        }
        let mut parts = Vec::new();
        for part in plan_parts(duration, &self.detect_silences(wav, cancel)?, limit) {
            if cancel.is_some_and(|c| c.is_cancelled()) {
                bail!("Cancelled");
            }
            let out = folder.join(format!("part_{:03}.wav", part.index + 1));
            cut_wav(wav, &part, &out)?;
            parts.push((part, out));
        }
        Ok(parts)
    }

    /// Write a copy of `info` with `tracks` added to `out` (its folder and [`output_name`]). Returns the tracks the
    /// output cannot hold.
    pub fn mux(
        &self,
        info: &MediaInfo,
        tracks: &[MuxTrack],
        out: &Path,
        container: &str,
        fonts: &[PathBuf],
        cancel: Cancel,
    ) -> Result<Vec<Stream>> {
        if out.exists() && std::fs::canonicalize(out)? == std::fs::canonicalize(&info.path)? {
            bail!("The output would replace {}.", info.name());
        }
        for track in tracks {
            if !matches!(extension_of(&track.path).as_str(), ".srt" | ".ass" | ".ssa" | ".vtt") {
                bail!("{} cannot be added to a video; use SRT, ASS or VTT.", name_of(&track.path));
            }
        }
        let covers = out.with_file_name(format!("{}.partial_covers", name_of(out)));
        let result = whole_file(out, |partial| {
            let command = mux_command(info, tracks, partial, container, fonts, &covers);
            for (stream, name) in &command.covers {
                std::fs::create_dir_all(&covers)?;
                let mut args = vec!["-i".to_string(), text(&info.path)];
                args.extend(strings(&["-map", &format!("0:{}", stream.index), "-c", "copy", "-frames:v", "1"]));
                args.extend(strings(&["-f", "image2", "-update", "1", &covers.join(name).to_string_lossy()]));
                self.run(args, &info.path, "error", cancel)?;
            }
            self.run(command.args, &info.path, "error", cancel)?;
            Ok(command.dropped)
        });
        let _ = std::fs::remove_dir_all(&covers);
        result
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// A program on PATH (absolute entries only, never one lying in the working folder).
fn on_path(name: &str) -> Option<PathBuf> {
    let file = ffmpeg_deps::binary_name(name, std::env::consts::OS);
    std::env::split_paths(&std::env::var_os("PATH")?).filter(|p| p.is_absolute()).map(|p| p.join(&file)).find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subtitle_style;
    use serde_json::json;

    fn cases() -> Value {
        serde_json::from_str(include_str!("../../../../../tests/fixtures/video_media_cases.json")).unwrap()
    }

    fn list(v: &Value) -> &Vec<Value> {
        v.as_array().unwrap()
    }

    fn s(v: &Value) -> &str {
        v.as_str().unwrap()
    }

    #[test]
    fn languages_match_python() {
        let c = cases();
        let table: Vec<Value> = LANGUAGES.iter().map(|l| json!([l.0, l.1, l.2])).collect();
        assert_eq!(&table, list(&c["languages"]));
        for l in LANGUAGES {
            assert_eq!((language_code(l.0), language_code(l.1), language_code(l.2)), (l.0, l.0, l.0));
            assert_eq!(iso639_2(l.2), l.1);
        }
        for case in list(&c["language_codes"]) {
            assert_eq!(language_code(s(&case[0])), s(&case[1]), "{case}");
        }
        assert_eq!(iso639_2(""), "und");
    }

    #[test]
    fn probes_and_preselection_match_python() {
        for case in list(&cases()["probes"]) {
            let info = parse_probe(&case["json"], Path::new(s(&case["name"])));
            assert_eq!((json!(info.duration), json!(info.has_video())), (case["duration"].clone(), case["has_video"].clone()));
            let streams: Vec<Value> = info
                .streams
                .iter()
                .map(|x| {
                    let mut v = serde_json::to_value(x).unwrap();
                    v["text"] = json!(x.is_text());
                    v["picture"] = json!(x.is_picture());
                    v["cover"] = json!(x.is_cover());
                    v
                })
                .collect();
            assert_eq!(&streams, list(&case["streams"]), "{}", case["name"]);
            for (language, index) in case["audio"].as_object().unwrap() {
                assert_eq!(&json!(pick_audio(&info, language).map(|a| a.index)), index, "{} {language}", case["name"]);
            }
            let sources = subtitle_sources(&info, vec![]);
            for (language, index) in case["subtitle"].as_object().unwrap() {
                let picked = pick_subtitle(&sources, language).map(|p| p.stream.as_ref().unwrap().index);
                assert_eq!(&json!(picked), index, "{} {language}", case["name"]);
            }
        }
    }

    #[test]
    fn picture_times_match_python() {
        for case in list(&cases()["picture_times"]) {
            let times = picture_times(list(&case["frames"]), case["start"].as_f64().unwrap(), case["duration"].as_f64().unwrap());
            assert_eq!(json!(times), case["pictures"], "{}", case["name"]);
        }
        let (dvd, disc) = (Stream { width: 720, height: 576, ..Default::default() }, Stream { width: 3840, height: 2160, ..Default::default() });
        assert_eq!(picture_canvas(&MediaInfo::default(), &dvd), (1920, 1080));
        assert_eq!(picture_canvas(&MediaInfo::default(), &disc), (3840, 2160));
    }

    #[test]
    fn sidecar_files_match_python() {
        for case in list(&cases()["sidecars"]) {
            let tmp = tempfile::tempdir().unwrap();
            for name in list(&case["files"]) {
                std::fs::write(tmp.path().join(s(name)), b"").unwrap();
            }
            let found = find_sidecars(&tmp.path().join(s(&case["video"])));
            let shown: Vec<Value> = found
                .iter()
                .map(|x| {
                    json!({"file": name_of(x.path.as_ref().unwrap()), "codec": x.codec, "language": x.language, "title": x.title,
                           "forced": x.forced, "default": x.default, "partial": x.partial()})
                })
                .collect();
            assert_eq!(&shown, list(&case["found"]));
            for (language, name) in case["picked"].as_object().unwrap() {
                assert_eq!(name_of(pick_subtitle(&found, language).unwrap().path.as_ref().unwrap()), s(name));
            }
        }
    }

    #[test]
    fn silences_and_parts_match_python() {
        let c = cases();
        for case in list(&c["silences"]) {
            assert_eq!(json!(parse_silences(s(&case["text"]), case["duration"].as_f64().unwrap())), case["expected"]);
        }
        for case in list(&c["parts"]) {
            let silences: Vec<(f64, f64)> = serde_json::from_value(case["silences"].clone()).unwrap();
            let parts = plan_parts(case["duration"].as_f64().unwrap(), &silences, case["max"].as_f64().unwrap());
            assert_eq!(json!(parts.iter().map(|p| (p.start, p.end)).collect::<Vec<_>>()), case["expected"]);
            assert!(parts.iter().all(|p| p.end - p.start <= case["max"].as_f64().unwrap()));
        }
        for case in list(&c["fits"]) {
            assert_eq!(json!(seconds_that_fit(case[0].as_u64().unwrap())), case[1]);
        }
    }

    #[test]
    fn mux_commands_match_python() {
        let c = cases();
        let tmp = tempfile::tempdir().unwrap();
        let at = |name: &str| name.split('/').fold(tmp.path().to_path_buf(), |p, part| p.join(part));
        for case in list(&c["mux"]) {
            let probe = list(&c["probes"]).iter().find(|p| p["name"] == case["probe"]).unwrap();
            let info = parse_probe(&probe["json"], &at(s(&case["file"])));
            let tracks: Vec<MuxTrack> = list(&case["tracks"])
                .iter()
                .map(|t| MuxTrack { path: at(s(&t[0])), language: s(&t[1]).into(), title: s(&t[2]).into() })
                .collect();
            let fonts: Vec<PathBuf> = list(&case["fonts"]).iter().map(|f| at(s(f))).collect();
            let container = s(&case["container"]);
            let made = mux_command(&info, &tracks, &at("out.partial"), container, &fonts, &at("covers"));
            let expected: Vec<String> = list(&case["args"])
                .iter()
                .map(|a| s(a).strip_prefix("@/").map(|p| at(p).to_string_lossy().into_owned()).unwrap_or_else(|| s(a).into()))
                .collect();
            assert_eq!(made.args, expected, "{}", case["name"]);
            assert_eq!(json!(made.covers.iter().map(|(x, n)| (x.index, n)).collect::<Vec<_>>()), case["covers"]);
            assert_eq!(json!(made.dropped.iter().map(|x| x.index).collect::<Vec<_>>()), case["dropped"], "{}", case["name"]);
            assert_eq!(output_name(&info, container), s(&case["output"]));
            assert_eq!(style_warning(&info, container).is_some(), case["warns"].as_bool().unwrap());
        }
    }

    #[test]
    fn a_part_of_a_wav_is_a_wav() {
        let tmp = tempfile::tempdir().unwrap();
        let wav = tmp.path().join("a.wav");
        let pcm: Vec<u8> = (0..SAMPLE_RATE * 3).flat_map(|n| (n as i16).to_le_bytes()).collect();
        std::fs::write(&wav, glossarion_extras::tts::wav_from_pcm(&pcm, SAMPLE_RATE)).unwrap();
        assert_eq!(wav_seconds(&wav).unwrap(), 3.0);
        let out = tmp.path().join("parts").join("part_001.wav");
        cut_wav(&wav, &AudioPart { index: 0, start: 1.0, end: 2.5 }, &out).unwrap();
        assert_eq!(wav_seconds(&out).unwrap(), 1.5);
        let cut = std::fs::read(&out).unwrap();
        assert_eq!(&cut[WAV_HEADER as usize..], &pcm[BYTES_PER_SECOND as usize..(BYTES_PER_SECOND * 5 / 2) as usize]);
        std::fs::write(&wav, b"nothing").unwrap();
        assert!(wav_seconds(&wav).is_err());
    }

    #[test]
    fn nothing_half_written_stays_and_bad_requests_are_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("x.bin");
        std::fs::write(&out, b"old").unwrap();
        let failed: Result<()> = whole_file(&out, |partial| {
            std::fs::write(partial, b"half")?;
            bail!("Cancelled")
        });
        assert!(failed.is_err());
        assert_eq!(std::fs::read(&out).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(tmp.path()).unwrap().count(), 1);

        let tools = FfmpegTools { ffmpeg: "no-such-program".into(), ffprobe: "no-such-program".into() };
        let video = tmp.path().join("ep01.mkv");
        std::fs::write(&video, b"video").unwrap();
        let info = MediaInfo { path: video.clone(), ..Default::default() };
        let error = |r: Result<Vec<Stream>>| r.unwrap_err().to_string();
        assert_eq!(error(tools.mux(&info, &[], &video, "same", &[], None)), "The output would replace ep01.mkv.");
        let lrc = MuxTrack { path: "a.lrc".into(), ..Default::default() };
        assert_eq!(error(tools.mux(&info, &[lrc], &out, "same", &[], None)), "a.lrc cannot be added to a video; use SRT, ASS or VTT.");
        assert_eq!(tools.extract_audio(&info, &out, None, None).unwrap_err().to_string(), "ep01.mkv has no audio track.");
        assert!(tools.probe(&video, None).unwrap_err().to_string().contains("could not start"));
    }

    /// The whole path with the pinned programs on generated files. Runs in CI (`GLOSSARION_FFMPEG_E2E=1`);
    /// downloads ~60 MB.
    #[tokio::test]
    async fn real_programs_probe_extract_cut_and_mux() {
        if std::env::var("GLOSSARION_FFMPEG_E2E").ok().as_deref() != Some("1") {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let cancel = CancellationToken::new();
        let data = tmp.path().join("data");
        for asset in ffmpeg_deps::missing_assets(&data) {
            ffmpeg_deps::install_asset(&data, asset, &asset.url(), &cancel, &mut |_| {}, &|_| {}).await.unwrap();
        }
        assert!(ffmpeg_deps::status(&data).installed);
        let tools = FfmpegTools::find(&data).unwrap();
        let at = |name: &str| tmp.path().join(name);
        let path = |name: &str| at(name).to_string_lossy().into_owned();
        std::fs::write(at("a.srt"), "1\n00:00:00,500 --> 00:00:01,500\nHello <i>there</i>\n").unwrap();
        std::fs::write(at("Font.ttf"), [0u8, 1, 0, 0, 1, 2, 3, 4]).unwrap();
        let make = |args: Vec<&str>| {
            tools.run(strings(&args), Path::new("test"), "error", None).unwrap();
        };
        let picture = ["-f", "lavfi", "-i", "testsrc=duration=4:size=160x120:rate=24"];
        let tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=4,volume='if(between(t,1.5,2.5),0,1)':eval=frame"];
        let (srt, jpg, mkv, mp4, avi) = (path("a.srt"), path("cover.jpg"), path("in.mkv"), path("in.mp4"), path("in.avi"));
        make(vec!["-f", "lavfi", "-i", "testsrc=duration=0.1:size=64x64:rate=24", "-frames:v", "1", "-update", "1", &jpg]);
        let mut args = [picture, tone].concat();
        args.extend(["-i", &srt, "-map", "0", "-map", "1", "-map", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"]);
        args.extend(["-c:s", "ass", "-metadata:s:s:0", "language=jpn", "-disposition:s:0", "default", "-attach", &jpg]);
        args.extend(["-metadata:s:t:0", "mimetype=image/jpeg", "-metadata:s:t:0", "filename=cover.jpg", &mkv]);
        make(args);
        make(vec![
            "-i", &mkv, "-map", "0:0", "-map", "0:1", "-map", "0:2", "-c", "copy", "-c:s", "mov_text", "-timecode", "01:00:00:00", &mp4,
        ]);
        let mut args = [picture, tone].concat();
        args.extend(["-c:v", "mpeg4", "-bf", "2", "-c:a", "mp3", &avi]);
        make(args);

        let subtitles = |info: &MediaInfo| -> Vec<(String, String, bool)> {
            info.subtitles().iter().map(|x| (x.codec.clone(), x.language.clone(), x.has("default"))).collect()
        };
        let own = |rows: &[(&str, &str, bool)]| -> Vec<(String, String, bool)> {
            rows.iter().map(|(c, l, d)| (c.to_string(), l.to_string(), *d)).collect()
        };
        let new = [MuxTrack { path: at("a.srt"), language: "English".into(), ..Default::default() }];
        let info = tools.probe(&at("in.mkv"), None).unwrap();
        let out = at("out").join(output_name(&info, "same"));
        assert!(tools.mux(&info, &new, &out, "same", &[at("Font.ttf")], None).unwrap().is_empty());
        let made = tools.probe(&out, None).unwrap();
        assert_eq!(subtitles(&made), own(&[("subrip", "en", true), ("ass", "ja", false)]));
        assert!(made.streams.iter().any(|x| x.is_cover()));
        assert!(made.of("attachment").any(|x| x.filename == "Font.ttf"));
        let mp4 = tools.probe(&at("in.mp4"), None).unwrap();
        for (container, expected) in [
            ("same", own(&[("mov_text", "en", true), ("mov_text", "ja", false)])),
            ("mkv", own(&[("subrip", "en", true), ("subrip", "ja", false)])),
        ] {
            let out = at("out").join(output_name(&mp4, container));
            tools.mux(&mp4, &new, &out, container, &[], None).unwrap();
            assert_eq!(subtitles(&tools.probe(&out, None).unwrap()), expected);
        }
        let avi = tools.probe(&at("in.avi"), None).unwrap();
        let out = at("avi").join(output_name(&avi, "same"));
        tools.mux(&avi, &new, &out, "same", &[], None).unwrap();
        assert_eq!(subtitles(&tools.probe(&out, None).unwrap()), own(&[("subrip", "en", true)]));

        // Blu-ray LPCM becomes plain PCM; a cover WebM cannot hold is left out and reported
        let (disc, clip) = (path("bd.m2ts"), path("clip.webm"));
        let mut args = vec!["-i", mkv.as_str(), "-map", "0:v:0", "-map", "0:a", "-map", "0:a", "-c:v", "copy", "-c:a", "pcm_bluray"];
        args.extend(["-ac", "2", "-ar", "48000", "-sample_fmt:a:0", "s16", "-sample_fmt:a:1", "s32", &disc]);
        make(args);
        let mut args = vec!["-i", mkv.as_str(), "-map", "0:v:0", "-map", "0:a", "-c:v", "libvpx", "-c:a", "libopus", "-attach", &jpg];
        args.extend(["-metadata:s:t:0", "mimetype=image/jpeg", "-metadata:s:t:0", "filename=cover.jpg", "-f", "matroska", &clip]);
        make(args);
        for (name, codecs, dropped) in [
            ("bd.m2ts", vec!["h264", "pcm_s16le", "pcm_s24le", "subrip"], vec![]),
            ("clip.webm", vec!["vp8", "opus", "webvtt"], vec!["mjpeg"]),
        ] {
            let info = tools.probe(&at(name), None).unwrap();
            let out = at("held").join(output_name(&info, "same"));
            let left_out = tools.mux(&info, &new, &out, "same", &[], None).unwrap();
            assert_eq!(left_out.iter().map(|x| x.codec.as_str()).collect::<Vec<_>>(), dropped);
            let made = tools.probe(&out, None).unwrap();
            assert_eq!(made.streams.iter().map(|x| x.codec.as_str()).collect::<Vec<_>>(), codecs);
        }

        // a VTT file with a style: ffmpeg leaves the STYLE block out of the video (6.1 the lines too), the ASS track made
        // from it keeps lines and look
        let style = "Style: Mine,Comic Test,70,&H0000FFFF,&H000000FF,&H00000000,&H80000000,-1";
        let (vtt, _) = subtitle_style::convert(&std::fs::read_to_string(at("a.srt")).unwrap(), ".srt", "vtt", style, false);
        assert!(vtt.contains("Comic Test"));
        std::fs::write(at("a.vtt"), &vtt).unwrap();
        std::fs::write(at("a.ass"), subtitle_style::video_track(&vtt, style)).unwrap();
        for (name, codec, kept) in [("a.vtt", "webvtt", false), ("a.ass", "ass", true)] {
            let track = [MuxTrack { path: at(name), language: "English".into(), ..Default::default() }];
            let out = at("styled").join(format!("{codec}.mkv"));
            tools.mux(&info, &track, &out, "same", &[], None).unwrap();
            let made = tools.probe(&out, None).unwrap();
            assert_eq!(made.subtitles()[0].codec, codec);
            let back = tools.extract_subtitle(&made, made.subtitles()[0], &at("styled").join(codec), None).unwrap();
            let back = std::fs::read_to_string(&back).unwrap();
            assert!(back.contains("Comic Test") == kept && (back.contains("there") || !kept), "{back}");
        }

        // VobSub pictures that start later than their packets
        std::fs::write(at("late.mkv"), include_bytes!("../../../../../tests/fixtures/vobsub_late.mkv")).unwrap();
        let late = tools.probe(&at("late.mkv"), None).unwrap();
        let log = |_: &str, line: String| panic!("{line}");
        let pictures = tools.extract_pictures(&late, late.subtitles()[0], &at("late"), None, &log).unwrap();
        let times: Vec<_> = pictures.iter().map(|p| (p.start, p.end)).collect();
        assert_eq!(times, [(102, 1490), (2352, 3740), (6000, 7490)]);

        let text_track = tools.extract_subtitle(&mp4, mp4.subtitles()[0], &at("back"), None).unwrap();
        assert_eq!(name_of(&text_track), "back.srt");
        assert!(std::fs::read_to_string(&text_track).unwrap().contains("Hello <i>there</i>"));

        let wav = at("a.wav");
        tools.extract_audio(&info, &wav, None, None).unwrap();
        let silences = tools.detect_silences(&wav, None).unwrap();
        assert!(silences.len() == 1 && (silences[0].0 - 1.5).abs() < 0.1 && (silences[0].1 - 2.5).abs() < 0.1, "{silences:?}");
        let parts = tools.split_audio(&wav, &at("parts"), WAV_HEADER + 3 * BYTES_PER_SECOND, None).unwrap();
        assert!(parts.len() == 2 && (parts[0].0.end - 2.0).abs() < 0.1, "{parts:?}");

        // damaged AC3 packets that say mono in a stereo track: what comes after them stays at its time in the file
        let damaged = path("damaged.mkv");
        let tone = "sine=frequency=440:duration=12,volume='if(between(t,9,10),0,1)':eval=frame";
        make(vec!["-f", "lavfi", "-i", tone, "-ar", "48000", "-ac", "2", "-c:a", "ac3", &damaged]);
        let args = strings(&["-v", "error", "-select_streams", "a:0", "-show_packets", "-of", "json", &damaged]);
        let (_, packets, _) = ffmpeg_deps::run_output(&tools.ffprobe, &args, None).unwrap();
        let packets: Value = serde_json::from_slice(&packets).unwrap();
        let mut data = std::fs::read(&damaged).unwrap();
        for number in [100, 160, 220] {
            let start: usize = packets["packets"][number]["pos"].as_str().unwrap().parse().unwrap();
            data[start + 4 + 6] = data[start + 4 + 6] & 0x1f | 0x20; // after the block's own header
        }
        std::fs::write(&damaged, data).unwrap();
        let late = tools.probe(&at("damaged.mkv"), None).unwrap();
        let wav = at("damaged.wav");
        tools.extract_audio(&late, &wav, None, None).unwrap();
        let silences: Vec<_> = tools.detect_silences(&wav, None).unwrap().iter().map(|s| (s.0.round(), s.1.round())).collect();
        assert_eq!((wav_seconds(&wav).unwrap().round(), silences), (12.0, vec![(9.0, 10.0)]));

        // Stop, and a file that is no video
        cancel.cancel();
        let stopped = tools.mux(&info, &new, &at("stopped").join("x.mkv"), "same", &[], Some(&cancel));
        assert_eq!(stopped.unwrap_err().to_string(), "Cancelled");
        assert_eq!(std::fs::read_dir(at("stopped")).unwrap().count(), 0);
        assert!(tools.probe(&at("a.srt"), None).unwrap().audio().is_empty());
        std::fs::write(at("broken.mp4"), b"no video").unwrap();
        assert!(tools.probe(&at("broken.mp4"), None).unwrap_err().to_string().starts_with("broken.mp4 could not be read"));
    }
}
