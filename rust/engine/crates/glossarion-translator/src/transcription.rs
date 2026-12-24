//! Speech to timed subtitles: which service transcribes, what it is sent, and its answer as an `.srt`.
//! Port of `src/transcription_core.py` and `UnifiedClient.transcribe_audio`;
//! `tests/fixtures/transcription_cases.json` checks both.
//!
//! * **Pool.** The Transcription keys (`transcription_keys` / `use_transcription_keys`). A keyless
//!   `koboldpull/` entry runs Whisper on this computer; every other entry is an API.
//!   [`ensure_local_entry`] puts the local one in, [`Transcriber::new`] narrows the pool to one side.
//! * **Prompt.** Whatever a model is told comes from the editable "Transcription" prompt profile. Models that
//!   follow instructions (Gemini) get it whole; Whisper takes no instructions, so its `prompt` field gets only
//!   what `{glossary_terms}` stands for, and nothing when the profile has no such placeholder.
//!
//! Cutting the audio into parts is `video_media.rs`.

use crate::dispatch;
use crate::video_media::{self, language_code};
use anyhow::{anyhow, bail, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use glossarion_core::config::ConfigStore;
use glossarion_core::profiles;
use glossarion_extras::tts::{error_message, retry_wait};
use glossarion_providers::local_models::{self, SttDevice, SttStop, KOBOLD_PREFIX, STT_BACKEND_KEY, STT_DEVICE_KEY};
use glossarion_providers::{parse_retry_after, KeyContext, KeyPoolEntry, KeyRotator, PoolPick, StreamCallback, StreamDelta};
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

pub const LOCAL_MODEL: &str = "koboldpull/whisper-large-v3-turbo";
pub const POOL_ID: &str = "transcription";
pub const KEYS: &str = "transcription_keys";
pub const TOGGLE: &str = "use_transcription_keys";
/// The prompt profile whose text a transcription model gets.
pub const PROFILE_NAME: &str = "Transcription";

pub const NO_API_KEYS: &str =
    "Transcription Keys has no enabled API entry. Add one (for example groq/whisper-large-v3-turbo).";
pub const NO_LOCAL: &str = "Transcription Keys has no enabled koboldpull/ entry.";

fn no_times(model: &str) -> anyhow::Error {
    let model = if model.is_empty() { "The model" } else { model };
    anyhow!("{model} returned text without times, so it can't be made into subtitles.")
}

// ---- the pool ------------------------------------------------------------------------------------

/// The model of a pool entry as one name: this app keeps the provider apart (`koboldpull` + `whisper-tiny`).
pub fn entry_model(provider: &str, model: &str) -> String {
    let (provider, model) = (provider.trim().to_ascii_lowercase(), model.trim());
    let prefix = format!("{provider}/");
    let own_name = matches!(provider.as_str(), "koboldpull" | "groq");
    if own_name && !model.is_empty() && !model.to_ascii_lowercase().starts_with(&prefix) {
        return format!("{prefix}{model}");
    }
    model.to_string()
}

fn field<'a>(entry: &'a Value, key: &str) -> &'a str {
    entry.get(key).and_then(Value::as_str).unwrap_or("")
}

/// A `koboldpull/` entry: Whisper on this computer (or on the user's own KoboldCpp).
pub fn is_local_entry(entry: &Value) -> bool {
    is_local_model(&entry_model(field(entry, "provider"), field(entry, "model")))
}

fn is_local_model(model: &str) -> bool {
    model.to_ascii_lowercase().starts_with(KOBOLD_PREFIX)
}

/// Add the local Whisper entry (no key) to the end of the Transcription pool and turn the pool on, when it has
/// no `koboldpull/` entry. The user's own entries are never removed or reordered. True when it was added.
pub fn ensure_local_entry(cfg: &ConfigStore) -> Result<bool> {
    let has_one = cfg
        .get(KEYS)?
        .as_ref()
        .and_then(Value::as_array)
        .is_some_and(|keys| keys.iter().any(is_local_entry));
    if has_one {
        return Ok(false);
    }
    let entry = json!({"name": "Whisper on this computer", "provider": "koboldpull", "model": LOCAL_MODEL, "api_key": ""});
    profiles::add_pool_key(cfg, POOL_ID, entry.as_object().expect("an object"))?;
    profiles::toggle_key_pool(cfg, POOL_ID, true)?;
    Ok(true)
}

// ---- which service -------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteKind {
    Koboldpull,
    /// `/audio/transcriptions` as OpenAI, Groq and most local servers have it
    OpenAi,
    Mistral,
    Gemini,
}

/// `model`: the name sent; `url`: the endpoint ("" for koboldpull, known once its server runs, and Gemini);
/// `max_bytes`: one part's WAV.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Route {
    pub kind: RouteKind,
    pub model: String,
    pub url: String,
    pub max_bytes: u64,
}

const OPENAI_URL: &str = "https://api.openai.com/v1";
const GROQ_URL: &str = "https://api.groq.com/openai/v1";
const MISTRAL_URL: &str = "https://api.mistral.ai/v1";
const GEMINI_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const PATH: &str = "/audio/transcriptions";
const API_BYTES: u64 = 25_000_000;
/// Gemini takes 20 MB per request with the audio inside it as Base64 (a third larger).
const GEMINI_BYTES: u64 = 14_000_000;
/// KoboldCpp has no limit; parts of about ten minutes keep Stop, progress and resume useful.
const LOCAL_BYTES: u64 = 20_000_000;

fn endpoint_url(base: &str) -> String {
    let base = base.trim().trim_end_matches('/');
    if base.ends_with(PATH) { base.to_string() } else { format!("{base}{PATH}") }
}

fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("valid built-in regex"))
}

fn last_part(name: &str) -> String {
    name.rsplit('/').next().unwrap_or(name).to_string()
}

/// The service for a pool entry's `model` (`endpoint`: the entry's own server; `groq_url`: the Groq address set
/// in Settings). An error for a model that can't give timed text.
pub fn pick_route(model: &str, endpoint: &str, groq_url: &str) -> Result<Route> {
    static UNTIMED: OnceLock<Regex> = OnceLock::new();
    let name = model.trim();
    let lower = name.to_lowercase();
    let route = |kind, model: String, url: String, max_bytes| Ok(Route { kind, model, url, max_bytes });
    let groq = || endpoint_url(if groq_url.trim().is_empty() { GROQ_URL } else { groq_url });
    if is_local_model(name) {
        return route(RouteKind::Koboldpull, name.into(), String::new(), LOCAL_BYTES);
    }
    if rx(&UNTIMED, r"gpt-[\w.-]*transcribe").is_match(&lower) {
        bail!("{name} returns no times, so it can't make subtitles. Use groq/whisper-large-v3-turbo or whisper-1.");
    }
    if !endpoint.trim().is_empty() {
        return route(RouteKind::OpenAi, name.into(), endpoint_url(endpoint), API_BYTES);
    }
    if ["gemini", "models/gemini", "google/gemini"].iter().any(|p| lower.starts_with(p)) {
        return route(RouteKind::Gemini, last_part(name), String::new(), GEMINI_BYTES);
    }
    if lower.starts_with("groq/") {
        return route(RouteKind::OpenAi, name[5..].into(), groq(), API_BYTES);
    }
    if lower.contains("voxtral") {
        return route(RouteKind::Mistral, last_part(name), endpoint_url(MISTRAL_URL), API_BYTES);
    }
    if matches!(lower.as_str(), "whisper-1" | "openai/whisper-1") {
        return route(RouteKind::OpenAi, "whisper-1".into(), endpoint_url(OPENAI_URL), API_BYTES);
    }
    // Groq is the service with these names
    if matches!(lower.as_str(), "whisper-large-v3" | "whisper-large-v3-turbo") {
        return route(RouteKind::OpenAi, name.into(), groq(), API_BYTES);
    }
    bail!(
        "{} can't transcribe audio. Use {LOCAL_MODEL} (free, on this computer), groq/whisper-large-v3-turbo, whisper-1, \
         voxtral-mini-latest, a Gemini model, or an entry with its own endpoint.",
        if name.is_empty() { "This entry" } else { name }
    )
}

/// The form fields beside `file`. `language`: a code or name, "" / `auto` to detect; `hint`: Whisper's `prompt`
/// field.
pub fn request_fields(route: &Route, language: &str, hint: &str) -> Vec<(&'static str, String)> {
    let local = route.kind == RouteKind::Koboldpull;
    let mut fields = vec![("model", if local { last_part(&route.model) } else { route.model.clone() })];
    if route.kind == RouteKind::Mistral {
        // it refuses a language together with timestamps, and has no prompt field
        fields.push(("timestamp_granularities", "segment".into()));
        return fields;
    }
    fields.push(("response_format", "verbose_json".into()));
    fields.push(("timestamp_granularities[]", "segment".into()));
    let code = language_code(language);
    if !code.is_empty() {
        fields.push(("language", code.into()));
    }
    if !hint.is_empty() {
        fields.push(("prompt", hint.into()));
    }
    if local {
        fields.push(("suppress_non_speech", "true".into()));
    }
    fields
}

// ---- the prompt ----------------------------------------------------------------------------------

const TERMS: &str = "{glossary_terms}";
/// Whisper reads the last 224 tokens of its prompt; more would push the first terms out.
const HINT_CHARS: usize = 600;

fn joined(terms: &[String]) -> String {
    terms.iter().map(|t| t.trim()).filter(|t| !t.is_empty()).collect::<Vec<_>>().join(", ")
}

/// The profile's text with its placeholders filled. A line that needs `{glossary_terms}` goes away when there
/// are none. `{source_lang}` is the language's name, or `auto-detect`.
pub fn render_prompt(template: &str, source_language: &str, glossary_terms: &[String]) -> String {
    let terms = joined(glossary_terms);
    let code = language_code(source_language);
    let name = video_media::LANGUAGES.iter().find(|l| l.0 == code).map(|l| l.2).unwrap_or("auto-detect");
    let lines: Vec<&str> = template.lines().filter(|l| !terms.is_empty() || !l.contains(TERMS)).collect();
    lines.join("\n").replace("{source_lang}", name).replace(TERMS, &terms).trim().to_string()
}

/// Whisper's `prompt` field: the glossary terms when the profile asks for them, cut between two terms.
pub fn whisper_hint(template: &str, glossary_terms: &[String]) -> String {
    if !template.contains(TERMS) {
        return String::new();
    }
    let terms = joined(glossary_terms);
    if terms.chars().count() <= HINT_CHARS {
        return terms;
    }
    let cut: String = terms.chars().take(HINT_CHARS).collect();
    cut.rsplit_once(',').map(|(kept, _)| kept.trim().to_string()).unwrap_or_default()
}

// ---- the answer ----------------------------------------------------------------------------------

/// One subtitle: `start` / `end` in milliseconds.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Cue {
    pub start: i64,
    pub end: i64,
    pub text: String,
}

fn ms(seconds: f64) -> i64 {
    ((seconds * 1000.0 + 0.5) as i64).max(0)
}

fn clean(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The cues of a `/audio/transcriptions` answer (`segments` with `start` / `end` in seconds). An answer with no
/// speech gives none; text without times is an error.
pub fn parse_response(data: &Value, model: &str) -> Result<Vec<Cue>> {
    let mut cues = Vec::new();
    for segment in data.get("segments").and_then(Value::as_array).into_iter().flatten() {
        let time = |key: &str| segment.get(key).and_then(Value::as_f64).map(ms);
        let text = clean(field(segment, "text"));
        if let (false, Some(start), Some(end)) = (text.is_empty(), time("start"), time("end")) {
            if end > start {
                cues.push(Cue { start, end, text });
            }
        }
    }
    if cues.is_empty() && !clean(field(data, "text")).is_empty() {
        return Err(no_times(model));
    }
    Ok(cues)
}

const TIME: &str = r"(?:([0-9]{1,2}):)?([0-9]{1,3}):([0-9]{1,2})(?:[.,]([0-9]{1,3}))?";

fn time_ms(parts: &regex::Captures, first: usize) -> i64 {
    let number = |i: usize| parts.get(first + i).and_then(|m| m.as_str().parse::<i64>().ok()).unwrap_or(0);
    let fraction = parts.get(first + 3).map(|m| m.as_str()).unwrap_or("0");
    let thousandths: i64 = format!("{fraction:0<3}").parse().unwrap_or(0);
    ((number(0) * 60 + number(1)) * 60 + number(2)) * 1000 + thousandths
}

/// The cues of an answer written as `[MM:SS.mmm --> MM:SS.mmm] text` lines (the Transcription profile's format);
/// a line without times continues the one before it.
pub fn parse_lines(text: &str, model: &str) -> Result<Vec<Cue>> {
    static LINE: OnceLock<Regex> = OnceLock::new();
    let line_rx = LINE.get_or_init(|| {
        Regex::new(&format!(r"^\W*?{TIME}\s*(?:-->|->|-|–|—|to)\s*{TIME}\s*\]?\s*[:|]?\s*(.*)$")).expect("valid built-in regex")
    });
    let mut cues: Vec<Cue> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            continue;
        }
        if let Some(found) = line_rx.captures(line) {
            cues.push(Cue { start: time_ms(&found, 1), end: time_ms(&found, 5), text: clean(&found[9]) });
        } else if let Some(last) = cues.last_mut() {
            if !trimmed.is_empty() && !trimmed.chars().all(|c| c.is_ascii_digit()) {
                last.text = clean(&format!("{} {line}", last.text));
            }
        }
    }
    cues.retain(|c| !c.text.is_empty() && c.end > c.start);
    if cues.is_empty() && !clean(text).is_empty() {
        return Err(no_times(model));
    }
    Ok(cues)
}

/// Whisper repeats one line over music and silence: a run of more than three equal lines keeps its first.
fn drop_loops(cues: Vec<Cue>) -> Vec<Cue> {
    let mut kept = Vec::with_capacity(cues.len());
    for run in cues.chunk_by(|a, b| a.text.to_lowercase() == b.text.to_lowercase()) {
        kept.extend_from_slice(if run.len() > 3 { &run[..1] } else { run });
    }
    kept
}

/// One list from `(part start, part end or None, its cues)` (seconds): each cue moved by its part's start and
/// kept inside the part, repeated lines dropped, no cue ending after the next one starts.
pub fn merge_parts(parts: &[(f64, Option<f64>, Vec<Cue>)]) -> Vec<Cue> {
    let mut cues = Vec::new();
    for (start, end, found) in parts {
        let offset = ms(*start);
        let limit = end.map(ms).unwrap_or(i64::MAX);
        for cue in found {
            let (first, last) = (cue.start + offset, (cue.end + offset).min(limit));
            if last > first {
                cues.push(Cue { start: first, end: last, text: cue.text.clone() });
            }
        }
    }
    cues.sort_by_key(|c| (c.start, c.end));
    let mut cues = drop_loops(cues);
    for i in 1..cues.len() {
        let next = cues[i].start;
        let cue = &mut cues[i - 1];
        if cue.end > next && next > cue.start {
            cue.end = next;
        }
    }
    cues
}

// ---- readable subtitles --------------------------------------------------------------------------

/// Two lines of 42 letters (21 Chinese, Japanese or Korean ones), shown at most this long.
pub const MAX_WIDTH: usize = 84;
pub const MAX_MS: i64 = 7000;
/// A line this short is not cut, however long it is shown.
const MIN_WIDTH: usize = 24;
const SENTENCE: &str = ".!?…。！？";
const COMMA: &str = ",;:、，；：";

fn wide(c: char) -> bool {
    matches!(c as u32,
        0x1100..=0x115F | 0x2E80..=0xA4CF | 0xAC00..=0xD7A3 | 0xF900..=0xFAFF | 0xFE30..=0xFE6F
        | 0xFF00..=0xFF60 | 0xFFE0..=0xFFE6 | 0x20000..=0x3FFFD)
}

/// How wide the text is on screen, in letters: Chinese, Japanese and Korean characters count twice.
pub fn width(text: &str) -> usize {
    text.chars().map(|c| if wide(c) { 2 } else { 1 }).sum()
}

/// Where to cut a line in two (a byte index): the sentence end, else comma, else space (or a place between two
/// wide characters) nearest its middle; the first two only away from the ends. None when there is nowhere.
fn cut(text: &str) -> Option<usize> {
    let total = width(text);
    let mut before = 0;
    let mut best: Option<(u8, usize, usize)> = None; // rank, distance, index: the smallest wins
    let mut chars = text.char_indices().peekable();
    while let Some((_, c)) = chars.next() {
        let Some(&(at, next)) = chars.peek() else { break };
        before += if wide(c) { 2 } else { 1 };
        let open_after = next == ' ' || wide(c);
        let mut rank = if SENTENCE.contains(c) && !SENTENCE.contains(next) && open_after {
            0
        } else if COMMA.contains(c) && open_after {
            1
        } else if next == ' ' {
            2
        } else if wide(c) && wide(next) && !SENTENCE.contains(next) && !COMMA.contains(next) {
            3
        } else {
            continue;
        };
        if rank < 2 && !(total <= before * 5 && before * 5 <= total * 4) {
            rank = 2;
        }
        let candidate = (rank, (before * 2).abs_diff(total), at);
        if best.is_none_or(|b| candidate < b) {
            best = Some(candidate);
        }
    }
    best.map(|b| b.2)
}

/// Cut long cues into readable ones, their time shared out by text length.
pub fn split_cues(cues: Vec<Cue>) -> Vec<Cue> {
    let mut result = Vec::with_capacity(cues.len());
    for cue in cues {
        let size = width(&cue.text);
        let too_long = size > MAX_WIDTH || (cue.end - cue.start > MAX_MS && size > MIN_WIDTH);
        let Some(at) = too_long.then(|| cut(&cue.text)).flatten() else {
            result.push(cue);
            continue;
        };
        let (left, right) = (cue.text[..at].trim().to_string(), cue.text[at..].trim().to_string());
        let (l, r) = (width(&left) as i64, width(&right) as i64);
        let middle = cue.start + (cue.end - cue.start) * l / (l + r);
        result.extend(split_cues(vec![
            Cue { start: cue.start, end: middle, text: left },
            Cue { start: middle, end: cue.end, text: right },
        ]));
    }
    result
}

fn stamp(ms: i64) -> String {
    format!("{:02}:{:02}:{:02},{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000)
}

/// A line of the live log; `start`: where its audio part starts, in seconds.
pub fn spoken_line(cue: &Cue, start: f64) -> String {
    let seconds = (cue.start + (start * 1000.0 + 0.5) as i64) / 1000;
    format!("🎙️ [{}:{:02}:{:02}] {}", seconds / 3600, seconds / 60 % 60, seconds % 60, cue.text)
}

/// Finds the finished lines of a [`parse_lines`] answer while it is being written.
#[derive(Default)]
struct LiveLines {
    text: String,
    shown: usize,
}

impl LiveLines {
    /// The cues that `text` finished; `last`: nothing follows, so the last cue is finished too.
    fn feed(&mut self, text: &str, last: bool) -> Vec<Cue> {
        self.text.push_str(text);
        if !last && !text.contains('\n') {
            return vec![];
        }
        let whole = if last { &self.text[..] } else { self.text.rsplit_once('\n').map_or("", |(before, _)| before) };
        let cues = parse_lines(whole, "").unwrap_or_default();
        let until = if last { cues.len() } else { cues.len().saturating_sub(1) }; // the next line may go on with the last cue
        let ready = cues.get(self.shown..until).unwrap_or_default().to_vec();
        self.shown += ready.len();
        ready
    }
}

pub fn to_srt(cues: &[Cue]) -> String {
    let blocks: Vec<String> = cues
        .iter()
        .enumerate()
        .map(|(i, c)| format!("{}\n{} --> {}\n{}\n", i + 1, stamp(c.start), stamp(c.end), c.text))
        .collect();
    blocks.join("\n")
}

// ---- the requests --------------------------------------------------------------------------------

/// One part to transcribe. `language`: the spoken language as a code or name, "" to detect it; `prompt`: the text
/// of the "Transcription" prompt profile, whose placeholder `glossary_terms` fills.
#[derive(Debug, Clone, Copy)]
pub struct AudioRequest<'a> {
    pub path: &'a Path,
    /// Where the file starts in the whole recording, in seconds (for the times of the live log).
    pub start: f64,
    pub language: &'a str,
    pub prompt: &'a str,
    pub glossary_terms: &'a [String],
}

/// A request that failed. `rate_limited`: another key may still work now.
struct Failed {
    error: anyhow::Error,
    rate_limited: Option<Duration>,
}

impl From<anyhow::Error> for Failed {
    fn from(error: anyhow::Error) -> Self {
        Failed { error, rate_limited: None }
    }
}

/// The Transcription pool for one run (`transcription_core.configure_key_pool`).
pub struct Transcriber {
    http: reqwest::Client,
    data_dir: PathBuf,
    local: KeyRotator,
    api: KeyRotator,
    entries: Vec<KeyPoolEntry>,
    /// The Transcription pool is on: a run uses its `koboldpull/` entries or the others, not both.
    sides: bool,
    use_api: AtomicBool,
    device: SttDevice,
    groq_url: String,
    gemini_url: String,
    delay: (f64, f64),
    retries: u32,
    /// Streaming is on: the lines are shown in the log as they come.
    live: bool,
}

/// Logs finished lines.
type Show<'a> = &'a (dyn Fn(&[Cue]) + Send + Sync);

impl Transcriber {
    /// `backend`: `local` or `api`; None: the saved choice, else local. Adds the local entry when the pool has
    /// none. With the pool turned off the main multi-key pool is used when it is on, else the main key and model.
    pub fn new(cfg: &ConfigStore, data_dir: &Path, backend: Option<&str>) -> Result<Self> {
        ensure_local_entry(cfg)?;
        let saved = cfg.get_str(STT_BACKEND_KEY).unwrap_or_default();
        let backend = backend.filter(|b| matches!(*b, "local" | "api")).unwrap_or(saved.trim());
        let (sides, mut raw) = profiles::list_raw_pool_entries(cfg, POOL_ID)?;
        if !sides {
            let (multi, main) = profiles::list_raw_pool_entries(cfg, "multi")?;
            raw = if multi { main } else { vec![] };
        }
        let mut entries: Vec<KeyPoolEntry> =
            raw.into_iter().zip(1..).map(|(item, id)| dispatch::pool_entry(item, id)).collect();
        if !sides && entries.is_empty() {
            entries.push(main_entry(cfg));
        }
        for entry in &mut entries {
            entry.model = entry_model(&entry.provider, &entry.model);
            entry.keyless = true; // the user's own server may need no key; the services say so themselves
        }
        let rotator = |local: bool| {
            let side: Vec<KeyPoolEntry> = entries.iter().filter(|e| !sides || is_local_model(&e.model) == local).cloned().collect();
            let frequency = cfg.get_u64_any(&["rotation_frequency"], 1).max(1) as usize;
            KeyRotator::with_rotation(side, cfg.get_bool_any(&["force_key_rotation"], true), frequency)
        };
        Ok(Transcriber {
            http: reqwest::Client::builder().connect_timeout(Duration::from_secs(20)).build()?,
            data_dir: data_dir.to_path_buf(),
            local: rotator(true),
            api: rotator(false),
            use_api: AtomicBool::new(backend == "api"),
            device: SttDevice::new(&cfg.get_str(STT_DEVICE_KEY).unwrap_or_default(), crate::compute::nvidia_gpu_name()),
            groq_url: cfg.get_str("groq_base_url").unwrap_or_default(),
            gemini_url: GEMINI_URL.into(),
            delay: dispatch::global_delay_range(cfg),
            retries: cfg.get_u64_any(&["max_retries"], 7).clamp(1, 10) as u32,
            live: cfg.get_bool_any(&["enable_streaming"], true) && crate::request_settings::stream_logs_allowed(cfg, "koboldpull"),
            entries,
            sides,
        })
    }

    /// Whether this run transcribes with API entries (also after "Use an API key instead").
    pub fn uses_api(&self) -> bool {
        self.use_api.load(Ordering::SeqCst)
    }

    /// The largest WAV part every enabled entry of the run takes (for `video_media.rs`'s `split_audio`).
    pub fn max_part_bytes(&self) -> u64 {
        let api = self.uses_api();
        self.entries
            .iter()
            .filter(|e| e.enabled && (!self.sides || is_local_model(&e.model) != api))
            .filter_map(|e| pick_route(&e.model, &e.custom_endpoint, &self.groq_url).ok())
            .map(|r| r.max_bytes)
            .min()
            .unwrap_or(LOCAL_BYTES)
    }

    /// The speech in `request.path` as timed cues, counted from the file's start ([`merge_parts`] joins the parts
    /// of a longer recording). A service without times is an error instead of untimed text.
    pub async fn transcribe(
        &self,
        request: AudioRequest<'_>,
        cancel: &CancellationToken,
        log: &Arc<dyn Fn(String) + Send + Sync>,
    ) -> Result<Vec<Cue>> {
        // entries out for this request, and the rate-limited ones that already had their one rest
        let (mut failed, mut rested): (HashSet<i64>, HashSet<i64>) = Default::default();
        let mut last: Option<anyhow::Error> = None;
        loop {
            let api = self.uses_api();
            let rotator = if api { &self.api } else { &self.local };
            let entry = match rotator.pick_for(Some(KeyContext::Transcription), &failed) {
                PoolPick::Ready(entry) => entry,
                PoolPick::AllCoolingDown { wait_secs, .. } => {
                    log(format!("⏳ Transcription: every key is resting, waiting {wait_secs}s"));
                    pause(Duration::from_secs(wait_secs), cancel).await?;
                    continue;
                }
                PoolPick::Empty => {
                    return Err(last.unwrap_or_else(|| {
                        anyhow!(match (self.sides, api) {
                            (false, _) => "Transcription key pool has no available keys",
                            (_, true) => NO_API_KEYS,
                            _ => NO_LOCAL,
                        })
                    }))
                }
            };
            if let Some(until) = rotator.queue_wait_until(Some(KeyContext::Transcription)) {
                let wait = (until - chrono::Utc::now()).to_std().unwrap_or_default();
                log(format!("⏳ Request Queue (transcription): waiting {}s", wait.as_secs()));
                pause(wait, cancel).await?;
            }
            let mut tried = failed.clone();
            tried.insert(entry.id);
            let sent = tokio::select! {
                _ = cancel.cancelled() => {
                    if !api {
                        local_models::stop_transcription_server();
                    }
                    bail!("Cancelled");
                }
                sent = self.send(&entry, request, rotator, &tried, log) => sent,
            };
            let failure = match sent {
                Ok(cues) => {
                    rotator.record_success(entry.id);
                    return Ok(cues);
                }
                Err(failure) => failure,
            };
            match failure.error.downcast_ref::<SttStop>() {
                Some(SttStop::UseApi) if !api => {
                    log("🎙️ Transcription: using the API entries of Transcription Keys".into());
                    self.use_api.store(true, Ordering::SeqCst);
                    failed.clear();
                    rested.clear();
                    last = None;
                    continue;
                }
                Some(SttStop::NoAnswer | SttStop::Declined(_)) => return Err(failure.error),
                _ => {}
            }
            rotator.record_error(entry.id, &failure.error.to_string());
            match failure.rate_limited {
                Some(wait) if rested.insert(entry.id) => {
                    rotator.mark_cooldown(entry.id, wait.as_secs().max(entry.cooldown_secs) as i64)
                }
                _ => {
                    failed.insert(entry.id);
                }
            }
            log(format!("⚠️ Transcription with {} failed: {}", entry.model, failure.error));
            last = Some(failure.error);
        }
    }

    /// `tried`: this entry and those that failed for this request.
    async fn send(
        &self,
        entry: &KeyPoolEntry,
        request: AudioRequest<'_>,
        rotator: &KeyRotator,
        tried: &HashSet<i64>,
        log: &Arc<dyn Fn(String) + Send + Sync>,
    ) -> Result<Vec<Cue>, Failed> {
        let route = pick_route(&entry.model, &entry.custom_endpoint, &self.groq_url)?;
        let audio = tokio::fs::read(request.path).await.map_err(|e| anyhow!("{}: {e}", request.path.display()))?;
        let file = file_name(request.path);
        let own_delay = entry.api_call_delay_ms as f64 / 1000.0;
        let delay = match route.kind {
            RouteKind::Koboldpull => (0.0, 0.0), // nothing to spare on this computer
            _ if own_delay > 0.0 => (own_delay, (entry.api_call_delay_max_ms as f64 / 1000.0).max(own_delay)),
            _ => self.delay,
        };
        let (_turn, wait) = dispatch::reserve_api_call_turn("transcription", delay)?;
        tokio::time::sleep(wait).await;
        log(format!("🎙️ Transcription: {} ({file}, {:.1} MB)", entry.model, audio.len() as f64 / 1e6));

        let show = |cues: &[Cue]| cues.iter().for_each(|c| log(spoken_line(c, request.start)));
        let live: Option<Show> = if self.live { Some(&show) } else { None };
        if route.kind == RouteKind::Gemini {
            let prompt = render_prompt(request.prompt, request.language, request.glossary_terms);
            return self.gemini(entry, &route, &audio, &prompt, rotator, tried, log, live).await;
        }
        let fields = request_fields(&route, request.language, &whisper_hint(request.prompt, request.glossary_terms));
        if route.kind != RouteKind::Koboldpull {
            let timeout = Duration::from_secs(600);
            let build = || {
                let post = self.form(&route.url, request.path, &audio, &fields).timeout(timeout);
                if entry.api_key.is_empty() { post } else { post.bearer_auth(&entry.api_key) }
            };
            let data = self.post(build, tried, rotator, log, None).await?;
            let cues = parse_response(&data, &route.model)?;
            if let Some(show) = live {
                show(&cues); // these services answer a part at once
            }
            return Ok(cues);
        }
        // KoboldCpp takes one transcription at a time and refuses a long queue
        static TURN: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
        let _turn = TURN.lock().await;
        let progress: Option<StreamCallback> = Some(Arc::new({
            let log = log.clone();
            move |delta| {
                if let StreamDelta::Status(text) = delta {
                    log(text);
                }
            }
        }));
        let base = local_models::kobold_transcription_url(&self.http, &self.data_dir, &route.model, &self.device, &progress).await?;
        self.whisper(&format!("{base}/v1{PATH}"), &route, request, audio, fields, tried, rotator, log, live).await
    }

    /// Whisper in KoboldCpp at `url`.
    #[allow(clippy::too_many_arguments)]
    async fn whisper(
        &self,
        url: &str,
        route: &Route,
        request: AudioRequest<'_>,
        audio: Vec<u8>,
        mut fields: Vec<(&'static str, String)>,
        tried: &HashSet<i64>,
        rotator: &KeyRotator,
        log: &Arc<dyn Fn(String) + Send + Sync>,
        live: Option<Show<'_>>,
    ) -> Result<Vec<Cue>, Failed> {
        // it only answers a whole file, so with live lines it gets the part in short pieces
        let pieces = match live {
            Some(_) => {
                let path = request.path.to_path_buf();
                tokio::task::spawn_blocking(move || crate::video_media::wav_pieces(&path)).await.map_err(anyhow::Error::from)??
            }
            None => vec![(0.0, f64::INFINITY, audio)],
        };
        let mut found = Vec::new();
        for (start, end, sound) in &pieces {
            let data = self.post(|| self.form(url, request.path, sound, &fields), tried, rotator, log, None).await?;
            let cues = parse_response(&data, &route.model).map_err(|e| {
                anyhow!("{e} KoboldCpp gives times from version 1.127 with a Whisper .bin model (--transcribemodel).")
            })?;
            let spoken = crate::video_media::language_code(field(&data, "language"));
            if !cues.is_empty() && !spoken.is_empty() && !fields.iter().any(|(name, _)| *name == "language") {
                fields.push(("language", spoken.to_string())); // one language for the whole part
            }
            found.push((*start, Some(*end).filter(|e| e.is_finite()), cues));
            if let Some(show) = live {
                show(&merge_parts(&found[found.len() - 1..]));
            }
        }
        Ok(if found.len() == 1 { found.remove(0).2 } else { merge_parts(&found) })
    }

    fn form(&self, url: &str, path: &Path, audio: &[u8], fields: &[(&'static str, String)]) -> reqwest::RequestBuilder {
        let mut form = reqwest::multipart::Form::new();
        for (name, value) in fields {
            form = form.text(*name, value.clone());
        }
        let part = reqwest::multipart::Part::bytes(audio.to_vec()).file_name(file_name(path).to_string()).mime_str("audio/wav");
        self.http.post(url).multipart(form.part("file", part.expect("a valid type")))
    }

    /// Gemini listens to the audio and writes the timed lines the prompt asks for (approximate timing); `live` gets them
    /// while it writes.
    #[allow(clippy::too_many_arguments)]
    async fn gemini(
        &self,
        entry: &KeyPoolEntry,
        route: &Route,
        audio: &[u8],
        prompt: &str,
        rotator: &KeyRotator,
        tried: &HashSet<i64>,
        log: &Arc<dyn Fn(String) + Send + Sync>,
        live: Option<Show<'_>>,
    ) -> Result<Vec<Cue>, Failed> {
        if entry.api_key.is_empty() {
            return Err(anyhow!("Gemini transcription needs a Gemini API key").into());
        }
        let mut parts = vec![json!({"inlineData": {"mimeType": "audio/wav", "data": STANDARD.encode(audio)}})];
        if !prompt.is_empty() {
            parts.push(json!({"text": prompt}));
        }
        let method = if live.is_some() { "streamGenerateContent?alt=sse" } else { "generateContent" };
        let url = format!("{}/models/{}:{method}", self.gemini_url, route.model);
        let body = json!({"contents": [{"parts": parts}]});
        let build = || self.http.post(&url).header("x-goog-api-key", &entry.api_key).timeout(Duration::from_secs(600)).json(&body);
        let data = self.post(build, tried, rotator, log, live).await?;
        let candidate = data.pointer("/candidates/0").cloned().unwrap_or(Value::Null);
        let blocked = data.pointer("/promptFeedback/blockReason").and_then(Value::as_str).unwrap_or("");
        let reason = Some(field(&candidate, "finishReason")).filter(|r| !r.is_empty()).unwrap_or(blocked);
        if !matches!(reason, "" | "STOP") {
            // a cut-off or refused answer would leave part of the audio without subtitles
            return Err(anyhow!("{} did not finish the transcription ({reason})", route.model).into());
        }
        Ok(parse_lines(&gemini_text(&candidate), &route.model)?)
    }

    /// Send one request and return its JSON; retried after a 429, a server error or a lost connection. After a 429
    /// the pool moves on at once when a key outside `tried` is free. `live`: the answer is a Gemini stream.
    async fn post(
        &self,
        build: impl Fn() -> reqwest::RequestBuilder,
        tried: &HashSet<i64>,
        rotator: &KeyRotator,
        log: &Arc<dyn Fn(String) + Send + Sync>,
        live: Option<Show<'_>>,
    ) -> Result<Value, Failed> {
        let mut attempt = 0;
        loop {
            let (status, problem, asked) = match build().send().await {
                Err(e) => (None, e.to_string(), None),
                Ok(response) if live.is_some() && response.status() == 200 => {
                    match read_gemini_lines(response, live.expect("checked")).await {
                        Ok(data) => return Ok(data),
                        Err(e) => (None, e.to_string(), None),
                    }
                }
                Ok(response) => {
                    let status = response.status().as_u16();
                    let headers = response.headers().clone();
                    let text = response.text().await.unwrap_or_default();
                    let data: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
                    if matches!(status, 200 | 201) && data.is_object() {
                        return Ok(data);
                    }
                    let problem = if matches!(status, 200 | 201) {
                        "the server sent no JSON object".to_string()
                    } else {
                        format!("HTTP {status}: {}", error_message(&data, &text))
                    };
                    (Some(status), problem, parse_retry_after(&headers, &text).map(Duration::from_secs))
                }
            };
            attempt += 1;
            let limited = status == Some(429);
            let retry = matches!(status, None | Some(200 | 201 | 408 | 429 | 500..));
            let others = limited && rotator.has_ready(Some(KeyContext::Transcription), tried);
            if !retry || others || attempt >= self.retries {
                return Err(Failed {
                    error: anyhow!("Transcription failed: {problem}"),
                    rate_limited: (limited && others).then(|| asked.unwrap_or_default()),
                });
            }
            let wait = asked.unwrap_or_else(|| retry_wait(attempt - 1));
            log(format!("⏳ Transcription failed ({}), retrying in {:.0}s", problem.chars().take(200).collect::<String>(), wait.as_secs_f64()));
            tokio::time::sleep(wait).await;
        }
    }
}

fn gemini_text(candidate: &Value) -> String {
    let parts = candidate.pointer("/content/parts").and_then(Value::as_array).into_iter().flatten();
    parts.filter(|p| p.get("thought").and_then(Value::as_bool) != Some(true)).map(|p| field(p, "text")).collect()
}

/// Read a streamed Gemini answer, give `show` each finished line, and return the whole answer as if it had come at
/// once. An answer that ends early is a lost connection.
async fn read_gemini_lines(mut response: reqwest::Response, show: Show<'_>) -> Result<Value> {
    let (mut lines, mut left) = (LiveLines::default(), Vec::<u8>::new());
    let (mut reason, mut feedback) = (Value::Null, Value::Null);
    loop {
        let chunk = response.chunk().await?;
        match &chunk {
            Some(bytes) => left.extend_from_slice(bytes),
            None => left.push(b'\n'), // the last line may have no end
        }
        while let Some(end) = left.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = left.drain(..=end).collect();
            let Some(data) = line.strip_prefix(b"data:") else { continue };
            let data: Value = serde_json::from_slice(data)?;
            if data.get("error").is_some_and(|e| !e.is_null()) {
                bail!("{}", error_message(&data, "the server sent an error"));
            }
            if let Some(told) = data.get("promptFeedback").filter(|f| !f.is_null()) {
                feedback = told.clone();
            }
            if let Some(candidate) = data.pointer("/candidates/0") {
                if let Some(told) = candidate.get("finishReason").filter(|r| !r.is_null()) {
                    reason = told.clone();
                }
                show(&lines.feed(&gemini_text(candidate), false));
            }
        }
        if chunk.is_none() {
            break;
        }
    }
    if reason.is_null() && feedback.is_null() {
        bail!("the answer ended early");
    }
    show(&lines.feed("", true));
    Ok(json!({"promptFeedback": feedback, "candidates": [{"finishReason": reason, "content": {"parts": [{"text": lines.text}]}}]}))
}

fn file_name(path: &Path) -> &str {
    path.file_name().and_then(|n| n.to_str()).unwrap_or("audio.wav")
}

/// The main key and model as a pool of one.
fn main_entry(cfg: &ConfigStore) -> KeyPoolEntry {
    KeyPoolEntry {
        id: 1,
        name: "Main".into(),
        api_key: cfg.get_str("api_key").unwrap_or_default(),
        model: cfg.get_str("model").unwrap_or_default(),
        enabled: true,
        ..Default::default()
    }
}

async fn pause(wait: Duration, cancel: &CancellationToken) -> Result<()> {
    tokio::select! {
        _ = cancel.cancelled() => Err(anyhow!("Cancelled")),
        _ = tokio::time::sleep(wait) => Ok(()),
    }
}

/// The text of the "Transcription" prompt profile: the user's version, else the built-in one.
pub fn profile_prompt(cfg: &ConfigStore) -> String {
    let items = profiles::list_profiles(cfg).map(|v| v.items).unwrap_or_default();
    items.into_iter().find(|p| p.name == PROFILE_NAME).map(|p| p.content).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glossarion_core::db::Db;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn cases() -> Value {
        serde_json::from_str(include_str!("../../../../../tests/fixtures/transcription_cases.json")).unwrap()
    }

    fn list(v: &Value) -> &Vec<Value> {
        v.as_array().unwrap()
    }

    fn s(v: &Value) -> &str {
        v.as_str().unwrap_or("")
    }

    fn cue(v: &Value) -> Cue {
        Cue { start: v[0].as_i64().unwrap(), end: v[1].as_i64().unwrap(), text: s(&v[2]).into() }
    }

    fn cues(v: &Value) -> Vec<Cue> {
        list(v).iter().map(cue).collect()
    }

    fn check(got: Result<Vec<Cue>>, case: &Value) {
        match case.get("error") {
            Some(error) => assert!(got.unwrap_err().to_string().contains(s(error)), "{case}"),
            None => assert_eq!(got.unwrap(), cues(&case["cues"]), "{case}"),
        }
    }

    #[test]
    fn routes_and_fields_match_python() {
        let c = cases();
        for case in list(&c["routes"]) {
            let got = pick_route(s(&case["model"]), s(&case["endpoint"]), "");
            if let Some(error) = case.get("error") {
                assert!(got.unwrap_err().to_string().contains(s(error)), "{case}");
                continue;
            }
            let route = got.unwrap();
            let kind = match route.kind {
                RouteKind::Koboldpull => "koboldpull",
                RouteKind::OpenAi => "openai",
                RouteKind::Mistral => "mistral",
                RouteKind::Gemini => "gemini",
            };
            assert_eq!(
                json!([kind, route.model, route.url, route.max_bytes]),
                json!([case["kind"], case["sent"], case["url"], case["max_bytes"]]),
                "{case}"
            );
        }
        for case in list(&c["fields"]) {
            let route = pick_route(s(&case["model"]), "", "").unwrap();
            assert_eq!(json!(request_fields(&route, s(&case["language"]), s(&case["hint"]))), case["fields"], "{case}");
        }
        assert_eq!(pick_route("groq/whisper-large-v3", "", "http://proxy/v1/").unwrap().url, "http://proxy/v1/audio/transcriptions");
    }

    #[test]
    fn prompts_match_python() {
        for case in list(&cases()["prompts"]) {
            let terms: Vec<String> = list(&case["terms"]).iter().map(|t| s(t).to_string()).collect();
            let template = s(&case["template"]);
            assert_eq!(render_prompt(template, s(&case["language"]), &terms), s(&case["text"]), "{case}");
            assert_eq!(whisper_hint(template, &terms), s(&case["hint"]), "{case}");
        }
        let many: Vec<String> = (0..200).map(|i| format!("Name{i}")).collect();
        let hint = whisper_hint(TERMS, &many);
        assert!(hint.chars().count() <= HINT_CHARS && many.contains(&hint.rsplit(", ").next().unwrap().to_string()));
        assert!(profile_prompt(&config(json!({}))).contains(TERMS));
        assert_eq!(profile_prompt(&config(json!({"prompt_profiles": {"Transcription": "mine"}}))), "mine");
    }

    #[test]
    fn answers_and_subtitles_match_python() {
        let c = cases();
        for case in list(&c["responses"]) {
            check(parse_response(&case["data"], "m"), case);
        }
        for case in list(&c["lines"]) {
            check(parse_lines(s(&case["text"]), "m"), case);
        }
        for case in list(&c["merge"]) {
            let parts: Vec<_> = list(&case["parts"]).iter().map(|p| (p[0].as_f64().unwrap(), p[1].as_f64(), cues(&p[2]))).collect();
            assert_eq!(merge_parts(&parts), cues(&case["cues"]), "{case}");
        }
        for case in list(&c["split"]) {
            assert_eq!(split_cues(vec![cue(&case["cue"])]), cues(&case["cues"]), "{case}");
        }
        for case in list(&c["srt"]) {
            assert_eq!(to_srt(&cues(&case["cues"])), s(&case["text"]));
        }
    }

    fn config(values: Value) -> ConfigStore {
        let cfg = ConfigStore::new(Db::open_in_memory().unwrap());
        cfg.patch(values.as_object().unwrap()).unwrap();
        cfg
    }

    #[test]
    fn the_local_entry_is_added_once_after_the_users_own() {
        for case in list(&cases()["entries"]) {
            let cfg = config(json!({ KEYS: case["keys"] }));
            assert_eq!(ensure_local_entry(&cfg).unwrap(), case["changed"].as_bool().unwrap(), "{case}");
            assert!(!ensure_local_entry(&cfg).unwrap());
            let keys = cfg.get(KEYS).unwrap().unwrap();
            let models: Vec<&str> = list(&keys).iter().map(|k| s(&k["model"])).collect();
            assert_eq!(json!(models), case["models"], "{case}");
            let local = list(&keys).iter().filter(|k| is_local_entry(k)).count();
            assert_eq!(json!([local, keys.as_array().unwrap().len() - local]), json!([case["local"], case["api"]]), "{case}");
            assert_eq!(cfg.get_bool_any(&[TOGGLE], false), case["changed"].as_bool().unwrap());
        }
        // this app's own entries keep the provider apart from the model
        assert!(is_local_entry(&json!({"provider": "koboldpull", "model": "whisper-tiny"})));
        assert_eq!(entry_model("groq", "whisper-large-v3"), "groq/whisper-large-v3");
        assert_eq!(entry_model("groq", "groq/whisper-large-v3"), "groq/whisper-large-v3");
        assert_eq!(entry_model("openai", "whisper-1"), "whisper-1");
    }

    /// A server that gives `answers` in turn and keeps what it was sent.
    async fn server(answers: Vec<(u16, Value)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let kept = seen.clone();
        tokio::spawn(async move {
            for (status, body) in answers {
                let (mut socket, _) = listener.accept().await.unwrap();
                let (mut data, mut buf) = (Vec::new(), [0u8; 65536]);
                loop {
                    let n = socket.read(&mut buf).await.unwrap();
                    data.extend_from_slice(&buf[..n]);
                    let text = String::from_utf8_lossy(&data);
                    let Some(end) = text.find("\r\n\r\n") else { continue };
                    let length = text[..end]
                        .lines()
                        .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap()))
                        .unwrap_or(0);
                    if data.len() >= end + 4 + length || n == 0 {
                        break;
                    }
                }
                kept.lock().unwrap().push(String::from_utf8_lossy(&data).into_owned());
                let body = body.as_str().map_or_else(|| body.to_string(), String::from);
                let answer = format!(
                    "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\nconnection: close\r\ncontent-length: {}\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(answer.as_bytes()).await.unwrap();
            }
        });
        (url, seen)
    }

    fn quiet() -> Arc<dyn Fn(String) + Send + Sync> {
        Arc::new(|_| {})
    }

    async fn run(t: &Transcriber, terms: &[String]) -> Result<Vec<Cue>> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part1.wav");
        std::fs::write(&path, b"RIFFdata").unwrap();
        let request = AudioRequest { path: &path, start: 0.0, language: "Japanese", prompt: "Speech in {source_lang}. {glossary_terms}", glossary_terms: terms };
        t.transcribe(request, &CancellationToken::new(), &quiet()).await
    }

    fn own_server(url: &str, key: &str) -> Value {
        json!({"provider": "custom", "model": "my-whisper", "api_key": key, "custom_endpoint": format!("{url}/v1"), "use_individual_endpoint": true})
    }

    #[tokio::test]
    async fn an_api_entry_gets_the_audio_and_a_free_key_takes_over_after_a_429() {
        let answer = json!({"text": "a", "segments": [{"start": 0.5, "end": 2.0, "text": " Hello "}]});
        let (url, seen) = server(vec![(429, json!({"error": {"message": "slow down"}})), (200, answer)]).await;
        let cfg = config(json!({"delay": 0, TOGGLE: true, KEYS: [own_server(&url, "first-key"), own_server(&url, "second-key")]}));
        let t = Transcriber::new(&cfg, Path::new("."), Some("api")).unwrap();
        assert_eq!(t.max_part_bytes(), API_BYTES);
        assert_eq!(run(&t, &["Aoi".into()]).await.unwrap(), [Cue { start: 500, end: 2000, text: "Hello".into() }]);
        let seen = seen.lock().unwrap();
        assert!(seen[0].contains("Bearer first-key") && seen[1].contains("Bearer second-key"));
        for part in ["POST /v1/audio/transcriptions", "name=\"timestamp_granularities[]\"", "filename=\"part1.wav\"", "RIFFdata", "\r\n\r\nja\r\n", "\r\n\r\nAoi\r\n"] {
            assert!(seen[1].contains(part), "{part}: {}", seen[1]);
        }
        assert!(!seen[1].contains("Speech in")); // Whisper takes no instructions
    }

    fn keys_of(seen: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
        let key = |r: &String| r.lines().find_map(|l| l.split_once("Bearer ").map(|(_, k)| k.to_string())).unwrap_or_default();
        seen.lock().unwrap().iter().map(key).collect()
    }

    #[tokio::test]
    async fn the_next_entry_takes_over_after_any_failure() {
        let good = || (200, json!({"segments": [{"start": 0, "end": 1, "text": "Hi"}]}));
        let refused = || (401, json!({"error": "bad key"}));
        let limited = || (429, json!({"error": "limit"}));
        let pool = |url: &str, keys: &[&str]| {
            let entry = |key: &&str| {
                let mut entry = own_server(url, key);
                entry["cooldown"] = json!(1);
                entry
            };
            let cfg = config(json!({"delay": 0, "max_retries": 2, TOGGLE: true, KEYS: keys.iter().map(entry).collect::<Vec<_>>()}));
            Transcriber::new(&cfg, Path::new("."), Some("api")).unwrap()
        };
        let (url, seen) = server(vec![refused(), good()]).await;
        assert_eq!(run(&pool(&url, &["sk-1", "sk-2"]), &[]).await.unwrap().len(), 1);
        assert_eq!(keys_of(&seen), ["sk-1", "sk-2"]);
        // every entry refused: each is tried once and the last error is given
        let (url, seen) = server(vec![refused(), refused(), (403, json!({"error": "no access"}))]).await;
        let error = run(&pool(&url, &["sk-1", "sk-2", "sk-3"]), &[]).await.unwrap_err().to_string();
        assert_eq!(error, "Transcription failed: HTTP 403: no access");
        assert_eq!(keys_of(&seen), ["sk-1", "sk-2", "sk-3"]);
        // a rate-limited entry comes back after its rest when no other one works
        let (url, seen) = server(vec![limited(), refused(), good()]).await;
        assert_eq!(run(&pool(&url, &["sk-1", "sk-2"]), &[]).await.unwrap().len(), 1);
        assert_eq!(keys_of(&seen), ["sk-1", "sk-2", "sk-1"]);
        // a refused entry is not a free one: the other's own retries end the request
        let (url, seen) = server(vec![refused(), limited(), limited()]).await;
        assert!(run(&pool(&url, &["sk-1", "sk-2"]), &[]).await.unwrap_err().to_string().contains("HTTP 429"));
        assert_eq!(keys_of(&seen), ["sk-1", "sk-2", "sk-2"]);
    }

    #[tokio::test]
    async fn without_the_pool_the_main_multi_keys_transcribe() {
        let good = json!({"segments": [{"start": 0, "end": 1, "text": "Hi"}]});
        let (url, seen) = server(vec![(401, json!({"error": "bad key"})), (200, good)]).await;
        let mut not_for_audio = own_server(&url, "sk-0");
        not_for_audio["disabled_contexts"] = json!(["transcription"]);
        let cfg = config(json!({"delay": 0, "api_key": "main", "model": "gpt-5.4", "use_multi_api_keys": true, "multi_api_keys": [
            not_for_audio, {"provider": "openai", "model": "gpt-5.4", "api_key": "x"}, own_server(&url, "sk-1"), own_server(&url, "sk-2")]}));
        ensure_local_entry(&cfg).unwrap();
        cfg.patch(json!({ TOGGLE: false }).as_object().unwrap()).unwrap();
        let t = Transcriber::new(&cfg, Path::new("."), None).unwrap();
        assert_eq!(t.max_part_bytes(), API_BYTES);
        assert_eq!(run(&t, &[]).await.unwrap().len(), 1);
        assert_eq!(keys_of(&seen), ["sk-1", "sk-2"]);
        // the main pool off too: the main key and model
        cfg.patch(json!({"use_multi_api_keys": false}).as_object().unwrap()).unwrap();
        let t = Transcriber::new(&cfg, Path::new("."), None).unwrap();
        assert!(run(&t, &[]).await.unwrap_err().to_string().contains("gpt-5.4 can't transcribe"));
    }

    #[tokio::test]
    async fn untimed_text_and_missing_entries_are_errors() {
        let (url, _) = server(vec![(200, json!({"text": "words"})), (400, json!({"error": {"message": "bad file"}}))]).await;
        let cfg = config(json!({"delay": 0, TOGGLE: true, KEYS: [own_server(&url, "")]}));
        let t = Transcriber::new(&cfg, Path::new("."), Some("api")).unwrap();
        assert!(run(&t, &[]).await.unwrap_err().to_string().contains("without times"));
        assert_eq!(run(&t, &[]).await.unwrap_err().to_string(), "Transcription failed: HTTP 400: bad file");

        let cfg = config(json!({}));
        let t = Transcriber::new(&cfg, Path::new("."), Some("api")).unwrap();
        assert_eq!(run(&t, &[]).await.unwrap_err().to_string(), NO_API_KEYS);
        // the saved choice counts when the run gives none
        assert!(!Transcriber::new(&cfg, Path::new("."), None).unwrap().uses_api());
        let cfg = config(json!({STT_BACKEND_KEY: "api"}));
        assert!(Transcriber::new(&cfg, Path::new("."), None).unwrap().uses_api());
    }

    #[tokio::test]
    async fn gemini_gets_the_whole_prompt_and_a_cut_off_answer_is_refused() {
        let reply = |reason: &str| {
            json!({"candidates": [{"finishReason": reason, "content": {"parts": [
                {"text": "thinking", "thought": true}, {"text": "[00:01.000 --> 00:02.500] こんにちは"}]}}]})
        };
        let (url, seen) = server(vec![(200, reply("STOP")), (200, reply("MAX_TOKENS"))]).await;
        let cfg = config(json!({"delay": 0, "enable_streaming": false, TOGGLE: true, KEYS: [{"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "g-key"}]}));
        let mut t = Transcriber::new(&cfg, Path::new("."), Some("api")).unwrap();
        t.gemini_url = url;
        assert_eq!(t.max_part_bytes(), GEMINI_BYTES);
        assert_eq!(run(&t, &["Aoi".into()]).await.unwrap(), [Cue { start: 1000, end: 2500, text: "こんにちは".into() }]);
        assert!(run(&t, &[]).await.unwrap_err().to_string().contains("did not finish the transcription (MAX_TOKENS)"));
        let seen = seen.lock().unwrap();
        assert!(seen[0].starts_with("POST /models/gemini-2.5-flash:generateContent"));
        assert!(seen[0].contains("x-goog-api-key: g-key") && seen[0].contains("Speech in Japanese. Aoi"));
        assert!(seen[0].contains(&STANDARD.encode(b"RIFFdata")));
    }

    /// A WAV that is loud except for 0.4 seconds from each second in `quiet`.
    fn tone(seconds: u64, quiet: &[f64]) -> Vec<u8> {
        let mut samples: Vec<i16> = [8000, -8000].repeat(8000 * seconds as usize);
        for at in quiet {
            let first = (at * 16000.0) as usize;
            samples[first..first + 6400].fill(0);
        }
        let pcm: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        glossarion_extras::tts::wav_from_pcm(&pcm, 16000)
    }

    fn kept() -> (Arc<dyn Fn(String) + Send + Sync>, Arc<Mutex<Vec<String>>>) {
        let lines: Arc<Mutex<Vec<String>>> = Arc::default();
        let into = lines.clone();
        (Arc::new(move |line| into.lock().unwrap().push(line)), lines)
    }

    fn spoken(lines: &Arc<Mutex<Vec<String>>>) -> Vec<String> {
        std::mem::take(&mut *lines.lock().unwrap()).into_iter().filter_map(|l| l.strip_prefix("🎙️ [").map(|l| format!("[{l}"))).collect()
    }

    #[test]
    fn pieces_and_live_lines_match_python() {
        let dir = tempfile::tempdir().unwrap();
        for case in list(&cases()["pieces"]) {
            let quiet: Vec<f64> = list(&case["quiet"]).iter().map(|q| q.as_f64().unwrap()).collect();
            let path = dir.path().join("a.wav");
            std::fs::write(&path, tone(case["seconds"].as_u64().unwrap(), &quiet)).unwrap();
            let pieces = crate::video_media::wav_pieces(&path).unwrap();
            let want: Vec<(f64, f64)> = list(&case["pieces"]).iter().map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap())).collect();
            assert_eq!(pieces.iter().map(|(a, b, _)| (*a, *b)).collect::<Vec<_>>(), want, "{case}");
            for (start, end, wav) in pieces {
                assert_eq!(wav.len(), 44 + ((end - start) * 32000.0).round() as usize);
            }
        }
        for case in list(&cases()["live"]) {
            let (mut lines, texts) = (LiveLines::default(), list(&case["texts"]));
            for (number, (text, shown)) in texts.iter().zip(list(&case["shown"])).enumerate() {
                assert_eq!(lines.feed(s(text), number + 1 == texts.len()), cues(shown), "{case}");
            }
        }
    }

    #[tokio::test]
    async fn koboldcpp_gets_short_pieces_and_every_line_is_shown() {
        let answers = vec![
            (200, json!({"language": "ja", "segments": [{"start": 1, "end": 2, "text": "one"}]})),
            (200, json!({"segments": [{"start": 3, "end": 999, "text": "two"}]})),
            (200, json!({"segments": [{"start": 1, "end": 2, "text": "all"}]})),
        ];
        let (url, seen) = server(answers).await;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part_002.wav");
        std::fs::write(&path, tone(100, &[45.0])).unwrap();
        let request = AudioRequest { path: &path, start: 3600.0, language: "", prompt: "", glossary_terms: &[] };
        let entries = json!({"delay": 0, "batch_translation": true, "enable_batch_translation": true, "allow_batch_stream_logs": true,
            TOGGLE: true, KEYS: [{"provider": "koboldpull", "model": "whisper-tiny"}]});
        let cfg = config(entries);
        let t = Transcriber::new(&cfg, dir.path(), None).unwrap();
        let (log, lines) = kept();
        let file = std::fs::read(&path).unwrap();
        let cue = |start, end, text: &str| Cue { start, end, text: text.into() };
        let show = |found: &[Cue]| found.iter().for_each(|c| log(spoken_line(c, request.start)));
        let (route, url, tried) = (pick_route("koboldpull/whisper-tiny", "", "").unwrap(), format!("{url}/v1{PATH}"), HashSet::new());
        async fn send(sent: impl std::future::Future<Output = Result<Vec<Cue>, Failed>>) -> Vec<Cue> {
            sent.await.map_err(|f| f.error).unwrap()
        }
        let live: Option<Show> = if t.live { Some(&show) } else { None };
        let found = send(t.whisper(&url, &route, request, file.clone(), vec![], &tried, &t.local, &quiet(), live)).await;
        assert_eq!(found, [cue(1000, 2000, "one"), cue(48200, 100000, "two")]);
        assert_eq!(spoken(&lines), ["[1:00:01] one", "[1:00:48] two"]);
        // turned off for a batch run: the whole part at once, nothing shown
        cfg.patch(json!({"allow_batch_stream_logs": false}).as_object().unwrap()).unwrap();
        let t = Transcriber::new(&cfg, dir.path(), None).unwrap();
        let live: Option<Show> = if t.live { Some(&show) } else { None };
        let found = send(t.whisper(&url, &route, request, file, vec![], &tried, &t.local, &quiet(), live)).await;
        assert_eq!(found, [cue(1000, 2000, "all")]);
        assert!(spoken(&lines).is_empty());
        let seen = seen.lock().unwrap();
        assert!(!seen[0].contains("name=\"language\"") && seen[1].contains("name=\"language\"\r\n\r\nja\r\n")); // one language for the part
        assert!(seen[2].len() > seen[0].len());
    }

    #[tokio::test]
    async fn gemini_lines_are_shown_while_it_writes() {
        let chunk = |text: &str, reason: Option<&str>| {
            format!("data: {}\r\n\r\n", json!({"candidates": [{"finishReason": reason, "content": {"parts": [{"text": text}]}}]}))
        };
        let first = chunk("[00:00.000 --> 00:02.500] Hel", None);
        let middle = chunk("lo.\n[00:03.000 --> 00:04.000] Two", None);
        let whole = format!("{first}{middle}{}", chunk(" words\n", Some("STOP")));
        let cut = format!("{first}{middle}{}", chunk("", Some("MAX_TOKENS")));
        let (url, seen) = server(vec![(200, json!(first)), (200, json!(whole)), (200, json!(cut))]).await;
        let cfg = config(json!({"delay": 0, "allow_batch_stream_logs": true, TOGGLE: true, KEYS: [{"provider": "gemini", "model": "gemini-2.5-flash", "api_key": "g-key"}]}));
        let mut t = Transcriber::new(&cfg, Path::new("."), Some("api")).unwrap();
        t.gemini_url = url;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part1.wav");
        std::fs::write(&path, b"RIFFdata").unwrap();
        let request = AudioRequest { path: &path, start: 60.0, language: "", prompt: "", glossary_terms: &[] };
        let (log, lines) = kept();
        let cue = |start, end, text: &str| Cue { start, end, text: text.into() };
        // the first answer breaks off: sent again
        let found = t.transcribe(request, &CancellationToken::new(), &log).await.unwrap();
        assert_eq!(found, [cue(0, 2500, "Hello."), cue(3000, 4000, "Two words")]);
        assert_eq!(spoken(&lines), ["[0:01:00] Hello.", "[0:01:03] Two words"]);
        let error = t.transcribe(request, &CancellationToken::new(), &log).await.unwrap_err().to_string();
        assert!(error.contains("did not finish the transcription (MAX_TOKENS)"), "{error}");
        assert!(seen.lock().unwrap()[0].starts_with("POST /models/gemini-2.5-flash:streamGenerateContent?alt=sse"));
    }

    /// The real KoboldCpp with Whisper tiny through the app's own path. Set `GLOSSARION_WHISPER_WAV` (a WAV with
    /// speech) and `GLOSSARION_KOBOLD_DATA` (a data folder; about 125 MB download into it).
    #[tokio::test]
    async fn real_whisper_when_asked_for() {
        let (Ok(wav), Ok(data)) = (std::env::var("GLOSSARION_WHISPER_WAV"), std::env::var("GLOSSARION_KOBOLD_DATA")) else {
            return;
        };
        let cfg = config(json!({STT_DEVICE_KEY: "cpu", TOGGLE: true, KEYS: [{"provider": "koboldpull", "model": "whisper-tiny"}]}));
        let t = Transcriber::new(&cfg, Path::new(&data), None).unwrap();
        let log: Arc<dyn Fn(String) + Send + Sync> = Arc::new(|line| println!("{line}"));
        let request = AudioRequest { path: Path::new(&wav), start: 0.0, language: "en", prompt: "", glossary_terms: &[] };
        let cues = t.transcribe(request, &CancellationToken::new(), &log).await;
        local_models::stop_transcription_server();
        let cues = cues.unwrap();
        println!("{}", to_srt(&cues));
        assert!(!cues.is_empty() && cues.iter().all(|c| c.end > c.start));
    }
}
