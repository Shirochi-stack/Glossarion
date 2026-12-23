//! Text-to-speech (port of the HTTP routes in `src/unified_api_client.py` `text_to_speech` and of
//! `src/tts_core.py`'s text splitting and MP3 joining).
//!
//! Routes, picked like `_dispatch_tts_request_inner`: a `koboldpull/` model (a KoboldCpp voice the
//! app downloads and runs), the local Halgakos voice (provider `halgakos_local`), Inworld
//! (`inworld-*` model or provider `inworld`), Google Cloud Text-to-Speech (provider `google_cloud`
//! or a `google-tts*` model; a service-account JSON file, not an API key), Gemini native TTS
//! (provider `gemini`/`google`, a `gemini-*` model, or an `AIza` key with no explicit OpenAI
//! endpoint) and OpenAI-compatible `/audio/speech` (everything else).

use anyhow::{anyhow, bail, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use glossarion_providers::local_models;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::time::Duration;

pub const INWORLD_CHUNK_UNITS: usize = 1800;
pub const INWORLD_TTS_URL: &str = "https://api.inworld.ai/tts/v1/voice";
pub const GOOGLE_CLOUD_TTS_URL: &str = "https://texttospeech.googleapis.com/v1/text:synthesize";
/// Google Cloud's request limit is 5000 bytes of text.
pub const GOOGLE_CLOUD_CHUNK_BYTES: usize = 4800;
/// The local voices (KoboldCpp, Halgakos) get a long text in clips of about this many characters.
pub const LOCAL_CHUNK_UNITS: usize = 600;
pub const READER_SPEEDS: &[f64] = &[0.75, 1.0, 1.25, 1.5, 2.0];
pub const PROVIDER_CHOICES: &[&str] = &["", "inworld", "openai", "gemini", "google_cloud", "halgakos_local"];
pub const GOOGLE_CLOUD_PROVIDERS: &[&str] = &["google_cloud", "google-cloud", "cloud_tts", "google_cloud_tts"];

/// Everything one synthesis needs, resolved from a key-pool entry or the global settings.
#[derive(Debug, Clone, Default)]
pub struct TtsSetup {
    /// "pool", "endpoint" or "key"
    pub source: String,
    pub provider: String,
    pub model: String,
    pub api_key: String,
    pub voice: String,
    /// OpenAI-compatible `/audio/speech` endpoint ("" = api.openai.com).
    pub endpoint: String,
    pub audio_format: String,
    pub language_code: String,
    /// Google Cloud: the service-account JSON file (`google_cloud_credentials`, else the Google
    /// Vision credentials setting).
    pub credentials: String,
    /// Where the local voices keep KoboldCpp and their models ("" = the app data folder).
    pub data_dir: PathBuf,
}

#[derive(Debug, Clone)]
pub struct Audio {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub ext: &'static str,
}

pub fn utf16_len(text: &str) -> usize {
    text.chars().map(|c| c.len_utf16()).sum()
}

fn hard_split(text: &str, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut size = 0usize;
    for ch in text.chars() {
        let w = ch.len_utf16();
        if size + w > limit && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            size = 0;
        }
        cur.push(ch);
        size += w;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Sentences of one paragraph: a split after `.!?` and the CJK/ellipsis ends followed by closing
/// quotes/brackets and whitespace, and right after `。！？`.
fn split_sentences(para: &str) -> Vec<String> {
    const ENDS: &[char] = &['.', '!', '?', '。', '！', '？', '…'];
    const CJK_ENDS: &[char] = &['。', '！', '？'];
    const CLOSERS: &[char] = &['"', '\'', ')', ']', '”', '」', '』'];
    let chars: Vec<char> = para.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        cur.push(c);
        i += 1;
        if ENDS.contains(&c) {
            let mut j = i;
            while j < chars.len() && CLOSERS.contains(&chars[j]) {
                j += 1;
            }
            let ws_end = {
                let mut k = j;
                while k < chars.len() && chars[k].is_whitespace() {
                    k += 1;
                }
                k
            };
            if ws_end > j {
                // closers belong to the sentence, the whitespace is the separator
                for ch in &chars[i..j] {
                    cur.push(*ch);
                }
                out.push(std::mem::take(&mut cur));
                i = ws_end;
            } else if CJK_ENDS.contains(&c) {
                out.push(std::mem::take(&mut cur));
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Split `text` into pieces of at most `limit` UTF-16 units: on paragraph breaks first, then sentence
/// ends, then (last resort) anywhere. Pieces are packed greedily so a short text stays one piece.
pub fn split_tts_text(text: &str, limit: usize, whole_sentences: bool) -> Vec<String> {
    let text = text.trim();
    let limit = limit.max(2);
    if text.is_empty() {
        return Vec::new();
    }
    if utf16_len(text) <= limit {
        return vec![text.to_string()];
    }
    let mut units: Vec<String> = Vec::new();
    for para in text.split('\n') {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        if utf16_len(para) <= limit {
            units.push(para.to_string());
            continue;
        }
        for sent in split_sentences(para) {
            let sent = sent.trim().to_string();
            if sent.is_empty() {
                continue;
            }
            if utf16_len(&sent) <= limit || whole_sentences {
                units.push(sent);
            } else {
                for piece in hard_split(&sent, limit) {
                    let p = piece.trim();
                    if !p.is_empty() {
                        units.push(p.to_string());
                    }
                }
            }
        }
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for unit in units {
        let joined = if cur.is_empty() { unit.clone() } else { format!("{cur}\n{unit}") };
        if !cur.is_empty() && utf16_len(&joined) > limit {
            chunks.push(std::mem::take(&mut cur));
            cur = unit;
        } else {
            cur = joined;
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

fn strip_id3v2(data: &[u8]) -> &[u8] {
    if data.len() >= 10 && &data[..3] == b"ID3" {
        let size = (((data[6] & 0x7F) as usize) << 21)
            | (((data[7] & 0x7F) as usize) << 14)
            | (((data[8] & 0x7F) as usize) << 7)
            | ((data[9] & 0x7F) as usize);
        let start = 10 + size;
        if start <= data.len() {
            return &data[start..];
        }
        return &[];
    }
    data
}

/// One MP3 from several: MP3 frames concatenate cleanly; the ID3v2 header of the later parts is dropped.
pub fn join_mp3(parts: &[Vec<u8>]) -> Vec<u8> {
    let mut iter = parts.iter().filter(|p| !p.is_empty());
    let Some(first) = iter.next() else { return Vec::new() };
    let mut out = first.clone();
    for p in iter {
        out.extend_from_slice(strip_id3v2(p));
    }
    out
}

/// A 16-bit mono PCM buffer as a WAV file.
pub fn wav_from_pcm(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let channels: u16 = 1;
    let bits: u16 = 16;
    let byte_rate = sample_rate * channels as u32 * (bits as u32 / 8);
    let block_align = channels * (bits / 8);
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

fn looks_like_inworld_key(key: &str) -> bool {
    let mut t = key.trim();
    if t.get(..6).map_or(false, |p| p.eq_ignore_ascii_case("basic ")) {
        t = t[6..].trim();
    }
    match STANDARD.decode(t) {
        Ok(d) => d.contains(&b':'),
        Err(_) => false,
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Route {
    Kobold,
    HalgakosLocal,
    Inworld,
    GoogleCloud,
    Gemini,
    OpenAi,
}

/// Which backend a setup uses (`_dispatch_tts_request_inner`).
pub fn pick_route(setup: &TtsSetup) -> Route {
    let provider = setup.provider.trim().to_ascii_lowercase();
    let model_l = setup.model.trim().to_ascii_lowercase();
    if model_l.starts_with(local_models::KOBOLD_PREFIX) || provider == "koboldpull" {
        return Route::Kobold;
    }
    if local_models::HALGAKOS_PROVIDERS.contains(&provider.as_str()) {
        return Route::HalgakosLocal;
    }
    let inworld = matches!(provider.as_str(), "inworld" | "inworld_tts" | "inworld-tts") || model_l.starts_with("inworld-");
    if inworld {
        return Route::Inworld;
    }
    if GOOGLE_CLOUD_PROVIDERS.contains(&provider.as_str())
        || model_l.starts_with("google-tts")
        || model_l.starts_with("google/cloud-tts")
    {
        return Route::GoogleCloud;
    }
    let openai_forced = matches!(
        provider.as_str(),
        "openai" | "local" | "generic" | "openai_compatible" | "openai-compatible" | "custom"
    );
    let gemini_requested = matches!(
        provider.as_str(),
        "google" | "gemini" | "google_ai" | "google-ai" | "google_tts" | "gemini_tts"
    ) || model_l.starts_with("gemini-")
        || model_l.starts_with("models/gemini-");
    let explicit_endpoint = !setup.endpoint.trim().is_empty();
    let aiza = setup.api_key.starts_with("AIza");
    if !openai_forced && (gemini_requested || (aiza && !explicit_endpoint)) {
        Route::Gemini
    } else {
        Route::OpenAi
    }
}

/// The extension a setup writes (`preferred_tts_audio_extension`): Gemini and the local voices
/// always write WAV; Google Cloud writes MP3 or (any other format) WAV.
pub fn preferred_extension(setup: &TtsSetup) -> &'static str {
    match pick_route(setup) {
        Route::Gemini | Route::Kobold | Route::HalgakosLocal => "wav",
        Route::Inworld => "mp3",
        Route::GoogleCloud => {
            if google_cloud_mp3(setup) {
                "mp3"
            } else {
                "wav"
            }
        }
        Route::OpenAi => match setup.audio_format.trim().to_ascii_lowercase().as_str() {
            "wav" => "wav",
            "flac" => "flac",
            "opus" => "opus",
            "aac" => "aac",
            "pcm" => "pcm",
            _ => "mp3",
        },
    }
}

fn setting_str(cfg: &serde_json::Map<String, Value>, key: &str) -> String {
    cfg.get(key).and_then(|v| v.as_str()).unwrap_or("").trim().to_string()
}

fn setting_bool(cfg: &serde_json::Map<String, Value>, key: &str, default: bool) -> bool {
    match cfg.get(key) {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|f| f != 0.0).unwrap_or(default),
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => true,
            "false" | "0" | "no" | "off" => false,
            _ => default,
        },
        _ => default,
    }
}

fn entry_str(entry: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = entry.get(*k).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return s.trim().to_string();
            }
        }
    }
    String::new()
}

/// What text-to-speech uses (`tts_core.resolve_tts_setup`), from the settings: the enabled Audio /
/// TTS pool entry `pool_turn` (round-robin) when the pool is on, else the TTS endpoint override,
/// else the main API key. Read-aloud and the Audio output mode both use it.
pub fn resolve_setup(cfg: &serde_json::Map<String, Value>, pool_turn: usize) -> Result<TtsSetup, String> {
    let global_voice = setting_str(cfg, "tts_voice");
    let global_endpoint = {
        let e = setting_str(cfg, "openai_tts_endpoint");
        if e.is_empty() && setting_bool(cfg, "use_custom_openai_endpoint", false) {
            setting_str(cfg, "openai_base_url")
        } else {
            e
        }
    };
    let base = TtsSetup {
        voice: global_voice,
        endpoint: global_endpoint.clone(),
        audio_format: {
            let f = setting_str(cfg, "tts_audio_format");
            if f.is_empty() { "mp3".into() } else { f }
        },
        language_code: setting_str(cfg, "tts_language_code"),
        provider: setting_str(cfg, "tts_provider"),
        model: setting_str(cfg, "tts_model"),
        credentials: {
            let c = setting_str(cfg, "google_cloud_credentials");
            if c.is_empty() { setting_str(cfg, "google_vision_credentials") } else { c }
        },
        ..Default::default()
    };
    if setting_bool(cfg, "use_tts_keys", false) {
        let entries: Vec<Value> = cfg
            .get("tts_keys")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter(|e| e.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        if !entries.is_empty() {
            let e = &entries[pool_turn % entries.len()];
            let individual = e.get("use_individual_endpoint").and_then(|v| v.as_bool()).unwrap_or(false);
            let own_endpoint = entry_str(e, &["custom_endpoint", "azure_endpoint"]);
            let mut s = base.clone();
            s.source = "pool".into();
            s.provider = {
                let p = entry_str(e, &["tts_provider", "provider"]);
                if p.is_empty() { s.provider } else { p }
            };
            s.model = entry_str(e, &["model"]);
            s.api_key = entry_str(e, &["api_key"]);
            let v = entry_str(e, &["tts_voice"]);
            if !v.is_empty() {
                s.voice = v;
            }
            if individual && !own_endpoint.is_empty() {
                s.endpoint = own_endpoint;
            }
            return Ok(s);
        }
    }
    if !global_endpoint.is_empty() {
        let mut s = base;
        s.source = "endpoint".into();
        s.api_key = setting_str(cfg, "api_key");
        return Ok(s);
    }
    let key = {
        let k = setting_str(cfg, "api_key");
        if k.is_empty() { setting_str(cfg, "openai_api_key") } else { k }
    };
    if !key.is_empty() {
        let mut s = base;
        s.source = "key".into();
        s.api_key = key;
        return Ok(s);
    }
    // The local voices and Google Cloud need no API key.
    if base.model.to_ascii_lowercase().starts_with(local_models::KOBOLD_PREFIX)
        || local_models::HALGAKOS_PROVIDERS.contains(&base.provider.to_ascii_lowercase().as_str())
        || GOOGLE_CLOUD_PROVIDERS.contains(&base.provider.to_ascii_lowercase().as_str())
    {
        let mut s = base;
        s.source = "settings".into();
        return Ok(s);
    }
    Err("No text-to-speech provider is set. Add a key to the Audio / TTS key pool (Inworld, an OpenAI-compatible or local server, Gemini or Google Cloud), or set up the local Halgakos voice.".into())
}

/// The Audio / TTS pool entry of the local Halgakos voice (`tts_voice_setup.local_voice_entry`): no
/// API key, it runs on this computer.
pub fn local_voice_entry(model_id: &str) -> Value {
    let model = if model_id.trim().is_empty() { local_models::HALGAKOS_MODELS[0].id } else { model_id.trim() };
    json!({
        "api_key": "", "model": model, "enabled": true, "times_used": 0, "api_call_delay": 0.0,
        "use_individual_endpoint": false,
        "tts_provider": local_models::HALGAKOS_PROVIDERS[0], "tts_voice": local_models::HALGAKOS_VOICE,
    })
}

/// The Audio / TTS pool with `entry` added (or the same voice already there enabled) first, so reading
/// uses it (`tts_voice_setup.add_tts_pool_entry`). The caller saves it with `use_tts_keys` on.
pub fn add_tts_pool_entry(cfg: &serde_json::Map<String, Value>, entry: Value) -> Vec<Value> {
    let same = |a: &Value, b: &Value| {
        ["api_key", "model", "tts_provider", "tts_voice"].iter().all(|k| {
            a.get(*k).and_then(|v| v.as_str()).unwrap_or("").trim() == b.get(*k).and_then(|v| v.as_str()).unwrap_or("").trim()
        })
    };
    let mut keys: Vec<Value> = cfg
        .get("tts_keys")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().filter(|k| k.is_object()).cloned().collect())
        .unwrap_or_default();
    let mut new = match keys.iter().position(|k| same(k, &entry)) {
        Some(i) => keys.remove(i),
        None => entry,
    };
    new["enabled"] = json!(true);
    keys.insert(0, new);
    keys
}

fn mime_for_ext(ext: &str) -> &'static str {
    match ext {
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "opus" | "ogg" => "audio/ogg",
        "aac" => "audio/aac",
        "pcm" => "audio/L16",
        _ => "audio/mpeg",
    }
}

/// The message of a speech or transcription server's error answer.
pub fn error_message(body: &Value, fallback: &str) -> String {
    if let Some(e) = body.get("error") {
        if let Some(m) = e.get("message").and_then(|v| v.as_str()) {
            return m.to_string();
        }
        if let Some(s) = e.as_str() {
            return s.to_string();
        }
    }
    for k in ["detail", "message"] {
        if let Some(s) = body.get(k).and_then(|v| v.as_str()) {
            return s.to_string();
        }
    }
    fallback.chars().take(500).collect()
}

/// The wait before retry number `attempt` (from 0) when the server asked for none.
pub fn retry_wait(attempt: u32) -> Duration {
    let base = 2u64.pow(attempt.min(5)).min(30);
    Duration::from_millis(base * 1000 + (attempt as u64 * 137) % 1000)
}

/// Synthesize `text` (already within the route's request limit, or split by the caller).
/// `instructions`: a speaking direction, sent where the route takes one (OpenAI-compatible).
pub async fn synthesize(
    http: &reqwest::Client,
    setup: &TtsSetup,
    text: &str,
    voice: Option<&str>,
    instructions: Option<&str>,
    max_retries: u32,
) -> Result<Audio> {
    if text.trim().is_empty() {
        bail!("TTS input text is empty");
    }
    let voice = voice
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(String::from)
        .unwrap_or_else(|| setup.voice.trim().to_string());
    match pick_route(setup) {
        Route::Kobold => synth_local(http, setup, text, &voice, instructions, true).await,
        Route::HalgakosLocal => synth_local(http, setup, text, &voice, None, false).await,
        Route::Inworld => synth_inworld(http, setup, text, &voice, max_retries).await,
        Route::GoogleCloud => synth_google_cloud(http, setup, text, &voice).await,
        Route::Gemini => synth_gemini(http, setup, text, &voice).await,
        Route::OpenAi => synth_openai(http, setup, text, &voice, instructions, max_retries).await,
    }
}

fn data_dir(setup: &TtsSetup) -> PathBuf {
    if setup.data_dir.as_os_str().is_empty() {
        glossarion_providers::paths::data_dir_or_temp()
    } else {
        setup.data_dir.clone()
    }
}

/// The PCM data and format chunk of a WAV file: (fmt chunk body, data).
fn wav_parts(wav: &[u8]) -> Option<(&[u8], &[u8])> {
    if wav.len() < 12 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12;
    let mut fmt = None;
    while pos + 8 <= wav.len() {
        let id = &wav[pos..pos + 4];
        let size = u32::from_le_bytes([wav[pos + 4], wav[pos + 5], wav[pos + 6], wav[pos + 7]]) as usize;
        let body_end = (pos + 8 + size).min(wav.len());
        let body = &wav[pos + 8..body_end];
        if id == b"fmt " {
            fmt = Some(body);
        } else if id == b"data" {
            return fmt.map(|f| (f, body));
        }
        pos = pos + 8 + size + (size & 1);
    }
    None
}

/// One WAV from several of the same format (the clips of a long text).
pub fn join_wav(parts: &[Vec<u8>]) -> Result<Vec<u8>> {
    let parts: Vec<&Vec<u8>> = parts.iter().filter(|p| !p.is_empty()).collect();
    if parts.len() == 1 {
        return Ok(parts[0].clone());
    }
    let mut fmt_body: Option<&[u8]> = None;
    let mut data: Vec<u8> = Vec::new();
    for p in &parts {
        let (fmt, body) = wav_parts(p).ok_or_else(|| anyhow!("The voice returned audio that is not a WAV file"))?;
        match fmt_body {
            None => fmt_body = Some(fmt),
            Some(f) if f != fmt => bail!("The voice returned clips in different WAV formats"),
            _ => {}
        }
        data.extend_from_slice(body);
    }
    let Some(fmt) = fmt_body else { return Ok(Vec::new()) };
    let mut out = Vec::with_capacity(28 + fmt.len() + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + fmt.len() + 8 + data.len()) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
    out.extend_from_slice(fmt);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    Ok(out)
}

/// A `koboldpull/` KoboldCpp voice (`kobold`) or the local Halgakos voice: the app downloads
/// KoboldCpp and the model (asked first) and runs them on this computer; a long text goes in
/// clips of whole sentences.
async fn synth_local(
    http: &reqwest::Client,
    setup: &TtsSetup,
    text: &str,
    voice: &str,
    instructions: Option<&str>,
    kobold: bool,
) -> Result<Audio> {
    let dir = data_dir(setup);
    if !kobold {
        let v = voice.trim().to_ascii_lowercase();
        if !(v.is_empty() || v == local_models::HALGAKOS_VOICE) {
            bail!("The local voice only speaks as '{}', not '{voice}'.", local_models::HALGAKOS_VOICE);
        }
    }
    let model = setup.model.trim();
    let mut clips: Vec<Vec<u8>> = Vec::new();
    for piece in split_tts_text(text, LOCAL_CHUNK_UNITS, true) {
        let wav = if kobold {
            local_models::kobold_speech(http, &dir, model, &piece, voice, instructions.unwrap_or(""), None, &None).await?
        } else {
            let id = if model.eq_ignore_ascii_case("tts-1") { "" } else { model };
            local_models::halgakos_speech(http, &dir, id, &piece, voice, None, &None).await?
        };
        clips.push(wav);
    }
    if clips.is_empty() {
        bail!("TTS input text is empty");
    }
    Ok(Audio { bytes: join_wav(&clips)?, mime: "audio/wav", ext: "wav" })
}

fn google_cloud_mp3(setup: &TtsSetup) -> bool {
    let f = setup.audio_format.trim().to_ascii_lowercase();
    f.is_empty() || f == "mp3"
}

/// Pieces of at most `limit` UTF-8 bytes (Google Cloud counts bytes).
fn split_bytes(text: &str, limit: usize) -> Vec<String> {
    let mut units = limit;
    loop {
        let pieces = split_tts_text(text, units, false);
        if units <= 50 || pieces.iter().all(|p| p.len() <= limit) {
            return pieces;
        }
        units /= 2;
    }
}

/// The Google Cloud Text-to-Speech request body (`_text_to_speech_google_cloud`).
pub fn google_cloud_body(setup: &TtsSetup, text: &str, voice: &str) -> Value {
    let language = if setup.language_code.trim().is_empty() { "en-US" } else { setup.language_code.trim() };
    let name = if voice.trim().is_empty() { "en-US-Neural2-J" } else { voice.trim() };
    json!({
        "input": { "text": text },
        "voice": { "languageCode": language, "name": name },
        "audioConfig": { "audioEncoding": if google_cloud_mp3(setup) { "MP3" } else { "LINEAR16" } },
    })
}

/// Google Cloud Text-to-Speech with a service-account JSON file (an API key is not accepted).
async fn synth_google_cloud(http: &reqwest::Client, setup: &TtsSetup, text: &str, voice: &str) -> Result<Audio> {
    let path = glossarion_providers::google_auth::credentials_path(&setup.credentials).ok_or_else(|| {
        anyhow!(
            "Google Cloud Text-to-Speech needs a Google Cloud service-account JSON file (Settings: Google Cloud \
             credentials); an API key is not accepted."
        )
    })?;
    let (token, _) = glossarion_providers::google_auth::access_token(&path, glossarion_providers::google_auth::CLOUD_PLATFORM_SCOPE)
        .await
        .map_err(|e| anyhow!("Google Cloud Text-to-Speech: {e}"))?;
    let mp3 = google_cloud_mp3(setup);
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    for piece in split_bytes(text, GOOGLE_CLOUD_CHUNK_BYTES) {
        let resp = http
            .post(GOOGLE_CLOUD_TTS_URL)
            .bearer_auth(&token)
            .json(&google_cloud_body(setup, &piece, voice))
            .send()
            .await
            .map_err(|e| anyhow!("Google Cloud TTS request failed: {e}"))?;
        let status = resp.status().as_u16();
        let body: Value = resp.json().await.unwrap_or(Value::Null);
        if status != 200 {
            bail!("Google Cloud TTS API error ({status}): {}", error_message(&body, ""));
        }
        let content = body.get("audioContent").and_then(|v| v.as_str()).unwrap_or("");
        if content.is_empty() {
            bail!("Google Cloud TTS returned no audioContent");
        }
        blobs.push(
            STANDARD
                .decode(content)
                .map_err(|e| anyhow!("Google Cloud TTS audioContent was not valid base64: {e}"))?,
        );
    }
    if mp3 {
        Ok(Audio { bytes: join_mp3(&blobs), mime: "audio/mpeg", ext: "mp3" })
    } else {
        Ok(Audio { bytes: join_wav(&blobs)?, mime: "audio/wav", ext: "wav" })
    }
}

async fn synth_openai(
    http: &reqwest::Client,
    setup: &TtsSetup,
    text: &str,
    voice: &str,
    instructions: Option<&str>,
    max_retries: u32,
) -> Result<Audio> {
    let endpoint = {
        let e = setup.endpoint.trim();
        if e.is_empty() {
            "https://api.openai.com/v1/audio/speech".to_string()
        } else if e.trim_end_matches('/').ends_with("/audio/speech") {
            e.trim_end_matches('/').to_string()
        } else {
            format!("{}/audio/speech", e.trim_end_matches('/'))
        }
    };
    let is_openai_host = endpoint.to_ascii_lowercase().contains("api.openai.com");
    let configured = setup.model.trim().to_string();
    let mut model = if configured.is_empty() { "tts-1".to_string() } else { configured.clone() };
    let model_l = model.to_ascii_lowercase();
    if is_openai_host
        && configured.is_empty()
        && !["tts", "speech", "playai"].iter().any(|t| model_l.contains(t))
    {
        model = "tts-1".into();
    }
    if is_openai_host && model.contains('/') {
        let l = model.to_ascii_lowercase();
        if !["tts-", "gpt-", "gemini-", "playai-"].iter().any(|p| l.starts_with(p)) {
            model = model.rsplit('/').next().unwrap_or("tts-1").to_string();
        }
    }
    let voice = if voice.is_empty() && is_openai_host { "alloy" } else { voice };
    let ext = preferred_extension(setup);
    let format = match ext {
        "mp3" | "wav" | "flac" | "opus" | "aac" | "pcm" => ext,
        _ => "mp3",
    };
    let mut payload = json!({ "model": model, "input": text, "response_format": format });
    if !voice.is_empty() {
        payload["voice"] = json!(voice);
    }
    if let Some(i) = instructions.map(str::trim).filter(|s| !s.is_empty()) {
        payload["instructions"] = json!(i);
    }
    let attempts = max_retries.max(1);
    let mut last_err = anyhow!("TTS request failed");
    for attempt in 0..attempts {
        let mut req = http.post(&endpoint).json(&payload);
        let key = setup.api_key.trim();
        if !key.is_empty() && key != "dummy-key-for-dedicated-endpoint" {
            req = req.bearer_auth(key);
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(e) => {
                let msg = e.to_string();
                if e.is_connect() {
                    bail!("TTS endpoint is not accepting connections at {endpoint}. Start the local TTS server or check the port/path. ({msg})");
                }
                last_err = anyhow!("TTS request failed: {msg}");
                if attempt + 1 < attempts {
                    tokio::time::sleep(retry_wait(attempt)).await;
                }
                continue;
            }
        };
        let status = resp.status().as_u16();
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        let body = resp.bytes().await.map(|b| b.to_vec()).unwrap_or_default();
        if status == 429 && attempt + 1 < attempts {
            tokio::time::sleep(retry_wait(attempt)).await;
            continue;
        }
        if status != 200 && status != 201 {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let fallback = String::from_utf8_lossy(&body).into_owned();
            let mut msg = error_message(&parsed, &fallback);
            if msg.to_ascii_lowercase().contains("voice") && voice.is_empty() {
                msg.push_str(" Set the TTS voice to a voice file or speaker name your local server recognizes.");
            }
            bail!("TTS API error ({status}): {msg}");
        }
        if body.is_empty() {
            bail!("TTS API returned an empty audio body (status {status})");
        }
        let looks_json = ctype.contains("application/json") || body.first().map(|b| *b == b'{' || *b == b'[').unwrap_or(false);
        if looks_json {
            let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            bail!(
                "TTS API returned JSON instead of audio (status {status}): {}",
                error_message(&parsed, &String::from_utf8_lossy(&body))
            );
        }
        if !ctype.is_empty()
            && !(ctype.starts_with("audio/") || ctype.contains("octet-stream") || ctype.contains("binary"))
        {
            bail!("TTS API returned non-audio content-type '{ctype}' (status {status})");
        }
        return Ok(Audio { bytes: body, mime: mime_for_ext(format), ext: static_ext(format) });
    }
    Err(last_err)
}

fn static_ext(ext: &str) -> &'static str {
    match ext {
        "wav" => "wav",
        "flac" => "flac",
        "opus" => "opus",
        "aac" => "aac",
        "pcm" => "pcm",
        _ => "mp3",
    }
}

async fn synth_inworld(
    http: &reqwest::Client,
    setup: &TtsSetup,
    text: &str,
    voice: &str,
    max_retries: u32,
) -> Result<Audio> {
    let key = setup.api_key.trim();
    if key.is_empty() || key == "dummy-key-for-dedicated-endpoint" {
        bail!("Inworld TTS needs an API key (the Base64 key from the Inworld portal).");
    }
    if !looks_like_inworld_key(key) {
        bail!("Inworld TTS needs an Inworld API key: add it to the Audio / TTS key pool (the main translation key is not sent to Inworld).");
    }
    if voice.is_empty() {
        bail!("Inworld TTS needs a voice id (set it on the TTS key or in the TTS voice setting).");
    }
    let mut model = setup.model.trim().to_string();
    if !model.to_ascii_lowercase().starts_with("inworld-") {
        model = "inworld-tts-2".into();
    }
    let fmt = setup.audio_format.trim().to_ascii_lowercase();
    let (encoding, ext) = match fmt.as_str() {
        "wav" => ("LINEAR16", "wav"),
        "flac" => ("FLAC", "flac"),
        "ogg" | "opus" => ("OGG_OPUS", "opus"),
        _ => ("MP3", "mp3"),
    };
    let auth = if key.get(..6).map_or(false, |p| p.eq_ignore_ascii_case("basic ")) {
        key.to_string()
    } else {
        format!("Basic {key}")
    };
    let pieces = split_tts_text(text, INWORLD_CHUNK_UNITS, false);
    if pieces.is_empty() {
        bail!("TTS input text is empty");
    }
    if pieces.len() > 1 && encoding != "MP3" {
        bail!(
            "Inworld TTS: this text needs {} requests and only MP3 parts can be joined; set the audio format to mp3 for long text.",
            pieces.len()
        );
    }
    let attempts = max_retries.max(1);
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    for piece in &pieces {
        let payload = json!({
            "text": piece,
            "voiceId": voice,
            "modelId": model,
            "audioConfig": { "audioEncoding": encoding, "sampleRateHertz": 24000 },
        });
        let mut done: Option<Vec<u8>> = None;
        let mut last = anyhow!("Inworld TTS request failed");
        for attempt in 0..attempts {
            let resp = match http
                .post(INWORLD_TTS_URL)
                .header(reqwest::header::AUTHORIZATION, auth.clone())
                .json(&payload)
                .send()
                .await
            {
                Ok(r) => r,
                Err(e) => {
                    last = anyhow!("Inworld TTS request failed: {e}");
                    if attempt + 1 < attempts {
                        tokio::time::sleep(retry_wait(attempt)).await;
                    }
                    continue;
                }
            };
            let status = resp.status().as_u16();
            let body: Value = resp.json().await.unwrap_or(Value::Null);
            if status == 429 && attempt + 1 < attempts {
                tokio::time::sleep(retry_wait(attempt)).await;
                continue;
            }
            if status != 200 && status != 201 {
                bail!("Inworld TTS API error ({status}): {}", error_message(&body, ""));
            }
            let holder = body.get("result").filter(|v| v.is_object()).unwrap_or(&body);
            let content = holder.get("audioContent").and_then(|v| v.as_str()).unwrap_or("");
            if content.is_empty() {
                bail!("Inworld TTS returned no audioContent");
            }
            let bytes = STANDARD
                .decode(content)
                .map_err(|e| anyhow!("Inworld TTS audioContent was not valid base64: {e}"))?;
            done = Some(bytes);
            break;
        }
        match done {
            Some(b) => blobs.push(b),
            None => return Err(last),
        }
    }
    let bytes = if encoding == "MP3" { join_mp3(&blobs) } else { blobs.concat() };
    Ok(Audio { bytes, mime: mime_for_ext(ext), ext })
}

async fn synth_gemini(http: &reqwest::Client, setup: &TtsSetup, text: &str, voice: &str) -> Result<Audio> {
    let key = setup.api_key.trim();
    if key.is_empty() {
        bail!("Gemini TTS requires a Google AI Studio/Gemini API key");
    }
    let mut model = setup.model.trim().to_string();
    let ml = model.to_ascii_lowercase();
    if !(ml.starts_with("gemini-") || ml.starts_with("models/gemini-")) || !ml.contains("tts") {
        model = "gemini-2.5-flash-preview-tts".into();
    }
    let model_path = if model.starts_with("models/") { model.clone() } else { format!("models/{model}") };
    let voice_name = if voice.is_empty() { "Kore" } else { voice };
    let mut speech = json!({
        "voiceConfig": { "prebuiltVoiceConfig": { "voiceName": voice_name } }
    });
    if !setup.language_code.trim().is_empty() {
        speech["languageCode"] = json!(setup.language_code.trim());
    }
    let payload = json!({
        "contents": [{ "parts": [{ "text": text }] }],
        "generationConfig": { "responseModalities": ["AUDIO"], "speechConfig": speech },
    });
    let url = format!("https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent");
    let resp = http
        .post(url)
        .header("x-goog-api-key", key)
        .json(&payload)
        .send()
        .await
        .map_err(|e| anyhow!("Gemini TTS request failed: {e}"))?;
    let status = resp.status().as_u16();
    let body: Value = resp.json().await.unwrap_or(Value::Null);
    if status != 200 && status != 201 {
        bail!("Gemini TTS API error ({status}): {}", error_message(&body, ""));
    }
    let part = body
        .pointer("/candidates/0/content/parts/0")
        .cloned()
        .unwrap_or(Value::Null);
    let data = part
        .get("inlineData")
        .or_else(|| part.get("inline_data"))
        .and_then(|d| d.get("data"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if data.is_empty() {
        bail!("Gemini TTS API returned no audio data");
    }
    let pcm = STANDARD
        .decode(data)
        .map_err(|e| anyhow!("Gemini TTS audio was not valid base64: {e}"))?;
    Ok(Audio { bytes: wav_from_pcm(&pcm, 24000), mime: "audio/wav", ext: "wav" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_stays_one_piece() {
        assert_eq!(split_tts_text("  Hello there.  ", 100, false), vec!["Hello there."]);
        assert!(split_tts_text("   ", 100, false).is_empty());
    }

    #[test]
    fn long_text_splits_on_paragraphs_then_sentences() {
        let text = "First paragraph here.\nSecond paragraph is a little longer than the first one.";
        let parts = split_tts_text(text, 30, false);
        assert!(parts.iter().all(|p| utf16_len(p) <= 30), "{parts:?}");
        assert_eq!(parts[0], "First paragraph here.");
        let sentences = split_tts_text("One two three. Four five six. Seven eight nine.", 18, false);
        assert_eq!(sentences, vec!["One two three.", "Four five six.", "Seven eight nine."]);
    }

    #[test]
    fn whole_sentences_are_never_cut() {
        let s = "This sentence is much longer than the limit but stays whole.";
        let parts = split_tts_text(&format!("{s} Short."), 10, true);
        assert!(parts.contains(&s.to_string()), "{parts:?}");
        let cut = split_tts_text(s, 10, false);
        assert!(cut.iter().all(|p| utf16_len(p) <= 10));
    }

    #[test]
    fn cjk_sentence_ends_split_without_spaces() {
        let parts = split_tts_text("今日は天気です。明日は雨です。", 8, false);
        assert_eq!(parts, vec!["今日は天気です。", "明日は雨です。"]);
    }

    #[test]
    fn utf16_units_count_astral_characters_twice() {
        assert_eq!(utf16_len("ab"), 2);
        assert_eq!(utf16_len("a\u{1F600}"), 3);
    }

    #[test]
    fn mp3_parts_drop_later_id3_headers() {
        let mut second = b"ID3".to_vec();
        second.extend_from_slice(&[4, 0, 0, 0, 0, 0, 2]); // size bytes 6..10 = 0,0,0,2
        second.extend_from_slice(&[9, 9]); // the tag body
        second.extend_from_slice(&[0xFF, 0xFB]); // a frame
        let joined = join_mp3(&[vec![0xFF, 0xFB, 1], second]);
        assert_eq!(joined, vec![0xFF, 0xFB, 1, 0xFF, 0xFB]);
    }

    #[test]
    fn wav_header_is_44_bytes_and_sized() {
        let wav = wav_from_pcm(&[0u8; 100], 24000);
        assert_eq!(wav.len(), 144);
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 100);
    }

    #[test]
    fn routes_follow_the_python_dispatch() {
        let mut s = TtsSetup::default();
        s.provider = "inworld".into();
        assert_eq!(pick_route(&s), Route::Inworld);
        s = TtsSetup::default();
        s.model = "gemini-2.5-flash-preview-tts".into();
        assert_eq!(pick_route(&s), Route::Gemini);
        s = TtsSetup::default();
        s.api_key = "AIzaXYZ".into();
        assert_eq!(pick_route(&s), Route::Gemini);
        s.endpoint = "http://localhost:8000/v1".into();
        assert_eq!(pick_route(&s), Route::OpenAi);
        s = TtsSetup::default();
        s.provider = "openai".into();
        s.api_key = "AIzaXYZ".into();
        assert_eq!(pick_route(&s), Route::OpenAi);
    }

    #[test]
    fn extension_follows_the_route() {
        let mut s = TtsSetup::default();
        s.provider = "gemini".into();
        assert_eq!(preferred_extension(&s), "wav");
        s = TtsSetup::default();
        s.audio_format = "flac".into();
        assert_eq!(preferred_extension(&s), "flac");
        assert_eq!(preferred_extension(&TtsSetup::default()), "mp3");
    }

    #[test]
    fn inworld_keys_are_base64_id_secret() {
        let good = STANDARD.encode("id:secret");
        assert!(looks_like_inworld_key(&good));
        assert!(looks_like_inworld_key(&format!("Basic {good}")));
        assert!(!looks_like_inworld_key("sk-notbase64!!"));
        assert!(!looks_like_inworld_key(&STANDARD.encode("nocolon")));
    }

    #[test]
    fn local_voices_and_google_cloud_have_their_routes() {
        let mut s = TtsSetup::default();
        s.model = "koboldpull/hf.co/koboldcpp/tts/Kokoro_no_espeak_Q4.gguf".into();
        s.provider = "inworld".into();
        assert_eq!(pick_route(&s), Route::Kobold, "a koboldpull/ model wins, as in Glossarion");
        assert_eq!(preferred_extension(&s), "wav");
        s = TtsSetup { provider: "halgakos_local".into(), model: "Qwen/Qwen3-TTS-12Hz-1.7B-Base".into(), ..Default::default() };
        assert_eq!(pick_route(&s), Route::HalgakosLocal);
        assert_eq!(preferred_extension(&s), "wav");
        s = TtsSetup { provider: "google_cloud".into(), api_key: "AIzaX".into(), ..Default::default() };
        assert_eq!(pick_route(&s), Route::GoogleCloud);
        assert_eq!(preferred_extension(&s), "mp3");
        s.audio_format = "wav".into();
        assert_eq!(preferred_extension(&s), "wav");
        s = TtsSetup { model: "google-tts-standard".into(), ..Default::default() };
        assert_eq!(pick_route(&s), Route::GoogleCloud);
        assert!(PROVIDER_CHOICES.contains(&"google_cloud") && PROVIDER_CHOICES.contains(&"halgakos_local"));
    }

    #[test]
    fn google_cloud_body_uses_glossarions_defaults() {
        let s = TtsSetup { provider: "google_cloud".into(), audio_format: "mp3".into(), ..Default::default() };
        let b = google_cloud_body(&s, "Hi", "");
        assert_eq!(b["voice"], json!({"languageCode": "en-US", "name": "en-US-Neural2-J"}));
        assert_eq!(b["audioConfig"]["audioEncoding"], "MP3");
        let s = TtsSetup { audio_format: "wav".into(), language_code: "ko-KR".into(), ..Default::default() };
        let b = google_cloud_body(&s, "Hi", "ko-KR-Neural2-A");
        assert_eq!(b["voice"]["name"], "ko-KR-Neural2-A");
        assert_eq!(b["audioConfig"]["audioEncoding"], "LINEAR16");
        let long = "가나다라. ".repeat(2000);
        assert!(split_bytes(&long, GOOGLE_CLOUD_CHUNK_BYTES).iter().all(|p| p.len() <= GOOGLE_CLOUD_CHUNK_BYTES));
    }

    #[test]
    fn settings_without_a_key_still_reach_the_local_voice() {
        let cfg: serde_json::Map<String, Value> =
            serde_json::from_value(json!({"tts_provider": "halgakos_local", "tts_model": ""})).unwrap();
        let s = resolve_setup(&cfg, 0).unwrap();
        assert_eq!(pick_route(&s), Route::HalgakosLocal);
        let cfg: serde_json::Map<String, Value> = serde_json::from_value(json!({})).unwrap();
        assert!(resolve_setup(&cfg, 0).unwrap_err().contains("Google Cloud"));
        let cfg: serde_json::Map<String, Value> =
            serde_json::from_value(json!({"tts_provider": "google_cloud", "google_vision_credentials": "/k.json"})).unwrap();
        assert_eq!(resolve_setup(&cfg, 0).unwrap().credentials, "/k.json");
    }

    #[test]
    fn the_local_voice_entry_goes_first_in_the_pool() {
        let cfg: serde_json::Map<String, Value> = serde_json::from_value(json!({"tts_keys": [
            {"api_key": "k", "model": "tts-1", "enabled": true},
            {"api_key": "", "model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "tts_provider": "halgakos_local", "tts_voice": "halgakos", "enabled": false},
        ]}))
        .unwrap();
        let keys = add_tts_pool_entry(&cfg, local_voice_entry(""));
        assert_eq!(keys.len(), 2, "the same voice is not added twice");
        assert_eq!(keys[0]["tts_provider"], "halgakos_local");
        assert_eq!(keys[0]["enabled"], true);
        let keys = add_tts_pool_entry(&cfg, local_voice_entry("Qwen/Qwen3-TTS-12Hz-0.6B-Base"));
        assert_eq!(keys.len(), 3);
        assert_eq!(keys[0]["model"], "Qwen/Qwen3-TTS-12Hz-0.6B-Base");
    }

    #[test]
    fn wav_clips_join_into_one_file() {
        let a = wav_from_pcm(&[1, 2, 3, 4], 24000);
        let b = wav_from_pcm(&[5, 6], 24000);
        let joined = join_wav(&[a.clone(), b]).unwrap();
        assert_eq!(joined, wav_from_pcm(&[1, 2, 3, 4, 5, 6], 24000));
        assert_eq!(join_wav(&[a.clone()]).unwrap(), a);
        assert!(join_wav(&[a, wav_from_pcm(&[1, 2], 16000)]).is_err());
        assert!(join_wav(&[b"nope".to_vec(), b"no".to_vec()]).is_err());
    }
}
