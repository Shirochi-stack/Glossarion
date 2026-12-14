//! The Glossarion Discord bot (port of `src/discord_bot.py`), run from the engine.
//!
//! A native Discord gateway client: it connects with the bot token, registers the slash commands
//! (`/translate`, `/extract`, `/models`, `/settings`, `/help`) and answers interactions. What the commands
//! do is up to a [`BotBackend`] (the server wires it to the engine's job runner). Results larger than
//! Discord allows are uploaded to Litterbox and sent as a link, like the Python bot's offload.
//!
//! The bot uses the engine's own settings and keys, so only the Discord users or servers listed in
//! the bot settings may run `/translate` and `/extract`; with no list nobody can (the Python bot asked
//! each user for their own key instead).

use crate::share;
use anyhow::{anyhow, bail, Result};
use async_trait::async_trait;
use futures::{SinkExt, StreamExt};
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::watch;
use tokio_tungstenite::tungstenite::Message;

pub const API: &str = "https://discord.com/api/v10";
pub const GATEWAY: &str = "wss://gateway.discord.gg/?v=10&encoding=json";
/// Largest file attached to a reply; bigger results become a link.
pub const MAX_ATTACH_BYTES: usize = 8 * 1024 * 1024;
/// Largest input file the bot downloads.
pub const MAX_INPUT_BYTES: u64 = 100 * 1024 * 1024;
pub const INPUT_EXTENSIONS: &[&str] = &["epub", "txt", "md", "srt", "vtt"];

#[derive(Debug, Clone, Default)]
pub struct BotConfig {
    pub token: String,
    /// Discord user ids allowed to run `/translate` and `/extract`.
    pub allowed_users: HashSet<String>,
    /// Discord server (guild) ids whose members may run them.
    pub allowed_guilds: HashSet<String>,
}

impl BotConfig {
    /// Parse the settings' comma/space separated id lists.
    pub fn parse_ids(text: &str) -> HashSet<String> {
        text.split(|c: char| c == ',' || c == ';' || c.is_whitespace())
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()))
            .map(String::from)
            .collect()
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct BotStatus {
    /// "stopped", "connecting", "online" or "error"
    pub state: String,
    pub message: String,
    pub bot_name: String,
    pub commands_run: u64,
}

/// A finished result the bot sends back.
pub struct BotOutput {
    pub name: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobKind {
    Translate,
    ExtractGlossary,
}

pub struct JobRequest {
    pub kind: JobKind,
    pub file_name: String,
    pub bytes: Vec<u8>,
    pub send_zip: bool,
}

#[async_trait]
pub trait BotBackend: Send + Sync + 'static {
    /// Run a translation or glossary extraction; `progress` is called with short status lines.
    async fn run_job(&self, req: JobRequest, progress: &(dyn Fn(String) + Send + Sync)) -> Result<BotOutput>;
    fn models(&self) -> Vec<String>;
    fn settings_summary(&self) -> String;
}

pub fn command_definitions() -> Value {
    json!([
        {
            "name": "translate",
            "description": "Translate an EPUB/TXT/SRT file with Glossarion",
            "type": 1,
            "options": [
                { "name": "file", "description": "The book to translate", "type": 11, "required": true },
                { "name": "send_zip", "description": "Send the result as a ZIP", "type": 5, "required": false }
            ]
        },
        {
            "name": "extract",
            "description": "Extract a glossary from a file",
            "type": 1,
            "options": [
                { "name": "file", "description": "The book to read", "type": 11, "required": true },
                { "name": "send_zip", "description": "Send the result as a ZIP", "type": 5, "required": false }
            ]
        },
        { "name": "models", "description": "List available AI models", "type": 1 },
        { "name": "settings", "description": "Show the Glossarion settings the bot uses", "type": 1 },
        { "name": "help", "description": "Show help", "type": 1 }
    ])
}

pub fn help_text() -> String {
    "**Glossarion Discord Bot**\nTranslate EPUB/TXT files using AI\n\n\
     **Commands**\n\
     `/translate` - Translate a file\n\
     `/extract` - Extract a glossary\n\
     `/models` - List models\n\
     `/settings` - Show the settings the bot uses\n\
     `/help` - This message\n\n\
     Use `send_zip: True` to force ZIP output.\n\n\
     **Notes**\n\
     \u{2022} Results over 8 MB are uploaded to Litterbox and sent as a link (kept 3 days)\n\
     \u{2022} Uses the Glossarion config and keys of the computer the bot runs on\n\
     \u{2022} Only users or servers on the bot's allow list can run `/translate` and `/extract`"
        .to_string()
}

/// What `/models` shows: the models grouped by their first dash-separated word.
pub fn models_text(models: &[String]) -> String {
    if models.is_empty() {
        return "No models are listed yet. Poll a provider's models in Glossarion first.".into();
    }
    let mut groups: Vec<(String, Vec<&String>)> = Vec::new();
    for m in models {
        let provider = m.split('-').next().unwrap_or(m).to_string();
        match groups.iter_mut().find(|(p, _)| *p == provider) {
            Some((_, v)) => v.push(m),
            None => groups.push((provider, vec![m])),
        }
    }
    let mut out = String::from("**Available Models**\n");
    for (provider, list) in groups.iter().take(10) {
        out.push_str(&format!("\n**{}**\n", provider.to_uppercase()));
        for m in list.iter().take(5) {
            out.push_str(&format!("\u{2022} `{m}`\n"));
        }
        if list.len() > 5 {
            out.push_str(&format!("\u{2022} ... +{} more\n", list.len() - 5));
        }
    }
    truncate_message(&out)
}

/// Discord messages are at most 2000 characters.
pub fn truncate_message(text: &str) -> String {
    if text.chars().count() <= 1990 {
        return text.to_string();
    }
    let cut: String = text.chars().take(1985).collect();
    format!("{cut}\n...")
}

#[derive(Debug, Clone, Default)]
pub struct Attachment {
    pub id: String,
    pub filename: String,
    pub url: String,
    pub size: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Interaction {
    pub id: String,
    pub token: String,
    pub app_id: String,
    pub user_id: String,
    pub guild_id: Option<String>,
    pub command: String,
    pub attachment: Option<Attachment>,
    pub send_zip: bool,
}

/// `INTERACTION_CREATE` data -> an [`Interaction`] (application commands only).
pub fn parse_interaction(d: &Value) -> Option<Interaction> {
    if d.get("type").and_then(|v| v.as_u64()) != Some(2) {
        return None;
    }
    let s = |v: Option<&Value>| v.and_then(|x| x.as_str()).unwrap_or("").to_string();
    let user_id = d
        .pointer("/member/user/id")
        .or_else(|| d.pointer("/user/id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let data = d.get("data")?;
    let mut out = Interaction {
        id: s(d.get("id")),
        token: s(d.get("token")),
        app_id: s(d.get("application_id")),
        user_id,
        guild_id: d.get("guild_id").and_then(|v| v.as_str()).map(String::from),
        command: s(data.get("name")),
        ..Default::default()
    };
    if let Some(opts) = data.get("options").and_then(|v| v.as_array()) {
        for o in opts {
            match o.get("name").and_then(|v| v.as_str()).unwrap_or("") {
                "file" => {
                    let att_id = o.get("value").and_then(|v| v.as_str()).unwrap_or("");
                    if let Some(a) = data.pointer(&format!("/resolved/attachments/{att_id}")) {
                        out.attachment = Some(Attachment {
                            id: att_id.to_string(),
                            filename: s(a.get("filename")),
                            url: s(a.get("url")),
                            size: a.get("size").and_then(|v| v.as_u64()).unwrap_or(0),
                        });
                    }
                }
                "send_zip" => out.send_zip = o.get("value").and_then(|v| v.as_bool()).unwrap_or(false),
                _ => {}
            }
        }
    }
    if out.id.is_empty() || out.token.is_empty() || out.command.is_empty() {
        return None;
    }
    Some(out)
}

pub fn is_allowed(cfg: &BotConfig, it: &Interaction) -> bool {
    if cfg.allowed_users.contains(&it.user_id) {
        return true;
    }
    match &it.guild_id {
        Some(g) => cfg.allowed_guilds.contains(g),
        None => false,
    }
}

/// Only Discord's own CDN hosts are downloaded from (the URL comes from the interaction data).
pub fn is_discord_cdn(url: &str) -> bool {
    match url::Url::parse(url) {
        Ok(u) => {
            u.scheme() == "https"
                && u.host_str()
                    .map(|h| {
                        h == "cdn.discordapp.com"
                            || h == "media.discordapp.net"
                            || h.ends_with(".discordapp.com")
                            || h.ends_with(".discordapp.net")
                    })
                    .unwrap_or(false)
        }
        Err(_) => false,
    }
}

pub fn safe_file_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let cleaned: String = base
        .chars()
        .map(|c| if c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*') { '_' } else { c })
        .collect();
    let cleaned = cleaned.trim().trim_matches('.').to_string();
    if cleaned.is_empty() {
        "file".into()
    } else {
        cleaned
    }
}

pub fn has_supported_extension(name: &str) -> bool {
    let ext = PathBuf::from(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    INPUT_EXTENSIONS.contains(&ext.as_str())
}

fn set_status(status: &Arc<Mutex<BotStatus>>, state: &str, message: &str) {
    if let Ok(mut s) = status.lock() {
        s.state = state.into();
        s.message = message.into();
    }
}

/// Run the bot until `stop` turns true. Reconnects on dropped connections; stops on a fatal
/// gateway close (bad token, disallowed intents).
pub async fn run(
    cfg: BotConfig,
    backend: Arc<dyn BotBackend>,
    status: Arc<Mutex<BotStatus>>,
    mut stop: watch::Receiver<bool>,
) {
    if cfg.token.trim().is_empty() {
        set_status(&status, "error", "No bot token is set.");
        return;
    }
    let http = reqwest::Client::builder()
        .user_agent("DiscordBot (https://github.com/Shirochi-stack/Glossarion, 1)")
        .timeout(Duration::from_secs(120))
        .build()
        .unwrap_or_default();
    let mut backoff = 2u64;
    loop {
        if *stop.borrow() {
            break;
        }
        set_status(&status, "connecting", "Connecting to Discord...");
        match session(&cfg, &http, &backend, &status, &mut stop).await {
            Ok(Outcome::Stop) => break,
            Ok(Outcome::Reconnect) => {
                backoff = 2;
            }
            Ok(Outcome::Fatal(msg)) => {
                set_status(&status, "error", &msg);
                return;
            }
            Err(e) => {
                set_status(&status, "connecting", &format!("Connection lost ({e}); retrying..."));
            }
        }
        let wait = Duration::from_secs(backoff);
        backoff = (backoff * 2).min(60);
        tokio::select! {
            _ = tokio::time::sleep(wait) => {}
            _ = stop.changed() => {}
        }
    }
    set_status(&status, "stopped", "");
}

enum Outcome {
    Stop,
    Reconnect,
    Fatal(String),
}

async fn session(
    cfg: &BotConfig,
    http: &reqwest::Client,
    backend: &Arc<dyn BotBackend>,
    status: &Arc<Mutex<BotStatus>>,
    stop: &mut watch::Receiver<bool>,
) -> Result<Outcome> {
    let (ws, _) = tokio::time::timeout(Duration::from_secs(20), tokio_tungstenite::connect_async(GATEWAY))
        .await
        .map_err(|_| anyhow!("timed out connecting to the Discord gateway"))??;
    let (mut tx, mut rx) = ws.split();

    // Hello (op 10)
    let hello = loop {
        match rx.next().await {
            Some(Ok(Message::Text(t))) => {
                let v: Value = serde_json::from_str(t.as_str())?;
                if v.get("op").and_then(|o| o.as_u64()) == Some(10) {
                    break v;
                }
            }
            Some(Ok(_)) => continue,
            _ => bail!("the gateway closed before saying hello"),
        }
    };
    let interval_ms = hello.pointer("/d/heartbeat_interval").and_then(|v| v.as_u64()).unwrap_or(41250);
    let identify = json!({
        "op": 2,
        "d": {
            "token": cfg.token,
            "intents": 0,
            "properties": { "os": std::env::consts::OS, "browser": "glossarion", "device": "glossarion" }
        }
    });
    tx.send(Message::Text(identify.to_string().into())).await?;

    let mut hb = tokio::time::interval(Duration::from_millis(interval_ms.max(1000)));
    let mut seq: Option<u64> = None;
    let cfg_arc = Arc::new(cfg.clone());
    loop {
        tokio::select! {
            changed = stop.changed() => {
                if changed.is_err() || *stop.borrow() {
                    let _ = tx.close().await;
                    return Ok(Outcome::Stop);
                }
            }
            _ = hb.tick() => {
                tx.send(Message::Text(json!({ "op": 1, "d": seq }).to_string().into())).await?;
            }
            msg = rx.next() => {
                let msg = match msg {
                    Some(Ok(m)) => m,
                    Some(Err(e)) => return Err(anyhow!("{e}")),
                    None => return Ok(Outcome::Reconnect),
                };
                match msg {
                    Message::Text(t) => {
                        let v: Value = match serde_json::from_str(t.as_str()) {
                            Ok(v) => v,
                            Err(_) => continue,
                        };
                        if let Some(s) = v.get("s").and_then(|x| x.as_u64()) {
                            seq = Some(s);
                        }
                        match v.get("op").and_then(|o| o.as_u64()) {
                            Some(0) => {
                                let kind = v.get("t").and_then(|x| x.as_str()).unwrap_or("");
                                let d = v.get("d").cloned().unwrap_or(Value::Null);
                                if kind == "READY" {
                                    let app_id = d.pointer("/application/id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                    let name = d.pointer("/user/username").and_then(|x| x.as_str()).unwrap_or("").to_string();
                                    if let Ok(mut s) = status.lock() {
                                        s.state = "online".into();
                                        s.message = "Connected".into();
                                        s.bot_name = name;
                                    }
                                    let http2 = http.clone();
                                    let token = cfg.token.clone();
                                    let st2 = status.clone();
                                    tokio::spawn(async move {
                                        if let Err(e) = register_commands(&http2, &token, &app_id).await {
                                            set_status(&st2, "online", &format!("Connected, but the slash commands could not be registered: {e}"));
                                        }
                                    });
                                } else if kind == "INTERACTION_CREATE" {
                                    if let Some(it) = parse_interaction(&d) {
                                        let http2 = http.clone();
                                        let backend2 = backend.clone();
                                        let cfg2 = cfg_arc.clone();
                                        let st2 = status.clone();
                                        tokio::spawn(async move {
                                            handle_interaction(&http2, &cfg2, &backend2, &st2, it).await;
                                        });
                                    }
                                }
                            }
                            Some(1) => {
                                tx.send(Message::Text(json!({ "op": 1, "d": seq }).to_string().into())).await?;
                            }
                            Some(7) | Some(9) => return Ok(Outcome::Reconnect),
                            _ => {}
                        }
                    }
                    Message::Close(frame) => {
                        let code = frame.map(|f| u16::from(f.code)).unwrap_or(0);
                        return Ok(match code {
                            4004 => Outcome::Fatal("Discord rejected the bot token.".into()),
                            4013 | 4014 => Outcome::Fatal("Discord rejected the bot's intents.".into()),
                            4010 | 4011 | 4012 => Outcome::Fatal(format!("Discord closed the connection (code {code}).")),
                            _ => Outcome::Reconnect,
                        });
                    }
                    _ => {}
                }
            }
        }
    }
}

async fn register_commands(http: &reqwest::Client, token: &str, app_id: &str) -> Result<()> {
    if app_id.is_empty() {
        bail!("no application id");
    }
    let resp = http
        .put(format!("{API}/applications/{app_id}/commands"))
        .header(reqwest::header::AUTHORIZATION, format!("Bot {token}"))
        .json(&command_definitions())
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("Discord answered HTTP {}", resp.status().as_u16());
    }
    Ok(())
}

async fn callback(http: &reqwest::Client, it: &Interaction, kind: u8, data: Value) -> Result<()> {
    let resp = http
        .post(format!("{API}/interactions/{}/{}/callback", it.id, it.token))
        .json(&json!({ "type": kind, "data": data }))
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("Discord answered HTTP {}", resp.status().as_u16());
    }
    Ok(())
}

async fn edit_original(http: &reqwest::Client, it: &Interaction, content: &str, file: Option<(&str, Vec<u8>)>) -> Result<()> {
    let url = format!("{API}/webhooks/{}/{}/messages/@original", it.app_id, it.token);
    let payload = json!({ "content": truncate_message(content) });
    let req = match file {
        Some((name, bytes)) => {
            let part = reqwest::multipart::Part::bytes(bytes)
                .file_name(safe_file_name(name))
                .mime_str("application/octet-stream")?;
            let form = reqwest::multipart::Form::new()
                .text("payload_json", payload.to_string())
                .part("files[0]", part);
            http.patch(&url).multipart(form)
        }
        None => http.patch(&url).json(&payload),
    };
    let resp = req.send().await?;
    if !resp.status().is_success() {
        bail!("Discord answered HTTP {}", resp.status().as_u16());
    }
    Ok(())
}

async fn handle_interaction(
    http: &reqwest::Client,
    cfg: &BotConfig,
    backend: &Arc<dyn BotBackend>,
    status: &Arc<Mutex<BotStatus>>,
    it: Interaction,
) {
    if let Ok(mut s) = status.lock() {
        s.commands_run += 1;
    }
    match it.command.as_str() {
        "help" => {
            let _ = callback(http, &it, 4, json!({ "content": help_text(), "flags": 64 })).await;
        }
        "models" => {
            let _ = callback(http, &it, 4, json!({ "content": models_text(&backend.models()), "flags": 64 })).await;
        }
        "settings" => {
            let text = truncate_message(&backend.settings_summary());
            let _ = callback(http, &it, 4, json!({ "content": text, "flags": 64 })).await;
        }
        "translate" | "extract" => {
            if !is_allowed(cfg, &it) {
                let _ = callback(
                    http,
                    &it,
                    4,
                    json!({
                        "content": "You are not on this bot's allow list. Ask the person who runs it to add your Discord user id or this server.",
                        "flags": 64
                    }),
                )
                .await;
                return;
            }
            if callback(http, &it, 5, json!({})).await.is_err() {
                return;
            }
            let kind = if it.command == "translate" { JobKind::Translate } else { JobKind::ExtractGlossary };
            match run_file_command(http, backend, &it, kind).await {
                Ok(()) => {}
                Err(e) => {
                    let _ = edit_original(http, &it, &format!("Failed: {e}"), None).await;
                }
            }
        }
        _ => {
            let _ = callback(http, &it, 4, json!({ "content": "Unknown command.", "flags": 64 })).await;
        }
    }
}

async fn run_file_command(
    http: &reqwest::Client,
    backend: &Arc<dyn BotBackend>,
    it: &Interaction,
    kind: JobKind,
) -> Result<()> {
    let att = it.attachment.clone().ok_or_else(|| anyhow!("Please attach a file."))?;
    let name = safe_file_name(&att.filename);
    if !has_supported_extension(&name) {
        bail!("Unsupported file type. Send one of: {}.", INPUT_EXTENSIONS.join(", "));
    }
    if att.size > MAX_INPUT_BYTES {
        bail!("That file is larger than {} MB.", MAX_INPUT_BYTES / (1024 * 1024));
    }
    if !is_discord_cdn(&att.url) {
        bail!("The attachment is not on Discord's servers.");
    }
    let resp = http.get(&att.url).send().await?;
    if !resp.status().is_success() {
        bail!("Could not download the attachment (HTTP {}).", resp.status().as_u16());
    }
    let bytes = resp.bytes().await?.to_vec();
    if bytes.len() as u64 > MAX_INPUT_BYTES {
        bail!("That file is larger than {} MB.", MAX_INPUT_BYTES / (1024 * 1024));
    }
    let _ = edit_original(http, it, &format!("Working on `{name}`..."), None).await;
    let progress = |_line: String| {};
    let out = backend
        .run_job(JobRequest { kind, file_name: name.clone(), bytes, send_zip: it.send_zip }, &progress)
        .await?;
    if out.bytes.len() > MAX_ATTACH_BYTES {
        let tmp = std::env::temp_dir().join(format!("glossarion_bot_{}_{}", std::process::id(), safe_file_name(&out.name)));
        tokio::fs::write(&tmp, &out.bytes).await?;
        let uploaded = share::upload_litterbox(http, &tmp, &safe_file_name(&out.name), "72h").await;
        let _ = tokio::fs::remove_file(&tmp).await;
        let res = uploaded?;
        edit_original(
            http,
            it,
            &format!("Done: `{}` is too large for Discord, so it is hosted for 3 days: {}", out.name, res.url),
            None,
        )
        .await
    } else {
        let label = match kind {
            JobKind::Translate => "Translation finished",
            JobKind::ExtractGlossary => "Glossary extracted",
        };
        let out_name = out.name.clone();
        edit_original(http, it, &format!("{label}: `{out_name}`"), Some((&out_name, out.bytes))).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_interaction() -> Value {
        json!({
            "id": "111", "token": "tok", "application_id": "222", "type": 2,
            "guild_id": "333",
            "member": { "user": { "id": "444" } },
            "data": {
                "name": "translate",
                "options": [
                    { "name": "file", "type": 11, "value": "555" },
                    { "name": "send_zip", "type": 5, "value": true }
                ],
                "resolved": { "attachments": { "555": {
                    "filename": "book.epub", "size": 1234,
                    "url": "https://cdn.discordapp.com/attachments/1/2/book.epub"
                } } }
            }
        })
    }

    #[test]
    fn interactions_are_parsed() {
        let it = parse_interaction(&sample_interaction()).unwrap();
        assert_eq!(it.command, "translate");
        assert_eq!(it.user_id, "444");
        assert_eq!(it.guild_id.as_deref(), Some("333"));
        assert!(it.send_zip);
        let att = it.attachment.unwrap();
        assert_eq!(att.filename, "book.epub");
        assert_eq!(att.size, 1234);
    }

    #[test]
    fn non_commands_are_ignored() {
        assert!(parse_interaction(&json!({ "type": 3, "id": "1", "token": "t", "data": { "name": "x" } })).is_none());
    }

    #[test]
    fn the_allow_list_decides_who_runs_jobs() {
        let it = parse_interaction(&sample_interaction()).unwrap();
        let mut cfg = BotConfig::default();
        assert!(!is_allowed(&cfg, &it));
        cfg.allowed_users = BotConfig::parse_ids("444, 999");
        assert!(is_allowed(&cfg, &it));
        let mut cfg = BotConfig::default();
        cfg.allowed_guilds = BotConfig::parse_ids("333");
        assert!(is_allowed(&cfg, &it));
        let mut dm = it.clone();
        dm.guild_id = None;
        assert!(!is_allowed(&cfg, &dm));
    }

    #[test]
    fn id_lists_ignore_junk() {
        let ids = BotConfig::parse_ids("12 34;abc,56,");
        assert_eq!(ids.len(), 3);
        assert!(ids.contains("12") && ids.contains("34") && ids.contains("56"));
    }

    #[test]
    fn only_discord_cdn_urls_are_downloaded() {
        assert!(is_discord_cdn("https://cdn.discordapp.com/attachments/1/2/a.epub"));
        assert!(is_discord_cdn("https://media.discordapp.net/attachments/1/2/a.epub"));
        assert!(!is_discord_cdn("http://cdn.discordapp.com/a"));
        assert!(!is_discord_cdn("https://evil.example.com/cdn.discordapp.com"));
        assert!(!is_discord_cdn("https://discordapp.com.evil.test/a"));
        assert!(!is_discord_cdn("file:///etc/passwd"));
    }

    #[test]
    fn file_names_are_made_safe() {
        assert_eq!(safe_file_name("../../etc/passwd"), "passwd");
        assert_eq!(safe_file_name("a:b?.epub"), "a_b_.epub");
        assert_eq!(safe_file_name("..."), "file");
        assert!(has_supported_extension("Book.EPUB"));
        assert!(!has_supported_extension("run.exe"));
    }

    #[test]
    fn messages_stay_under_the_discord_limit() {
        let long = "x".repeat(5000);
        assert!(truncate_message(&long).chars().count() <= 2000);
        assert_eq!(truncate_message("short"), "short");
    }

    #[test]
    fn models_are_grouped_by_provider_prefix() {
        let text = models_text(&["gpt-4o".into(), "gpt-4.1".into(), "claude-3".into()]);
        assert!(text.contains("**GPT**"));
        assert!(text.contains("**CLAUDE**"));
        assert!(models_text(&[]).contains("No models"));
    }

    #[test]
    fn commands_include_the_python_set() {
        let defs = command_definitions();
        let names: Vec<&str> = defs.as_array().unwrap().iter().filter_map(|c| c["name"].as_str()).collect();
        assert_eq!(names, vec!["translate", "extract", "models", "settings", "help"]);
    }
}
