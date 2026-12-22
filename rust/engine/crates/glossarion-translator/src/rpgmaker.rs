//! Native RPG Maker MV/MZ JSON extractor & in-place translator.
//! Preserves all event codes, indentation, and non-text fields while translating
//! dialogue (`101` speaker, `401`, `102`, `405`), database metadata (`name`, `description`, `nickname`,
//! `message1..4`), and, like PySide6 `rpgmaker_handler`, the text kept elsewhere: event command
//! lists of any other JSON file of the game (`scenario/*.json`), plugin command arguments (`356`, `357`),
//! plugin parameters (`js/plugins.js`) and the menu and UI words in the plugins' own code
//! (`js/plugins/*.js`, `rpg_plugin_code`).

use crate::rpg_plugin_code::{enabled_plugins, PluginCode, PluginStrings};
use anyhow::{anyhow, Result};
use regex::Regex;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct RpgStringSlot {
    pub id: String,
    pub original: String,
}

const DB_TEXT_FIELDS: &[&str] = &[
    "name",
    "description",
    "nickname",
    "profile",
    "message1",
    "message2",
    "message3",
    "message4",
    "displayName",
    "gameTitle",
    "currencyUnit",
];

/// Name lists of System.json the engine itself shows (Equip screen, skill command names).
const SYSTEM_NAME_LISTS: &[&str] = &["equipTypes", "skillTypes"];

const ENGINE_FILES: &[&str] = &[
    "Actors.json", "Armors.json", "Classes.json", "CommonEvents.json", "Enemies.json", "Items.json", "Skills.json",
    "States.json", "System.json", "Weapons.json",
];

/// The plugin PySide6 GTool adds to a game.
const FONT_PATCH_PLUGIN: &str = "GTool_FontPatch";

/// Folder of the output for files of the game folder itself.
const ROOT_OUTPUT: &str = "_game_root";

/// Folders never searched for text: saves, the app's own output, the browser runtime.
const SKIP_SCAN_DIRS: &[&str] = &[
    "save",
    "gtool_translation",
    "translated_data",
    "locales",
    "node_modules",
    "swiftshader",
    ".git",
];

/// In a slot id: the step from a string into the JSON it holds (MZ struct and list arguments).
const INTO_JSON: char = '\u{1}';
/// In a slot id: the word of an MV plugin command line.
const WORD: char = '\u{2}';

fn needs_translation(s: &str) -> bool {
    let t = s.trim();
    !t.is_ascii() && t.chars().any(char::is_alphabetic)
}

fn escape_pointer(part: &str) -> String {
    part.replace('~', "~0").replace('/', "~1")
}

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).unwrap())
}

/// Extract RPG Maker escape/control codes (`\N[1]`, `\V[2]`, `\C[3]`, `\I[4]`, `\P[1]`, `%1`)
/// that exist in `original` and return any that were dropped in `translated`.
pub fn missing_rpg_control_codes(original: &str, translated: &str) -> Vec<String> {
    static CODE_RE: OnceLock<Regex> = OnceLock::new();
    let mut missing = Vec::new();
    for m in re(&CODE_RE, r"(?i)\\(?:N|V|P|C|I)\[\d+\]|%\d+").find_iter(original) {
        let code = m.as_str();
        if !translated.contains(code) && !missing.iter().any(|x| x == code) {
            missing.push(code.to_string());
        }
    }
    missing
}

// ---------------------------------------------------------------------------
// Which plugin text is shown to the player (PySide6 `_is_display_text`)
// ---------------------------------------------------------------------------

const DISPLAY_WORDS: &[&str] = &[
    "text", "message", "msg", "title", "caption", "description", "desc", "help", "hint", "tooltip", "dialogue",
    "dialog", "sentence", "speech", "subtitle", "vocab", "content", "notice", "speaker", "choice", "line",
];
const TECHNICAL_WORDS: &[&str] = &[
    "id", "key", "file", "filename", "image", "img", "picture", "pic", "icon", "font", "face", "sprite", "sound", "se",
    "bgm", "bgs", "me", "voice", "audio", "music", "movie", "video", "switch", "variable", "var", "script", "code",
    "eval", "js", "func", "function", "class", "symbol", "scene", "color", "colour", "path", "folder", "dir",
    "directory", "event", "scenario", "map", "tag", "note", "meta", "regex", "pattern", "plugin", "type", "mode",
    "animation", "motion", "command", "url", "align", "position", "layer", "target", "condition", "formula", "sort",
    "category", "group", "parameter", "param", "arg", "arrayfunc", "arrayeval",
];
const DISPLAY_WORDS_CJK: &[&str] = &[
    "テキスト", "メッセージ", "文章", "文言", "説明", "説明文", "表示名", "タイトル", "文字列", "ヘルプ", "セリフ", "台詞",
    "텍스트", "메시지", "설명", "文本", "说明", "描述", "标题",
];
const TECHNICAL_WORDS_CJK: &[&str] = &[
    "ファイル", "画像", "ピクチャ", "スイッチ", "変数", "スクリプト", "フォント", "番号", "識別子", "色", "カラー", "キー",
    "イベント", "タグ", "フォルダ", "シーン", "パス", "ID", "파일", "이미지", "스위치", "변수", "文件", "图片", "开关",
    "变量", "脚本",
];

pub(crate) fn is_cjk(c: char) -> bool {
    matches!(c, '\u{1100}'..='\u{11FF}' | '\u{3040}'..='\u{30FF}' | '\u{3130}'..='\u{318F}'
        | '\u{3400}'..='\u{9FFF}' | '\u{AC00}'..='\u{D7AF}' | '\u{FF66}'..='\u{FF9F}')
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub(crate) enum ParamKind {
    Display,
    Technical,
    Neutral,
}

/// The words of `messageText`, `Help_Text`, `MEVolume`, lower case.
pub(crate) fn name_words(name: &str) -> Vec<String> {
    let chars: Vec<char> = name.chars().collect();
    let mut words: Vec<String> = Vec::new();
    let mut word = String::new();
    for (i, &c) in chars.iter().enumerate() {
        let starts = c.is_ascii_uppercase()
            && (i == 0
                || !chars[i - 1].is_ascii_uppercase()
                || chars.get(i + 1).map(|n| n.is_ascii_lowercase()).unwrap_or(false));
        if (starts || !c.is_ascii_alphabetic()) && !word.is_empty() {
            words.push(std::mem::take(&mut word));
        }
        if c.is_ascii_alphabetic() {
            word.push(c.to_ascii_lowercase());
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

/// What a plugin parameter's name says about its value; the last word decides
/// (`eventText` is text, `textFile` a file).
pub(crate) fn param_kind(name: &str) -> ParamKind {
    // The type some plugins (VisuStella MZ) add to a name: `Text:str`, `Help:json`, `List:arraystruct`.
    // `:func` and `:eval` stay on it: they mean script code.
    static TYPE: OnceLock<Regex> = OnceLock::new();
    let name = re(&TYPE, r"(?i):(?:array)?(?:str|json|num|struct)$").replace(name.trim(), "");
    let name = name.as_ref();
    if name.chars().any(is_cjk) {
        let bare = name.trim_end_matches(|c: char| {
            c.is_whitespace() || c.is_ascii_digit() || matches!(c, '_' | ':' | '：' | '(' | ')' | '（' | '）' | '-')
        });
        if DISPLAY_WORDS_CJK.iter().any(|w| bare.ends_with(w)) {
            return ParamKind::Display;
        }
        if TECHNICAL_WORDS_CJK.iter().any(|w| bare.contains(w)) {
            return ParamKind::Technical;
        }
        return ParamKind::Neutral;
    }
    let words = name_words(name);
    let known = |word: &str, group: &[&str]| {
        group.contains(&word) || word.strip_suffix('s').map(|w| group.contains(&w)).unwrap_or(false)
    };
    let ends_display_name = words.len() >= 2 && words[words.len() - 2] == "display" && words[words.len() - 1] == "name";
    if ends_display_name || words.last().map(|w| known(w, DISPLAY_WORDS)).unwrap_or(false) {
        ParamKind::Display
    } else if words.iter().any(|w| known(w, TECHNICAL_WORDS)) {
        ParamKind::Technical
    } else {
        ParamKind::Neutral
    }
}

/// Names the game looks things up by: a translation of one of them would not be found again.
#[derive(Debug, Default)]
pub struct RpgReferences {
    /// Names event libraries keep their command lists under.
    scenarios: HashSet<String>,
    /// Switches, variables, common events, maps, troops, files, folders.
    names: HashSet<String>,
    /// The note tags of the database, with the lines between them.
    note_tags: String,
    /// The words of MV plugin commands, the arguments of MZ ones, the strings in script calls.
    command_words: HashSet<String>,
    /// What the plugins' code looks up or passes on.
    plugin_strings: PluginStrings,
}

impl RpgReferences {
    /// The name an event library keeps a command list under?
    pub(crate) fn is_scenario(&self, text: &str) -> bool {
        self.scenarios.contains(text)
    }

    pub(crate) fn in_note_tag(&self, text: &str) -> bool {
        self.note_tags.contains(text)
    }

    pub(crate) fn in_command(&self, text: &str) -> bool {
        self.command_words.contains(text)
    }

    pub(crate) fn is_reference(&self, text: &str) -> bool {
        let last = text.rsplit(['/', '\\']).next().unwrap_or(text);
        [text, last].iter().any(|t| self.scenarios.contains(*t) || self.names.contains(*t))
    }
}

/// A sentence, or text with an escape code: nobody names a switch or a file like that.
pub(crate) fn is_sentence(text: &str) -> bool {
    static SENTENCE: OnceLock<Regex> = OnceLock::new();
    re(&SENTENCE, r"[。！？!?…「」『』\n]|\\[A-Za-z]+\[\d+\]").is_match(text)
}

/// A file name, a path, or script code.
pub(crate) fn is_file_or_script(text: &str) -> bool {
    static SCRIPT: OnceLock<Regex> = OnceLock::new();
    static FILE: OnceLock<Regex> = OnceLock::new();
    let file = re(
        &FILE,
        r"(?i)^\S*\.(?:png|jpe?g|webp|gif|bmp|svg|ogg|mp3|wav|m4a|mp4|webm|avi|json|js|txt|csv|css|html?|ttf|otf|woff2?|rpgmvp|rpgmvo|rpgmvm|png_|ogg_|m4a_|efkefc)$|^(?:www/)?(?:img|audio|movies|fonts|data|js)/",
    );
    let script = re(
        &SCRIPT,
        r"\$(?:game|data|plugin)|\bfunction\s*\(|=>|\bthis\.|\breturn\b[^\n]*;|\b(?:var|let|const)\s+\w+\s*=|[=!]==?|&&|\|\||\b\w+\.\w+\(|^\s*//",
    );
    file.is_match(text) || script.is_match(text)
}

/// Is `text`, the value of the plugin parameter `name`, shown to the player? Never file names, paths,
/// script code or anything under a technical name (id, file, switch, script, image, se, ...). Under a
/// display name (text, message, title, help, ...) CJK text is. Under any other name only a CJK
/// sentence (or text with an escape code) that is not the name of something in the game.
fn is_display_text(name: &str, text: &str, refs: &RpgReferences) -> bool {
    static TAGS: OnceLock<Regex> = OnceLock::new();
    let text = text.trim();
    if !text.chars().any(is_cjk)
        || re(&TAGS, r"<[^>]+>").replace_all(text, "").trim().is_empty()
        || is_file_or_script(text)
    {
        return false;
    }
    match param_kind(name) {
        ParamKind::Technical => false,
        ParamKind::Display => !refs.is_scenario(text),
        ParamKind::Neutral => {
            (is_sentence(text) || text.split_whitespace().count() >= 3) && !refs.is_reference(text)
        }
    }
}

/// The value of a string that holds JSON itself.
fn embedded_json(text: &str) -> Option<Value> {
    if !text.starts_with(['{', '[', '"']) {
        return None;
    }
    serde_json::from_str::<Value>(text)
        .ok()
        .filter(|v| v.is_object() || v.is_array() || v.is_string())
}

/// The display text in a plugin parameter value, `name` being the innermost parameter name.
fn collect_params(val: &Value, name: &str, path: &str, refs: &RpgReferences, out: &mut Vec<RpgStringSlot>) {
    match val {
        Value::String(s) => {
            if let Some(inner) = embedded_json(s) {
                collect_params(&inner, name, &format!("{path}{INTO_JSON}"), refs, out);
            } else if is_display_text(name, s, refs) {
                push(out, path.to_string(), s);
            }
        }
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                collect_params(item, name, &format!("{path}/{i}"), refs, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                collect_params(v, k, &format!("{path}/{}", escape_pointer(k)), refs, out);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Extraction
// ---------------------------------------------------------------------------

fn push(out: &mut Vec<RpgStringSlot>, id: String, original: &str) {
    out.push(RpgStringSlot {
        id,
        original: original.to_string(),
    });
}

fn command(val: &Value) -> Option<(i64, &Vec<Value>)> {
    let map = val.as_object()?;
    Some((map.get("code")?.as_i64()?, map.get("parameters")?.as_array()?))
}

/// A list of event commands: every item has a code and parameters. A file that is not one of the
/// engine's own must have the indent too (`strict`).
fn is_event_list(arr: &[Value], strict: bool) -> bool {
    !arr.is_empty() && arr.iter().all(|c| command(c).is_some() && (!strict || c.get("indent").is_some()))
}

/// The text of an event command list. Script code (355/655), comments (108/408) and the editor's copy
/// of a plugin command's arguments (657) are never read. A dialogue box (consecutive 401 or 405 lines)
/// is one slot with the id of its first line.
fn collect_commands(list: &[Value], path: &str, refs: &RpgReferences, out: &mut Vec<RpgStringSlot>) {
    let mut i = 0;
    while i < list.len() {
        let at = i;
        i += 1;
        let Some((code, params)) = command(&list[at]) else { continue };
        let base = format!("{path}/{at}/parameters");
        let mut text_at = |n: usize| {
            if let Some(s) = params.get(n).and_then(Value::as_str).filter(|s| needs_translation(s)) {
                push(out, format!("{base}/{n}"), s);
            }
        };
        match code {
            401 | 405 => {
                let mut lines = vec![first_line(params)];
                while let Some((_, next)) = list.get(i).and_then(command).filter(|(c, _)| *c == code) {
                    lines.push(first_line(next));
                    i += 1;
                }
                let block = lines.join("\n");
                if needs_translation(&block) {
                    push(out, format!("{base}/0"), &block);
                }
            }
            // MZ Show Text header: the speaker name box
            101 => text_at(4),
            // Change Name / Nickname / Profile: parameters = [actorId, newText]
            320 | 324 | 325 => text_at(1),
            102 => {
                for (ci, c) in params.first().and_then(Value::as_array).into_iter().flatten().enumerate() {
                    if let Some(s) = c.as_str().filter(|s| needs_translation(s)) {
                        push(out, format!("{base}/0/{ci}"), s);
                    }
                }
            }
            // MZ plugin command: only the arguments, never the plugin / command names
            357 => {
                if let Some(args) = params.get(3) {
                    collect_params(args, "", &format!("{base}/3"), refs, out);
                }
            }
            // MV plugin command: "Command arg arg"
            356 => {
                let words: Vec<&str> = params.first().and_then(Value::as_str).unwrap_or("").split(' ').collect();
                for (wi, word) in words.iter().enumerate().skip(1) {
                    if is_display_text(words[0], word, refs) {
                        push(out, format!("{base}/0{WORD}{wi}"), word);
                    }
                }
            }
            _ => {}
        }
    }
}

fn first_line(params: &[Value]) -> &str {
    params.first().and_then(Value::as_str).unwrap_or("")
}

/// Walk a parsed RPG Maker JSON document and collect all translatable strings.
pub fn extract_rpg_strings(doc: &Value) -> Vec<RpgStringSlot> {
    let mut out = Vec::new();
    walk_collect(doc, "", &RpgReferences::default(), &mut out);
    out
}

/// Every string in a plugin command's arguments, also in the JSON a string holds.
fn argument_texts(val: &Value, out: &mut HashSet<String>) {
    match val {
        Value::String(s) => match embedded_json(s) {
            Some(inner) => argument_texts(&inner, out),
            None => {
                out.insert(s.trim().to_string());
            }
        },
        Value::Array(arr) => arr.iter().for_each(|v| argument_texts(v, out)),
        Value::Object(map) => map.values().for_each(|v| argument_texts(v, out)),
        _ => {}
    }
}

/// The words event commands hand to plugins and scripts, of every command list in a document.
fn collect_command_words(val: &Value, out: &mut HashSet<String>) {
    static QUOTED: OnceLock<Regex> = OnceLock::new();
    match val {
        Value::Array(arr) if is_event_list(arr, true) => {
            for (code, params) in arr.iter().filter_map(command) {
                match code {
                    356 => out.extend(first_line(params).split(' ').map(str::to_string)),
                    357 => params.get(3).into_iter().for_each(|args| argument_texts(args, out)),
                    // Conditional Branch, Control Variables, Script: may hold script code
                    111 | 122 | 355 | 655 => {
                        for script in params.iter().filter_map(Value::as_str) {
                            for m in re(&QUOTED, r#"'([^'\n]*)'|"([^"\n]*)""#).captures_iter(script) {
                                out.extend(m.get(1).or(m.get(2)).map(|s| s.as_str().to_string()));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        Value::Array(arr) => arr.iter().for_each(|v| collect_command_words(v, out)),
        Value::Object(map) => map.values().for_each(|v| collect_command_words(v, out)),
        _ => {}
    }
}

/// The translatable strings of one file of [`discover_rpg_files`].
pub fn extract_rpg_file_strings(file: &RpgFile, doc: &Value, refs: &RpgReferences) -> Vec<RpgStringSlot> {
    let mut out = Vec::new();
    match file.kind {
        RpgFileKind::Database => walk_collect(doc, "", refs, &mut out),
        RpgFileKind::EventLibrary => walk_library(doc, "", refs, &mut out),
        RpgFileKind::PluginParameters => {
            for (i, plugin) in doc.as_array().into_iter().flatten().enumerate() {
                if plugin.get("status").and_then(Value::as_bool) == Some(true) {
                    if let Some(params) = plugin.get("parameters") {
                        collect_params(params, "", &format!("/{i}/parameters"), refs, &mut out);
                    }
                }
            }
        }
        // parsed before: a file whose code cannot be read is not in the list
        RpgFileKind::PluginCode => {
            let code = doc.as_str().unwrap_or("");
            if let Ok(plugin) = PluginCode::read(code, &mut PluginStrings::default()) {
                out = plugin.slots(&refs.plugin_strings, refs);
            }
        }
    }
    out
}

/// Only the event command lists of a document (a scenario file, Troops.json).
fn walk_library(val: &Value, path: &str, refs: &RpgReferences, out: &mut Vec<RpgStringSlot>) {
    match val {
        Value::Array(arr) if is_event_list(arr, true) => collect_commands(arr, path, refs, out),
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                walk_library(item, &format!("{path}/{i}"), refs, out);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                walk_library(v, &format!("{path}/{}", escape_pointer(k)), refs, out);
            }
        }
        _ => {}
    }
}

fn walk_collect(val: &Value, path: &str, refs: &RpgReferences, out: &mut Vec<RpgStringSlot>) {
    match val {
        Value::Array(arr) if is_event_list(arr, false) => collect_commands(arr, path, refs, out),
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                walk_collect(item, &format!("{path}/{i}"), refs, out);
            }
        }
        Value::Object(map) => {
            // A single command (a move route), or a sound: {name, volume, pitch, pan} names an audio file
            if map.contains_key("code") || (map.contains_key("volume") && map.contains_key("pitch")) {
                return;
            }
            // System.json `terms` block: `basic`, `commands`, `params` (arrays) and `messages` (map)
            if path == "/terms" {
                for (k, v) in map {
                    let child_path = format!("{path}/{k}");
                    match v {
                        Value::Array(arr) => {
                            for (i, item) in arr.iter().enumerate() {
                                if let Some(s) = item.as_str().filter(|s| needs_translation(s)) {
                                    push(out, format!("{child_path}/{i}"), s);
                                }
                            }
                        }
                        Value::Object(msgs) => {
                            for (mk, mv) in msgs {
                                if let Some(s) = mv.as_str().filter(|s| needs_translation(s)) {
                                    push(out, format!("{child_path}/{}", escape_pointer(mk)), s);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return;
            }
            for (k, v) in map {
                let child_path = format!("{path}/{}", escape_pointer(k));
                if DB_TEXT_FIELDS.contains(&k.as_str()) {
                    if let Some(s) = v.as_str().filter(|s| needs_translation(s)) {
                        push(out, child_path, s);
                        continue;
                    }
                }
                if path.is_empty() && SYSTEM_NAME_LISTS.contains(&k.as_str()) {
                    for (i, item) in v.as_array().into_iter().flatten().enumerate() {
                        // a name some note tag uses (`<Equip Slot: ...>`) has to stay
                        if let Some(s) = item.as_str().filter(|s| needs_translation(s) && !refs.note_tags.contains(s)) {
                            push(out, format!("{child_path}/{i}"), s);
                        }
                    }
                    continue;
                }
                walk_collect(v, &child_path, refs, out);
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Applying
// ---------------------------------------------------------------------------

/// Spread `text` over `count` message lines at word boundaries; empty lines are a space.
fn wrap_to_lines(text: &str, count: usize) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    let total: usize = words.iter().map(|w| w.chars().count()).sum::<usize>() + words.len().saturating_sub(1);
    let target = total as f64 / count.max(1) as f64;
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for word in words {
        let joined = line.chars().count() + word.chars().count() + usize::from(!line.is_empty());
        if !line.is_empty() && joined as f64 > target && lines.len() + 1 < count {
            lines.push(std::mem::take(&mut line));
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    lines.push(line);
    lines.resize(count.max(1), " ".into());
    lines
}

/// Write a dialogue box back over the lines it was read from.
fn apply_message(list: &mut [Value], first: usize, tr: &str) -> bool {
    let code_at = |v: &Value| command(v).map(|(c, _)| c);
    let Some(code) = list.get(first).and_then(code_at) else { return false };
    let count = list[first..].iter().take_while(|v| code_at(v) == Some(code)).count();
    let mut lines: Vec<String> = tr.split('\n').map(str::to_string).collect();
    if lines.len() < count {
        lines = wrap_to_lines(tr, count);
    } else if lines.len() > count {
        let rest = lines.split_off(count - 1).join(" ");
        lines.push(rest);
    }
    for (cmd, line) in list[first..first + count].iter_mut().zip(lines) {
        if let Some(slot) = cmd.pointer_mut("/parameters/0") {
            *slot = Value::String(line);
        }
    }
    true
}

fn apply_one(doc: &mut Value, id: &str, tr: &str) -> bool {
    // into the JSON a string holds, then back into the string
    if let Some((outer, inner)) = id.split_once(INTO_JSON) {
        let Some(slot) = doc.pointer_mut(outer) else { return false };
        let Some(mut value) = slot.as_str().and_then(embedded_json) else { return false };
        if !apply_one(&mut value, inner, tr) {
            return false;
        }
        *slot = Value::String(value.to_string());
        return true;
    }
    if let Some((ptr, word)) = id.split_once(WORD) {
        let Some(slot) = doc.pointer_mut(ptr) else { return false };
        let mut words: Vec<String> = slot.as_str().unwrap_or("").split(' ').map(str::to_string).collect();
        let Some(target) = word.parse::<usize>().ok().and_then(|i| words.get_mut(i)) else { return false };
        // The engine splits the line at spaces: no-break spaces keep the text one argument
        *target = tr.split_whitespace().collect::<Vec<_>>().join("\u{a0}");
        *slot = Value::String(words.join(" "));
        return true;
    }
    if let Some((list, first)) = id.strip_suffix("/parameters/0").and_then(|p| p.rsplit_once('/')) {
        if let (Some(cmds), Ok(first)) = (doc.pointer_mut(list).and_then(Value::as_array_mut), first.parse::<usize>()) {
            if matches!(cmds.get(first).and_then(command), Some((401 | 405, _))) {
                return apply_message(cmds, first, tr);
            }
        }
    }
    match doc.pointer_mut(id) {
        Some(slot) if slot.is_string() => {
            *slot = Value::String(tr.to_string());
            true
        }
        _ => false,
    }
}

/// Apply `slot id -> translated_string` back into the RPG Maker JSON document (or the code of a plugin) in-place.
pub fn apply_rpg_translations(doc: &mut Value, translations: &HashMap<String, String>) -> usize {
    if let Value::String(code) = doc {
        let patched = PluginCode::read(code, &mut PluginStrings::default()).and_then(|plugin| plugin.patched(translations));
        let Ok((patched, count)) = patched else { return 0 };
        *code = patched;
        return count;
    }
    translations
        .iter()
        .filter(|(id, tr)| !tr.trim().is_empty() && apply_one(doc, id, tr))
        .count()
}

// ---------------------------------------------------------------------------
// The files of a game
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RpgFileKind {
    /// `data/*.json`: database, maps, common events.
    Database,
    /// Any other JSON file with event command lists; nothing but those lists is text.
    EventLibrary,
    /// `js/plugins.js`.
    PluginParameters,
    /// `js/plugins/*.js`: the document is the code itself.
    PluginCode,
}

#[derive(Debug, Clone)]
pub struct RpgFile {
    pub path: PathBuf,
    /// Where the translated copy goes in the output folder: the bare name for a file of the data
    /// folder, else its path from the game folder (`scenario/Scenario.json`, `js/plugins.js`), below
    /// `_game_root` for a file of the game folder itself (it may share its name with a data file).
    pub output: String,
    pub kind: RpgFileKind,
}

impl RpgFile {
    /// The document and the text around it (`js/plugins.js` is a script with one array).
    pub fn read(&self) -> Result<(Value, String, String)> {
        let raw = std::fs::read_to_string(&self.path)?;
        let (mark, raw) = raw.split_at(if raw.starts_with('\u{feff}') { '\u{feff}'.len_utf8() } else { 0 });
        if self.kind == RpgFileKind::PluginCode {
            return Ok((Value::String(raw.to_string()), mark.to_string(), String::new()));
        }
        if self.kind != RpgFileKind::PluginParameters {
            return Ok((serde_json::from_str(raw)?, String::new(), String::new()));
        }
        static ARRAY: OnceLock<Regex> = OnceLock::new();
        let start = re(&ARRAY, r"\$plugins\s*=\s*\[").find(raw).ok_or_else(|| anyhow!("no $plugins array"))?.end() - 1;
        let mut stream = serde_json::Deserializer::from_str(&raw[start..]).into_iter::<Value>();
        let doc = stream.next().ok_or_else(|| anyhow!("no $plugins array"))??;
        let end = start + stream.byte_offset();
        Ok((doc, raw[..start].to_string(), raw[end..].to_string()))
    }

    /// The file's text again after translating its document.
    pub fn render(&self, doc: &Value, before: &str, after: &str) -> Result<String> {
        if self.kind == RpgFileKind::PluginCode {
            return Ok(format!("{before}{}{after}", doc.as_str().unwrap_or("")));
        }
        if self.kind != RpgFileKind::PluginParameters {
            return Ok(serde_json::to_string_pretty(doc)?);
        }
        let rows: Vec<String> = doc.as_array().into_iter().flatten().map(Value::to_string).collect();
        Ok(format!("{before}[\n{}\n]{after}", rows.join(",\n")))
    }
}

/// `(game folder, data folder)` of a project folder or of its data folder.
fn game_layout(root: &Path) -> (PathBuf, PathBuf) {
    for data in [root.join("data"), root.join("www").join("data")] {
        if data.is_dir() {
            return (root.to_path_buf(), data);
        }
    }
    let is_data = root.file_name().map(|n| n.eq_ignore_ascii_case("data")).unwrap_or(false);
    match root.parent().filter(|p| is_data && p.join("js").is_dir()) {
        Some(game) => (game.to_path_buf(), root.to_path_buf()),
        None => (root.to_path_buf(), root.to_path_buf()),
    }
}

/// Every file below `dir`, sorted, without [`SKIP_SCAN_DIRS`] and second copies of the data folder.
fn walk_files(dir: &Path, data_dir: &Path, out: &mut Vec<PathBuf>) {
    if dir != data_dir && dir.join("System.json").is_file() && dir.join("MapInfos.json").is_file() {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        match e.file_type() {
            Ok(t) if t.is_dir() => {
                let name = e.file_name().to_string_lossy().to_lowercase();
                if !SKIP_SCAN_DIRS.contains(&name.as_str()) {
                    walk_files(&e.path(), data_dir, out);
                }
            }
            Ok(t) if t.is_file() => out.push(e.path()),
            _ => {}
        }
    }
}

fn read_json(path: &Path) -> Option<Value> {
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(raw.strip_prefix('\u{feff}').unwrap_or(&raw)).ok()
}

/// The database and map files, whose event lists have no names.
fn is_engine_file(name: &str) -> bool {
    static MAP: OnceLock<Regex> = OnceLock::new();
    ENGINE_FILES.contains(&name) || re(&MAP, r"^Map\d+\.json$").is_match(name)
}

/// The names event command lists are kept under; `None` when the document holds no list.
fn library_names(val: &Value, path: &mut Vec<String>, names: &mut HashSet<String>) -> bool {
    match val {
        Value::Array(arr) if is_event_list(arr, true) => {
            names.extend(path.iter().cloned());
            true
        }
        Value::Array(arr) => arr.iter().fold(false, |found, item| library_names(item, path, names) || found),
        Value::Object(map) => map.iter().fold(false, |found, (k, v)| {
            path.push(k.clone());
            let here = library_names(v, path, names);
            path.pop();
            here || found
        }),
        _ => false,
    }
}

/// Every file of the game that can hold text the player sees, and the names in it that must stay:
/// the database and maps, every other JSON file whose content is event command lists (found by
/// structure, not by name), the plugin parameters and, with `plugin_code` (the setting
/// `gtool_translate_plugin_code`), the plugins whose code holds menu or UI words.
pub fn discover_rpg_files(root: &Path, plugin_code: bool) -> Result<(Vec<RpgFile>, RpgReferences)> {
    let (game_dir, data_dir) = game_layout(root);
    let mut refs = RpgReferences::default();
    let mut files: Vec<RpgFile> = discover_rpg_json_files(root)?
        .into_iter()
        .map(|path| {
            let output = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            // Troop names are for the editor; the battle event pages are text
            let kind = if output == "Troops.json" { RpgFileKind::EventLibrary } else { RpgFileKind::Database };
            RpgFile { path, output, kind }
        })
        .collect();

    let mut all = Vec::new();
    walk_files(&game_dir, &data_dir, &mut all);
    for path in &all {
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        refs.names.insert(name.split('.').next().unwrap_or("").to_string());
        let folders = path.strip_prefix(&game_dir).ok().and_then(Path::parent);
        refs.names.extend(folders.into_iter().flatten().map(|f| f.to_string_lossy().into_owned()));
        // the text of the data folder's files is in `files` already; a scenario file kept there
        // still names its event lists
        let in_data = path.parent() == Some(data_dir.as_path());
        if !name.to_lowercase().ends_with(".json") || (in_data && is_engine_file(&name)) {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(path) else { continue };
        if !["\"code\"", "\"indent\"", "\"parameters\""].iter().all(|k| raw.contains(k)) {
            continue;
        }
        let has_lists = read_json(path).map(|doc| {
            collect_command_words(&doc, &mut refs.command_words);
            library_names(&doc, &mut Vec::new(), &mut refs.scenarios)
        });
        if has_lists == Some(true) && !in_data {
            let mut output = path.strip_prefix(&game_dir).unwrap_or(path).to_string_lossy().replace('\\', "/");
            if !output.contains('/') {
                output = format!("{ROOT_OUTPUT}/{output}");
            }
            files.push(RpgFile { path: path.clone(), output, kind: RpgFileKind::EventLibrary });
        }
    }
    let js_dir = data_dir.parent().unwrap_or(&game_dir).join("js");
    let plugins = js_dir.join("plugins.js");
    let output_of = |path: &Path| path.strip_prefix(&game_dir).unwrap_or(path).to_string_lossy().replace('\\', "/");
    if plugins.is_file() {
        files.push(RpgFile { path: plugins.clone(), output: output_of(&plugins), kind: RpgFileKind::PluginParameters });
    }

    if let Some(system) = read_json(&data_dir.join("System.json")) {
        for list in ["switches", "variables"] {
            let names = system.get(list).and_then(Value::as_array).into_iter().flatten();
            refs.names.extend(names.filter_map(Value::as_str).map(|s| s.trim().to_string()));
        }
    }
    static TAG: OnceLock<Regex> = OnceLock::new();
    for path in all.iter().filter(|p| p.parent() == Some(data_dir.as_path())) {
        let named = ["CommonEvents.json", "MapInfos.json", "Troops.json"].iter().any(|n| path.ends_with(n));
        let doc = if path.extension().map(|e| e == "json").unwrap_or(false) { read_json(path) } else { None };
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if let Some(doc) = doc.as_ref().filter(|_| plugin_code && name != "Troops.json" && is_engine_file(&name)) {
            collect_command_words(doc, &mut refs.command_words);
        }
        for entry in doc.as_ref().and_then(Value::as_array).into_iter().flatten() {
            if let Some(name) = entry.get("name").and_then(Value::as_str).filter(|_| named) {
                refs.names.insert(name.trim().to_string());
            }
            // from the first tag to the last: `<Equip Slot: X>`, or X between `<Equip Slot>` and its end tag
            let note = entry.get("note").and_then(Value::as_str).unwrap_or("");
            if let Some(tags) = re(&TAG, r"(?s)<.*>").find(note) {
                refs.note_tags.push_str(tags.as_str());
                refs.note_tags.push('\n');
            }
        }
    }
    if plugin_code {
        let list = files.iter().find(|f| f.kind == RpgFileKind::PluginParameters).and_then(|f| f.read().ok());
        let enabled: Vec<String> = match &list {
            Some((list, _, _)) => list
                .as_array()
                .into_iter()
                .flatten()
                .filter(|p| p.get("status").and_then(Value::as_bool) == Some(true))
                .filter_map(|p| p.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).map(str::to_string))
                .collect(),
            None => std::fs::read_to_string(&plugins).map(|js| enabled_plugins(&js)).unwrap_or_default(),
        };
        let mut seen = HashSet::new();
        let mut sources = Vec::new();
        for name in enabled.iter().filter(|name| *name != FONT_PATCH_PLUGIN && seen.insert(name.as_str())) {
            let path = js_dir.join("plugins").join(format!("{name}.js"));
            let file = RpgFile { output: output_of(&path), path, kind: RpgFileKind::PluginCode };
            if !file.path.is_file() {
                continue;
            }
            // the code of every plugin first: a string one of them looks up stays in all of them
            match file.read().and_then(|(doc, _, _)| {
                PluginCode::read(doc.as_str().unwrap_or(""), &mut refs.plugin_strings)?;
                Ok(doc)
            }) {
                Ok(doc) => sources.push((file, doc)),
                Err(e) => tracing::warn!("{}: the plugin code could not be read: {e}", file.output),
            }
        }
        files.extend(sources.into_iter().filter(|(f, doc)| !extract_rpg_file_strings(f, doc, &refs).is_empty()).map(|(f, _)| f));
    }
    Ok((files, refs))
}

/// Discover translatable RPG Maker `data/*.json` files in a project or data folder.
pub fn discover_rpg_json_files(root: &Path) -> Result<Vec<PathBuf>> {
    let (_, data_dir) = game_layout(root);
    let mut files = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&data_dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("json") {
                let name = e.file_name().to_string_lossy().to_string();
                if name != "MapInfos.json" && name != "Animations.json" && name != "Tilesets.json" {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extracts_and_applies_rpgmaker_event_dialogue_and_names() {
        let mut doc = json!({
            "displayName": "王都",
            "events": [
                null,
                {
                    "id": 1,
                    "pages": [{
                        "list": [
                            { "code": 401, "indent": 0, "parameters": ["こんにちは、勇者様！"] },
                            { "code": 102, "indent": 0, "parameters": [["はい", "いいえ"], 1] },
                            { "code": 101, "indent": 0, "parameters": ["Actor1", 0, 0, 2] }
                        ]
                    }]
                }
            ]
        });
        let slots = extract_rpg_strings(&doc);
        assert_eq!(slots.len(), 4);
        let mut map = HashMap::new();
        map.insert("/displayName".into(), "Royal Capital".into());
        map.insert(
            "/events/1/pages/0/list/0/parameters/0".into(),
            "Hello, Hero!".into(),
        );
        map.insert(
            "/events/1/pages/0/list/1/parameters/0/0".into(),
            "Yes".into(),
        );
        map.insert(
            "/events/1/pages/0/list/1/parameters/0/1".into(),
            "No".into(),
        );
        let n = apply_rpg_translations(&mut doc, &map);
        assert_eq!(n, 4);
        assert_eq!(doc["displayName"], "Royal Capital");
        assert_eq!(
            doc["events"][1]["pages"][0]["list"][0]["parameters"][0],
            "Hello, Hero!"
        );
        assert_eq!(
            doc["events"][1]["pages"][0]["list"][1]["parameters"][0][0],
            "Yes"
        );
    }

    #[test]
    fn extracts_system_terms_and_actor_change_commands_and_validates_control_codes() {
        let mut system = json!({
            "gameTitle": "異世界の冒険",
            "currencyUnit": "ゴールド",
            "terms": {
                "basic": ["レベル", "Lv", "HP", "攻撃力"],
                "commands": ["戦う", null, "逃げる"],
                "messages": {
                    "actionFailure": "%1には効かなかった！",
                    "victory": "\\N[1]たちの勝利！"
                }
            }
        });
        let slots = extract_rpg_strings(&system);
        assert_eq!(slots.len(), 8);
        assert!(slots.iter().any(|s| s.id == "/gameTitle" && s.original == "異世界の冒険"));
        assert!(slots.iter().any(|s| s.id == "/terms/basic/0" && s.original == "レベル"));
        assert!(slots.iter().any(|s| s.id == "/terms/messages/victory"));

        let mut map = HashMap::new();
        map.insert("/gameTitle".into(), "Isekai Adventure".into());
        map.insert("/terms/messages/victory".into(), "\\N[1]'s party is victorious!".into());
        assert_eq!(apply_rpg_translations(&mut system, &map), 2);
        assert_eq!(system["gameTitle"], "Isekai Adventure");

        // Control code validation catches dropped \N[1] or %1
        assert!(missing_rpg_control_codes("\\N[1]と\\C[2]%1\\C[0]", "\\N[1] and \\C[2]%1\\C[0]").is_empty());
        assert_eq!(
            missing_rpg_control_codes("\\N[1]が%1を倒した！", "Hero defeated the slime!"),
            vec!["\\N[1]", "%1"]
        );

        // Event codes 320/324/325 (Change Name / Nickname / Profile)
        let event_doc = json!({
            "list": [
                { "code": 320, "indent": 0, "parameters": [1, "アルス"] },
                { "code": 324, "indent": 0, "parameters": [1, "光の剣士"] },
                { "code": 325, "indent": 0, "parameters": [1, "王都出身の少年"] }
            ]
        });
        let ev_slots = extract_rpg_strings(&event_doc);
        assert_eq!(ev_slots.len(), 3);
        assert_eq!(ev_slots[0].id, "/list/0/parameters/1");
        assert_eq!(ev_slots[1].id, "/list/1/parameters/1");
        assert_eq!(ev_slots[2].id, "/list/2/parameters/1");
    }

    #[test]
    fn discovers_rpgmaker_mv_and_mz_data_layouts_excluding_non_text_files() {
        let tmp = tempfile::tempdir().unwrap();
        let mv_data = tmp.path().join("www").join("data");
        std::fs::create_dir_all(&mv_data).unwrap();
        for f in ["Actors.json", "Map001.json", "MapInfos.json", "Animations.json", "Tilesets.json"] {
            std::fs::write(mv_data.join(f), "{}").unwrap();
        }
        let discovered = discover_rpg_json_files(tmp.path()).unwrap();
        let names: Vec<String> = discovered
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["Actors.json", "Map001.json"]);
    }

    fn cmd(code: i64, parameters: Value) -> Value {
        json!({ "code": code, "indent": 0, "parameters": parameters })
    }

    fn write_json(path: PathBuf, doc: &Value) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, doc.to_string()).unwrap();
    }

    fn text_of(slots: &[RpgStringSlot]) -> Vec<&str> {
        slots.iter().map(|s| s.original.as_str()).collect()
    }

    /// The same fixture idea as `tests/test_rpgmaker_all_text.py`: dialogue outside `data/`, battle
    /// events, plugin text, next to ids, scripts, files and comments that must stay.
    fn full_game(root: &Path) -> Value {
        let lines = json!(["一行目", "二行目"]).to_string();
        let args = json!({
            "id": "序章_02", "text": "号外だ", "file": "扉。", "other": "序章_02", "extra": "本当に行くの？",
            "struct": json!({ "image": "扉。", "lines": lines }).to_string(),
        });
        let scenario = json!({
            "序章_01": [
                cmd(108, json!(["コメント。訳さない！"])), cmd(355, json!(["$gameMessage.add('スクリプト。');"])),
                cmd(357, json!(["Talk", "play", "再生", args])), cmd(657, json!(["本文 = 号外だ。"])),
                cmd(101, json!(["", 0, 0, 2, "村長"])), cmd(401, json!(["おはよう。"])), cmd(401, json!(["いい天気だね。"])),
                cmd(401, json!(["行こう。"])), cmd(101, json!(["", 0, 0, 2, "\\N[74]A"])), cmd(401, json!(["……"])),
                cmd(102, json!([["見る", "見ない"], 1])), cmd(402, json!([0, "見る"])), cmd(0, json!([])),
            ],
            "序章_02": [
                cmd(356, json!(["D_TEXT 新しい朝 24"])), cmd(356, json!(["PlaySe 鐘の音"])),
                cmd(325, json!([1, "王都の少年。"])), cmd(0, json!([])),
            ],
        });
        write_json(root.join("scenario/Scenario.json"), &scenario);
        write_json(root.join("data/System.json"), &json!({
            "gameTitle": "勇者", "equipTypes": ["", "武器", "盾", "兜"], "skillTypes": ["", "魔法"],
            "switches": ["", "扉を開けた？"], "titleBgm": { "name": "夜明け", "pan": 0, "pitch": 100, "volume": 90 },
        }));
        write_json(root.join("data/Weapons.json"),
            &json!([null, { "name": "木の剣", "description": "軽い剣。", "note": "<Equip Slot: 盾>" }]));
        write_json(root.join("data/Classes.json"),
            &json!([null, { "name": "", "note": "<Equip Slot>\n盾\n兜\n</Equip Slot>\n武器は自由。" }]));
        write_json(root.join("data/Enemies.json"), &json!([null, { "name": "スライム", "battlerName": "粘体" }]));
        write_json(root.join("data/Troops.json"),
            &json!([null, { "name": "スライム*2", "pages": [{ "list": [cmd(401, json!(["ぷるぷる。"])), cmd(0, json!([]))] }] }]));
        write_json(root.join("save/file1.json"), &json!([cmd(401, json!(["セーブの文章。"]))]));
        write_json(root.join("translated_data/old.json"), &json!([cmd(401, json!(["古い文章。"]))]));
        write_json(root.join("img/sheet.json"), &json!({ "frames": { "剣.png": {} }, "code": 1, "indent": 0, "parameters": [] }));
        write_json(root.join("js/rmmz_core.json"), &json!({}));
        let plugins = json!([
            { "name": "Menu", "status": true, "description": "メニュー。", "parameters": {
                "Help Text": "持ち物を見る", "Title Image": "題字。", "actor1": "ロザリー", "Help Message": "序章_01",
                "Open Script": "$gameMessage.add('こんにちは。')", "Popup": "扉を開けた？", "Label": "よろしいですか？" } },
            { "name": "Off", "status": false, "description": "", "parameters": { "Help Text": "使わない" } },
        ]);
        std::fs::write(root.join("js/plugins.js"),
            format!("// Generated by RPG Maker.\nvar $plugins =\n{};\n", serde_json::to_string_pretty(&plugins).unwrap())).unwrap();
        scenario
    }

    #[test]
    fn finds_text_outside_the_data_folder_and_leaves_lookup_names_alone() {
        let tmp = tempfile::tempdir().unwrap();
        let original = full_game(tmp.path());
        let (files, refs) = discover_rpg_files(tmp.path(), true).unwrap();
        let outputs: Vec<&str> = files.iter().map(|f| f.output.as_str()).collect();
        assert_eq!(outputs, vec!["Classes.json", "Enemies.json", "System.json", "Troops.json", "Weapons.json",
            "scenario/Scenario.json", "js/plugins.js"]);
        // the data folder itself may be the picked folder
        assert_eq!(discover_rpg_files(&tmp.path().join("data"), true).unwrap().0.len(), files.len());

        let found = |output: &str| {
            let file = files.iter().find(|f| f.output == output).unwrap();
            let (doc, before, after) = file.read().unwrap();
            let slots = extract_rpg_file_strings(file, &doc, &refs);
            (file, doc, before, after, slots)
        };
        assert_eq!(text_of(&found("Enemies.json").4), vec!["スライム"]);
        assert_eq!(text_of(&found("Troops.json").4), vec!["ぷるぷる。"]);
        assert_eq!(text_of(&found("Weapons.json").4), vec!["軽い剣。", "木の剣"]);
        // no BGM file name, no switch, and note tags use 盾 (inline) and 兜 (between two tags)
        assert_eq!(text_of(&found("System.json").4), vec!["武器", "勇者", "魔法"]);

        let (file, mut doc, before, after, slots) = found("scenario/Scenario.json");
        assert_eq!(text_of(&slots), vec!["本当に行くの？", "一行目", "二行目", "号外だ", "村長",
            "おはよう。\nいい天気だね。\n行こう。", "見る", "見ない", "新しい朝", "王都の少年。"]);
        let translated: HashMap<String, String> =
            slots.iter().map(|s| (s.id.clone(), format!("EN {}", s.original.replace('\n', " ")))).collect();
        assert_eq!(apply_rpg_translations(&mut doc, &translated), slots.len());
        let doc: Value = serde_json::from_str(&file.render(&doc, &before, &after).unwrap()).unwrap();
        let (list, source) = (&doc["序章_01"], &original["序章_01"]);
        for i in [0, 1, 3, 8, 9, 11, 12] {
            assert_eq!(list[i], source[i]);
        }
        let args = &list[2]["parameters"][3];
        assert_eq!(args["id"], "序章_02");
        assert_eq!(args["other"], "序章_02");
        assert_eq!(args["file"], "扉。");
        assert_eq!(args["text"], "EN 号外だ");
        let inner: Value = serde_json::from_str(args["struct"].as_str().unwrap()).unwrap();
        assert_eq!(inner["image"], "扉。");
        assert_eq!(serde_json::from_str::<Value>(inner["lines"].as_str().unwrap()).unwrap(), json!(["EN 一行目", "EN 二行目"]));
        let box_lines: Vec<&str> = (5..8).map(|i| list[i]["parameters"][0].as_str().unwrap()).collect();
        assert_eq!(box_lines.join(" "), "EN おはよう。 いい天気だね。 行こう。");
        assert!(box_lines.iter().all(|l| !l.is_empty()));
        assert_eq!(doc["序章_02"][0]["parameters"][0], "D_TEXT EN\u{a0}新しい朝 24");
        assert_eq!(doc["序章_02"][1], original["序章_02"][1]);

        let (file, mut doc, before, after, slots) = found("js/plugins.js");
        assert_eq!(text_of(&slots), vec!["持ち物を見る", "よろしいですか？"]);
        let translated = slots.iter().map(|s| (s.id.clone(), "Shown \"text\"".to_string())).collect();
        assert_eq!(apply_rpg_translations(&mut doc, &translated), 2);
        let js = file.render(&doc, &before, &after).unwrap();
        assert!(js.starts_with("// Generated by RPG Maker.\nvar $plugins =\n[\n{") && js.ends_with("}\n];\n"));
        std::fs::write(&file.path, &js).unwrap();
        let (again, _, _) = file.read().unwrap();
        assert_eq!(again[0]["parameters"]["Help Text"], "Shown \"text\"");
        assert_eq!(again[0]["parameters"]["actor1"], "ロザリー");
        assert_eq!(again[1]["parameters"]["Help Text"], "使わない");
    }

    /// `tests/test_rpgmaker_plugin_code.py` checks the same game rules in Python.
    #[test]
    fn menu_words_in_plugin_code_are_text_and_the_setting_turns_them_off() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        full_game(root);
        write_json(root.join("data/CommonEvents.json"),
            &json!([null, { "name": "", "list": [cmd(356, json!(["ShowPicture 見張り台"])), cmd(0, json!([]))] }]));
        let status = |name: &str, on: bool| json!({ "name": name, "status": on, "description": "", "parameters": {} });
        let plugins = json!([status("Vocab", true), status("sub/Other", true), status("Broken", true),
            status("Missing", true), status("Off", false)]);
        std::fs::write(root.join("js/plugins.js"), format!("var $plugins =\n{plugins};\n")).unwrap();
        let vocab = concat!(
            "\u{feff}// メニューの言葉。\r\nTextManager.save = 'セーブ';\r\n",
            "TextManager.count = function(n) { return `残り${n}個`; };\r\nconst FACES = { '笑': 1 };\r\n",
            "var pages = [{ title: '扉を開けた？', symbol: 'door' }, { title: \"序章_01\" }];\r\n",
            "if (mode === '戦闘') { this.drawText('戦闘', 0, 0); }\r\n",
            "Window_Bar.prototype.name = function() { return '見張り台'; };\r\n",
            "Window_Baz.prototype.name = function() { return '見張り'; };\r\n",
        );
        std::fs::create_dir_all(root.join("js/plugins/sub")).unwrap();
        for (name, code) in [
            ("Vocab", vocab),
            ("sub/Other", "Scene.prototype.helpText = function() { return '説明です'; };\nif (x == '見張り') {}\n"),
            ("Broken", "TextManager.a = 'あ;\n"),
            ("Off", vocab),
            ("Unlisted", vocab),
        ] {
            std::fs::write(root.join(format!("js/plugins/{name}.js")), code).unwrap();
        }

        let (off, _) = discover_rpg_files(root, false).unwrap();
        let (files, refs) = discover_rpg_files(root, true).unwrap();
        let outputs = |files: &[RpgFile]| files.iter().map(|f| f.output.clone()).collect::<Vec<_>>();
        let (first, code) = files.split_at(off.len());
        assert_eq!(outputs(first), outputs(&off));
        assert_eq!(outputs(code), ["js/plugins/Vocab.js", "js/plugins/sub/Other.js"]);

        let (mut doc, before, after) = code[0].read().unwrap();
        assert_eq!(code[0].render(&doc, &before, &after).unwrap(), vocab);
        let slots = extract_rpg_file_strings(&code[0], &doc, &refs);
        let found: Vec<(&str, &str)> = slots.iter().map(|s| (s.id.as_str(), s.original.as_str())).collect();
        assert_eq!(found, [("L2_1", "セーブ"), ("L3_1", "残り%1個"), ("L5_1", "扉を開けた？")]);
        let translated = slots.iter().map(|s| (s.id.clone(), format!("It's {}", s.original))).collect();
        assert_eq!(apply_rpg_translations(&mut doc, &translated), 3);
        let expected = vocab
            .replace("'セーブ'", "'It\\'s セーブ'")
            .replace("`残り", "`It's 残り")
            .replace("'扉を開けた？'", "'It\\'s 扉を開けた？'");
        assert_eq!(code[0].render(&doc, &before, &after).unwrap(), expected);
    }

    #[test]
    fn a_scenario_file_in_the_data_folder_protects_its_names_and_root_files_keep_their_own_output() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let list = |text: &str| json!([cmd(401, json!([text])), cmd(0, json!([]))]);
        write_json(root.join("data/System.json"), &json!({ "gameTitle": "勇者" }));
        write_json(root.join("data/Scenario.json"), &json!({ "外伝_01": list("昔の話。") }));
        write_json(root.join("data/Troops.json"), &json!([null, { "name": "", "pages": [{ "list": list("ぷるぷる。") }] }]));
        write_json(root.join("Troops.json"), &json!([list("根の敵。")]));
        let plugins = json!([{ "name": "Menu", "status": true, "parameters": {
            "Help Message": "外伝_01", "Title:str": "設定" } }]);
        std::fs::create_dir_all(root.join("js")).unwrap();
        std::fs::write(root.join("js/plugins.js"), format!("var $plugins =\n{plugins};\n")).unwrap();

        let (files, refs) = discover_rpg_files(root, true).unwrap();
        let found: Vec<(&str, Vec<String>)> = files
            .iter()
            .map(|f| {
                let slots = extract_rpg_file_strings(f, &f.read().unwrap().0, &refs);
                (f.output.as_str(), slots.into_iter().map(|s| s.original).collect())
            })
            .collect();
        let texts = |t: &str| vec![t.to_string()];
        assert_eq!(found, vec![
            ("Scenario.json", texts("昔の話。")), ("System.json", texts("勇者")), ("Troops.json", texts("ぷるぷる。")),
            ("_game_root/Troops.json", texts("根の敵。")), ("js/plugins.js", texts("設定")),
        ]);
    }

    #[test]
    fn display_text_rule_matches_pyside6() {
        let refs = RpgReferences::default();
        for (name, text, expected) in [
            ("text", "号外だ", true), ("messageText", "号外だ", true), ("ヘルプ文章", "号外だ", true),
            ("displayName", "村長", true), ("popup", "鍵を手に入れた！", true), ("popup", "\\C[2]鍵\\C[0]", true),
            ("text", "OK", false), ("text", "120", false), ("text", "タイトル画面.png", false),
            ("text", "img/pictures/題字", false), ("text", "$gameVariables.value(3) + '個'", false),
            ("textColor", "赤。", false), ("textFile", "扉。", false), ("eventId", "号外だ！", false),
            ("画像ファイル", "扉。", false), ("テキスト色", "赤。", false), ("actor1", "ロザリー", false),
            // the type VisuStella MZ plugins add to a name
            ("Text:str", "はじめる", true), ("Title:str", "設定", true), ("Help:json", "持ち物", true),
            ("Text:arraystr", "はじめる", true), ("ヘルプ:str", "持ち物", true),
            ("Filename:str", "扉。", false), ("Text:func", "号外だ！", false), ("Text:eval", "号外だ！", false),
            ("Text:arrayeval", "号外だ！", false), ("Name:str", "ロザリー", false),
        ] {
            assert_eq!(is_display_text(name, text, &refs), expected, "{name}: {text}");
        }
        assert_eq!(name_words("MEVolume help_Text2"), vec!["me", "volume", "help", "text"]);
    }
}
