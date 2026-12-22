//! Menu and UI words written in the code of an RPG Maker MV/MZ game's own plugins (`js/plugins/*.js`),
//! the same rules as PySide6 `rpgmaker_handler` (`PluginCode`, `_is_ui_literal`).
//!
//! Some plugins keep their words in code: `TextManager.save = 'セーブ'`, `title: '回想'`,
//! `this.drawText('体験版', ...)`. The files are split into tokens (never run), and a string literal is
//! only taken when the code around it says it is text for the player. Strings the code compares, looks
//! up, logs or names files with stay as they are.

use crate::rpgmaker::{is_cjk, is_file_or_script, is_sentence, name_words, param_kind, ParamKind, RpgReferences, RpgStringSlot};
use anyhow::{anyhow, bail, Result};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

fn re(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).unwrap())
}

// ---------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Id,
    Num,
    Str,
    Template,
    Regex,
    Op,
}

#[derive(Debug, Clone)]
struct Token {
    kind: Kind,
    text: String,
    start: usize,
    end: usize,
    /// Of a string; of a template with %1, %2 ... for its `${...}` (`None` when it has a % of its own).
    value: Option<String>,
    /// The `${...}` of a template, as written.
    holes: Vec<String>,
    /// Index of the bracket this token is in, -1 for none.
    outer: isize,
    /// Of a bracket: the other one.
    pair: isize,
}

const KEYWORDS: &[&str] = &[
    "return", "case", "throw", "typeof", "in", "of", "else", "do", "new", "delete", "void", "instanceof", "await",
    "yield", "if", "while", "for", "with", "switch", "function", "var", "let", "const", "default", "extends",
];
const COMPARE: &[&str] = &["==", "===", "!=", "!=="];
const ASSIGN: &[&str] = &["=", "+=", "||=", "??=", "&&="];
const LOGIC: &[&str] = &["?", "&&", "||", "??"];
/// Longest first.
const OPERATORS: &[&str] = &[
    ">>>=", "...", "===", "!==", "??=", "||=", "&&=", "<<=", ">>=", "**=", "=>", "==", "!=", "??", "||", "&&",
    "?.", "<=", ">=", "++", "--", "-=", "+=", "*=", "/=", "%=", "&=", "|=", "^=",
];

/// Calls that hand a string on: `String('x')`, `'%1個'.format(n)`, `'x'.concat(y)`
const PASS_CALLS: &[&str] = &[
    "String", "format", "concat", "replace", "replaceAll", "trim", "toString", "padStart", "padEnd", "repeat",
];
/// Calls that look something up by the string
const LOOKUP_CALLS: &[&str] = &[
    "indexOf", "lastIndexOf", "includes", "contains", "startsWith", "endsWith", "match", "matchAll", "test", "search",
    "split", "RegExp", "localeCompare", "getItem", "setItem", "removeItem", "require", "parameters", "registerCommand",
    "has", "get", "equals",
];
const LIST_LOOKUPS: &[&str] = &["indexOf", "lastIndexOf", "includes", "contains"];
/// Calls that write to the developer console
const LOG_CALLS: &[&str] = &["log", "warn", "error", "info", "debug", "trace", "assert"];
/// `drawText`, `setHelpText`, `showMessage`, `addTextLine`: something is done with a text word
const DRAW_VERBS: &[&str] = &[
    "draw", "show", "set", "add", "push", "display", "write", "render", "put", "print", "open", "say", "measure",
];
const DRAW_WORDS: &[&str] = &[
    "text", "message", "msg", "title", "caption", "label", "help", "hint", "tooltip", "notice", "toast", "popup",
    "dialog", "dialogue",
];
const DRAW_CALLS: &[&str] = &["alert", "confirm", "textWidth", "textSizeEx"];
/// `playBgm({name: 'x'})`, `new Sprite_Picture({title: 'x'})`: what such a call gets names a sound or a picture
const MEDIA_WORDS: &[&str] = &[
    "bgm", "bgs", "me", "se", "sound", "audio", "bitmap", "picture", "image", "img", "movie", "video", "sprite",
    "animation", "file",
];
/// The objects that hold a game's vocabulary
const VOCAB: &[&str] = &[
    "textmanager", "vocab", "vocabs", "vocabulary", "terms", "i18n", "l10n", "locale", "locales", "translations",
];
/// A table of files, sounds or keys: nothing in its rows is text
const FILE_WORDS: &[&str] = &[
    "file", "files", "filename", "image", "images", "img", "picture", "pictures", "pic", "pics", "icon", "icons",
    "sprite", "sprites", "sound", "sounds", "se", "bgm", "bgs", "me", "audio", "music", "movie", "movies", "video",
    "path", "paths", "folder", "folders", "dir", "key", "keys", "tag", "tags", "switch", "switches", "variable",
    "variables", "command", "commands", "regex", "pattern", "patterns", "font", "fonts", "color", "colors", "motion",
    "motions", "animation", "animations",
];
/// Values under these names are data, also in a vocabulary: a font family, the parameters of an event command
const DATA_WORDS: &[&str] = &["face", "family", "parameters"];
/// Five of them in one string: a list of characters
const CLOSING: &[char] = &[')', ']', '}', '）', '］', '｝', '〕', '〉', '》', '」', '』', '】'];

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '$' | '#')
}

fn char_at(code: &str, pos: usize) -> Option<char> {
    code.get(pos..)?.chars().next()
}

/// The end of a `\uXXXX` or `\u{X}` escape at `pos`.
fn unicode_escape(code: &str, pos: usize) -> Option<usize> {
    let rest = code.get(pos..)?.strip_prefix("\\u")?;
    if let Some(inner) = rest.strip_prefix('{') {
        let digits = inner.bytes().take_while(u8::is_ascii_hexdigit).count();
        return (digits > 0 && inner[digits..].starts_with('}')).then_some(pos + 4 + digits);
    }
    (rest.bytes().take(4).filter(u8::is_ascii_hexdigit).count() == 4).then_some(pos + 6)
}

fn unescape(raw: &str) -> String {
    static ESCAPE: OnceLock<Regex> = OnceLock::new();
    let escapes = re(&ESCAPE, r"(?s)\\(u\{[0-9A-Fa-f]+\}|u[0-9A-Fa-f]{4}|x[0-9A-Fa-f]{2}|\r\n|.)");
    let mut units: Vec<u16> = Vec::with_capacity(raw.len()); // two \uXXXX may be one character
    let mut at = 0;
    for m in escapes.captures_iter(raw) {
        let whole = m.get(0).unwrap();
        units.extend(raw[at..whole.start()].encode_utf16());
        at = whole.end();
        let escape = &m[1];
        let hex = escape.strip_prefix(['u', 'x']).filter(|h| !h.is_empty()).map(|h| h.trim_matches(['{', '}']));
        match (escape, hex) {
            (_, Some(hex)) => match u32::from_str_radix(hex, 16) {
                Ok(n) if n <= 0xFFFF => units.push(n as u16),
                Ok(n) if n <= 0x10FFFF => units.extend(char::from_u32(n).unwrap_or('\u{fffd}').encode_utf16(&mut [0; 2]).iter()),
                _ => units.extend(whole.as_str().encode_utf16()),
            },
            ("n", _) => units.push(10),
            ("t", _) => units.push(9),
            ("r", _) => units.push(13),
            ("b", _) => units.push(8),
            ("f", _) => units.push(12),
            ("v", _) => units.push(11),
            ("0", _) => units.push(0),
            ("\n" | "\r" | "\r\n" | "\u{2028}" | "\u{2029}", _) => {}
            (other, _) => units.extend(other.encode_utf16()),
        }
    }
    units.extend(raw[at..].encode_utf16());
    String::from_utf16_lossy(&units)
}

/// `text` as the inside of a string literal with these quotes.
fn escape(text: &str, quote: char) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote || (quote == '`' && c == '$') => {
                out.push('\\');
                out.push(c);
            }
            c if c < ' ' || matches!(c, '\u{2028}' | '\u{2029}') => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// The end of a `'...'` or `"..."` literal at `start`.
fn string_end(code: &str, start: usize) -> Option<usize> {
    let quote = char_at(code, start)?;
    let mut chars = code[start + 1..].char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => {
                if let Some((_, '\r')) = chars.next() {
                    chars.next_if(|&(_, n)| n == '\n');
                }
            }
            '\r' | '\n' => return None,
            c if c == quote => return Some(start + 1 + i + 1),
            _ => {}
        }
    }
    None
}

/// The template literal at `start`. Its `${...}` become %1, %2 ... in the value.
fn template(code: &str, start: usize) -> Result<Token> {
    let (mut pos, mut piece) = (start + 1, start + 1);
    let mut pieces: Vec<String> = Vec::new();
    let mut holes: Vec<String> = Vec::new();
    while let Some(c) = char_at(code, pos) {
        if c == '\\' {
            pos += 1 + char_at(code, pos + 1).map(char::len_utf8).unwrap_or(1);
        } else if c == '`' {
            pieces.push(unescape(&code[piece..pos].replace("\r\n", "\n")));
            // its own % would be taken for a place holder
            let value = if !holes.is_empty() && pieces.iter().any(|p| p.contains('%')) {
                None
            } else {
                let mut value = String::new();
                for (i, p) in pieces.iter().enumerate() {
                    if i > 0 {
                        value.push_str(&format!("%{i}"));
                    }
                    value.push_str(p);
                }
                Some(value)
            };
            let text = code[start..pos + 1].to_string();
            return Ok(Token { kind: Kind::Template, text, start, end: pos + 1, value, holes, outer: -1, pair: -1 });
        } else if code[pos..].starts_with("${") {
            pieces.push(unescape(&code[piece..pos].replace("\r\n", "\n")));
            let (_, end) = tokenize(code, pos + 2, true)?;
            holes.push(code[pos..end].to_string());
            pos = end;
            piece = end;
        } else {
            pos += c.len_utf8();
        }
    }
    bail!("a template literal does not end")
}

fn regex_may_start(tokens: &[Token]) -> bool {
    let Some(last) = tokens.last() else { return true };
    match last.kind {
        Kind::Op if last.text == ")" => {
            // if (x) /re/.test(y)
            last.pair > 0 && matches!(tokens[last.pair as usize - 1].text.as_str(), "if" | "while" | "for" | "with")
        }
        Kind::Op => !matches!(last.text.as_str(), "]" | "++" | "--"),
        Kind::Id => KEYWORDS.contains(&last.text.as_str()),
        _ => false,
    }
}

/// The next token's kind and end at `pos`; `None` for white space and comments (with their end).
fn next_token(code: &str, pos: usize, tokens: &[Token]) -> Result<(Option<Kind>, usize)> {
    static REGEX: OnceLock<Regex> = OnceLock::new();
    let rest = &code[pos..];
    let c = rest.chars().next().unwrap_or(' ');
    let while_len = |ok: &dyn Fn(char) -> bool| rest.find(|c: char| !ok(c)).unwrap_or(rest.len());
    if c.is_whitespace() || c == '\u{feff}' {
        return Ok((None, pos + while_len(&|c| c.is_whitespace() || c == '\u{feff}')));
    }
    if c == '/' && regex_may_start(tokens) {
        let pattern = re(&REGEX, r"^/(?:[^\\/\[\r\n*]|\\[^\r\n]|\[(?:[^\]\\\r\n]|\\[^\r\n])*\])(?:[^\\/\[\r\n]|\\[^\r\n]|\[(?:[^\]\\\r\n]|\\[^\r\n])*\])*/\w*");
        if let Some(m) = pattern.find(rest) {
            return Ok((Some(Kind::Regex), pos + m.end()));
        }
    }
    if rest.starts_with("//") {
        return Ok((None, pos + while_len(&|c| !matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}'))));
    }
    if rest.starts_with("/*") {
        if let Some(end) = rest[2..].find("*/") {
            return Ok((None, pos + 2 + end + 2));
        }
    }
    let second_digit = rest.as_bytes().get(1).map(u8::is_ascii_digit).unwrap_or(false);
    if c.is_ascii_digit() || (c == '.' && second_digit) {
        let mut end = 1;
        let bytes = rest.as_bytes();
        while let Some(d) = char_at(rest, end) {
            let exponent = matches!(bytes[end - 1], b'e' | b'E') && matches!(d, '+' | '-');
            if !(d.is_alphanumeric() || matches!(d, '_' | '.') || exponent) {
                break;
            }
            end += d.len_utf8();
        }
        return Ok((Some(Kind::Num), pos + end));
    }
    if is_word(c) || unicode_escape(code, pos).is_some() {
        let mut end = pos;
        loop {
            if let Some(next) = unicode_escape(code, end) {
                end = next;
            } else if let Some(c) = char_at(code, end).filter(|&c| is_word(c)) {
                end += c.len_utf8();
            } else {
                return Ok((Some(Kind::Id), end));
            }
        }
    }
    if matches!(c, '\'' | '"') {
        let end = string_end(code, pos).ok_or_else(|| anyhow!("a string does not end at {pos}"))?;
        return Ok((Some(Kind::Str), end));
    }
    // `a?.5:b` is no optional chain
    let third_digit = rest.as_bytes().get(2).map(u8::is_ascii_digit).unwrap_or(false);
    if let Some(op) = OPERATORS.iter().find(|op| rest.starts_with(**op) && !(**op == "?." && third_digit)) {
        return Ok((Some(Kind::Op), pos + op.len()));
    }
    if "-+*/%&|^~!<>=?:;,.@()[]{}".contains(c) {
        return Ok((Some(Kind::Op), pos + 1));
    }
    bail!("unexpected {c:?} at {pos}")
}

/// `(tokens, end)` of JavaScript code; `nested`: up to the `}` that ends a template's `${`.
fn tokenize(code: &str, mut pos: usize, nested: bool) -> Result<(Vec<Token>, usize)> {
    let mut tokens: Vec<Token> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    while pos < code.len() {
        let mut token = if code[pos..].starts_with('`') {
            template(code, pos)?
        } else {
            let (kind, end) = next_token(code, pos, &tokens)?;
            let Some(kind) = kind else {
                pos = end;
                continue;
            };
            let text = code[pos..end].to_string();
            let value = (kind == Kind::Str).then(|| unescape(&text[1..text.len() - 1]));
            Token { kind, text, start: pos, end, value, holes: Vec::new(), outer: -1, pair: -1 }
        };
        token.outer = stack.last().map(|&o| o as isize).unwrap_or(-1);
        pos = token.end;
        if token.kind == Kind::Op {
            match token.text.as_str() {
                ")" | "]" | "}" => {
                    let Some(open) = stack.pop() else {
                        if nested && token.text == "}" {
                            return Ok((tokens, token.end));
                        }
                        bail!("unexpected {} at {}", token.text, token.start);
                    };
                    if !matches!((tokens[open].text.as_str(), token.text.as_str()), ("(", ")") | ("[", "]") | ("{", "}")) {
                        bail!("unexpected {} at {}", token.text, token.start);
                    }
                    token.pair = open as isize;
                    token.outer = tokens[open].outer;
                    tokens[open].pair = tokens.len() as isize;
                }
                "(" | "[" | "{" => stack.push(tokens.len()),
                _ => {}
            }
        }
        tokens.push(token);
    }
    if !stack.is_empty() || nested {
        bail!("a bracket is not closed");
    }
    Ok((tokens, pos))
}

// ---------------------------------------------------------------------------
// How the code uses a literal
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UseKind {
    /// Compared, a key, searched for.
    Lookup,
    Log,
    /// An argument of a call nothing is known about.
    Call,
    /// An argument of a call for a sound or a picture.
    Media,
    /// An argument of `drawText` and the like.
    Draw,
    /// The value of a variable, a property or a function: `names`, innermost first, `owners` the
    /// objects they belong to.
    Named,
    Other,
}

struct Use<'a> {
    t: &'a [Token],
    names: Vec<String>,
    owners: Vec<String>,
    /// In a list next to numbers (a data table).
    row: bool,
    /// More than once in that list.
    twice: bool,
    in_list: bool,
}

/// What a call does with its argument.
enum CallKind {
    Pass,
    Is(UseKind),
}

impl<'a> Use<'a> {
    fn of(tokens: &'a [Token], index: usize) -> (UseKind, Use<'a>) {
        let mut found = Use { t: tokens, names: Vec::new(), owners: Vec::new(), row: false, twice: false, in_list: false };
        let kind = found.read(index as isize);
        (kind, found)
    }

    fn at(&self, i: isize) -> Option<&'a Token> {
        usize::try_from(i).ok().and_then(|i| self.t.get(i))
    }

    /// The operator or word at `i`; "" for a literal or past the ends.
    fn text(&self, i: isize) -> &'a str {
        self.at(i).filter(|t| matches!(t.kind, Kind::Op | Kind::Id)).map(|t| t.text.as_str()).unwrap_or("")
    }

    fn is_name(&self, i: isize) -> bool {
        self.at(i).is_some_and(|t| t.kind == Kind::Id && !KEYWORDS.contains(&t.text.as_str()))
    }

    /// `(parts, index of the first token)` of the member path that ends at `end`: `a.b('c')['d']`.
    fn path(&self, end: isize) -> (Vec<String>, isize) {
        let mut parts: Vec<String> = Vec::new();
        let mut i = end;
        let first = loop {
            let Some(t) = self.at(i) else { break 0 };
            let is_op = t.kind == Kind::Op;
            if is_op && t.text == "]" {
                let inside = &self.t[t.pair as usize + 1..i as usize];
                let key = match inside {
                    [one] if one.kind == Kind::Str => one.value.clone().unwrap_or_default(),
                    _ => String::new(),
                };
                parts.push(key);
                i = t.pair - 1;
                if !matches!(self.text(i), ")" | "]") && !self.is_name(i) {
                    break i + 1;
                }
                continue;
            }
            if is_op && t.text == ")" {
                i = t.pair - 1;
                if self.text(i) != "]" && !self.is_name(i) {
                    break i + 1; // (function () { ... })
                }
                continue;
            }
            match t.kind {
                Kind::Id => parts.push(t.text.clone()),
                Kind::Num | Kind::Op => break i + 1,
                _ => {}
            }
            if !matches!(self.text(i - 1), "." | "?.") {
                break i;
            }
            i -= 2;
        };
        parts.reverse();
        (parts, first)
    }

    fn name(&mut self, mut parts: Vec<String>) {
        while parts.last().is_some_and(String::is_empty) {
            parts.pop(); // labels[0] = 'x'
        }
        if let Some(last) = parts.pop() {
            self.names.push(last);
            self.owners.extend(parts);
        }
    }

    /// Name of the function whose `(` or arrow parameter list follows the token `before`.
    fn function_name(&mut self, before: isize) {
        let mut i = before;
        if matches!(self.text(i), "function" | "*") {
            i -= 1;
            if self.text(i) == "function" {
                i -= 1;
            }
        } else if self.is_name(i) && (matches!(self.text(i - 1), "function" | "*") || self.text(i) != "async") {
            // function name(, or name( of a class or an object
            self.names.push(self.text(i).to_string());
            return;
        }
        if self.text(i) == "async" {
            i -= 1;
        }
        if ASSIGN.contains(&self.text(i)) {
            let (parts, _) = self.path(i - 1);
            self.name(parts);
        } else if self.text(i) == ":" && i > 0 {
            if let Some(key) = self.at(i - 1) {
                self.name(vec![key.value.clone().filter(|v| !v.is_empty()).unwrap_or_else(|| key.text.clone())]);
            }
        }
    }

    /// Name the function a `return` at `i` belongs to.
    fn enclosing_function(&mut self, i: isize) {
        let mut o = self.at(i).map(|t| t.outer).unwrap_or(-1);
        while let Some(open) = self.at(o) {
            if open.text == "{" {
                if self.text(o - 1) == "=>" {
                    return self.arrow(o - 1);
                }
                if self.text(o - 1) == ")" {
                    let before = self.t[o as usize - 1].pair - 1;
                    if !matches!(self.text(before), "if" | "while" | "for" | "with" | "switch" | "catch") {
                        return self.function_name(before);
                    }
                }
            }
            o = open.outer;
        }
    }

    fn arrow(&mut self, i: isize) {
        let first = if self.text(i - 1) == ")" { self.t[i as usize - 1].pair } else { i - 1 };
        self.function_name(first - 1);
    }

    /// `(index of the token that says what the value is for, compared?)` left of `i` in its bracket.
    fn left(&self, i: isize, mut compare: bool) -> (isize, bool) {
        let mut i = i - 1;
        while let Some(t) = self.at(i).filter(|t| t.pair <= i) {
            if self.new_statement(i + 1) {
                return (i, false);
            }
            let text = t.text.as_str();
            if t.kind == Kind::Op {
                if matches!(text, ")" | "]" | "}") {
                    if text == "}" && !matches!(self.text(i + 1), "." | "?." | "[") {
                        return (i, false);
                    }
                    i = t.pair - 1;
                    continue;
                }
                if COMPARE.contains(&text) && compare {
                    return (i, true);
                }
                if LOGIC.contains(&text) {
                    compare = false; // c === 'x' ? 'yes' : 'no': only the first is compared
                } else if ASSIGN.contains(&text) || matches!(text, "," | ";" | "=>" | "(" | "[" | "{") {
                    return (i, false);
                } else if text == ":" {
                    let question = self.question(i);
                    if question < 0 {
                        return (i, false);
                    }
                    i = question;
                    compare = false;
                }
            } else if t.kind == Kind::Id
                && matches!(text, "return" | "case" | "throw" | "else" | "do" | "default" | "yield")
            {
                return (i, false);
            }
            i -= 1;
        }
        (i, false)
    }

    /// Does the token at `i` start a statement without a `;` before it? (two values in a row)
    fn new_statement(&self, i: isize) -> bool {
        let (Some(t), Some(before)) = (self.at(i), self.at(i - 1)) else { return false };
        if t.kind == Kind::Op || matches!(t.text.as_str(), "in" | "of" | "instanceof") {
            return false;
        }
        match before.kind {
            Kind::Op => matches!(before.text.as_str(), ")" | "]" | "}"),
            _ => !KEYWORDS.contains(&before.text.as_str()),
        }
    }

    /// The `?` of the `:` at `i`, or -1 when it belongs to a key or a case.
    fn question(&self, i: isize) -> isize {
        let inner = self.t[i as usize].outer;
        let (mut j, mut depth) = (i - 1, 0);
        while j > inner {
            let t = &self.t[j as usize];
            match (t.kind, t.text.as_str()) {
                (Kind::Op, ")" | "]" | "}") => j = t.pair,
                (Kind::Op, ":") => depth += 1,
                (Kind::Op, "?") if depth == 0 => return j,
                (Kind::Op, "?") => depth -= 1,
                (Kind::Op, "," | ";") | (Kind::Id, "case" | "default") => return -1,
                _ => {}
            }
            j -= 1;
        }
        -1
    }

    /// Is the value that ends at `i` compared or searched to the right?
    fn right_is_lookup(&self, i: isize) -> bool {
        let mut i = i + 1;
        while let Some(t) = self.at(i) {
            if self.new_statement(i) {
                return false;
            }
            let text = t.text.as_str();
            if t.kind == Kind::Op {
                if COMPARE.contains(&text) {
                    return true;
                }
                if matches!(text, "." | "?.") {
                    if LOOKUP_CALLS.contains(&self.text(i + 1)) {
                        return true;
                    }
                } else if matches!(text, "(" | "[" | "{") {
                    i = t.pair;
                } else if matches!(text, ")" | "]" | "}" | "," | ";" | ":" | "=>") || LOGIC.contains(&text) {
                    return false;
                }
            } else if t.kind == Kind::Id && matches!(text, "in" | "instanceof") {
                return true;
            }
            i += 1;
        }
        false
    }

    fn named(&self) -> UseKind {
        if self.names.is_empty() {
            UseKind::Other
        } else {
            UseKind::Named
        }
    }

    fn read(&mut self, index: isize) -> UseKind {
        let t = self.t;
        let (mut lo, mut hi) = (index, index);
        if t[index as usize].kind == Kind::Template && (self.is_name(index - 1) || matches!(self.text(index - 1), ")" | "]")) {
            return UseKind::Call; // a tagged template
        }
        loop {
            let o = t[lo as usize].outer;
            let open = self.at(o).map(|x| x.text.as_str()).unwrap_or("");
            if self.names.is_empty() && self.right_is_lookup(hi) {
                return UseKind::Lookup;
            }
            let (at, compared) = self.left(lo, self.names.is_empty());
            if compared {
                return UseKind::Lookup;
            }
            let sign = self.text(at);
            if at != o && at >= 0 {
                match sign {
                    "case" => return UseKind::Lookup,
                    "throw" => return UseKind::Log,
                    "return" => {
                        self.enclosing_function(at);
                        return self.named();
                    }
                    "=>" => {
                        self.arrow(at);
                        return self.named();
                    }
                    s if ASSIGN.contains(&s) => {
                        let (parts, _) = self.path(at - 1);
                        self.name(parts);
                        return self.named();
                    }
                    ":" if open == "{" && matches!(self.text(at - 2), "{" | ",") => {
                        let object = &t[o as usize + 1..t[o as usize].pair as usize];
                        if object.iter().any(|x| x.outer == o && matches!(x.text.as_str(), "volume" | "pitch")) {
                            return UseKind::Call; // {name: 'x', volume: 90}: a sound
                        }
                        let key = &t[at as usize - 1];
                        if matches!(key.kind, Kind::Id | Kind::Str) {
                            let name = key.value.clone().filter(|v| !v.is_empty()).unwrap_or_else(|| key.text.clone());
                            self.names.push(name);
                        }
                        hi = t[o as usize].pair;
                        lo = o;
                        continue;
                    }
                    _ => {}
                }
                if sign != "," || o < 0 || open == "{" {
                    if self.text(index + 1) == ":" && open == "{" {
                        return UseKind::Lookup; // a key: {'x': ...}
                    }
                    return self.named();
                }
            } else if o < 0 {
                return self.named();
            }
            // an item of a list, an argument, or in brackets of its own
            if open == "{" {
                return if self.text(hi + 1) == ":" { UseKind::Lookup } else { self.named() };
            }
            let callee = self.is_name(o - 1)
                || matches!(self.text(o - 1), ")" | "]")
                || self.at(o - 1).is_some_and(|x| matches!(x.kind, Kind::Str | Kind::Template));
            if open == "[" {
                if callee {
                    return UseKind::Lookup;
                }
                self.list(o, index);
                hi = t[o as usize].pair;
                lo = o;
                continue;
            }
            if callee || self.text(o - 1) == "?." {
                let (kind, first) = self.call(o, lo);
                match kind {
                    CallKind::Pass => {
                        hi = t[o as usize].pair;
                        lo = first;
                        continue;
                    }
                    CallKind::Is(kind) if matches!(kind, UseKind::Log | UseKind::Media) || self.names.is_empty() => return kind,
                    CallKind::Is(_) => return UseKind::Named,
                }
            }
            if matches!(
                self.text(o - 1),
                "new" | "delete" | "void" | "instanceof" | "if" | "while" | "for" | "with" | "switch" | "function"
                    | "var" | "let" | "const" | "extends"
            ) {
                return self.named(); // switch ('x'), function ('x')
            }
            hi = t[o as usize].pair;
            lo = o;
        }
    }

    /// The literal stands in the list that opens at `o`: a row of a data table, or a plain list?
    fn list(&mut self, o: isize, index: isize) {
        let value = &self.t[index as usize].value;
        let items = self.t[o as usize + 1..self.t[o as usize].pair as usize].iter().filter(|x| x.outer == o);
        let (mut numbers, mut same) = (false, 0);
        for item in items {
            numbers |= item.kind == Kind::Num;
            same += usize::from(item.value.is_some() && item.value == *value);
        }
        self.in_list = true;
        self.row |= self.names.is_empty() && numbers;
        self.twice |= same > 1;
    }

    /// `(kind, first token of the call)` for an argument of the call whose `(` is at `o`.
    fn call(&mut self, o: isize, lo: isize) -> (CallKind, isize) {
        let (mut parts, first) = self.path(if self.text(o - 1) != "?." { o - 1 } else { o - 2 });
        let name = parts.last().cloned().unwrap_or_default();
        let name = name.as_str();
        let before = &self.t[o as usize + 1..lo as usize];
        let position = before.iter().filter(|x| x.outer == o && x.kind == Kind::Op && x.text == ",").count();
        let owners: Vec<String> = parts.iter().rev().skip(1).map(|p| p.to_lowercase()).collect();
        let has_owner = |owner: &str| owners.iter().any(|p| p == owner);
        if LOG_CALLS.contains(&name) || name.ends_with("Error") || has_owner("console") {
            return (CallKind::Is(UseKind::Log), first);
        }
        if LOOKUP_CALLS.contains(&name) || (matches!(name, "replace" | "replaceAll") && position == 0) {
            return (CallKind::Is(UseKind::Lookup), first);
        }
        if PASS_CALLS.contains(&name) {
            return (CallKind::Pass, first);
        }
        if name == "addCommand" {
            return (CallKind::Is(if position == 0 { UseKind::Draw } else { UseKind::Lookup }), first);
        }
        if matches!(name, "push" | "unshift") && parts.len() > 1 {
            if self.names.is_empty() {
                parts.pop();
                self.name(parts);
            }
            return (CallKind::Is(UseKind::Named), first);
        }
        let words = name_words(name);
        let draws = words.first().is_some_and(|w| DRAW_VERBS.contains(&w.as_str()))
            && words.iter().any(|w| DRAW_WORDS.contains(&w.as_str()));
        if DRAW_CALLS.contains(&name) || (name == "add" && has_owner("$gamemessage")) || draws {
            return (CallKind::Is(UseKind::Draw), first);
        }
        let media = words.iter().any(|w| MEDIA_WORDS.contains(&w.as_str()));
        (CallKind::Is(if media { UseKind::Media } else { UseKind::Call }), first)
    }
}

// ---------------------------------------------------------------------------
// One plugin file
// ---------------------------------------------------------------------------

struct Literal {
    /// `L12_1`: line 12, the first string of the line.
    key: String,
    token: usize,
    kind: UseKind,
    names: Vec<String>,
    owners: Vec<String>,
    row: bool,
    twice: bool,
}

/// What all plugins of a game do with strings; a string one of them looks up stays in all of them.
#[derive(Debug, Default)]
pub struct PluginStrings {
    lookups: HashSet<String>,
    arguments: HashSet<String>,
}

/// One plugin file: its string literals with CJK letters and how the code uses them.
pub struct PluginCode<'a> {
    code: &'a str,
    tokens: Vec<Token>,
    literals: Vec<Literal>,
}

impl<'a> PluginCode<'a> {
    /// `code` without a byte order mark. Fails when the code cannot be split into tokens; what the
    /// plugin looks up goes into `strings`.
    pub fn read(code: &'a str, strings: &mut PluginStrings) -> Result<Self> {
        let (tokens, _) = tokenize(code, 0, false)?;
        let searched: HashSet<&str> = tokens
            .windows(3)
            .filter(|w| LIST_LOOKUPS.contains(&w[2].text.as_str()) && matches!(w[1].text.as_str(), "." | "?.") && w[0].kind == Kind::Id)
            .map(|w| w[0].text.as_str())
            .collect();
        let mut literals = Vec::new();
        let (mut line, mut on_line, mut at) = (1usize, 0usize, 0usize);
        for (i, token) in tokens.iter().enumerate() {
            if token.kind == Kind::Id && token.text.chars().any(is_cjk) {
                strings.lookups.insert(token.text.clone());
            }
            for hole in &token.holes {
                inner_uses(hole, &searched, strings)?;
            }
            if !matches!(token.kind, Kind::Str | Kind::Template) {
                continue;
            }
            let newlines = code[at..token.start].matches('\n').count();
            if newlines > 0 {
                line += newlines;
                on_line = 0;
            }
            at = token.start;
            on_line += 1;
            if token.value.as_ref().is_some_and(|v| v.chars().any(is_cjk)) {
                let (kind, found) = note_use(&tokens, i, &searched, strings);
                literals.push(Literal {
                    key: format!("L{line}_{on_line}"),
                    token: i,
                    kind,
                    names: found.names,
                    owners: found.owners,
                    row: found.row,
                    twice: found.twice,
                });
            }
        }
        Ok(PluginCode { code, tokens, literals })
    }

    /// The literals shown to the player. `strings`: of all plugins of the game.
    pub fn slots(&self, strings: &PluginStrings, refs: &RpgReferences) -> Vec<RpgStringSlot> {
        self.literals
            .iter()
            .filter_map(|l| {
                let text = self.tokens[l.token].value.as_deref()?;
                is_ui_literal(text, l, strings, refs).then(|| RpgStringSlot { id: l.key.clone(), original: text.to_string() })
            })
            .collect()
    }

    /// `(the code with these literals replaced, how many were)`. Checks its own result: everything
    /// but the replaced strings has to be the same code as before.
    pub fn patched(&self, translations: &HashMap<String, String>) -> Result<(String, usize)> {
        let mut out = String::with_capacity(self.code.len());
        let mut at = 0;
        let mut changed: HashSet<usize> = HashSet::new();
        for l in &self.literals {
            let token = &self.tokens[l.token];
            let translated = translations.get(&l.key).filter(|t| !t.trim().is_empty());
            if let Some(text) = translated.and_then(|t| literal(token, t)) {
                out.push_str(&self.code[at..token.start]);
                out.push_str(&text);
                at = token.end;
                changed.insert(l.token);
            }
        }
        out.push_str(&self.code[at..]);
        let (tokens, _) = tokenize(&out, 0, false)?;
        let sorted = |t: &Token| {
            let mut holes = t.holes.clone();
            holes.sort();
            holes
        };
        let same = tokens.len() == self.tokens.len()
            && tokens.iter().zip(&self.tokens).enumerate().all(|(i, (new, old))| {
                new.kind == old.kind && (new.text == old.text || changed.contains(&i)) && sorted(new) == sorted(old)
            });
        if !same {
            bail!("the patched code would not be the same program");
        }
        Ok((out, changed.len()))
    }
}

fn note_use<'a>(tokens: &'a [Token], i: usize, searched: &HashSet<&str>, strings: &mut PluginStrings) -> (UseKind, Use<'a>) {
    let (mut kind, found) = Use::of(tokens, i);
    if found.in_list && kind == UseKind::Named && found.names.iter().any(|n| searched.contains(n.as_str())) {
        kind = UseKind::Lookup;
    }
    let value = tokens[i].value.as_deref().unwrap_or("").trim().to_string();
    match kind {
        UseKind::Lookup => {
            strings.lookups.insert(value);
        }
        UseKind::Call | UseKind::Media => {
            strings.arguments.insert(value);
        }
        _ => {}
    }
    (kind, found)
}

/// Strings inside a template's `${...}`: never translated, but they may be lookups.
fn inner_uses(hole: &str, searched: &HashSet<&str>, strings: &mut PluginStrings) -> Result<()> {
    let (tokens, _) = tokenize(&hole[2..hole.len() - 1], 0, false)?;
    for (i, token) in tokens.iter().enumerate() {
        for inner in &token.holes {
            inner_uses(inner, searched, strings)?;
        }
        if token.value.as_ref().is_some_and(|v| v.chars().any(is_cjk)) {
            note_use(&tokens, i, searched, strings);
        }
    }
    Ok(())
}

/// The literal with `translated` in it: same quotes, same spaces around the text, same `${...}`.
fn literal(token: &Token, translated: &str) -> Option<String> {
    static PLACE: OnceLock<Regex> = OnceLock::new();
    let original = token.value.as_deref()?;
    let lead = &original[..original.len() - original.trim_start().len()];
    let trail = &original[original.trim_end().len()..];
    let text = format!("{lead}{}{trail}", translated.trim());
    let quote = token.text.chars().next()?;
    if token.holes.is_empty() {
        return Some(format!("{quote}{}{quote}", escape(&text, quote)));
    }
    let mut out = String::from(quote);
    let (mut at, mut used) = (0, vec![false; token.holes.len()]);
    for m in re(&PLACE, r"%\d+").find_iter(&text) {
        let n = m.as_str()[1..].parse::<usize>().ok().filter(|n| (1..=used.len()).contains(n))? - 1;
        if std::mem::replace(&mut used[n], true) {
            return None; // a place holder was doubled
        }
        out.push_str(&escape(&text[at..m.start()], quote));
        out.push_str(&token.holes[n]);
        at = m.end();
    }
    out.push_str(&escape(&text[at..], quote));
    out.push(quote);
    used.iter().all(|u| *u).then_some(out)
}

/// Is a string literal of a plugin's code shown to the player?
///
/// * never: a string that is compared, a key, or searched for anywhere in the plugins; a console
///   message; a file name, script code, a pattern or JSON; an argument of a call nothing is known about;
/// * yes: what is drawn (`drawText`, `addCommand`, ...), or set in the game's vocabulary (`TextManager`);
/// * by the name of its variable, property or function: yes under a display name (`title`, `helpText`,
///   `label`); never under a technical one (`file`, `se`, `switch`);
/// * a name, a row of a data table, or a sentence under any other name: only when it is not the name
///   of something in the game and no plugin passes it on.
fn is_ui_literal(text: &str, l: &Literal, strings: &PluginStrings, refs: &RpgReferences) -> bool {
    static DATA: OnceLock<Regex> = OnceLock::new();
    static TAGS: OnceLock<Regex> = OnceLock::new();
    // The source of a regular expression, JSON, or a `key:value` setting inside a string
    let data = re(&DATA, r#"\(\?[:=!<]|\\[wdsb][+*?)\]]|\[\^|\.[*+]|^[\[{]\s*[\\"{\[]|^[a-z]\w*:[^\s/]"#);
    let text = text.trim();
    let closing: HashSet<char> = text.chars().filter(|c| CLOSING.contains(c)).collect();
    let single_mark = text.chars().count() == 1 && !text.chars().all(char::is_alphabetic);
    if !text.chars().any(is_cjk)
        || single_mark
        || re(&TAGS, r"<[^>]+>").replace_all(text, "").trim().is_empty()
        || strings.lookups.contains(text)
        || is_file_or_script(text)
        || data.is_match(text)
        || closing.len() >= 5
    {
        return false;
    }
    match l.kind {
        UseKind::Draw => return true,
        UseKind::Named => {}
        _ => return false,
    }
    let Some(name) = l.names.first() else { return false };
    let words = name_words(name);
    let last = words.last().map(String::as_str).unwrap_or("");
    if DATA_WORDS.contains(&last) {
        return false;
    }
    if l.names.iter().chain(&l.owners).any(|p| VOCAB.contains(&p.to_lowercase().as_str())) {
        return true;
    }
    let kind = param_kind(name);
    if kind == ParamKind::Technical {
        if !l.row || words.iter().any(|w| FILE_WORDS.contains(&w.as_str())) {
            return false;
        }
    } else if kind == ParamKind::Display
        || matches!(last, "label" | "labels")
        || l.names[1..].iter().chain(&l.owners).any(|p| param_kind(p) == ParamKind::Display)
    {
        return !refs.is_scenario(text);
    }
    if text.chars().count() < 2
        || text.contains('_')
        || words.first().is_some_and(|w| w == "log")
        || l.twice
        || strings.arguments.contains(text)
        || refs.is_reference(text)
        || refs.in_note_tag(text)
        || refs.in_command(text)
    {
        return false;
    }
    l.row || matches!(last, "name" | "names") || is_sentence(text)
}

/// The enabled plugins in a js/plugins.js that somebody edited, so that it is no valid JSON any more.
pub fn enabled_plugins(plugins_js: &str) -> Vec<String> {
    static ENABLED: OnceLock<Regex> = OnceLock::new();
    let mut names: Vec<String> = Vec::new();
    for m in re(&ENABLED, r#"\bname"?\s*:\s*"([^"\\]+)"\s*,\s*"?status"?\s*:\s*true\b"#).captures_iter(plugins_js) {
        if !names.iter().any(|n| *n == m[1]) {
            names.push(m[1].to_string());
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(code: &str) -> Vec<String> {
        let mut strings = PluginStrings::default();
        let plugin = PluginCode::read(code, &mut strings).unwrap();
        plugin.slots(&strings, &RpgReferences::default()).into_iter().map(|s| s.original).collect()
    }

    /// The same cases as `tests/test_rpgmaker_plugin_code.py`.
    #[test]
    fn only_text_for_the_player_is_taken() {
        for code in [
            "TextManager.save = 'セーブ';",
            "const Vocab = { equip: '装備' };",
            "var item = { title: '回想' };",
            "this.drawText('体験版', 0, 0, 200);",
            "this.addCommand('回想', 'memory');",
            "$gameMessage.add(\"鍵がかかっている\");",
            "Foo.prototype.helpText = function() { return '説明です'; };",
            "class A { confirmText() { return ok ? '実行しますか？' : '戻る'; } }",
            "const labels = ['服', '靴'];",
            "Tool.prototype.name = function() { return '足踏み'; };",
            "const MAP = { 1001: ['最初の夜', 'First Night', 7] };",
        ] {
            assert!(!texts(code).is_empty(), "{code}");
        }
        for code in [
            "if (name === '見る') { go(); }",
            "switch (x) { case '見る': break; }",
            "var t = { '見る': 1 }; t['聞く'] = 2;",
            "if (['笑', '怒'].includes(face)) {}",
            "const FACES = ['笑顔', '怒り顔']; if (FACES.indexOf(x) >= 0) {}",
            "console.log('回想を登録しました。');",
            "throw new Error('設定が不正です。');",
            "this.addSprite('子宮_上');",
            "AudioManager.playBgm({ name: '灰の塔', pan: 0 });",
            "const SONG = { name: '灰の塔', volume: 90 };",
            "var file = '0子宮_';",
            "const BGM_LIST = [['隠れた真実', '隠れた真実', 75]];",
            "getParam(['スキップキー', 'Skip Key']);",
            "var re = /体験版/; // '説明です。'",
            "this._check = '(?:turn|ターン条件)。';",
            "Vocab.fontFace = '游ゴシック';",
            "var text = 'img/日本.png';",
            "TextManager.a = '見る'; if (x == '見る') {}",
        ] {
            assert_eq!(texts(code), Vec::<String>::new(), "{code}");
        }
    }

    #[test]
    fn patching_keeps_the_code() {
        let code = "/* 'x' */ TextManager.a = ' \\u6226う ';\r\nTextManager.b = `残り${n + `個${1}`}個`; x = a / b / '1';\r\n";
        let mut strings = PluginStrings::default();
        let plugin = PluginCode::read(code, &mut strings).unwrap();
        let slots = plugin.slots(&strings, &RpgReferences::default());
        assert_eq!(slots.iter().map(|s| (s.id.as_str(), s.original.as_str())).collect::<Vec<_>>(), [("L1_1", " 戦う "), ("L2_1", "残り%1個")]);
        let map = |b: &str| HashMap::from([("L1_1".to_string(), "It's \"a\\b\"\n".to_string()), ("L2_1".to_string(), b.to_string())]);
        let (patched, n) = plugin.patched(&map("%1 `${left}`")).unwrap();
        assert_eq!(n, 2);
        assert_eq!(
            patched,
            "/* 'x' */ TextManager.a = ' It\\'s \"a\\\\b\" ';\r\nTextManager.b = `${n + `個${1}`} \\`\\${left}\\``; x = a / b / '1';\r\n"
        );
        // a lost place holder leaves that string alone
        assert_eq!(plugin.patched(&map("none left")).unwrap().1, 1);
        assert_eq!(plugin.patched(&HashMap::new()).unwrap(), (code.to_string(), 0));
        // code that cannot be read is an error, not a guess
        assert!(PluginCode::read("var a = 'あ;\n", &mut PluginStrings::default()).is_err());
        assert!(PluginCode::read("foo(['あ');", &mut PluginStrings::default()).is_err());
    }

    #[test]
    fn enabled_plugins_are_read_from_plugins_js() {
        let js = "var $plugins = [\n{\"name\":\"A\",\"status\":true,\"parameters\":{}},\n{\"name\":\"B\",\"status\":false},\n{name: \"C\", status: true}];";
        assert_eq!(enabled_plugins(js), ["A", "C"]);
    }
}
