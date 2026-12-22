//! The thinking levels each Gemini model accepts, as `src/gemini_policy.py`: Google's "Controlling
//! thinking" table, built in and as the model catalog poll last read it from the docs page. A level
//! is lowered only when one of the two says the model lacks it; a model in neither is sent the
//! user's level unchanged, never one guessed from its name or number.
//!
//! The poll ([`poll`]) runs with the model catalog poll, never during a request, and saves the
//! table in the data folder in the same format Python Glossarion uses.

use regex::Regex;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};
use std::time::Duration;

/// The levels Glossarion knows; a new one in Google's table is added to them ([`all_levels`]).
pub const LEVELS: [&str; 5] = ["minimal", "low", "medium", "high", "xhigh"];

/// `GEMINI_THINKING_LEVEL_SUPPORT`: Google's table (https://aistudio.google.com/docs/thinking,
/// checked 2026-12-22; the other rows name their page).
const SUPPORT: [(&str, &[&str]); 18] = [
    ("gemini-helium", &["minimal", "low", "medium", "high", "xhigh"]),
    ("gemini-4-carbon", &["low", "medium", "high"]),
    // docs/whats-new-gemini-4-argon (requests go to carbon)
    ("gemini-4-argon", &["low", "medium", "high"]),
    ("gemini-4-neon", &["low", "medium", "high", "xhigh"]),
    ("gemini-4-hydrogen", &["low", "medium", "high", "xhigh"]),
    ("gemini-3.8-flash", &["low", "medium", "high"]),
    // docs/models/gemini-3.7-flash: minimal returns an error
    ("gemini-3.7-flash", &["low", "medium", "high"]),
    ("gemini-3.6-flash", &["minimal", "low", "medium", "high"]),
    // docs/whats-new-gemini-3.5
    ("gemini-3.5-flash", &["minimal", "low", "medium", "high"]),
    ("gemini-3.5-flash-lite", &["minimal", "low", "medium", "high"]),
    ("gemini-3.1-pro-preview", &["low", "medium", "high"]),
    ("gemini-3.1-flash-lite", &["minimal", "low", "medium", "high"]),
    ("gemini-3.1-flash-lite-image", &["minimal", "high"]),
    // docs/image-generation
    ("gemini-3.1-flash-image", &["minimal", "high"]),
    // no row of its own anywhere: high is the deepest level of every Gemini 3 model (docs/thinking), else as 3 Pro
    ("gemini-3-pro-image", &["low", "high"]),
    ("gemini-3-flash-preview", &["minimal", "low", "medium", "high"]),
    ("gemini-3-pro-preview", &["low", "high"]),
    ("gemini-robotics-er-2-preview", &["minimal", "low", "medium", "high"]),
];

/// Where the poll reads the table (the page is served as Markdown); the first that parses wins.
const DOC_URLS: [&str; 2] =
    ["https://aistudio.google.com/docs/thinking.md", "https://ai.google.dev/gemini-api/docs/thinking.md.txt"];
const CACHE_FILE: &str = "gemini_thinking_levels_cache.json";
/// A poll of one provider reads the page again only when the saved table is older than this; a full
/// refresh always does.
const POLL_TTL_SECONDS: f64 = 24.0 * 3600.0;
const FETCH_TIMEOUT: Duration = Duration::from_secs(6);

/// `{model id: levels}`.
pub type Table = BTreeMap<String, Vec<String>>;

#[derive(Default)]
struct Polled {
    models: Table,
    fetched_at: f64,
}

fn store() -> &'static RwLock<Polled> {
    static STORE: OnceLock<RwLock<Polled>> = OnceLock::new();
    STORE.get_or_init(|| RwLock::new(Polled::default()))
}

fn polled() -> Table {
    store().read().map(|p| p.models.clone()).unwrap_or_default()
}

/// The levels in their usual order, new ones after them, without duplicates.
fn ordered(names: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    for name in names {
        if !seen.contains(&name) {
            seen.push(name);
        }
    }
    let rank = |name: &String| LEVELS.iter().position(|level| level == name).unwrap_or(LEVELS.len());
    seen.sort_by_key(rank);
    seen
}

/// The level names of a "Levels Supported" cell. A note in brackets (`high (default)`) and an "and"
/// before the last one do not hide a level: a level read as missing would be lowered.
fn level_names(cell: &str) -> Vec<String> {
    static NOTE: OnceLock<Regex> = OnceLock::new();
    static SPLIT: OnceLock<Regex> = OnceLock::new();
    static NAME: OnceLock<Regex> = OnceLock::new();
    let note = NOTE.get_or_init(|| Regex::new(r"\([^)]*\)").unwrap());
    let split = SPLIT.get_or_init(|| Regex::new(r"[,;/]|\band\b|\bor\b").unwrap());
    let name = NAME.get_or_init(|| Regex::new(r"^[a-z][a-z0-9_]{1,23}$").unwrap());
    let text = cell.to_lowercase();
    let text = note.replace_all(&text, " ");
    ordered(split.split(&text).map(str::trim).filter(|word| name.is_match(word)).map(String::from))
}

/// `parse_thinking_levels_doc`: the table of the "Controlling thinking" section whose header has
/// `Model` and `Levels Supported`. Empty when the page has no such table.
pub fn parse_doc(text: &str) -> Table {
    static HEADING: OnceLock<Regex> = OnceLock::new();
    static MODEL: OnceLock<Regex> = OnceLock::new();
    let heading = HEADING.get_or_init(|| Regex::new(r"(?i)^##\s+Controlling thinking\b").unwrap());
    let model_id = MODEL.get_or_init(|| Regex::new(r"(?:gemini|gemma)-[a-z0-9.-]+").unwrap());
    let next_section = |line: &&str| !(line.starts_with("##") && line[2..].starts_with(char::is_whitespace));
    let lines: Vec<&str> = text.lines().collect();
    let section: Vec<&str> = match lines.iter().position(|line| heading.is_match(line)) {
        Some(start) => lines[start + 1..].iter().copied().take_while(next_section).collect(),
        None => lines,
    };
    let mut parsed = Table::new();
    let mut columns: Option<(usize, usize)> = None;
    for line in section {
        let line = line.trim();
        if !(line.starts_with('|') && line.ends_with('|')) {
            if columns.is_some() && !parsed.is_empty() {
                break; // the table ended
            }
            continue;
        }
        let cells: Vec<String> = line
            .trim_matches('|')
            .split('|')
            .map(|cell| cell.replace(['`', '*'], "").trim().to_lowercase())
            .collect();
        let Some((model_col, levels_col)) = columns else {
            let levels_col = cells.iter().position(|cell| cell.contains("levels supported"));
            columns = cells.iter().position(|cell| cell == "model").zip(levels_col);
            continue;
        };
        if model_col.max(levels_col) >= cells.len() {
            continue;
        }
        let levels = level_names(&cells[levels_col]);
        if let (Some(model), false) = (model_id.find(&cells[model_col]), levels.is_empty()) {
            parsed.insert(model.as_str().trim_end_matches(['.', '-']).to_string(), levels);
        }
    }
    parsed
}

fn cache_path(data_dir: &Path) -> PathBuf {
    data_dir.join(CACHE_FILE)
}

fn read_cache(data_dir: &Path) -> Polled {
    let Some(data) = std::fs::read(cache_path(data_dir)).ok().and_then(|raw| serde_json::from_slice::<Value>(&raw).ok())
    else {
        return Polled::default();
    };
    let models = data["models"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(model, levels)| {
            let names: Vec<&str> = levels.as_array()?.iter().filter_map(Value::as_str).collect();
            Some((model.to_lowercase(), level_names(&names.join(","))))
        })
        .filter(|(_, levels)| !levels.is_empty())
        .collect();
    Polled { models, fetched_at: data["fetched_at"].as_f64().unwrap_or(0.0) }
}

/// Reads the table an earlier poll saved in `data_dir` (engine start).
pub fn load(data_dir: &Path) {
    if let Ok(mut guard) = store().write() {
        *guard = read_cache(data_dir);
    }
}

/// Reads Google's table again and saves it in `data_dir`; the model catalog poll calls this after a
/// Gemini catalog came back. Skipped while the saved table is younger than a day unless `force`, and
/// with `GLOSSARION_DISABLE_THINKING_DOC_FETCH=1`. A failure keeps the saved / built-in table.
/// Returns the level names seen for the first time and the models that list them.
pub async fn poll(data_dir: &Path, force: bool) -> BTreeMap<String, Vec<String>> {
    if std::env::var("GLOSSARION_DISABLE_THINKING_DOC_FETCH").is_ok_and(|v| v == "1") {
        return BTreeMap::new();
    }
    poll_urls(data_dir, force, &DOC_URLS).await
}

async fn poll_urls(data_dir: &Path, force: bool, urls: &[&str]) -> BTreeMap<String, Vec<String>> {
    let now = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    let fresh = store()
        .read()
        .is_ok_and(|saved| !saved.models.is_empty() && now - saved.fetched_at < POLL_TTL_SECONDS);
    if fresh && !force {
        return BTreeMap::new();
    }
    for url in urls {
        let Some(models) = fetch(url).await.map(|page| parse_doc(&page)).filter(|models| !models.is_empty()) else {
            continue;
        };
        let known: BTreeSet<String> = all_levels().into_iter().collect();
        let mut new_levels: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (model, levels) in &models {
            for level in levels.iter().filter(|level| !known.contains(*level)) {
                new_levels.entry(level.clone()).or_default().push(model.clone());
            }
        }
        // this session uses what was read even when it cannot be saved
        let saved = json!({"fetched_at": now, "source": url, "models": &models});
        let temp = data_dir.join(format!(".{CACHE_FILE}.{}", std::process::id()));
        if std::fs::write(&temp, serde_json::to_vec_pretty(&saved).unwrap_or_default()).is_ok()
            && std::fs::rename(&temp, cache_path(data_dir)).is_err()
        {
            let _ = std::fs::remove_file(&temp);
        }
        if let Ok(mut guard) = store().write() {
            *guard = Polled { models, fetched_at: now };
        }
        return new_levels;
    }
    BTreeMap::new()
}

/// The page's text; redirects are followed (the page moved once already).
async fn fetch(url: &str) -> Option<String> {
    crate::adapter::shared_http_client()
        .get(url)
        .header("Accept", "text/markdown, text/plain, */*")
        .timeout(FETCH_TIMEOUT)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?
        .text()
        .await
        .ok()
}

/// `new_thinking_levels_message`: the log line for level names a poll found for the first time.
pub fn new_levels_message(new_levels: &BTreeMap<String, Vec<String>>) -> Option<String> {
    let parts: Vec<String> = new_levels
        .iter()
        .map(|(level, models)| {
            let more = if models.len() > 3 { format!(", +{} more", models.len() - 3) } else { String::new() };
            format!("{level} ({}{more})", models[..models.len().min(3)].join(", "))
        })
        .collect();
    let noun = if parts.len() == 1 { "level" } else { "levels" };
    (!parts.is_empty()).then(|| format!("🧠 New Gemini thinking {noun} found and added: {}", parts.join("; ")))
}

/// `all_thinking_levels`: the built-in five, then new ones the poll found in Google's table.
pub fn all_levels() -> Vec<String> {
    all_levels_in(&polled())
}

fn all_levels_in(polled: &Table) -> Vec<String> {
    ordered(LEVELS.iter().map(|level| level.to_string()).chain(polled.values().flatten().cloned()))
}

/// Whether what an id adds to a listed one leaves it that model: a release tag or date, or the
/// thinking / effort suffix some routes put on the name. Any other word (`-lite`, `-image`,
/// `-ultra` ...) is another model.
fn is_release_suffix(suffix: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"^(?:-(?:latest|preview|exp|experimental|customtools|agent|thinking|disabled|minimal|extra|low|",
            r"medium|high|\d{2}-\d{2,4}|\d{3,8}))+$"
        ))
        .unwrap()
    })
    .is_match(suffix)
}

/// `gemini_supported_thinking_levels` for the bare id of a model that uses levels: the polled row,
/// else the built-in one (exact id, then without `-latest` / with `-preview`, then the longest
/// listed id it is a release of), else every level.
pub(crate) fn supported(id: &str) -> Vec<String> {
    supported_in(&polled(), id)
}

fn supported_in(polled: &Table, id: &str) -> Vec<String> {
    let mut table: Table = SUPPORT
        .iter()
        .map(|(model, levels)| (model.to_string(), levels.iter().map(|level| level.to_string()).collect()))
        .collect();
    table.extend(polled.clone());
    let stripped = id.strip_suffix("-latest").unwrap_or(id);
    if let Some(levels) =
        table.get(id).or_else(|| table.get(stripped)).or_else(|| table.get(&format!("{stripped}-preview")))
    {
        return levels.clone();
    }
    let release_of = |key: &str| stripped.strip_prefix(key).is_some_and(is_release_suffix);
    table
        .iter()
        .filter(|(key, _)| release_of(key) || key.strip_suffix("-preview").is_some_and(release_of))
        .max_by_key(|(key, _)| key.len())
        .map(|(_, levels)| levels.clone())
        .unwrap_or_else(|| all_levels_in(polled))
}

/// `gemini_thinking_level` for the bare id of a model that uses levels: an unknown value becomes
/// `high`; a level Google's table says the model lacks becomes the nearest one it has (`xhigh` and
/// `medium` `high`, `minimal` `low`, `low` `minimal`).
pub(crate) fn level_for(id: &str, level: &str) -> String {
    level_in(&polled(), id, level)
}

/// `level` when Glossarion knows it, else `high`.
pub(crate) fn known_level(level: &str) -> String {
    known_level_in(&polled(), level)
}

fn known_level_in(polled: &Table, level: &str) -> String {
    let level = level.trim().to_ascii_lowercase();
    if all_levels_in(polled).contains(&level) { level } else { "high".into() }
}

fn level_in(polled: &Table, id: &str, level: &str) -> String {
    let level = known_level_in(polled, level);
    let supported = supported_in(polled, id);
    if supported.contains(&level) {
        return level;
    }
    let (nearest, end) = match level.as_str() {
        "xhigh" | "medium" => (Some("high"), supported.last()),
        "minimal" => (Some("low"), supported.first()),
        "low" => (Some("minimal"), supported.first()),
        _ => (None, supported.last()),
    };
    nearest.filter(|name| supported.iter().any(|s| s == name)).map(String::from).or(end.cloned()).unwrap_or(level)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const DOC: &str = "# Thinking\n\nSome text | with a pipe.\n\n## Controlling thinking {#thinking-levels}\n\n\
| Model | Default Thinking | Levels Supported |\n| --- | --- | --- |\n\
| gemini-4-carbon | On (medium) | low, medium, high |\n\
| `gemini-5-krypton` | On (medium) | minimal, medium (default), and high |\n\
| gemini-5-argon-ultra | On | low, ultra |\n\n\
### Understanding thinking levels\n\n| Level | Description |\n| --- | --- |\n| minimal | not a model row |\n\n\
## Thought signatures\n";

    fn table(rows: &[(&str, &[&str])]) -> Table {
        rows.iter().map(|(m, l)| (m.to_string(), l.iter().map(|s| s.to_string()).collect())).collect()
    }

    #[test]
    fn a_model_the_table_does_not_have_gets_the_level_unchanged() {
        let none = Table::new();
        for model in ["gemini-5-krypton", "gemini-lithium", "gemini-lithium-preview", "gemini-4-boron", "gemini-3.9-flash",
                      "gemini-robotics-er-3", "gemini-3.8-flash-lite", "gemini-4-carbon-ultra"] {
            assert_eq!(supported_in(&none, model), LEVELS, "{model}");
            for level in LEVELS {
                assert_eq!(level_in(&none, model, level), level, "{model}");
            }
        }
    }

    #[test]
    fn a_release_of_a_listed_model_has_its_levels() {
        let none = Table::new();
        for (model, levels) in [
            ("gemini-3-pro-preview-11-2025", "low high"),
            ("gemini-3-pro-low", "low high"),
            ("gemini-3.8-flash-001", "low medium high"),
            ("gemini-3.1-pro-preview-customtools", "low medium high"),
            ("gemini-3.5-flash-extra-low", "minimal low medium high"),
            ("gemini-3.1-flash-image-preview", "minimal high"),
            ("gemini-3-pro-image-preview", "low high"),
        ] {
            assert_eq!(supported_in(&none, model).join(" "), levels, "{model}");
        }
        assert_eq!(level_in(&none, "gemini-3.7-flash", "minimal"), "low");
        assert_eq!(level_in(&none, "gemini-3.1-flash-image", "low"), "minimal");
    }

    #[test]
    fn a_polled_row_wins_over_the_built_in_one() {
        let polled = table(&[("gemini-4-carbon", &["low", "high", "xhigh"]), ("gemini-5-krypton", &["low", "ultra"])]);
        assert_eq!(level_in(&Table::new(), "gemini-4-carbon", "xhigh"), "high");
        assert_eq!(level_in(&polled, "gemini-4-carbon", "xhigh"), "xhigh");
        // a new model is lowered as soon as Google's table says it lacks the level
        assert_eq!(level_in(&polled, "gemini-5-krypton-preview", "minimal"), "low");
        // a new level name is known, sent to a model that lists it, and capped for one that does not
        assert_eq!(all_levels_in(&polled).join(" "), "minimal low medium high xhigh ultra");
        assert_eq!(level_in(&polled, "gemini-5-krypton", "ultra"), "ultra");
        assert_eq!(level_in(&polled, "gemini-4-neon", "ultra"), "xhigh");
        assert_eq!(level_in(&Table::new(), "gemini-4-neon", "ultra"), "high");
    }

    #[test]
    fn the_doc_table_is_read_from_its_section_only() {
        assert_eq!(
            parse_doc(DOC),
            table(&[
                ("gemini-4-carbon", &["low", "medium", "high"]),
                ("gemini-5-argon-ultra", &["low", "ultra"]),
                ("gemini-5-krypton", &["minimal", "medium", "high"]),
            ])
        );
        assert_eq!(parse_doc(&DOC.replace('\n', "\r\n")).len(), 3);
        assert!(parse_doc("## Controlling thinking\nno table here\n").is_empty());
        assert!(parse_doc("").is_empty());
    }

    /// Answers one request per entry: the status line with its headers, and the body.
    async fn docs_server(answers: Vec<(String, &'static str)>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            for (head, body) in answers {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 8192];
                let _ = sock.read(&mut buf).await;
                let resp = format!("HTTP/1.1 {head}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            }
        });
        base
    }

    /// The only test that changes the process-wide table.
    #[tokio::test]
    async fn the_poll_follows_a_redirect_saves_the_table_and_requests_use_it() {
        let dir = tempfile::tempdir().unwrap();
        let base = docs_server(vec![
            ("404 Not Found".into(), ""),
            ("301 Moved Permanently\r\nLocation: /docs/thinking.md".into(), ""),
            ("200 OK".into(), DOC),
        ])
        .await;
        let (gone, moved) = (format!("{base}/gone"), format!("{base}/gemini-api/docs/thinking.md"));
        assert_eq!(crate::long_decode::thinking_level("gemini-5-krypton", "xhigh"), "xhigh");
        let new_levels = poll_urls(dir.path(), false, &[&gone, &moved]).await;
        assert_eq!(
            new_levels_message(&new_levels).as_deref(),
            Some("🧠 New Gemini thinking level found and added: ultra (gemini-5-argon-ultra)")
        );
        assert_eq!(crate::long_decode::thinking_level("models/gemini-5-krypton", "xhigh"), "high");
        assert_eq!(crate::long_decode::thinking_level("gemini-5-xenon", "xhigh"), "xhigh");
        // young enough: not read again
        assert!(poll_urls(dir.path(), false, &[&moved]).await.is_empty());
        // a new session reads the saved table; a folder without one leaves the built-in table
        load(dir.path());
        assert_eq!(crate::long_decode::thinking_level("gemini-5-krypton", "low"), "minimal");
        load(tempfile::tempdir().unwrap().path());
        assert_eq!(crate::long_decode::thinking_level("gemini-5-krypton", "low"), "low");
    }
}
