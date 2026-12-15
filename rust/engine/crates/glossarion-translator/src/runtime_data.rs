//! Runtime data: tables that used to be compiled into the app binary and now download the first time
//! they are needed (or from the dependency welcome screen).
//!
//! - `o200k_base`: the tiktoken BPE table behind exact token counts (chunking, budgets).
//! - `cl100k_base`: the table the OpenAI logit-bias script ban needs for GPT-4 / GPT-3.5 models.
//!
//! Both are the official OpenAI files from openaipublic, pinned to the SHA-256 that tiktoken itself
//! checks, stored in `<data dir>/deps/<id>/<version>/`. A download is automatic (no prompt) and writes
//! progress lines to the Live Activity log. It goes through `manga_deps::download_verified`: staged to a
//! `.part` file, resumed with a range request, renamed into place only after its size and SHA-256
//! match, so a table is never half-installed.
//!
//! Until a table is there the feature falls back: token counts use a character estimate, the OpenAI
//! script ban is skipped for that request. Each fallback is logged once.

use crate::events::EventBus;
use crate::manga_deps::{download_client, download_verified};
use anyhow::{anyhow, Result};
use base64::Engine as _;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};
use tiktoken_rs::{CoreBPE, Rank};
use tokio_util::sync::CancellationToken;

/// One data file the app downloads at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DataAsset {
    pub id: &'static str,
    /// Items with the same group share one row on the welcome screen.
    pub group: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    /// What the app does while the file is missing.
    pub fallback: &'static str,
    /// Folder name under `deps/<id>/`: the first 12 hex digits of the pinned SHA-256.
    pub version: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}

pub const O200K_BASE: DataAsset = DataAsset {
    id: "o200k_base",
    group: "tokenizer",
    name: "Tokenizer table o200k_base",
    description: "Exact token counts for chunking and token budgets; script-ban probes for local servers.",
    fallback: "token counts use a character estimate (4 characters per token, 1 per CJK character) and the local-server script ban is skipped",
    version: "446a9538cb6c",
    file: "o200k_base.tiktoken",
    url: "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    size: 3_613_922,
    sha256: "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
};

pub const CL100K_BASE: DataAsset = DataAsset {
    id: "cl100k_base",
    group: "tokenizer",
    name: "Tokenizer table cl100k_base",
    description: "Script ban (logit bias) for GPT-4 and GPT-3.5 models.",
    fallback: "the OpenAI logit-bias script ban is skipped",
    version: "223921b76ee9",
    file: "cl100k_base.tiktoken",
    url: "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
    size: 1_681_126,
    sha256: "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
};

/// The sentence-transformers model PySide6's silent truncation check loads
/// (`SentenceTransformer("all-MiniLM-L6-v2")`), as the ONNX export its own repository ships, pinned
/// to one revision. Never downloaded on its own: only from the Optional downloads screen
/// (`embed.rs`). Group `qa_embedding`: one row with its vocabulary.
pub const MINILM_ONNX: DataAsset = DataAsset {
    id: "minilm_onnx",
    group: "qa_embedding",
    name: "Sentence embedding model all-MiniLM-L6-v2",
    description: "Sentence embeddings for the QA Scanner's silent truncation check (borderline chapter endings).",
    fallback: "the silent truncation check judges borderline endings by the cheap score alone (flagged under 0.5), as PySide6 does without sentence-transformers",
    version: "6fd5d72fe458",
    file: "model.onnx",
    url: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/onnx/model.onnx",
    size: 90_405_214,
    sha256: "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
};

/// The WordPiece vocabulary of [`MINILM_ONNX`] (same revision).
pub const MINILM_VOCAB: DataAsset = DataAsset {
    id: "minilm_vocab",
    group: "qa_embedding",
    name: "Sentence embedding vocabulary (all-MiniLM-L6-v2)",
    description: "The tokenizer vocabulary of the sentence embedding model.",
    fallback: "the silent truncation check judges borderline endings by the cheap score alone (flagged under 0.5), as PySide6 does without sentence-transformers",
    version: "07eced375cec",
    file: "vocab.txt",
    url: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/vocab.txt",
    size: 231_508,
    sha256: "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
};

pub const ASSETS: &[DataAsset] = &[O200K_BASE, CL100K_BASE, MINILM_ONNX, MINILM_VOCAB];

/// tiktoken's cl100k_base split pattern (tiktoken_ext/openai_public.py).
const CL100K_PAT_STR: &str = "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}++|\\p{N}{1,3}+| ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*+|\\s++$|\\s*[\\r\\n]|\\s+(?!\\S)|\\s";

/// A failed automatic download is not retried before this much time has passed.
const RETRY_AFTER: Duration = Duration::from_secs(120);

pub fn asset(id: &str) -> Option<&'static DataAsset> {
    ASSETS.iter().find(|a| a.id == id)
}

pub fn asset_dir(data_dir: &Path, a: &DataAsset) -> PathBuf {
    crate::manga_deps::deps_dir(data_dir).join(a.id).join(a.version)
}

/// The installed file (complete: it only gets its name after the size and SHA-256 matched).
pub fn installed_path(data_dir: &Path, a: &DataAsset) -> Option<PathBuf> {
    let p = asset_dir(data_dir, a).join(a.file);
    let len = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
    (len == a.size).then_some(p)
}

// ---------------------------------------------------------------------------------------------
// Context: the data folder and the Live Activity log, set by the server when it opens
// ---------------------------------------------------------------------------------------------

struct Ctx {
    data_dir: PathBuf,
    bus: Option<EventBus>,
}

fn ctx_slot() -> &'static RwLock<Option<Ctx>> {
    static CTX: OnceLock<RwLock<Option<Ctx>>> = OnceLock::new();
    CTX.get_or_init(|| RwLock::new(None))
}

/// Where tables live and where download lines go. The server calls this once it has opened.
pub fn init(data_dir: &Path, bus: Option<EventBus>) {
    if let Ok(mut slot) = ctx_slot().write() {
        *slot = Some(Ctx { data_dir: data_dir.to_path_buf(), bus });
    }
}

fn ctx_data_dir() -> Option<PathBuf> {
    ctx_slot().read().ok().and_then(|c| c.as_ref().map(|c| c.data_dir.clone()))
}

fn log(level: &str, text: String) {
    match level {
        "error" | "warn" => tracing::warn!("{text}"),
        _ => tracing::info!("{text}"),
    }
    let bus = ctx_slot().read().ok().and_then(|c| c.as_ref().and_then(|c| c.bus.clone()));
    if let Some(bus) = bus {
        bus.log_stage("system", "", "deps", level, "runtime_data", text, None);
    }
}

fn mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
}

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------

fn cell(id: &str) -> Option<&'static OnceLock<CoreBPE>> {
    static O200K: OnceLock<CoreBPE> = OnceLock::new();
    static CL100K: OnceLock<CoreBPE> = OnceLock::new();
    match id {
        "o200k_base" => Some(&O200K),
        "cl100k_base" => Some(&CL100K),
        _ => None,
    }
}

/// Build the encoder from a `.tiktoken` file (`<base64 token> <rank>` per line), with the special
/// tokens and split pattern tiktoken uses for that encoding.
pub fn parse_bpe(a: &DataAsset, text: &str) -> Result<CoreBPE> {
    let mut encoder: rustc_hash::FxHashMap<Vec<u8>, Rank> = Default::default();
    for (n, line) in text.lines().enumerate() {
        if line.is_empty() {
            continue;
        }
        let (tok, rank) = line.split_once(' ').ok_or_else(|| anyhow!("{} line {} is malformed", a.file, n + 1))?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(tok)
            .map_err(|e| anyhow!("{} line {}: {e}", a.file, n + 1))?;
        let rank: Rank = rank.trim().parse().map_err(|e| anyhow!("{} line {}: {e}", a.file, n + 1))?;
        encoder.insert(bytes, rank);
    }
    let mut special: rustc_hash::FxHashMap<String, Rank> = Default::default();
    match a.id {
        "o200k_base" => {
            special.insert("<|endoftext|>".into(), 199_999);
            special.insert("<|endofprompt|>".into(), 200_018);
            CoreBPE::new(encoder, special, tiktoken_rs::O200K_BASE_PAT_STR)
        }
        "cl100k_base" => {
            special.insert("<|endoftext|>".into(), 100_257);
            special.insert("<|fim_prefix|>".into(), 100_258);
            special.insert("<|fim_middle|>".into(), 100_259);
            special.insert("<|fim_suffix|>".into(), 100_260);
            special.insert("<|endofprompt|>".into(), 100_276);
            CoreBPE::new(encoder, special, CL100K_PAT_STR)
        }
        other => Err(anyhow!("{other} is not a tokenizer table")),
    }
}

/// Test builds (and crates that enable `embedded-tokenizers` for their tests) keep tiktoken-rs's
/// compiled-in tables so their token counts stay exact without a network. Release builds never do.
#[cfg(any(test, feature = "embedded-tokenizers"))]
fn embedded(a: &DataAsset) -> Option<CoreBPE> {
    match a.id {
        "o200k_base" => tiktoken_rs::o200k_base().ok(),
        "cl100k_base" => tiktoken_rs::cl100k_base().ok(),
        _ => None,
    }
}

#[cfg(not(any(test, feature = "embedded-tokenizers")))]
fn embedded(_a: &DataAsset) -> Option<CoreBPE> {
    None
}

/// The o200k_base encoder, or `None` while its table is not downloaded (a download starts then).
pub fn o200k() -> Option<&'static CoreBPE> {
    bpe(&O200K_BASE)
}

/// The encoder for `a`: loaded once from the installed file. When the file is missing this starts
/// its download in the background, logs the fallback once and returns `None`.
pub fn bpe(a: &'static DataAsset) -> Option<&'static CoreBPE> {
    let cell = cell(a.id)?;
    if let Some(b) = cell.get() {
        return Some(b);
    }
    static LOAD: Mutex<()> = Mutex::new(());
    let _guard = LOAD.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(b) = cell.get() {
        return Some(b);
    }
    let data_dir = ctx_data_dir();
    if let Some(path) = data_dir.as_deref().and_then(|d| installed_path(d, a)) {
        match std::fs::read_to_string(&path).map_err(anyhow::Error::from).and_then(|t| parse_bpe(a, &t)) {
            Ok(b) => {
                let _ = cell.set(b);
                return cell.get();
            }
            Err(e) => {
                log("warn", format!("{} at {} could not be read ({e}); downloading it again.", a.name, path.display()));
                let _ = std::fs::remove_file(&path);
            }
        }
    }
    if let Some(b) = embedded(a) {
        let _ = cell.set(b);
        return cell.get();
    }
    if let Some(dir) = data_dir {
        note_fallback(a);
        request(&dir, a, true);
    }
    None
}

fn note_fallback(a: &'static DataAsset) {
    static NOTED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if noted.contains(&a.id) {
        return;
    }
    noted.push(a.id);
    log("info", format!("{} is not downloaded yet; until it is, {}.", a.name, a.fallback));
}

/// Token estimate used while the o200k_base table is missing: Glossarion's `len(text) // 4`, with one
/// token per CJK, kana or Hangul character so Korean, Japanese and Chinese chunks don't grow 4x too big.
pub fn estimate_tokens(text: &str) -> usize {
    let (mut wide, mut other) = (0usize, 0usize);
    for c in text.chars() {
        if is_wide_script(c) {
            wide += 1;
        } else {
            other += 1;
        }
    }
    let n = wide + other / 4;
    if n == 0 && !text.is_empty() { 1 } else { n }
}

fn is_wide_script(c: char) -> bool {
    matches!(c as u32,
        0x1100..=0x11FF | 0x3040..=0x30FF | 0x3130..=0x318F | 0x3400..=0x4DBF | 0x4E00..=0x9FFF
        | 0xA960..=0xA97F | 0xAC00..=0xD7AF | 0xD7B0..=0xD7FF | 0xF900..=0xFAFF | 0xFF66..=0xFF9F
        | 0x20000..=0x2FA1F)
}

// ---------------------------------------------------------------------------------------------
// Downloads
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct Progress {
    pub running: bool,
    pub done_bytes: u64,
    pub error: Option<String>,
}

#[derive(Default)]
struct State {
    progress: Progress,
    failed_at: Option<Instant>,
    cancel: Option<CancellationToken>,
}

fn states() -> &'static Mutex<HashMap<&'static str, State>> {
    static S: OnceLock<Mutex<HashMap<&'static str, State>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(HashMap::new()))
}

fn update(id: &'static str, f: impl FnOnce(&mut State)) {
    let mut s = states().lock().unwrap_or_else(|e| e.into_inner());
    f(s.entry(id).or_default());
}

pub fn progress(id: &str) -> Progress {
    let s = states().lock().unwrap_or_else(|e| e.into_inner());
    s.get(id).map(|st| st.progress.clone()).unwrap_or_default()
}

/// Start downloading `a` in the background. `auto` (a feature needed it) waits out [`RETRY_AFTER`]
/// after a failure; a request from the user retries at once. Returns `false` when nothing started
/// (already installed, already running, waiting to retry, or no async runtime).
pub fn request(data_dir: &Path, a: &'static DataAsset, auto: bool) -> bool {
    if installed_path(data_dir, a).is_some() {
        return false;
    }
    let Ok(handle) = tokio::runtime::Handle::try_current() else {
        return false;
    };
    let token = {
        let mut s = states().lock().unwrap_or_else(|e| e.into_inner());
        let st = s.entry(a.id).or_default();
        if st.progress.running {
            return false;
        }
        if auto && st.failed_at.is_some_and(|t| t.elapsed() < RETRY_AFTER) {
            return false;
        }
        let t = CancellationToken::new();
        st.cancel = Some(t.clone());
        st.progress = Progress { running: true, done_bytes: 0, error: None };
        t
    };
    let dir = data_dir.to_path_buf();
    handle.spawn(async move {
        let result = install(&dir, a, &token).await;
        let cancelled = token.is_cancelled();
        update(a.id, |st| {
            st.progress.running = false;
            st.cancel = None;
            match &result {
                Ok(_) => {
                    st.failed_at = None;
                    st.progress.done_bytes = a.size;
                }
                Err(e) => {
                    st.failed_at = (!cancelled).then(Instant::now);
                    st.progress.error = Some(if cancelled { "Cancelled".into() } else { e.to_string() });
                }
            }
        });
    });
    true
}

/// Stop every running data download (finished files stay; a partial one resumes next time).
pub fn cancel_all() {
    let s = states().lock().unwrap_or_else(|e| e.into_inner());
    for st in s.values() {
        if let Some(t) = &st.cancel {
            t.cancel();
        }
    }
}

/// Download, check and install `a` now (no-op when installed).
pub async fn install(data_dir: &Path, a: &'static DataAsset, cancel: &CancellationToken) -> Result<PathBuf> {
    if let Some(p) = installed_path(data_dir, a) {
        return Ok(p);
    }
    let dest = asset_dir(data_dir, a).join(a.file);
    let host = a.url.split('/').nth(2).unwrap_or(a.url);
    log("info", format!("Downloading {} ({}) from {host}…", a.name, mb(a.size)));
    let client = download_client();
    let mut next_mark: u64 = 25;
    let mut on_bytes = |done: u64| {
        update(a.id, |st| st.progress.done_bytes = done);
        let pct = done.saturating_mul(100) / a.size.max(1);
        while next_mark < 100 && pct >= next_mark {
            log("info", format!("{}: {next_mark}% ({} of {})", a.name, mb(done), mb(a.size)));
            next_mark += 25;
        }
    };
    match download_verified(&client, a.url, &dest, Some(a.size), Some(a.sha256), cancel, &mut on_bytes).await {
        Ok(()) => {
            log("info", format!("{} installed in {} (size and SHA-256 checked).", a.name, dest.display()));
            Ok(dest)
        }
        Err(e) if cancel.is_cancelled() => {
            log("info", format!("{} download cancelled; it resumes where it stopped next time.", a.name));
            Err(e)
        }
        Err(e) => {
            log("warn", format!("{} could not be downloaded: {e}. Until it is, {}.", a.name, a.fallback));
            Err(e)
        }
    }
}

/// Before a translation: make sure the table is there, waiting for its download (at most two minutes,
/// or until the job is stopped). Without a data folder (tests) this does nothing.
pub async fn prepare(a: &'static DataAsset, cancel: &CancellationToken) {
    let Some(dir) = ctx_data_dir() else { return };
    if cell(a.id).and_then(|c| c.get()).is_some() || installed_path(&dir, a).is_some() {
        return;
    }
    if cfg!(any(test, feature = "embedded-tokenizers")) {
        return;
    }
    request(&dir, a, true);
    let deadline = Instant::now() + Duration::from_secs(120);
    while progress(a.id).running && Instant::now() < deadline && !cancel.is_cancelled() {
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// One row of `GET /api/runtime-deps`.
#[derive(Debug, Clone, Serialize)]
pub struct DataItem {
    #[serde(flatten)]
    pub asset: DataAsset,
    pub installed: bool,
    pub path: String,
    pub progress: Progress,
}

pub fn status(data_dir: &Path) -> Vec<DataItem> {
    ASSETS
        .iter()
        .map(|a| DataItem {
            asset: *a,
            installed: installed_path(data_dir, a).is_some(),
            path: asset_dir(data_dir, a).join(a.file).to_string_lossy().into_owned(),
            progress: progress(a.id),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    #[test]
    fn assets_are_pinned_and_live_under_deps() {
        for a in ASSETS {
            assert_eq!(a.sha256.len(), 64);
            assert!(a.sha256.starts_with(a.version));
            assert!(a.url.ends_with(a.file));
            if a.group == "tokenizer" {
                assert!(a.url.starts_with("https://openaipublic.blob.core.windows.net/encodings/"));
                assert!(a.size > 1_000_000);
            } else {
                // one pinned revision of the official sentence-transformers repository
                assert_eq!(a.group, "qa_embedding");
                assert!(a.url.starts_with(
                    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
                ));
            }
        }
        let ids: std::collections::HashSet<_> = ASSETS.iter().map(|a| asset_dir(Path::new("/d"), a)).collect();
        assert_eq!(ids.len(), ASSETS.len());
        let p = asset_dir(Path::new("/data"), &O200K_BASE);
        assert!(p.ends_with("deps/o200k_base/446a9538cb6c"));
    }

    #[test]
    fn a_partial_or_missing_file_is_not_installed() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(installed_path(tmp.path(), &CL100K_BASE).is_none());
        let dir = asset_dir(tmp.path(), &CL100K_BASE);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("cl100k_base.tiktoken.part"), b"abc").unwrap();
        assert!(installed_path(tmp.path(), &CL100K_BASE).is_none());
        std::fs::write(dir.join("cl100k_base.tiktoken"), b"short").unwrap();
        assert!(installed_path(tmp.path(), &CL100K_BASE).is_none());
        let st = status(tmp.path());
        assert_eq!(st.len(), ASSETS.len());
        assert!(st.iter().all(|i| !i.installed));
    }

    #[test]
    fn a_table_parsed_from_the_file_format_matches_tiktoken() {
        // The embedded table (test builds only) written out in the downloaded file's format.
        let reference = tiktoken_rs::o200k_base().unwrap();
        let sample = "Hello world, this is a test. 안녕하세요, 世界! <|endoftext|>";
        let mut lines = String::new();
        for rank in 0..199_998u32 {
            if let Ok(bytes) = reference.decode_bytes(&[rank]) {
                lines.push_str(&base64::engine::general_purpose::STANDARD.encode(bytes));
                lines.push(' ');
                lines.push_str(&rank.to_string());
                lines.push('\n');
            }
        }
        let parsed = parse_bpe(&O200K_BASE, &lines).unwrap();
        assert_eq!(parsed.encode_with_special_tokens(sample), reference.encode_with_special_tokens(sample));
        assert!(parse_bpe(&O200K_BASE, "not-a-line").is_err());
    }

    #[test]
    fn the_estimate_counts_cjk_per_character() {
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("a"), 1);
        assert_eq!(estimate_tokens("abcdefgh"), 2);
        assert_eq!(estimate_tokens("안녕하세요"), 5);
        assert_eq!(estimate_tokens("世界abcd"), 3);
    }
}
