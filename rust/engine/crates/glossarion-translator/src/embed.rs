//! Sentence embeddings for the QA Scanner's silent truncation check
//! (`qa_scanner_settings.truncation_embed_threshold`), ported from `scan_html_folder.py`'s
//! `SentenceTransformer("all-MiniLM-L6-v2").encode([...])` onto ONNX Runtime.
//!
//! The model is the ONNX export the sentence-transformers repository ships (`onnx/model.onnx`, the
//! same weights), with its WordPiece vocabulary: [`runtime_data::MINILM_ONNX`] and
//! [`runtime_data::MINILM_VOCAB`], pinned by size and SHA-256. They are never downloaded on their
//! own: the user picks them on the Optional downloads screen. Until they are there the check takes
//! PySide6's no-embedding branch (`cheap_only_fallback`), as PySide6 does without
//! sentence-transformers. ONNX Runtime is the build the manga and NER models load
//! ([`crate::manga_deps`]); when it is missing it is downloaded first, as for the NER model.
//!
//! `encode` does what the model's sentence-transformers modules do: the uncased BERT tokenizer
//! (lower case, accents stripped, `max_seq_length` 256 with `[CLS]` / `[SEP]`), the transformer,
//! mean pooling over the attention mask, L2 normalisation.

use crate::name_check::{basic_words, WordPiece};
use crate::runtime_data::{self, MINILM_ONNX, MINILM_VOCAB};
use anyhow::{anyhow, Result};
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use tokio_util::sync::CancellationToken;

/// `sentence_bert_config.json` `max_seq_length` of all-MiniLM-L6-v2.
pub const MAX_SEQ_LENGTH: usize = 256;

/// The BERT normalizer of the uncased tokenizer (`do_lower_case`, accents stripped: NFD, then the
/// nonspacing marks removed).
pub fn uncased(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    static MN: OnceLock<Regex> = OnceLock::new();
    let mn = MN.get_or_init(|| Regex::new(r"\p{Mn}").expect("valid pattern"));
    let nfd: String = text.to_lowercase().nfd().collect();
    mn.replace_all(&nfd, "").into_owned()
}

/// The token ids of `text`: `[CLS]`, its WordPiece ids (cut to fit), `[SEP]`.
pub fn token_ids(wordpiece: &WordPiece, text: &str) -> Vec<i64> {
    let (cls, sep) = wordpiece.cls_sep();
    let norm = uncased(text);
    let mut ids = vec![cls];
    'words: for (start, end) in basic_words(&norm) {
        for id in wordpiece.pieces(&norm[start..end]) {
            if ids.len() >= MAX_SEQ_LENGTH - 1 {
                break 'words;
            }
            ids.push(id);
        }
    }
    ids.push(sep);
    ids
}

/// Mean pooling of the token embeddings `hidden` (`n` tokens of `dim`, every token attended), then
/// L2 normalisation (the model's `Pooling` and `Normalize` modules).
pub fn mean_pool_normalize(hidden: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; dim];
    if n == 0 || dim == 0 {
        return out;
    }
    for t in 0..n {
        for (o, v) in out.iter_mut().zip(&hidden[t * dim..(t + 1) * dim]) {
            *o += *v;
        }
    }
    for o in out.iter_mut() {
        *o /= n as f32;
    }
    let norm = out.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    for o in out.iter_mut() {
        *o /= norm;
    }
    out
}

pub struct SentenceEmbedder {
    wordpiece: WordPiece,
    session: Mutex<Session>,
}

impl SentenceEmbedder {
    /// Load the model and vocabulary on the CPU. ONNX Runtime must be loaded
    /// ([`crate::manga_deps::ensure_ort`]).
    pub fn load(model: &Path, vocab: &Path) -> Result<Self> {
        let wordpiece = WordPiece::from_vocab(&std::fs::read_to_string(vocab)?)?;
        let threads = std::thread::available_parallelism().map(|n| n.get().min(4)).unwrap_or(2);
        let session = Session::builder()
            .map_err(|e| anyhow!("ONNX Runtime unavailable: {e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("ONNX Runtime thread setup failed: {e}"))?
            .commit_from_file(model)
            .map_err(|e| anyhow!("cannot load model {}: {e}", model.display()))?;
        Ok(Self { wordpiece, session: Mutex::new(session) })
    }

    /// `SentenceTransformer.encode` of one text: its normalised sentence embedding.
    pub fn encode(&self, text: &str) -> Result<Vec<f32>> {
        let ids = token_ids(&self.wordpiece, text);
        let n = ids.len();
        let shape = vec![1i64, n as i64];
        let tensor = |data: Vec<i64>| Tensor::from_array((shape.clone(), data)).map_err(|e| anyhow!("embedding input: {e}"));
        let mut session = self.session.lock().map_err(|_| anyhow!("embedding session poisoned"))?;
        let outputs = session
            .run(ort::inputs![
                "input_ids" => tensor(ids)?,
                "attention_mask" => tensor(vec![1; n])?,
                "token_type_ids" => tensor(vec![0; n])?
            ])
            .map_err(|e| anyhow!("embedding model failed: {e}"))?;
        let (out_shape, hidden) = outputs[0].try_extract_tensor::<f32>().map_err(|e| anyhow!("embedding output: {e}"))?;
        let dims: Vec<i64> = out_shape.iter().copied().collect();
        let dim = dims.last().copied().unwrap_or(0).max(0) as usize;
        if dims.len() != 3 || dim == 0 || hidden.len() < n * dim {
            return Err(anyhow!("unexpected embedding output shape {dims:?}"));
        }
        Ok(mean_pool_normalize(&hidden[..n * dim], n, dim))
    }

    /// Cosine similarity of two texts' embeddings (`cosine_similarity([e0], [e1])`).
    pub fn similarity(&self, a: &str, b: &str) -> Result<f64> {
        let (ea, eb) = (self.encode(a)?, self.encode(b)?);
        Ok(glossarion_qa::file_checks::cosine_similarity(&ea, &eb))
    }
}

/// Whether the model files were downloaded (Optional downloads).
pub fn model_installed(data_dir: &Path) -> bool {
    runtime_data::installed_path(data_dir, &MINILM_ONNX).is_some() && runtime_data::installed_path(data_dir, &MINILM_VOCAB).is_some()
}

/// What the silent truncation check compares borderline tails with.
pub enum Embedder {
    Ready(Arc<SentenceEmbedder>),
    /// Not downloaded, or ONNX Runtime cannot run here: the cheap score alone decides.
    Unavailable(String),
    /// The model is there but did not load: borderline tails are not flagged.
    Failed(String),
}

/// The embedder of this data folder, loaded once per process. Does not download the model: that
/// is the user's choice on the Optional downloads screen.
pub async fn prepare(data_dir: &Path, log: &(dyn Fn(String) + Sync), cancel: &CancellationToken) -> Embedder {
    static LOADED: OnceLock<Mutex<Option<Arc<SentenceEmbedder>>>> = OnceLock::new();
    let slot = LOADED.get_or_init(|| Mutex::new(None));
    if let Some(e) = slot.lock().ok().and_then(|g| g.clone()) {
        return Embedder::Ready(e);
    }
    let (Some(model), Some(vocab)) = (
        runtime_data::installed_path(data_dir, &MINILM_ONNX),
        runtime_data::installed_path(data_dir, &MINILM_VOCAB),
    ) else {
        return Embedder::Unavailable(format!(
            "{} is not downloaded (Settings > Optional downloads > QA sentence embeddings)",
            MINILM_ONNX.name
        ));
    };
    if let Err(e) = crate::name_check::ensure_runtime(data_dir, "the silent truncation check's embedding model", log, cancel).await {
        return Embedder::Unavailable(format!("ONNX Runtime: {e}"));
    }
    log("   🔄 Loading embedding model for truncation detection (first use)...".into());
    let loaded = tokio::task::spawn_blocking(move || SentenceEmbedder::load(&model, &vocab))
        .await
        .map_err(|e| anyhow!("{e}"))
        .and_then(|r| r);
    match loaded {
        Ok(e) => {
            let e = Arc::new(e);
            if let Ok(mut g) = slot.lock() {
                *g = Some(e.clone());
            }
            Embedder::Ready(e)
        }
        Err(e) => Embedder::Failed(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> WordPiece {
        let words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "cafe", "hero", "##es", ",", "!", "日", "本"];
        WordPiece::from_vocab(&words.join("\n")).unwrap()
    }

    #[test]
    fn the_uncased_tokenizer_lowers_strips_accents_and_splits() {
        assert_eq!(uncased("Café HÉROS"), "cafe heros");
        // BERT ids: [CLS]=2, [SEP]=3; "heroes" -> hero ##es; CJK characters are words of their own
        assert_eq!(token_ids(&vocab(), "The CAFÉ, heroes!"), vec![2, 4, 5, 8, 6, 7, 9, 3]);
        assert_eq!(token_ids(&vocab(), "日本"), vec![2, 10, 11, 3]);
        assert_eq!(token_ids(&vocab(), "zebra"), vec![2, 1, 3]);
    }

    #[test]
    fn long_texts_are_cut_to_the_sequence_length() {
        let text = "the ".repeat(1000);
        let ids = token_ids(&vocab(), &text);
        assert_eq!(ids.len(), MAX_SEQ_LENGTH);
        assert_eq!((ids[0], ids[MAX_SEQ_LENGTH - 1]), (2, 3));
    }

    #[test]
    fn pooling_averages_tokens_and_normalises() {
        let hidden = [1.0, 0.0, 3.0, 4.0];
        let e = mean_pool_normalize(&hidden, 2, 2);
        // mean (2, 2) -> unit length
        assert!((e[0] - 0.707_106_8).abs() < 1e-6 && (e[1] - 0.707_106_8).abs() < 1e-6);
        assert_eq!(mean_pool_normalize(&[], 0, 3), vec![0.0; 3]);
    }

    #[tokio::test]
    async fn the_model_is_only_used_once_downloaded() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(!model_installed(tmp.path()));
        let e = prepare(tmp.path(), &|_: String| {}, &CancellationToken::new()).await;
        assert!(matches!(e, Embedder::Unavailable(ref why) if why.contains("not downloaded")));
    }
}
