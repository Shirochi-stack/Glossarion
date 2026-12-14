//! The QA scanner's performance caches (`qa_scanner_settings.cache_*`), like the `lru_cache`s
//! `scan_html_folder.configure_qa_cache` sets up for each scan: cleaned text, similarity ratios,
//! content signatures, semantic fingerprints and structural signatures. `cache_enabled` off
//! turns every cache off (size 0), a size of -1 is unbounded, and `cache_show_stats` logs the
//! hit / miss counts after the scan.

use serde_json::Value;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

/// The caches, in the order the statistics are printed.
pub const CACHE_NAMES: [&str; 5] =
    ["normalize_text", "similarity_ratio", "content_hashes", "semantic_fingerprint", "structural_signature"];

/// The size settings of the caches, in `CACHE_NAMES` order (-1 = unbounded).
const CACHE_SIZE_KEYS: [&str; 5] = [
    "qa_scanner_settings.cache_normalize_text",
    "qa_scanner_settings.cache_similarity_ratio",
    "qa_scanner_settings.cache_content_hashes",
    "qa_scanner_settings.cache_semantic_fingerprint",
    "qa_scanner_settings.cache_structural_signature",
];

/// PySide6 default sizes, in `CACHE_NAMES` order.
pub const DEFAULT_SIZES: [i64; 5] = [10000, 20000, 5000, 2000, 2000];

#[derive(Debug, Clone, PartialEq)]
pub struct CacheConfig {
    pub enabled: bool,
    pub show_stats: bool,
    /// `None` = unbounded (-1), else the most entries kept.
    pub sizes: [Option<usize>; 5],
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self { enabled: true, show_stats: false, sizes: DEFAULT_SIZES.map(|s| Some(s as usize)) }
    }
}

fn val_bool(v: &Value) -> Option<bool> {
    v.as_bool().or_else(|| {
        v.as_str().map(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
    })
}

impl CacheConfig {
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<Value>) -> Self {
        let mut c = Self::default();
        if let Some(v) = get("qa_scanner_settings.cache_enabled").as_ref().and_then(val_bool) {
            c.enabled = v;
        }
        if let Some(v) = get("qa_scanner_settings.cache_show_stats").as_ref().and_then(val_bool) {
            c.show_stats = v;
        }
        for (i, key) in CACHE_SIZE_KEYS.iter().enumerate() {
            let v = get(*key)
                .and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())));
            if let Some(n) = v {
                c.sizes[i] = if n < 0 { None } else { Some(n as usize) };
            }
        }
        c
    }

    /// The size a cache really gets: 0 while caching is off.
    fn effective(&self, i: usize) -> Option<usize> {
        if self.enabled {
            self.sizes[i]
        } else {
            Some(0)
        }
    }
}

/// A least-recently-used map from a 64-bit key to a value, with `lru_cache`-style counters.
#[derive(Debug)]
pub struct Lru<V> {
    cap: Option<usize>,
    map: HashMap<u64, (V, u64)>,
    order: BTreeMap<u64, u64>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
}

impl<V: Clone> Lru<V> {
    pub fn new(cap: Option<usize>) -> Self {
        Self { cap, map: HashMap::new(), order: BTreeMap::new(), tick: 0, hits: 0, misses: 0 }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn get(&mut self, key: u64) -> Option<V> {
        self.tick += 1;
        let tick = self.tick;
        match self.map.get_mut(&key) {
            Some((v, t)) => {
                self.order.remove(t);
                *t = tick;
                self.order.insert(tick, key);
                self.hits += 1;
                Some(v.clone())
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    pub fn put(&mut self, key: u64, value: V) {
        if self.cap == Some(0) {
            return;
        }
        self.tick += 1;
        if let Some((_, t)) = self.map.insert(key, (value, self.tick)) {
            self.order.remove(&t);
        }
        self.order.insert(self.tick, key);
        if let Some(cap) = self.cap {
            while self.map.len() > cap {
                if let Some((_, k)) = self.order.pop_first() {
                    self.map.remove(&k);
                } else {
                    break;
                }
            }
        }
    }
}

/// Every QA cache of one scan.
#[derive(Debug)]
pub struct QaCaches {
    pub normalize_text: Lru<String>,
    pub similarity_ratio: Lru<f64>,
    pub content_hashes: Lru<std::sync::Arc<std::collections::HashSet<String>>>,
    pub semantic_fingerprint: Lru<crate::hunter::SemanticFeatures>,
    pub structural_signature: Lru<crate::hunter::StructuralFeatures>,
}

impl QaCaches {
    pub fn new(cfg: &CacheConfig) -> Self {
        Self {
            normalize_text: Lru::new(cfg.effective(0)),
            similarity_ratio: Lru::new(cfg.effective(1)),
            content_hashes: Lru::new(cfg.effective(2)),
            semantic_fingerprint: Lru::new(cfg.effective(3)),
            structural_signature: Lru::new(cfg.effective(4)),
        }
    }

    /// `(name, hits, misses)` per cache.
    pub fn stats(&self) -> Vec<(&'static str, u64, u64)> {
        vec![
            (CACHE_NAMES[0], self.normalize_text.hits, self.normalize_text.misses),
            (CACHE_NAMES[1], self.similarity_ratio.hits, self.similarity_ratio.misses),
            (CACHE_NAMES[2], self.content_hashes.hits, self.content_hashes.misses),
            (CACHE_NAMES[3], self.semantic_fingerprint.hits, self.semantic_fingerprint.misses),
            (CACHE_NAMES[4], self.structural_signature.hits, self.structural_signature.misses),
        ]
    }
}

fn global() -> &'static Mutex<QaCaches> {
    static G: OnceLock<Mutex<QaCaches>> = OnceLock::new();
    G.get_or_init(|| Mutex::new(QaCaches::new(&CacheConfig::default())))
}

/// `configure_qa_cache`: new, empty caches with the given sizes (done at the start of each scan).
pub fn configure(cfg: &CacheConfig) {
    if let Ok(mut g) = global().lock() {
        *g = QaCaches::new(cfg);
    }
}

/// Run `f` on the scan's caches.
pub fn with<R>(f: impl FnOnce(&mut QaCaches) -> R) -> R {
    let mut g = global().lock().unwrap_or_else(|e| e.into_inner());
    f(&mut g)
}

/// The cache statistics lines `cache_show_stats` logs after a scan.
pub fn stats_lines() -> Vec<String> {
    with(|c| c.stats())
        .into_iter()
        .map(|(name, hits, misses)| {
            let total = hits + misses;
            let rate = if total > 0 { hits as f64 / total as f64 * 100.0 } else { 0.0 };
            format!("  {name}: {hits} hits, {misses} misses ({rate:.1}% hit rate)")
        })
        .collect()
}

pub fn key_of<T: Hash + ?Sized>(parts: &[&T]) -> u64 {
    let mut h = DefaultHasher::new();
    for p in parts {
        p.hash(&mut h);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_reads_sizes_enabled_and_stats() {
        let c = CacheConfig::from_lookup(&|_| None);
        assert_eq!(c, CacheConfig::default());
        let c = CacheConfig::from_lookup(&|k| match k {
            "qa_scanner_settings.cache_enabled" => Some(Value::Bool(false)),
            "qa_scanner_settings.cache_show_stats" => Some(Value::Bool(true)),
            "qa_scanner_settings.cache_similarity_ratio" => Some(Value::from(-1)),
            "qa_scanner_settings.cache_normalize_text" => Some(Value::from(3)),
            "qa_scanner_settings.cache_content_hashes" => Some(Value::from(7)),
            "qa_scanner_settings.cache_semantic_fingerprint" => Some(Value::from(8)),
            "qa_scanner_settings.cache_structural_signature" => Some(Value::from(9)),
            _ => None,
        });
        assert!(!c.enabled && c.show_stats);
        assert_eq!(c.sizes, [Some(3), None, Some(7), Some(8), Some(9)]);
        // Caching off: every cache has size 0.
        assert_eq!(c.effective(1), Some(0));
    }

    #[test]
    fn lru_evicts_least_recently_used_and_counts() {
        let mut l: Lru<u32> = Lru::new(Some(2));
        l.put(1, 10);
        l.put(2, 20);
        assert_eq!(l.get(1), Some(10));
        l.put(3, 30); // evicts 2
        assert_eq!(l.get(2), None);
        assert_eq!(l.get(3), Some(30));
        assert_eq!((l.hits, l.misses, l.len()), (2, 1, 2));
        let mut off: Lru<u32> = Lru::new(Some(0));
        off.put(1, 1);
        assert_eq!(off.get(1), None);
        assert!(off.is_empty());
        let mut unbounded: Lru<u32> = Lru::new(None);
        for i in 0..100 {
            unbounded.put(i, i as u32);
        }
        assert_eq!(unbounded.len(), 100);
    }
}
