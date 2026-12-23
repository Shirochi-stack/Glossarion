//! Same-character links in the Relations Tracker (`relations_tracker.json` next to the glossary).
//!
//! A glossary often has several entries for ONE character (a full name, a nickname, a title). The
//! link is the boolean `"same_character": true` on `entries[MAIN]["relations"][ALIAS]` (the format
//! the Python app writes too): ALIAS is another name of MAIN. A relation object may exist only to
//! carry the flag (no occurrences). The tracker is kept as a `serde_json::Value`, so every key this
//! module does not know round-trips when it rewrites the file.
//!
//! Groups are the union of the flagged pairs; a group's main is the name that is never an alias
//! (ties and cycles: most aliases, then the earliest first chapter, then key order).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Map, Value};

pub use crate::gender_tracking::tracker_key;

pub const TRACKER_BASENAME: &str = "relations_tracker.json";
pub const TRACKER_SUFFIX: &str = "_relations_tracker.json";
/// The flag on `entries[MAIN].relations[ALIAS]`.
pub const SAME_CHARACTER_KEY: &str = "same_character";
/// "Glossarion: enable relations tracker".
pub const CONFIG_ENABLE: &str = "glossary_enable_relations_tracker";

/// Relation labels that say the target is another name of the same character (case-insensitive).
pub const ALIAS_LABELS: [&str; 6] = ["nickname", "title", "alias", "designation", "other name", "same character"];

static TRACKER_LOCK: Mutex<()> = Mutex::new(());

/// A relation label that marks an alias (Nickname / Title / Alias / Designation / Other name /
/// Same character, any case).
pub fn is_alias_label(label: &str) -> bool {
    let l = label.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
    ALIAS_LABELS.contains(&l.as_str())
}

/// `tracker_path_for_glossary`: `X_glossary.csv` -> `X_relations_tracker.json`; `glossary.*` ->
/// `relations_tracker.json` (next to the gender tracker).
pub fn tracker_path_for_glossary(glossary_path: &Path) -> PathBuf {
    let dir = glossary_path.parent().map(Path::to_path_buf).unwrap_or_default();
    let stem = glossary_path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    if stem.eq_ignore_ascii_case("glossary") {
        return dir.join(TRACKER_BASENAME);
    }
    let stem = stem.strip_suffix("_glossary").map(str::to_string).unwrap_or(stem);
    dir.join(format!("{stem}{TRACKER_SUFFIX}"))
}

/// The tracker for a glossary, or None when it is missing or unreadable.
pub fn load_for_glossary(glossary_path: &Path) -> Option<Value> {
    read_tracker(&tracker_path_for_glossary(glossary_path))
}

/// A tracker file (BOM tolerated) when it is a JSON object.
pub fn read_tracker(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: Value = serde_json::from_str(text.trim_start_matches('\u{feff}')).ok()?;
    v.is_object().then_some(v)
}

fn is_flagged(rel: &Value) -> bool {
    match rel.get(SAME_CHARACTER_KEY) {
        Some(Value::Bool(b)) => *b,
        _ => false,
    }
}

/// `(main key, alias key)` of every same-character link, in key order.
pub fn same_character_pairs(tracker: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(entries) = tracker.get("entries").and_then(Value::as_object) else {
        return out;
    };
    for (key, item) in entries {
        let Some(rels) = item.get("relations").and_then(Value::as_object) else { continue };
        for (tkey, rel) in rels {
            if tkey != key && !tkey.is_empty() && is_flagged(rel) {
                out.push((key.clone(), tkey.clone()));
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// One character under several names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterGroup {
    /// The main name's tracker key.
    pub main: String,
    /// The other names' tracker keys (key order), without the main.
    pub aliases: Vec<String>,
}

fn chapter_num(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64().filter(|f| !f.is_nan()),
        Value::String(s) => s.trim().parse::<f64>().ok().filter(|f| !f.is_nan()),
        _ => None,
    }
}

/// The first chapter a name's relations were seen in (infinity when never).
fn first_chapter(tracker: &Value, key: &str) -> f64 {
    let mut best = f64::INFINITY;
    let rels = tracker
        .get("entries")
        .and_then(|e| e.get(key))
        .and_then(|i| i.get("relations"))
        .and_then(Value::as_object);
    for rel in rels.into_iter().flat_map(|r| r.values()) {
        for o in rel.get("occurrences").and_then(Value::as_array).into_iter().flatten() {
            if let Some(n) = chapter_num(o.get("chapter_num")) {
                best = best.min(n);
            }
        }
    }
    best
}

/// The linked groups (by main key).
pub fn character_groups(tracker: &Value) -> Vec<CharacterGroup> {
    let pairs = same_character_pairs(tracker);
    if pairs.is_empty() {
        return Vec::new();
    }
    // union-find over the keys
    let mut parent: BTreeMap<String, String> = BTreeMap::new();
    fn find(parent: &mut BTreeMap<String, String>, k: &str) -> String {
        let mut root = k.to_string();
        while let Some(p) = parent.get(&root) {
            if *p == root {
                break;
            }
            root = p.clone();
        }
        // path compression
        let mut cur = k.to_string();
        while cur != root {
            let next = parent.get(&cur).cloned().unwrap_or_else(|| root.clone());
            parent.insert(cur, root.clone());
            cur = next;
        }
        root
    }
    for (a, b) in &pairs {
        parent.entry(a.clone()).or_insert_with(|| a.clone());
        parent.entry(b.clone()).or_insert_with(|| b.clone());
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent.insert(hi, lo);
        }
    }
    let keys: Vec<String> = parent.keys().cloned().collect();
    let mut components: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for k in keys {
        let root = find(&mut parent, &k);
        components.entry(root).or_default().insert(k);
    }
    let mut alias_count: HashMap<&str, usize> = HashMap::new();
    let mut is_alias: BTreeSet<&str> = BTreeSet::new();
    for (main, alias) in &pairs {
        *alias_count.entry(main.as_str()).or_insert(0) += 1;
        is_alias.insert(alias.as_str());
    }
    let mut groups: Vec<CharacterGroup> = Vec::new();
    for members in components.values() {
        let mut candidates: Vec<&String> = members.iter().filter(|m| !is_alias.contains(m.as_str())).collect();
        if candidates.is_empty() {
            candidates = members.iter().collect();
        }
        if candidates.len() > 1 {
            let max_aliases = candidates.iter().map(|c| alias_count.get(c.as_str()).copied().unwrap_or(0)).max().unwrap_or(0);
            candidates.retain(|c| alias_count.get(c.as_str()).copied().unwrap_or(0) == max_aliases);
        }
        if candidates.len() > 1 {
            let firsts: Vec<f64> = candidates.iter().map(|c| first_chapter(tracker, c)).collect();
            let earliest = firsts.iter().cloned().fold(f64::INFINITY, f64::min);
            candidates = candidates.into_iter().zip(firsts).filter(|(_, f)| *f == earliest).map(|(c, _)| c).collect();
        }
        // members is a BTreeSet: the candidates are in key order
        let main = candidates[0].clone();
        let aliases = members.iter().filter(|m| **m != main).cloned().collect();
        groups.push(CharacterGroup { main, aliases });
    }
    groups.sort_by(|a, b| a.main.cmp(&b.main));
    groups
}

/// `{alias key: main key}` for every linked name that is not its group's main.
pub fn alias_to_main(tracker: &Value) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for g in character_groups(tracker) {
        for a in g.aliases {
            out.insert(a, g.main.clone());
        }
    }
    out
}

/// A relation object that only carried the flag (no occurrences, nothing else of its own).
fn flag_only(rel: &Value) -> bool {
    let Some(obj) = rel.as_object() else { return true };
    let empty_occurrences = obj.get("occurrences").and_then(Value::as_array).map(|a| a.is_empty()).unwrap_or(true);
    empty_occurrences
        && obj.keys().all(|k| matches!(k.as_str(), "target_raw" | "target_translated" | "occurrences"))
}

/// Remove the flag on `entries[from].relations[to]` (and the relation object when it held only the
/// flag). True when something changed.
fn clear_flag(tracker: &mut Value, from: &str, to: &str) -> bool {
    let Some(rels) = tracker
        .get_mut("entries")
        .and_then(|e| e.get_mut(from))
        .and_then(|i| i.get_mut("relations"))
        .and_then(Value::as_object_mut)
    else {
        return false;
    };
    let Some(rel) = rels.get_mut(to).and_then(Value::as_object_mut) else {
        return false;
    };
    if rel.remove(SAME_CHARACTER_KEY).is_none() {
        return false;
    }
    if flag_only(&Value::Object(rel.clone())) {
        rels.remove(to);
    }
    true
}

/// Link (`linked`) ALIAS as another name of MAIN, or unlink the two (both directions). Names are
/// raw names or tracker keys. Err when a name is empty or both are the same.
pub fn set_same_character(tracker: &mut Value, main_raw: &str, alias_raw: &str, linked: bool) -> Result<bool, String> {
    let (main, alias) = (tracker_key(main_raw), tracker_key(alias_raw));
    if main.is_empty() || alias.is_empty() {
        return Err("Both names are needed".into());
    }
    if main == alias {
        return Err("A name cannot be linked to itself".into());
    }
    if !linked {
        let a = clear_flag(tracker, &main, &alias);
        let b = clear_flag(tracker, &alias, &main);
        return Ok(a || b);
    }
    // the reverse link would make a cycle: this one replaces it
    clear_flag(tracker, &alias, &main);
    if !tracker.is_object() {
        *tracker = json!({});
    }
    let root = tracker.as_object_mut().expect("object");
    if !root.get("entries").is_some_and(Value::is_object) {
        root.insert("entries".into(), json!({}));
    }
    let entries = root.get_mut("entries").and_then(Value::as_object_mut).expect("entries");
    let item = entries.entry(main.clone()).or_insert_with(|| json!({"raw_name": main_raw.trim()}));
    if !item.is_object() {
        *item = json!({"raw_name": main_raw.trim()});
    }
    let item = item.as_object_mut().expect("object");
    if !item.get("relations").is_some_and(Value::is_object) {
        item.insert("relations".into(), json!({}));
    }
    let rels = item.get_mut("relations").and_then(Value::as_object_mut).expect("relations");
    let rel = rels.entry(alias.clone()).or_insert_with(|| json!({"target_raw": alias_raw.trim(), "occurrences": []}));
    if !rel.is_object() {
        *rel = json!({"target_raw": alias_raw.trim(), "occurrences": []});
    }
    let rel: &mut Map<String, Value> = rel.as_object_mut().expect("object");
    let changed = rel.get(SAME_CHARACTER_KEY) != Some(&Value::Bool(true));
    rel.insert(SAME_CHARACTER_KEY.into(), Value::Bool(true));
    Ok(changed)
}

/// Load, link / unlink, write (atomically; the keys this module does not know are kept).
pub fn update_tracker_file(path: &Path, main_raw: &str, alias_raw: &str, linked: bool) -> Result<bool, String> {
    let _guard = TRACKER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tracker = read_tracker(path).ok_or_else(|| "The relations tracker could not be read".to_string())?;
    let changed = set_same_character(&mut tracker, main_raw, alias_raw, linked)?;
    if changed {
        if let Some(obj) = tracker.as_object_mut() {
            obj.insert(
                "updated_at".into(),
                json!(chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()),
            );
        }
        let text = serde_json::to_string_pretty(&tracker).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, path).map_err(|e| e.to_string())?;
    }
    Ok(changed)
}

// ── Glossary refinement and the relations column (`relations_tracking.refinement_cells` /
// `record_refinement_links`) ─────────────────────────────────────────────────────────────────────
// With the Relations Tracker on, the Glossary Refinement sends each row's relations column filled
// from the tracker (the glossary file never holds the column) and records back the pairs the
// response adds, such as an alias row's `main raw_name: Nickname`, which also makes the two the
// same character.

const QUOTES: &str = "\"'`“”‘’「」『』«»";
const MAX_LABEL_CHARS: usize = 60;
const MAX_LABEL_WORDS: usize = 8;
const MAX_NAME_CHARS: usize = 80;
const LABEL_SIMILARITY: f64 = 0.85;
/// `FILLER_LABELS`: labels that name no real relationship (dropped when a cell is recorded).
const FILLER_LABELS: [&str; 8] = ["acquaintance", "stranger", "unknown", "none", "n/a", "surname", "same person", "self"];
/// `_QUALIFIERS`: a label that only adds one of these to another names a different relationship.
const QUALIFIERS: [&str; 13] = [
    "ex", "former", "late", "step", "half", "future", "fake", "adoptive", "adopted", "foster", "sworn", "co", "vice",
];
const BIG: f64 = 1e18;

fn is_quote(c: char) -> bool {
    QUOTES.contains(c)
}

/// `_strip_quotes`.
fn strip_quotes(text: &str) -> String {
    let mut text: String = text.trim().to_string();
    loop {
        let chars: Vec<char> = text.chars().collect();
        if chars.len() >= 2 && is_quote(chars[0]) && is_quote(chars[chars.len() - 1]) {
            text = chars[1..chars.len() - 1].iter().collect::<String>().trim().to_string();
        } else {
            break;
        }
    }
    text.trim_matches(is_quote).trim().to_string()
}

/// `parse_relations_cell`: `"도현: Older Brother; 하린: Best Friend"` -> `[("도현", "Older Brother"),
/// ("하린", "Best Friend")]`.
pub fn parse_relations_cell(text: &str) -> Vec<(String, String)> {
    let cell = strip_quotes(&text.replace('；', ";").replace('：', ":"));
    if cell.is_empty() {
        return Vec::new();
    }
    let mut pieces: Vec<String> = Vec::new();
    for chunk in cell.split([';', '\n', '\r']).filter(|c| !c.is_empty()) {
        if chunk.matches(':').count() > 1 {
            // "A: Father, B: Mother" -- commas used as the item separator.
            pieces.extend(chunk.split([',', '，', '、']).map(str::to_string));
        } else {
            pieces.push(chunk.to_string());
        }
    }
    let mut result = Vec::new();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for piece in pieces {
        let piece = strip_quotes(&piece);
        let Some((target, label)) = piece.split_once(':') else { continue };
        let target = strip_quotes(target);
        let label = strip_quotes(label);
        let label = label.trim_end_matches(['.', '。']).trim().to_string();
        if target.is_empty() || label.is_empty() || label.contains(':') {
            continue;
        }
        if target.chars().count() > MAX_NAME_CHARS || label.chars().count() > MAX_LABEL_CHARS {
            continue;
        }
        if label.split_whitespace().count() > MAX_LABEL_WORDS {
            continue;
        }
        if !seen.insert(tracker_key(&target)) {
            continue;
        }
        result.push((target, label));
    }
    result
}

/// `_label_key`: case-folded letters and digits only (PySide6 also applies NFKC first).
fn label_key(label: &str) -> String {
    let text = label.to_lowercase();
    let key: String = text.chars().filter(|c| c.is_alphanumeric()).collect();
    if key.is_empty() {
        text.trim().to_string()
    } else {
        key
    }
}

/// `is_filler_label`.
pub fn is_filler_label(label: &str) -> bool {
    let key = label_key(label);
    FILLER_LABELS.iter().any(|f| label_key(f) == key)
}

fn label_words(label: &str) -> Vec<String> {
    static WORD: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let re = WORD.get_or_init(|| regex::Regex::new(r"\w+").expect("word pattern"));
    let text = label.to_lowercase();
    re.find_iter(&text).map(|m| m.as_str().to_string()).collect()
}

/// `_differs_by_qualifier`.
fn differs_by_qualifier(a: &str, b: &str, ka: &str, kb: &str) -> bool {
    let (wa, wb) = (label_words(a), label_words(b));
    let (short_words, long_words) = if wb.len() < wa.len() { (wb, wa) } else { (wa, wb) };
    if short_words.len() < long_words.len() {
        let mut extra = long_words.clone();
        for word in &short_words {
            if let Some(pos) = extra.iter().position(|w| w == word) {
                extra.remove(pos);
            }
        }
        if extra.len() == long_words.len() - short_words.len() && extra.iter().all(|w| QUALIFIERS.contains(&w.as_str())) {
            return true;
        }
    }
    let (short_key, long_key) = if kb.chars().count() < ka.chars().count() { (kb, ka) } else { (ka, kb) };
    long_key.ends_with(short_key) && QUALIFIERS.contains(&&long_key[..long_key.len() - short_key.len()])
}

/// `difflib.SequenceMatcher(None, a, b).ratio()` (no junk; the "popular element" heuristic for
/// sequences of 200 or more items included).
pub(crate) fn sequence_ratio(a: &[char], b: &[char]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, c) in b.iter().enumerate() {
        b2j.entry(*c).or_default().push(j);
    }
    if b.len() >= 200 {
        let ntest = b.len() / 100 + 1;
        b2j.retain(|_, idxs| idxs.len() <= ntest);
    }
    fn longest(a: &[char], b: &[char], b2j: &HashMap<char, Vec<usize>>, alo: usize, ahi: usize, blo: usize, bhi: usize) -> (usize, usize, usize) {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for (i, ch) in a.iter().enumerate().take(ahi).skip(alo) {
            let mut new: HashMap<usize, usize> = HashMap::new();
            for &j in b2j.get(ch).map(Vec::as_slice).unwrap_or(&[]) {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = if j == 0 { 0 } else { j2len.get(&(j - 1)).copied().unwrap_or(0) } + 1;
                new.insert(j, k);
                if k > bestsize {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    bestsize = k;
                }
            }
            j2len = new;
        }
        while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    }
    let mut matched = 0usize;
    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest(a, b, &b2j, alo, ahi, blo, bhi);
        if k > 0 {
            matched += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    2.0 * matched as f64 / total as f64
}

/// `labels_equivalent`: the same relationship written another way (Older sister / Older Sister).
pub fn labels_equivalent(a: &str, b: &str) -> bool {
    let (ka, kb) = (label_key(a), label_key(b));
    if ka == kb {
        return true;
    }
    if ka.is_empty() || kb.is_empty() {
        return false;
    }
    if differs_by_qualifier(a, b, &ka, &kb) {
        return false;
    }
    let (ca, cb): (Vec<char>, Vec<char>) = (ka.chars().collect(), kb.chars().collect());
    sequence_ratio(&ca, &cb) >= LABEL_SIMILARITY
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        _ => false,
    }
}

/// `str(value)` of a chapter number as Python prints it (None for a missing one).
fn py_str(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True".into() } else { "False".into() },
        Some(other) => other.to_string(),
    }
}

fn basename(file: &str) -> String {
    file.rsplit(['/', '\\']).next().unwrap_or("").to_string()
}

fn file_number(file: &str) -> Option<f64> {
    let digits: String = file.chars().skip_while(|c| !c.is_ascii_digit()).take_while(char::is_ascii_digit).collect();
    digits.parse::<f64>().ok()
}

/// `_chapter_sort_key`: chapter_index, chapter_num, the number in the file name, the file.
fn chapter_sort_key(record: &Value) -> (f64, f64, f64, String) {
    let file = record.get("chapter_file").and_then(Value::as_str).unwrap_or("").to_string();
    (
        chapter_num(record.get("chapter_index")).unwrap_or(BIG),
        chapter_num(record.get("chapter_num")).unwrap_or(BIG),
        file_number(&file).unwrap_or(BIG),
        file,
    )
}

fn key_less(a: &(f64, f64, f64, String), b: &(f64, f64, f64, String)) -> bool {
    a.partial_cmp(b) == Some(std::cmp::Ordering::Less)
}

/// `_same_chapter`.
fn same_chapter(num_a: Option<&Value>, file_a: Option<&Value>, num_b: Option<&Value>, file_b: Option<&Value>) -> bool {
    let same = match (chapter_num(num_a), chapter_num(num_b)) {
        (Some(a), Some(b)) => a == b,
        _ => py_str(num_a) == py_str(num_b),
    };
    let fa = basename(file_a.and_then(Value::as_str).unwrap_or(""));
    let fb = basename(file_b.and_then(Value::as_str).unwrap_or(""));
    same && (fa.is_empty() || fb.is_empty() || fa == fb)
}

fn records<'a>(edits: &'a Value, name: &str) -> &'a [Value] {
    edits.get(name).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn on_edge(record: &Value, key: &str, tkey: &str) -> bool {
    record.get("entry").and_then(Value::as_str) == Some(key) && record.get("target").and_then(Value::as_str) == Some(tkey)
}

/// `_edit_verdict`: the label recorded for `label` on entry `key` -> target `tkey` given the user's
/// edits in the tracker (corrections, ignores, removed names, ignored pairs), or None when dropped.
fn edit_verdict(tracker: &Value, key: &str, tkey: &str, label: &str, num: Option<&Value>, file: Option<&Value>) -> Option<String> {
    let Some(edits) = tracker.get("edits").filter(|e| e.is_object()) else {
        return Some(label.to_string());
    };
    let removed = |k: &str| records(edits, "removed").iter().any(|r| r.as_str() == Some(k));
    let mut wanted = [key.to_string(), tkey.to_string()];
    wanted.sort();
    let pair_ignored = records(edits, "ignored_pairs").iter().any(|p| {
        p.as_array().is_some_and(|items| {
            let mut got: Vec<String> = items.iter().map(|x| x.as_str().map(str::to_string).unwrap_or_else(|| x.to_string())).collect();
            got.sort();
            got == wanted
        })
    });
    if removed(key) || removed(tkey) || pair_ignored {
        return None;
    }
    // `_corrected`: follow the corrections of this edge (at most 8 steps, no loops)
    let mut current = label.to_string();
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for _ in 0..8 {
        if !seen.insert(label_key(&current)) {
            break;
        }
        let hit = records(edits, "corrections").iter().find(|c| {
            on_edge(c, key, tkey)
                && truthy(c.get("to"))
                && labels_equivalent(c.get("from").and_then(Value::as_str).unwrap_or(""), &current)
        });
        match hit.and_then(|h| h.get("to")) {
            Some(to) => current = to.as_str().map(str::to_string).unwrap_or_else(|| to.to_string()),
            None => break,
        }
    }
    let ignored = |candidate: &str| {
        records(edits, "ignored").iter().any(|r| {
            on_edge(r, key, tkey)
                && labels_equivalent(r.get("label").and_then(Value::as_str).unwrap_or(""), candidate)
                && ((r.get("chapter_num").is_none() && r.get("chapter_file").is_none())
                    || same_chapter(r.get("chapter_num"), r.get("chapter_file"), num, file))
        })
    };
    if ignored(label) || ignored(&current) {
        return None;
    }
    Some(current)
}

/// The label a relation shows now (`_relation_state(..., "current")`): the last label of its
/// occurrences that are not a blip or a flip.
fn current_label(rel: &Value) -> Option<String> {
    rel.get("occurrences")
        .and_then(Value::as_array)?
        .iter()
        .filter(|o| o.is_object() && !truthy(o.get("blip")) && !truthy(o.get("flip")))
        .filter_map(|o| o.get("label").and_then(Value::as_str).filter(|l| !l.is_empty()))
        .last()
        .map(str::to_string)
}

/// `_clean_for_render`.
fn clean_for_render(text: &str) -> String {
    text.replace(';', ",").trim().to_string()
}

/// `refinement_cells`: `{tracker key: relations cell}` the Glossary Refinement sends on each row:
/// what the tracker knows after its last chapter, in the extraction's own cell format (on X's row
/// `Y raw_name: what X is to Y; ...`, which the tracker stores on the reverse edge
/// `entries[Y].relations[X]`).
pub fn refinement_cells(tracker: &Value) -> HashMap<String, String> {
    let mut cells: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let Some(entries) = tracker.get("entries").and_then(Value::as_object) else {
        return HashMap::new();
    };
    for (other_key, item) in entries {
        if !item.is_object() {
            continue;
        }
        let raw = item.get("raw_name").and_then(Value::as_str).filter(|s| !s.is_empty()).unwrap_or(other_key);
        let other = clean_for_render(raw);
        let Some(rels) = item.get("relations").and_then(Value::as_object) else { continue };
        for (key, rel) in rels {
            let label = current_label(rel).map(|l| clean_for_render(&l)).unwrap_or_default();
            if !other.is_empty() && !label.is_empty() && key != other_key {
                cells.entry(key.clone()).or_default().push(format!("{other}: {label}"));
            }
        }
    }
    cells.into_iter().map(|(k, parts)| (k, parts.join("; "))).collect()
}

/// `_first_chapter`: the earliest chapter record (a description or a relation occurrence) of the
/// names `keys` (None: of any name).
fn first_chapter_record(tracker: &Value, keys: Option<&[&str]>) -> Option<Value> {
    let has = |k: &str| keys.is_none_or(|ks| ks.contains(&k));
    let mut best: Option<(Value, (f64, f64, f64, String))> = None;
    for (key, item) in tracker.get("entries").and_then(Value::as_object).into_iter().flatten() {
        if !item.is_object() {
            continue;
        }
        let mut found: Vec<&Value> = Vec::new();
        if has(key) {
            found.extend(item.get("descriptions").and_then(Value::as_array).into_iter().flatten().filter(|d| d.is_object()));
        }
        for (tkey, rel) in item.get("relations").and_then(Value::as_object).into_iter().flatten() {
            if rel.is_object() && (has(key) || has(tkey)) {
                found.extend(rel.get("occurrences").and_then(Value::as_array).into_iter().flatten().filter(|o| o.is_object()));
            }
        }
        for record in found {
            let sort = chapter_sort_key(record);
            if best.as_ref().is_none_or(|(_, b)| key_less(&sort, b)) {
                best = Some((record.clone(), sort));
            }
        }
    }
    best.map(|(v, _)| v)
}

/// One refined row's name and relations cell.
#[derive(Debug, Clone, Default)]
pub struct RefinementRow {
    pub raw_name: String,
    pub translated_name: String,
    /// The relations column of the row ("" when empty).
    pub cell: String,
}

/// What [`record_refinement_links`] recorded.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RefinementLinkStats {
    /// New relations (pairs the tracker did not have).
    pub new: usize,
    /// Occurrences recorded.
    pub pairs: usize,
    /// Same-character links set (alias labels such as `main raw_name: Nickname`).
    pub same_character: usize,
}

/// `record_refinement_links`: record the relations cells a Glossary Refinement returned (in
/// place). Only pairs the tracker does not have yet are recorded (refinement adds links, such as an
/// alias row naming its main entry; it does not rewrite what the chapters recorded), each at the
/// earliest chapter the row's name was recorded at (else the other name's, else the tracker's first
/// chapter), so translation shows the link from there on. An alias label (Nickname, Title, Alias,
/// ...) on a row also links the row as another name of the named entry.
pub fn record_refinement_links(tracker: &mut Value, rows: &[RefinementRow], glossary_path: Option<&str>) -> RefinementLinkStats {
    let mut stats = RefinementLinkStats::default();
    if !tracker.is_object() {
        return stats;
    }
    if !tracker.get("entries").is_some_and(Value::is_object) {
        tracker["entries"] = json!({});
    }
    // (chapter record, [(row raw, other raw, label)]) in first-seen order of the chapters
    let mut batches: Vec<(Value, (f64, f64, f64, String), Vec<(String, String, String)>)> = Vec::new();
    let mut same_pairs: Vec<(String, String)> = Vec::new();
    for row in rows {
        let row_raw = row.raw_name.trim();
        if row_raw.is_empty() || row.cell.trim().is_empty() {
            continue;
        }
        let row_key = tracker_key(row_raw);
        for (other_raw, label) in parse_relations_cell(&row.cell) {
            let other_key = tracker_key(&other_raw);
            if other_key.is_empty() || other_key == row_key || is_filler_label(&label) {
                continue;
            }
            // stored on the reverse edge: entries[other].relations[row]
            if tracker["entries"].get(&other_key).and_then(|i| i.get("relations")).and_then(|r| r.get(&row_key)).is_some() {
                continue;
            }
            let chapter = first_chapter_record(tracker, Some(&[row_key.as_str()]))
                .or_else(|| first_chapter_record(tracker, Some(&[other_key.as_str()])))
                .or_else(|| first_chapter_record(tracker, None))
                .unwrap_or_else(|| json!({}));
            let sort = chapter_sort_key(&chapter);
            let item = (row_raw.to_string(), other_raw.clone(), label.clone());
            match batches.iter_mut().find(|(_, s, _)| *s == sort) {
                Some(batch) => batch.2.push(item),
                None => batches.push((chapter, sort, vec![item])),
            }
            if is_alias_label(&label) {
                same_pairs.push((other_key, row_key.clone()));
            }
        }
    }
    if batches.is_empty() {
        return stats;
    }
    if let Some(path) = glossary_path {
        tracker["glossary_path"] = json!(path);
    }
    let mut translated: HashMap<String, String> = HashMap::new();
    for row in rows {
        let (raw, tr) = (row.raw_name.trim(), row.translated_name.trim());
        if !raw.is_empty() && !tr.is_empty() {
            translated.entry(tracker_key(raw)).or_insert_with(|| tr.to_string());
        }
    }
    for (chapter, _, items) in batches {
        let file = basename(chapter.get("chapter_file").and_then(Value::as_str).unwrap_or(""));
        let file_value = json!(file);
        for (row_raw, other_raw, label) in items {
            let (key, tkey) = (tracker_key(&other_raw), tracker_key(&row_raw));
            let Some(label) = edit_verdict(tracker, &key, &tkey, &label, chapter.get("chapter_num"), Some(&file_value)) else {
                continue;
            };
            let target_translated = translated.get(&tkey).cloned().unwrap_or_else(|| {
                tracker["entries"].get(&tkey).and_then(|i| i.get("translated_name")).and_then(Value::as_str).unwrap_or("").to_string()
            });
            let own_translated = translated.get(&key).cloned().unwrap_or_default();
            let entries = tracker["entries"].as_object_mut().expect("entries");
            let item = entries.entry(key.clone()).or_insert(Value::Null);
            if !item.is_object() {
                *item = json!({"raw_name": other_raw, "translated_name": own_translated, "aliases": [], "relations": {}});
            }
            let item = item.as_object_mut().expect("object");
            item.entry("aliases").or_insert_with(|| json!([]));
            if !own_translated.is_empty() && !truthy(item.get("translated_name")) {
                item.insert("translated_name".into(), json!(own_translated));
            }
            if !item.get("relations").is_some_and(Value::is_object) {
                item.insert("relations".into(), json!({}));
            }
            let rels = item.get_mut("relations").and_then(Value::as_object_mut).expect("relations");
            if !rels.get(&tkey).is_some_and(Value::is_object) {
                rels.insert(
                    tkey.clone(),
                    json!({"target_raw": row_raw, "target_translated": target_translated, "occurrences": [], "changes": []}),
                );
                stats.new += 1;
            } else if !truthy(rels[&tkey].get("target_translated")) && translated.contains_key(&tkey) {
                rels[&tkey]["target_translated"] = json!(translated[&tkey]);
            }
            let rel = rels.get_mut(&tkey).and_then(Value::as_object_mut).expect("relation");
            if !rel.get("occurrences").is_some_and(Value::is_array) {
                rel.insert("occurrences".into(), json!([]));
            }
            let occurrences = rel.get_mut("occurrences").and_then(Value::as_array_mut).expect("occurrences");
            // normalize_tracker keeps one occurrence per label and chapter
            let duplicate = occurrences.iter().any(|o| {
                label_key(o.get("label").and_then(Value::as_str).unwrap_or("")) == label_key(&label)
                    && py_str(o.get("chapter_num")) == py_str(chapter.get("chapter_num"))
                    && o.get("chapter_file").and_then(Value::as_str).unwrap_or("") == file
            });
            if !duplicate {
                occurrences.push(json!({
                    "label": label,
                    "chapter_index": chapter.get("chapter_index").cloned().unwrap_or(Value::Null),
                    "chapter_num": chapter.get("chapter_num").cloned().unwrap_or(Value::Null),
                    "chapter_file": file,
                }));
            }
            stats.pairs += 1;
        }
    }
    // "main raw_name: Nickname" on an alias row: the alias is another name of the main entry (only
    // links recorded just now).
    for (main_key, alias_key) in same_pairs {
        if let Some(rel) = tracker["entries"]
            .get_mut(&main_key)
            .and_then(|i| i.get_mut("relations"))
            .and_then(|r| r.get_mut(&alias_key))
            .and_then(Value::as_object_mut)
        {
            if rel.get(SAME_CHARACTER_KEY) != Some(&Value::Bool(true)) {
                rel.insert(SAME_CHARACTER_KEY.into(), Value::Bool(true));
                stats.same_character += 1;
            }
        }
    }
    stats
}

/// The refinement cells of a glossary's tracker (empty when it has none).
pub fn refinement_cells_for_glossary(glossary_path: &Path) -> HashMap<String, String> {
    load_for_glossary(glossary_path).map(|t| refinement_cells(&t)).unwrap_or_default()
}

/// `_record_refinement_relations`: load the glossary's tracker (a new one when there is none),
/// record the links of `rows` and write it when anything was recorded. Nothing is done when no row
/// has a relations cell.
pub fn record_refinement_links_for_glossary(glossary_path: &Path, rows: &[RefinementRow]) -> Result<RefinementLinkStats, String> {
    if !rows.iter().any(|r| !r.cell.trim().is_empty()) {
        return Ok(RefinementLinkStats::default());
    }
    let path = tracker_path_for_glossary(glossary_path);
    let _guard = TRACKER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut tracker = if path.exists() {
        read_tracker(&path).ok_or_else(|| "The relations tracker could not be read".to_string())?
    } else {
        json!({"version": 1, "entries": {}})
    };
    let stats = record_refinement_links(&mut tracker, rows, Some(&glossary_path.to_string_lossy()));
    if stats.pairs > 0 {
        let root = tracker.as_object_mut().expect("object");
        root.insert("version".into(), json!(1));
        root.insert("updated_at".into(), json!(chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()));
        let text = serde_json::to_string_pretty(&tracker).map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, text).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, &path).map_err(|e| e.to_string())?;
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn occ(label: &str, chapter: i64) -> Value {
        json!({"label": label, "chapter_num": chapter, "chapter_file": format!("response_{chapter:03}.html")})
    }

    fn tracker() -> Value {
        json!({
            "version": 2,
            "custom_top": {"kept": true},
            "entries": {
                "금 박사": {
                    "raw_name": "금 박사",
                    "relations": {
                        "금바리": {"target_raw": "금바리", "occurrences": [], "same_character": true},
                        "하린": {"target_raw": "하린", "occurrences": [occ("Colleague", 3)]}
                    }
                },
                "초상현상 h-1124": {
                    "raw_name": "초상현상 H-1124",
                    "extra_field": 7,
                    "relations": {
                        "금 박사": {"target_raw": "금 박사", "occurrences": [occ("Designation", 5)], "same_character": false}
                    }
                },
                "금바리": {"raw_name": "금바리", "relations": {}}
            }
        })
    }

    #[test]
    fn alias_labels_are_matched_case_insensitively() {
        for l in ["Nickname", "TITLE", "alias", "Designation", "other  name", "Same Character"] {
            assert!(is_alias_label(l), "{l}");
        }
        assert!(!is_alias_label("Friend"));
        assert!(!is_alias_label(""));
    }

    #[test]
    fn tracker_path_follows_the_glossary_name() {
        assert!(tracker_path_for_glossary(Path::new("/b/glossary.csv")).ends_with("relations_tracker.json"));
        assert!(tracker_path_for_glossary(Path::new("/b/Book_glossary.csv")).ends_with("Book_relations_tracker.json"));
        assert!(tracker_path_for_glossary(Path::new("/b/Other.csv")).ends_with("Other_relations_tracker.json"));
    }

    #[test]
    fn groups_pick_the_name_that_is_never_an_alias() {
        let mut t = tracker();
        assert_eq!(same_character_pairs(&t), vec![("금 박사".to_string(), "금바리".to_string())]);
        set_same_character(&mut t, "초상현상 H-1124", "금바리", true).unwrap();
        set_same_character(&mut t, "금 박사", "초상현상 H-1124", true).unwrap();
        let groups = character_groups(&t);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].main, "금 박사");
        assert_eq!(groups[0].aliases, vec!["금바리".to_string(), "초상현상 h-1124".to_string()]);
        let map = alias_to_main(&t);
        assert_eq!(map["금바리"], "금 박사");
        assert!(!map.contains_key("금 박사"));
    }

    #[test]
    fn cycles_fall_back_to_most_aliases_then_first_chapter_then_key() {
        // a <-> b cycle through c: every name is an alias somewhere
        let t = json!({"entries": {
            "a": {"relations": {"b": {"same_character": true, "occurrences": [occ("x", 9)]}}},
            "b": {"relations": {"c": {"same_character": true}, "a": {"same_character": true}}},
            "c": {"relations": {"a": {"same_character": true, "occurrences": [occ("y", 1)]}}}
        }});
        assert_eq!(character_groups(&t)[0].main, "b"); // two aliases
        let t2 = json!({"entries": {
            "a": {"relations": {"b": {"same_character": true, "occurrences": [occ("x", 9)]}}},
            "b": {"relations": {"a": {"same_character": true, "occurrences": [occ("y", 2)]}}}
        }});
        assert_eq!(character_groups(&t2)[0].main, "b"); // earlier first chapter
        let t3 = json!({"entries": {
            "b": {"relations": {"a": {"same_character": true}}},
            "a": {"relations": {"b": {"same_character": true}}}
        }});
        assert_eq!(character_groups(&t3)[0].main, "a"); // key order
    }

    #[test]
    fn unlink_removes_flag_only_relations_and_keeps_real_ones() {
        let mut t = tracker();
        // the reverse relation has occurrences: linking keeps them and adds the flag
        set_same_character(&mut t, "초상현상 H-1124", "금 박사", true).unwrap();
        assert_eq!(t["entries"]["초상현상 h-1124"]["relations"]["금 박사"]["same_character"], true);
        assert_eq!(t["entries"]["초상현상 h-1124"]["relations"]["금 박사"]["occurrences"].as_array().unwrap().len(), 1);
        assert!(set_same_character(&mut t, "금 박사", "금바리", false).unwrap());
        assert!(t["entries"]["금 박사"]["relations"].get("금바리").is_none());
        assert!(set_same_character(&mut t, "금 박사", "초상현상 H-1124", false).unwrap());
        let rel = &t["entries"]["초상현상 h-1124"]["relations"]["금 박사"];
        assert!(rel.get("same_character").is_none());
        assert_eq!(rel["occurrences"].as_array().unwrap().len(), 1);
        assert!(!set_same_character(&mut t, "금 박사", "초상현상 H-1124", false).unwrap());
        assert!(set_same_character(&mut t, "x", "X", true).is_err());
        assert!(character_groups(&t).is_empty());
    }

    #[test]
    fn linking_a_reverse_pair_replaces_it() {
        let mut t = tracker();
        set_same_character(&mut t, "금바리", "금 박사", true).unwrap();
        assert_eq!(same_character_pairs(&t), vec![("금바리".to_string(), "금 박사".to_string())]);
        assert_eq!(character_groups(&t)[0].main, "금바리");
    }

    #[test]
    fn the_file_round_trips_unknown_keys() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join(TRACKER_BASENAME);
        std::fs::write(&path, serde_json::to_string(&tracker()).unwrap()).unwrap();
        assert!(update_tracker_file(&path, "하린", "금바리", true).unwrap());
        let back = read_tracker(&path).unwrap();
        assert_eq!(back["custom_top"]["kept"], true);
        assert_eq!(back["entries"]["초상현상 h-1124"]["extra_field"], 7);
        assert_eq!(back["entries"]["하린"]["relations"]["금바리"]["same_character"], true);
        assert_eq!(back["entries"]["금 박사"]["relations"]["하린"]["occurrences"][0]["label"], "Colleague");
        assert_eq!(load_for_glossary(&tmp.path().join("glossary.csv")).unwrap()["custom_top"]["kept"], true);
    }

    #[test]
    fn relations_cells_parse_like_pyside6() {
        assert_eq!(
            parse_relations_cell("도현: Older Brother; 하린: Best Friend."),
            vec![("도현".to_string(), "Older Brother".to_string()), ("하린".to_string(), "Best Friend".to_string())]
        );
        assert_eq!(
            parse_relations_cell("\"A: Father, B: Mother\""),
            vec![("A".to_string(), "Father".to_string()), ("B".to_string(), "Mother".to_string())]
        );
        assert_eq!(parse_relations_cell("김민지：Title；김민지: Alias"), vec![("김민지".to_string(), "Title".to_string())]);
        assert!(parse_relations_cell("no colon here").is_empty());
        assert!(is_filler_label("Same Person") && is_filler_label("N/A") && !is_filler_label("Title"));
        assert!(labels_equivalent("Older sister", "Older Sister"));
        assert!(labels_equivalent("Friend", "Friends"));
        assert!(!labels_equivalent("Husband", "Ex-husband"));
        assert!(!labels_equivalent("Father", "Stepfather"));
        assert!(!labels_equivalent("Father", "Mother"));
    }

    /// The tracker `tests/test_refinement_relations_linking.py::_seed_tracker` writes.
    fn seeded() -> Value {
        json!({"version": 1, "entries": {
            "김민수": {"raw_name": "김민수", "translated_name": "Kim Min-su", "aliases": [], "relations": {
                "김민지": {"target_raw": "김민지", "target_translated": "Kim Min-ji", "changes": [], "occurrences": [
                    {"label": "Older Sister", "chapter_index": 2, "chapter_num": 3, "chapter_file": "ch003.xhtml"}]}}},
            "검후": {"raw_name": "검후", "translated_name": "Sword Empress", "aliases": [], "relations": {},
                "descriptions": [{"text": "Kim Min-ji's title", "chapter_index": 6, "chapter_num": 7,
                                  "chapter_file": "ch007.xhtml"}]}
        }})
    }

    fn row(raw: &str, tr: &str, cell: &str) -> RefinementRow {
        RefinementRow { raw_name: raw.into(), translated_name: tr.into(), cell: cell.into() }
    }

    #[test]
    fn refinement_sends_the_tracker_cells_and_records_only_new_pairs() {
        let mut t = seeded();
        let cells = refinement_cells(&t);
        assert_eq!(cells.get("김민지").map(String::as_str), Some("김민수: Older Sister"));
        assert!(!cells.contains_key("검후"));
        let rows = vec![
            row("김민지", "Kim Min-ji", "김민수: Older Sister"), // already known: not recorded again
            row("김민수", "Kim Min-su", ""),
            row("검후", "Sword Empress", "김민지: Title"), // the link refinement adds
        ];
        let stats = record_refinement_links(&mut t, &rows, Some("/b/glossary.csv"));
        assert_eq!(stats, RefinementLinkStats { new: 1, pairs: 1, same_character: 1 });
        let link = &t["entries"]["김민지"]["relations"]["검후"];
        // at the earliest chapter of the row's name (검후's description, chapter 7)
        assert_eq!(link["occurrences"], json!([{"label": "Title", "chapter_index": 6, "chapter_num": 7, "chapter_file": "ch007.xhtml"}]));
        assert_eq!(link["target_translated"], "Sword Empress");
        assert_eq!(t["entries"]["김민지"]["translated_name"], "Kim Min-ji");
        assert_eq!(t["entries"]["김민수"]["relations"]["김민지"]["occurrences"].as_array().unwrap().len(), 1);
        assert_eq!(t["glossary_path"], "/b/glossary.csv");
        // a Title link makes 검후 another name of 김민지
        assert_eq!(character_groups(&t), vec![CharacterGroup { main: "김민지".into(), aliases: vec!["검후".into()] }]);
        // the same response again records nothing
        assert_eq!(record_refinement_links(&mut t, &rows, None), RefinementLinkStats::default());
        // the cell now carries the link on 검후's row
        assert_eq!(refinement_cells(&t).get("검후").map(String::as_str), Some("김민지: Title"));
    }

    #[test]
    fn refinement_links_follow_the_users_edits_and_skip_filler() {
        let mut t = seeded();
        t["edits"] = json!({"ignored_pairs": [["검후", "김민지"]],
                            "corrections": [{"entry": "김민수", "target": "검후", "from": "Friend", "to": "Rival"}]});
        let rows = vec![
            row("검후", "Sword Empress", "김민지: Title; 김민수: Friend; 하린: Stranger"),
        ];
        let stats = record_refinement_links(&mut t, &rows, None);
        assert_eq!(stats, RefinementLinkStats { new: 1, pairs: 1, same_character: 0 });
        assert!(t["entries"].get("김민지").is_none());
        assert_eq!(t["entries"]["김민수"]["relations"]["검후"]["occurrences"][0]["label"], "Rival");
        assert!(t["entries"].get("하린").is_none());
    }

    #[test]
    fn refinement_links_reach_the_file_only_when_a_row_has_a_cell() {
        let tmp = tempfile::tempdir().unwrap();
        let glossary = tmp.path().join("glossary.csv");
        let path = tracker_path_for_glossary(&glossary);
        assert_eq!(record_refinement_links_for_glossary(&glossary, &[row("검후", "", "")]).unwrap(), RefinementLinkStats::default());
        assert!(!path.exists());
        // no tracker yet: a new one is made
        let stats = record_refinement_links_for_glossary(&glossary, &[row("검후", "Sword Empress", "김민지: Title")]).unwrap();
        assert_eq!(stats.pairs, 1);
        let back = read_tracker(&path).unwrap();
        assert_eq!(back["entries"]["김민지"]["relations"]["검후"]["same_character"], true);
        assert_eq!(back["version"], 1);
        assert_eq!(refinement_cells_for_glossary(&glossary).get("검후").map(String::as_str), Some("김민지: Title"));
    }
}
