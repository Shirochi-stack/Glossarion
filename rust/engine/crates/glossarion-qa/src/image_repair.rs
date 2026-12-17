//! "Auto Link / Image Tag Repair" (`qa_scanner_settings.auto_repair_image_links`), ported from
//! `scan_html_folder._auto_repair_flagged_pages` and `image_reference_map.py`.
//!
//! Before a scan, the pages the scan would flag for a missing, extra or changed image reference (or,
//! with the link target check on, a lost or changed link target) get their image links repaired
//! and their pictures put back inside the links that wrap them in the source page.
//!
//! An image reference is repaired by the identity of the image it was bound to, as PySide6 does:
//! the identity is the image's path in the source EPUB plus the SHA-256 of its bytes, and each
//! translated page's references are bound to identities in the output folder's
//! `image_reference_map.json` (PySide6's own sidecar format: `parents`, `pages`, `current`, the
//! `repairs` journal). PySide6's "current" images are the files of its extracted `images/` folder;
//! the Rust app reads images straight from the source EPUB and the book build flattens them to their
//! file names (`epub_compiler.rs`), so here "current" is the source EPUB's images by file name
//! ([`epub_images`]). When the source EPUB is replaced (an image renamed, or re-encoded from JPEG
//! to WebP), the pages' old bindings are kept and resolved to the new image with the same bytes
//! (or, for a re-encoded image, the one new image at the same path stem). A name nothing binds is
//! left as it is and logged as unresolved, never guessed by position. PySide6's
//! `image_rename_map.json`, when the output folder has one, is read as its alias table.
//!
//! PySide6 also moves a reference whose folder does not exist next to the output page to
//! `images/`; the Rust book build takes every image by its file name wherever the link points, so
//! only file names are repaired here.

use anyhow::{anyhow, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use crate::checks::{link_target_issues, QaCheckSettings};
use crate::file_checks::image_issues;
use crate::glossary_name_check::casefold;

/// `image_reference_map.SIDECAR`.
pub const SIDECAR: &str = "image_reference_map.json";
const RENAME_MAP: &str = "image_rename_map.json";
/// `image_reference_map.IMAGE_EXTENSIONS`.
const IMAGE_EXTENSIONS: [&str; 7] = ["jpg", "jpeg", "png", "gif", "svg", "bmp", "webp"];

/// The page would be flagged by the image check, or (`check_link_targets`) by the link target check.
pub fn page_needs_repair(source_html: &str, translated_html: &str, check_link_targets: bool) -> bool {
    if !image_issues(source_html, translated_html).is_empty() {
        return true;
    }
    if !check_link_targets {
        return false;
    }
    let s = QaCheckSettings { check_missing_images: true, check_link_targets: true, ..QaCheckSettings::default() };
    link_target_issues(translated_html, Some(source_html), &s).iter().any(|i| {
        i.text.starts_with("missing_link_targets_") || i.text.starts_with("changed_link_targets_")
    })
}

fn tag_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    C.get_or_init(|| Regex::new(r"(?s)<(/?)([A-Za-z][\w:.-]*)\b[^>]*?(/?)>").expect("valid pattern"))
}

fn attr_re(name: &str) -> Regex {
    Regex::new(&format!(r#"(?is)\s{}\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))"#, regex::escape(name))).expect("valid pattern")
}

/// Value span (byte range inside `tag`) and value of attribute `name`.
fn attr_span(tag: &str, name: &str) -> Option<(usize, usize, String)> {
    let c = attr_re(name).captures(tag)?;
    let m = c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3))?;
    Some((m.start(), m.end(), m.as_str().to_string()))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() && b[i + 1].is_ascii_hexdigit() && b[i + 2].is_ascii_hexdigit() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `_basename`: the file name of a local reference ("" for a URL with a scheme, a data URL or none).
fn local_basename(url: &str) -> String {
    let u = url.replace('\\', "/");
    static SCHEME: OnceLock<Regex> = OnceLock::new();
    let scheme = SCHEME.get_or_init(|| Regex::new(r"^(?i:[a-z][a-z0-9+.-]*:|//)").expect("valid pattern"));
    if scheme.is_match(u.trim()) {
        return String::new();
    }
    let path = u.split(['?', '#']).next().unwrap_or("");
    percent_decode(path.rsplit('/').next().unwrap_or(""))
}

/// `_replace_basename`: `url` naming `filename`, keeping its folder, escaping, query and fragment.
fn replace_basename(url: &str, filename: &str) -> String {
    let path_len = url.find(['?', '#']).unwrap_or(url.len());
    let path = &url[..path_len];
    let split = path.rfind(['/', '\\']).map(|i| i + 1).unwrap_or(0);
    format!("{}{filename}{}", &url[..split], &url[path_len..])
}

fn has_image_extension(name: &str) -> bool {
    Path::new(name)
        .extension()
        .map(|e| IMAGE_EXTENSIONS.contains(&e.to_string_lossy().to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

/// `is_interactive_image_src`: Glossarion's own Interactive Images are never repaired.
fn interactive(url: &str) -> bool {
    let value = url.split(['?', '#']).next().unwrap_or("").replace('\\', "/");
    let parts: Vec<&str> = value.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    if parts.len() > 1 && parts[..parts.len() - 1].iter().any(|p| p.eq_ignore_ascii_case("Interactive_Images")) {
        return true;
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)^Glossarion_ch\d+_\d+\.(png|jpe?g|webp|gif)$").expect("valid pattern"));
    parts.last().is_some_and(|p| re.is_match(p))
}

/// One image reference of a page: the byte span of its (still escaped) value and the URL.
#[derive(Debug, Clone)]
struct Reference {
    start: usize,
    end: usize,
    url: String,
}

fn css_url_re() -> &'static Regex {
    static C: OnceLock<Regex> = OnceLock::new();
    C.get_or_init(|| Regex::new(r#"(?is)url\(\s*(?:"([^"]*)"|'([^']*)'|([^)]*?))\s*\)"#).expect("valid pattern"))
}

/// `_references`: the local image URLs of a page in document order: `<img src>`, `<image
/// xlink:href / href>`, `<object data>`, `<video poster>` (Interactive Images left out) and the
/// image `url(...)`s of `style` attributes.
fn references(html: &str) -> Vec<Reference> {
    let mut out = Vec::new();
    for m in tag_re().captures_iter(html) {
        if !m[1].is_empty() {
            continue;
        }
        let whole = m.get(0).expect("match");
        let tag = whole.as_str();
        let attrs: &[&str] = match m[2].to_ascii_lowercase().as_str() {
            "img" => &["src"],
            "image" => &["xlink:href", "href"],
            "object" => &["data"],
            "video" => &["poster"],
            _ => &[],
        };
        for attr in attrs {
            if let Some((s, e, raw)) = attr_span(tag, attr) {
                let url = crate::checks::unescape_entities(&raw);
                if !local_basename(&url).is_empty() && !interactive(&url) {
                    out.push(Reference { start: whole.start() + s, end: whole.start() + e, url });
                }
            }
        }
        if let Some((s, _, raw)) = attr_span(tag, "style") {
            for c in css_url_re().captures_iter(&raw) {
                let Some(g) = c.get(1).or_else(|| c.get(2)).or_else(|| c.get(3)) else { continue };
                let url = crate::checks::unescape_entities(g.as_str());
                let name = local_basename(&url);
                if !name.is_empty() && has_image_extension(&name) {
                    out.push(Reference { start: whole.start() + s + g.start(), end: whole.start() + s + g.end(), url });
                }
            }
        }
    }
    out
}

/// The file names of the local images a page links to (`_references`), in document order.
pub fn linked_image_names(html: &str) -> Vec<String> {
    references(html).iter().map(|r| local_basename(&r.url)).filter(|n| !n.is_empty()).collect()
}

fn escape_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;").replace('<', "&lt;")
}

fn splice(html: &str, mut edits: Vec<(usize, usize, String)>) -> String {
    edits.sort_by_key(|e| std::cmp::Reverse(e.0));
    let mut out = html.to_string();
    for (s, e, text) in edits {
        out.replace_range(s..e, &text);
    }
    out
}

/// `_digest`: hex SHA-256.
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// `_parent`'s identity of an image: SHA-256 of `source_path + "\0" + sha256`.
pub fn parent_identity(source_path: &str, sha256: &str) -> String {
    digest(format!("{source_path}\0{sha256}").as_bytes())
}

/// An image of the source EPUB: its path in the archive, the SHA-256 of its bytes, its file name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceImage {
    pub source_path: String,
    pub sha256: String,
    pub filename: String,
}

/// The images of the source EPUB by file name (`publish_extracted_images`): a file name two members
/// share establishes no unique image and is left out, as PySide6 leaves out flattened collisions.
pub fn epub_images(epub: &Path) -> Result<Vec<SourceImage>> {
    let file = std::fs::File::open(epub).map_err(|e| anyhow!("cannot open {}: {e}", epub.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|e| anyhow!("{} is not a readable EPUB: {e}", epub.display()))?;
    let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for i in 0..zip.len() {
        let Ok(entry) = zip.by_index(i) else { continue };
        if entry.is_dir() {
            continue;
        }
        let Ok(name) = entry.name().map(|n| n.into_owned()) else { continue };
        let base = name.rsplit('/').next().unwrap_or(&name).to_string();
        if has_image_extension(&base) {
            by_name.entry(casefold(&base)).or_default().push(i);
        }
    }
    let mut out = Vec::new();
    for members in by_name.values() {
        if members.len() != 1 {
            continue;
        }
        let mut entry = zip.by_index(members[0])?;
        let source_path = entry.name().map(|n| n.into_owned()).unwrap_or_default();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        let filename = source_path.rsplit('/').next().unwrap_or(&source_path).to_string();
        out.push(SourceImage { sha256: digest(&bytes), source_path, filename });
    }
    Ok(out)
}

/// Whether the output folder's `image_rename_map.json` may be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenameMapState {
    /// The folder has no rename map.
    Absent,
    /// PySide6's `.resources_extracted` marker vouches for the map: its source fingerprint is the
    /// current source EPUB's.
    Valid,
    /// The map belongs to another source (or nothing says which): it is ignored.
    Stale(&'static str),
}

/// PySide6 trusts `image_rename_map.json` only while its `.resources_extracted` marker's source
/// fingerprint matches the source EPUB (`_extract_all_resources` deletes the map otherwise); the
/// Rust app reads it under the same rule and never deletes it.
pub fn rename_map_state(folder: &Path, source_epub: &Path) -> RenameMapState {
    use glossarion_core::source_fingerprint::{cached_source_fingerprint, pyside6_resource_marker_fingerprint};
    if !folder.join(RENAME_MAP).is_file() {
        return RenameMapState::Absent;
    }
    let Some(marker) = pyside6_resource_marker_fingerprint(folder) else {
        return RenameMapState::Stale("no valid .resources_extracted marker says which source EPUB it belongs to");
    };
    match cached_source_fingerprint(source_epub) {
        None => RenameMapState::Stale("the source EPUB could not be fingerprinted"),
        Some(fp) if fp.same_as(&marker) => RenameMapState::Valid,
        Some(_) => RenameMapState::Stale("it was made for another version of the source EPUB"),
    }
}

/// `_renames`: PySide6's `image_rename_map.json` of the output folder, each name followed to its
/// last target, keyed by the casefolded original name. Empty when the folder has none or the map
/// does not belong to `source_epub` ([`rename_map_state`]).
pub fn renames(folder: &Path, source_epub: &Path) -> HashMap<String, String> {
    if rename_map_state(folder, source_epub) != RenameMapState::Valid {
        return HashMap::new();
    }
    raw_renames(folder)
}

fn raw_renames(folder: &Path) -> HashMap<String, String> {
    let raw: Map<String, Value> = std::fs::read_to_string(folder.join(RENAME_MAP))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default();
    let raw: HashMap<&str, &str> = raw.iter().filter_map(|(k, v)| v.as_str().map(|v| (k.as_str(), v))).collect();
    let mut out = HashMap::new();
    for original in raw.keys() {
        let mut target = Some(*original);
        let mut seen = HashSet::new();
        while let Some(t) = target {
            match raw.get(t) {
                Some(next) if next != &t => {
                    if !seen.insert(t) {
                        target = None;
                        break;
                    }
                    target = Some(*next);
                }
                _ => break,
            }
        }
        if let Some(t) = target.filter(|t| !t.is_empty() && !t.contains('/') && !t.contains('\\')) {
            out.insert(casefold(original), t.to_string());
        }
    }
    out
}

/// One image identity (`parents` entry).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Parent {
    #[serde(default)]
    pub source_path: String,
    #[serde(default)]
    pub sha256: String,
    #[serde(default)]
    pub filename: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

type Refs = BTreeMap<String, Option<String>>;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RepairJournal {
    before_sha256: String,
    after_sha256: String,
    before_refs: Refs,
    after_refs: Refs,
}

/// The output folder's `image_reference_map.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceMap {
    pub version: u32,
    pub parents: BTreeMap<String, Parent>,
    /// Page file name -> its references' file names -> the identity each is bound to.
    pub pages: BTreeMap<String, Refs>,
    /// File name -> identity of the images there are now.
    pub current: BTreeMap<String, String>,
    #[serde(default)]
    pub pending: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    repairs: BTreeMap<String, RepairJournal>,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

impl Default for ReferenceMap {
    fn default() -> Self {
        Self {
            version: 1,
            parents: BTreeMap::new(),
            pages: BTreeMap::new(),
            current: BTreeMap::new(),
            pending: false,
            repairs: BTreeMap::new(),
            extra: Map::new(),
        }
    }
}

/// What [`ReferenceMap::repair_page`] did to one page.
#[derive(Debug, Clone, Default)]
pub struct PageRepair {
    pub html: String,
    pub modified: bool,
    /// `(old file name, new file name)` of each repaired reference.
    pub changes: Vec<(String, String)>,
    /// File names no current image could be found for.
    pub unresolved: Vec<String>,
    refs: Refs,
}

impl ReferenceMap {
    /// `_load`: the sidecar of `folder` (a new map when there is none). A map of another version
    /// or shape is an error, so it is never overwritten.
    pub fn load(folder: &Path) -> Result<Self> {
        let text = match std::fs::read_to_string(folder.join(SIDECAR)) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(anyhow!("cannot read {SIDECAR}: {e}")),
        };
        let map: Self = serde_json::from_str(&text).map_err(|_| anyhow!("Unsupported image reference map"))?;
        if map.version != 1 {
            return Err(anyhow!("Unsupported image reference map"));
        }
        Ok(map)
    }

    pub fn exists(folder: &Path) -> bool {
        folder.join(SIDECAR).is_file()
    }

    /// `_save`: with each identity's `referencing_pages`; written atomically, only when it changed.
    pub fn save(&mut self, folder: &Path) -> Result<()> {
        let mut referencing: HashMap<String, Vec<String>> = HashMap::new();
        for (page, refs) in &self.pages {
            let ids: HashSet<&String> = refs.values().flatten().collect();
            for id in ids {
                referencing.entry(id.clone()).or_default().push(page.clone());
            }
        }
        for (id, record) in self.parents.iter_mut() {
            let mut pages = referencing.remove(id).unwrap_or_default();
            pages.sort();
            record.extra.insert("referencing_pages".into(), Value::from(pages));
        }
        let text = serde_json::to_string_pretty(&*self)? + "\n";
        let path = folder.join(SIDECAR);
        if std::fs::read_to_string(&path).is_ok_and(|old| old == text) {
            return Ok(());
        }
        let tmp = folder.join(format!(".image-reference-{}.tmp", std::process::id()));
        std::fs::write(&tmp, &text)?;
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(())
    }

    /// `_recover_pages`: finish a repair a stopped run left in the journal, by the page's bytes.
    pub fn recover(&mut self, folder: &Path) -> Result<()> {
        for (name, update) in std::mem::take(&mut self.repairs) {
            let Ok(bytes) = std::fs::read(folder.join(&name)) else { continue };
            let d = digest(&bytes);
            if d == update.after_sha256 {
                self.pages.insert(name, update.after_refs);
            } else if d == update.before_sha256 {
                self.pages.insert(name, update.before_refs);
            } else {
                return Err(anyhow!("Image repair interrupted and {name} was subsequently edited"));
            }
        }
        Ok(())
    }

    /// `_lookup`: the identity a file name has now (an existing name before its alias).
    fn lookup(&self, name: &str, renames: &HashMap<String, String>) -> Option<String> {
        let folded: HashMap<String, &String> = self.current.iter().map(|(k, v)| (casefold(k), v)).collect();
        folded
            .get(&casefold(name))
            .or_else(|| renames.get(&casefold(name)).and_then(|alias| folded.get(&casefold(alias))))
            .map(|v| (*v).clone())
    }

    /// `_binding`: the page's earlier binding of `name`, else what the name is now.
    fn binding(&self, prior: &Refs, name: &str, renames: &HashMap<String, String>) -> Option<String> {
        let key = casefold(name);
        match prior.iter().find(|(k, _)| casefold(k) == key) {
            Some((_, v)) => v.clone(),
            None => self.lookup(name, renames),
        }
    }

    fn current_ids(&self) -> HashSet<&String> {
        self.current.values().collect()
    }

    /// `_reencoded_parent`: the one current image at the same path stem in another image format.
    fn reencoded_parent(&self, old: &Parent) -> Option<String> {
        let full_path = old.source_path.contains('/');
        let stem = |source_path: &str| -> Option<String> {
            let p = if full_path { source_path } else { source_path.rsplit('/').next().unwrap_or(source_path) };
            let (root, ext) = match p.rfind('.') {
                Some(i) if !p[i..].contains('/') => (&p[..i], &p[i + 1..]),
                _ => (p, ""),
            };
            IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()).then(|| casefold(root))
        };
        let wanted = stem(&old.source_path)?;
        let matches: Vec<&String> = self
            .current_ids()
            .into_iter()
            .filter(|i| self.parents.get(*i).and_then(|p| stem(&p.source_path)).as_deref() == Some(wanted.as_str()))
            .collect();
        if matches.len() != 1 {
            return None;
        }
        let ext = |s: &str| s.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        if ext(&self.parents[matches[0]].source_path) == ext(&old.source_path) {
            return None; // the same file with new contents: a different image
        }
        Some(matches[0].clone())
    }

    /// `_resolve_parent`: the current image identity `identity` is now.
    fn resolve_parent(&self, identity: &str, reencoded: bool, linked_name: &str) -> Option<String> {
        let old = self.parents.get(identity)?;
        let candidates: Vec<&String> =
            self.current_ids().into_iter().filter(|i| self.parents.get(*i).is_some_and(|p| p.sha256 == old.sha256)).collect();
        if candidates.is_empty() && reencoded {
            return self.reencoded_parent(old);
        }
        let mut same_path: Vec<&String> =
            candidates.iter().copied().filter(|i| self.parents[*i].source_path == old.source_path).collect();
        if same_path.is_empty() && !old.source_path.contains('/') {
            same_path = candidates
                .iter()
                .copied()
                .filter(|i| {
                    let p = &self.parents[*i].source_path;
                    casefold(p.rsplit('/').next().unwrap_or(p)) == casefold(&old.source_path)
                })
                .collect();
        }
        if same_path.len() == 1 {
            return Some(same_path[0].clone());
        }
        if candidates.len() == 1 {
            return Some(candidates[0].clone());
        }
        if !linked_name.is_empty() {
            let linked: Vec<&String> =
                candidates.into_iter().filter(|i| casefold(&self.parents[*i].filename) == casefold(linked_name)).collect();
            if linked.len() == 1 {
                return Some(linked[0].clone());
            }
        }
        None
    }

    /// The source images become the current ones (`publish_extracted_images`).
    fn publish(&mut self, images: &[SourceImage]) {
        let mut current = BTreeMap::new();
        for img in images {
            let id = parent_identity(&img.source_path, &img.sha256);
            let record = self.parents.entry(id.clone()).or_default();
            record.source_path = img.source_path.clone();
            record.sha256 = img.sha256.clone();
            record.filename = img.filename.clone();
            current.insert(img.filename.clone(), id);
        }
        self.current = current;
        self.pending = false;
    }

    /// `_capture_pages` for one page: each reference bound to its earlier binding or what its name is now.
    fn capture_page(&mut self, page: &str, html: &str, renames: &HashMap<String, String>) {
        let prior = self.pages.get(page).cloned().unwrap_or_default();
        let mut refs = Refs::new();
        for r in references(html) {
            let name = local_basename(&r.url);
            let bound = self.binding(&prior, &name, renames);
            refs.insert(name, bound);
        }
        self.pages.insert(page.to_string(), refs);
    }

    /// Bring the map up to the source EPUB's images. A new map takes the images first and binds
    /// every page to them; when the images changed since the last time (the source EPUB was
    /// replaced) the pages are bound to the old images first (`snapshot_before_refresh`), keeping
    /// their earlier bindings, and the new images published after; pages the map does not know
    /// yet are bound to the images there are now.
    pub fn sync(&mut self, images: &[SourceImage], pages: &[(String, String)], renames: &HashMap<String, String>) {
        let fresh = self.current.is_empty() && self.parents.is_empty();
        let new_current: BTreeMap<String, String> =
            images.iter().map(|i| (i.filename.clone(), parent_identity(&i.source_path, &i.sha256))).collect();
        if fresh {
            self.publish(images);
            for (page, html) in pages {
                self.capture_page(page, html, renames);
            }
            return;
        }
        if self.current != new_current {
            for (page, html) in pages {
                self.capture_page(page, html, renames);
            }
            self.publish(images);
            return;
        }
        for (page, html) in pages {
            if !self.pages.contains_key(page) {
                self.capture_page(page, html, renames);
            }
        }
    }

    /// `record_translated_page`: bind a newly written page's references to the current images.
    pub fn record_page(&mut self, page: &str, html: &str, renames: &HashMap<String, String>) {
        let refs: Refs = references(html)
            .into_iter()
            .map(|r| {
                let name = local_basename(&r.url);
                let id = self.lookup(&name, renames);
                (name, id)
            })
            .collect();
        self.pages.insert(page.to_string(), refs);
    }

    /// `repair_image_references` for one page: each reference resolved through its binding to the
    /// current image and renamed to that image's file name; a reference nothing resolves is kept
    /// (and reported). Nothing is written: see [`ReferenceMap::begin_repair`].
    pub fn repair_page(&mut self, page: &str, html: &str, renames: &HashMap<String, String>) -> PageRepair {
        let refs_found = references(html);
        if refs_found.is_empty() {
            self.pages.insert(page.to_string(), Refs::new());
            return PageRepair { html: html.to_string(), ..Default::default() };
        }
        let prior = self.pages.get(page).cloned().unwrap_or_default();
        let mut out = PageRepair::default();
        let mut edits = Vec::new();
        for r in refs_found {
            let name = local_basename(&r.url);
            let identity = self.binding(&prior, &name, renames);
            let target = identity.as_deref().and_then(|i| self.resolve_parent(i, true, &name));
            let verified = target.as_ref().filter(|t| self.current_ids().contains(t));
            let filename = verified.and_then(|t| self.parents.get(t)).map(|p| p.filename.clone()).unwrap_or_default();
            let Some(target) = verified.cloned().filter(|_| !filename.is_empty()) else {
                out.refs.insert(name.clone(), identity);
                out.unresolved.push(name);
                continue;
            };
            let replacement = replace_basename(&r.url, &filename);
            out.refs.insert(filename.clone(), Some(target));
            if replacement != r.url {
                edits.push((r.start, r.end, escape_attr(&replacement)));
                out.changes.push((name, filename));
            }
        }
        out.modified = !edits.is_empty();
        out.html = if out.modified { splice(html, edits) } else { html.to_string() };
        if !out.modified {
            self.pages.insert(page.to_string(), out.refs.clone());
        }
        out
    }

    /// Journal a repaired page before it is written: a stop between writing the page and saving its
    /// new bindings is recovered by the page's bytes ([`ReferenceMap::recover`]).
    pub fn begin_repair(&mut self, page: &str, before: &[u8], repair: &PageRepair) {
        let prior = self.pages.get(page).cloned().unwrap_or_default();
        self.repairs.insert(
            page.to_string(),
            RepairJournal {
                before_sha256: digest(before),
                after_sha256: digest(repair.html.as_bytes()),
                before_refs: prior,
                after_refs: repair.refs.clone(),
            },
        );
    }

    /// The repaired page was written: its new bindings replace the journal entry.
    pub fn finish_repair(&mut self, page: &str, repair: &PageRepair) {
        self.repairs.remove(page);
        self.pages.insert(page.to_string(), repair.refs.clone());
    }

    /// A journalled repair whose page could not be written: the old bindings stay.
    pub fn abandon_repair(&mut self, page: &str) {
        self.repairs.remove(page);
    }
}

/// `_LOCK`: one reader / writer of the image reference maps at a time (chapters are written by
/// several workers at once).
pub fn map_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// `record_translated_page`: after a translation writes `page` (a file of `folder`), bind its
/// references to the current images, when the folder has a map.
pub fn record_translated_page(folder: &Path, page: &str, html: &str, source_epub: &Path) {
    if !ReferenceMap::exists(folder) {
        return;
    }
    let _guard = map_lock();
    let Ok(mut map) = ReferenceMap::load(folder) else { return };
    if map.pending || map.recover(folder).is_err() {
        return;
    }
    let renames = renames(folder, source_epub);
    map.record_page(page, html, &renames);
    let _ = map.save(folder);
}

/// One `<img>` of a page: the tag's byte span and the href of the `<a>` around it, if any.
#[derive(Debug, Clone)]
struct Picture {
    start: usize,
    end: usize,
    link: Option<String>,
}

fn pictures(html: &str) -> Vec<Picture> {
    let mut out = Vec::new();
    let mut links: Vec<Option<String>> = Vec::new();
    for m in tag_re().captures_iter(html) {
        let whole = m.get(0).expect("match");
        let name = m[2].to_ascii_lowercase();
        let closing = !m[1].is_empty();
        if name == "a" {
            if closing {
                links.pop();
            } else if m[3].is_empty() {
                links.push(attr_span(whole.as_str(), "href").map(|(_, _, v)| v));
            }
        } else if name == "img" && !closing {
            let link = links.iter().rev().find_map(|l| l.clone()).filter(|h| !h.is_empty());
            out.push(Picture { start: whole.start(), end: whole.end(), link });
        }
    }
    out
}

/// `relink_source_pictures`: put each picture back inside the link that wraps it in the source.
/// Pictures are paired by position, so nothing is done unless source and output have the same
/// number of pictures. The empty link an older build left right after the picture is removed.
pub fn relink_source_pictures(translated_html: &str, source_html: &str) -> (String, usize) {
    let src = pictures(source_html);
    let out = pictures(translated_html);
    if src.len() != out.len() {
        return (translated_html.to_string(), 0);
    }
    static EMPTY_LINK: OnceLock<Regex> = OnceLock::new();
    let empty_link = EMPTY_LINK.get_or_init(|| Regex::new(r"(?is)^<a\b[^>]*>\s*</a\s*>").expect("valid pattern"));
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for (s, o) in src.iter().zip(&out) {
        let Some(href) = s.link.as_ref() else { continue };
        if o.link.is_some() {
            continue;
        }
        let mut end = o.end;
        if let Some(m) = empty_link.find(&translated_html[o.end..]) {
            end = o.end + m.end();
        }
        let img = &translated_html[o.start..o.end];
        edits.push((o.start, end, format!("<a href=\"{href}\">{img}</a>")));
    }
    let n = edits.len();
    if n == 0 {
        return (translated_html.to_string(), 0);
    }
    (splice(translated_html, edits), n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn epub(dir: &Path, name: &str, files: &[(&str, &[u8])]) -> std::path::PathBuf {
        let path = dir.join(name);
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&path).unwrap());
        let opts = zip::write::SimpleFileOptions::default();
        for (n, bytes) in files {
            zip.start_file(*n, opts).unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap();
        path
    }

    /// PySide6's `.resources_extracted` marker for `source`, as `_write_resource_extraction_marker` writes it.
    fn write_marker(folder: &Path, source: &Path) {
        let fp = glossarion_core::source_fingerprint::source_epub_content_fingerprint(source).unwrap();
        let marker = serde_json::json!({
            "version": 3,
            "created_at": "2026-12-01T00:00:00+00:00",
            "source_epub": fp,
            "images": {"source_filenames": []},
            "resources": {"css": [], "fonts": [], "epub_structure": [], "other": []},
        });
        std::fs::write(folder.join(".resources_extracted"), serde_json::to_string_pretty(&marker).unwrap()).unwrap();
    }

    #[test]
    fn a_stale_rename_map_is_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        let old = epub(tmp.path(), "old.epub", &[("OEBPS/Images/1.png", b"ONE")]);
        let new = epub(tmp.path(), "new.epub", &[("OEBPS/Images/1.png", b"OTHER-ONE")]);
        assert_eq!(rename_map_state(&out, &new), RenameMapState::Absent);
        std::fs::write(out.join(RENAME_MAP), r#"{"1.png": "chapter001_img_1.png"}"#).unwrap();
        // no marker: nothing says which source the map belongs to
        assert!(matches!(rename_map_state(&out, &new), RenameMapState::Stale(_)));
        assert!(renames(&out, &new).is_empty());
        // PySide6 extracted it from the old source: stale for the new one, valid for the old one
        write_marker(&out, &old);
        assert!(matches!(rename_map_state(&out, &new), RenameMapState::Stale(_)));
        assert!(renames(&out, &new).is_empty());
        assert_eq!(rename_map_state(&out, &old), RenameMapState::Valid);
        assert_eq!(renames(&out, &old)["1.png"], "chapter001_img_1.png");
        // ignoring never deletes it
        assert!(out.join(RENAME_MAP).is_file());
    }

    #[test]
    fn flags_pages_with_changed_images_or_links() {
        let src = r##"<p><img src="../Images/a.jpg"/></p><a href="#n1">1</a>"##;
        assert!(!page_needs_repair(src, r##"<p><img src="../Images/a.jpg"/></p><a href="#n1">1</a>"##, true));
        assert!(page_needs_repair(src, r##"<p><img src="images/b.jpg"/></p><a href="#n1">1</a>"##, false));
        let lost_link = r#"<p><img src="../Images/a.jpg"/></p>1"#;
        assert!(page_needs_repair(src, lost_link, true));
        assert!(!page_needs_repair(src, lost_link, false));
    }

    #[test]
    fn references_cover_every_image_setter() {
        let html = r#"<img src="../Images/a%20b.jpg?x=1"/><svg><image xlink:href="c.png"/></svg><object data="d.svg"></object><video poster="e.webp"></video><div style="background: url('f.gif')"></div><img src="https://x/y.jpg"/><img src="Interactive_Images/Glossarion_ch1_1.png"/>"#;
        let names: Vec<String> = references(html).iter().map(|r| local_basename(&r.url)).collect();
        assert_eq!(names, ["a b.jpg", "c.png", "d.svg", "e.webp", "f.gif"]);
        assert_eq!(replace_basename("../Images/a%20b.jpg?x=1#f", "z.webp"), "../Images/z.webp?x=1#f");
    }

    #[test]
    fn a_renamed_or_reencoded_source_image_is_followed_by_identity_not_position() {
        let tmp = tempfile::tempdir().unwrap();
        let old = epub(tmp.path(), "old.epub", &[
            ("OEBPS/Images/pic.jpg", b"PICTURE-ONE"),
            ("OEBPS/Images/map.jpg", b"MAP-BYTES"),
            ("OEBPS/Text/c1.xhtml", b"<html/>"),
        ]);
        let out = tmp.path().join("out");
        std::fs::create_dir_all(&out).unwrap();
        // the translation swapped the two pictures' order: position plays no part
        let page = r#"<p><img src="../Images/map.jpg"/></p><p><img alt="x" src="../Images/pic.jpg"/></p>"#;
        let mut map = ReferenceMap::load(&out).unwrap();
        map.sync(&epub_images(&old).unwrap(), &[("c1.html".into(), page.into())], &HashMap::new());
        map.save(&out).unwrap();

        // the new source build renamed pic.jpg (same bytes) and re-encoded map.jpg as WebP
        let new = epub(tmp.path(), "new.epub", &[
            ("OEBPS/Images/illustration_01.jpg", b"PICTURE-ONE"),
            ("OEBPS/Images/map.webp", b"MAP-WEBP"),
        ]);
        let mut map = ReferenceMap::load(&out).unwrap();
        map.sync(&epub_images(&new).unwrap(), &[("c1.html".into(), page.into())], &HashMap::new());
        let r = map.repair_page("c1.html", page, &HashMap::new());
        assert!(r.modified);
        assert_eq!(r.html, r#"<p><img src="../Images/map.webp"/></p><p><img alt="x" src="../Images/illustration_01.jpg"/></p>"#);
        assert_eq!(r.changes, vec![("map.jpg".to_string(), "map.webp".to_string()), ("pic.jpg".to_string(), "illustration_01.jpg".to_string())]);
        assert!(r.unresolved.is_empty());
        map.begin_repair("c1.html", page.as_bytes(), &r);
        map.save(&out).unwrap();
        std::fs::write(out.join("c1.html"), &r.html).unwrap();
        // a stop before the bindings were saved: the journal is recovered by the page's bytes
        let mut again = ReferenceMap::load(&out).unwrap();
        again.recover(&out).unwrap();
        assert_eq!(again.pages["c1.html"].keys().collect::<Vec<_>>(), ["illustration_01.jpg", "map.webp"]);
        // and a repaired page has nothing left to repair
        let r2 = again.repair_page("c1.html", &r.html, &HashMap::new());
        assert!(!r2.modified && r2.unresolved.is_empty());
    }

    #[test]
    fn a_name_nothing_binds_is_left_alone_and_reported() {
        let tmp = tempfile::tempdir().unwrap();
        let src = epub(tmp.path(), "b.epub", &[("OEBPS/Images/a.jpg", b"A"), ("OEBPS/Images/b.png", b"B")]);
        let page = r#"<img src="../Images/a_translated.jpg"/><img src="../Images/b.png"/>"#;
        let mut map = ReferenceMap::default();
        map.sync(&epub_images(&src).unwrap(), &[("p.html".into(), page.into())], &HashMap::new());
        let r = map.repair_page("p.html", page, &HashMap::new());
        assert!(!r.modified);
        assert_eq!(r.html, page);
        assert_eq!(r.unresolved, vec!["a_translated.jpg".to_string()]);
        // PySide6's rename map makes the alias resolve
        let mut aliases = HashMap::new();
        aliases.insert("a_translated.jpg".to_string(), "a.jpg".to_string());
        let mut map = ReferenceMap::default();
        map.sync(&epub_images(&src).unwrap(), &[], &aliases);
        let r = map.repair_page("p.html", page, &aliases);
        assert_eq!(r.html, r#"<img src="../Images/a.jpg"/><img src="../Images/b.png"/>"#);
    }

    #[test]
    fn colliding_file_names_establish_no_image() {
        let tmp = tempfile::tempdir().unwrap();
        let src = epub(tmp.path(), "c.epub", &[("A/x.jpg", b"1"), ("B/x.jpg", b"2"), ("B/y.gif", b"3")]);
        let imgs = epub_images(&src).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].filename, "y.gif");
        assert_eq!(imgs[0].sha256, digest(b"3"));
    }

    #[test]
    fn the_sidecar_round_trips_in_pyside6_format_and_records_pages() {
        let tmp = tempfile::tempdir().unwrap();
        let id = parent_identity("OEBPS/Images/a.jpg", &digest(b"A"));
        let py = format!(
            r#"{{"version": 1, "parents": {{"{id}": {{"source_path": "OEBPS/Images/a.jpg", "sha256": "{}", "filename": "a.jpg", "source_pages": ["OEBPS/Text/c1.xhtml"]}}}}, "pages": {{"response_c1.html": {{"a.jpg": "{id}", "gone.png": null}}}}, "current": {{"a.jpg": "{id}"}}, "pending": false}}"#,
            digest(b"A")
        );
        std::fs::write(tmp.path().join(SIDECAR), py).unwrap();
        std::fs::write(tmp.path().join(RENAME_MAP), r#"{"old.jpg": "mid.jpg", "mid.jpg": "a.jpg"}"#).unwrap();
        let source = epub(tmp.path(), "src.epub", &[("OEBPS/Images/a.jpg", b"A")]);
        write_marker(tmp.path(), &source);
        assert_eq!(renames(tmp.path(), &source)["old.jpg"], "a.jpg");
        record_translated_page(tmp.path(), "c2.html", r#"<img src="old.jpg"/><img src="none.jpg"/>"#, &source);
        let map = ReferenceMap::load(tmp.path()).unwrap();
        assert_eq!(map.pages["c2.html"]["old.jpg"].as_deref(), Some(id.as_str()));
        assert_eq!(map.pages["c2.html"]["none.jpg"], None);
        assert_eq!(map.pages["response_c1.html"]["gone.png"], None);
        assert_eq!(map.parents[&id].extra["source_pages"], serde_json::json!(["OEBPS/Text/c1.xhtml"]));
        assert_eq!(map.parents[&id].extra["referencing_pages"], serde_json::json!(["c2.html", "response_c1.html"]));
        // another version is never overwritten
        std::fs::write(tmp.path().join(SIDECAR), r#"{"version": 2}"#).unwrap();
        assert!(ReferenceMap::load(tmp.path()).is_err());
    }

    #[test]
    fn puts_pictures_back_in_their_links() {
        let src = r#"<p><a href="big.html"><img src="a.jpg"/></a></p><p><img src="b.jpg"/></p>"#;
        let out = r#"<p><img src="a.jpg"/><a href="big.html"></a></p><p><img src="b.jpg"/></p>"#;
        let (fixed, n) = relink_source_pictures(out, src);
        assert_eq!(n, 1);
        assert_eq!(fixed, r#"<p><a href="big.html"><img src="a.jpg"/></a></p><p><img src="b.jpg"/></p>"#);
        // already linked: nothing to do
        assert_eq!(relink_source_pictures(&fixed, src).1, 0);
    }
}
