//! Image-only ZIP / CBZ archives as EPUB books (port of `src/image_archive_epub.py`, without the
//! reading-order dialog): pages are read in natural filename order, nested archives become chapters of
//! their own, and loose pages are split into chapters when their file names carry a chapter number.

use anyhow::{bail, Result};
use regex::Regex;
use std::io::{Cursor, Read, Seek};
use std::path::Path;
use std::sync::OnceLock;

use crate::epub_package::{
    media_type_for_ext, natural_cmp, write_epub, xml_escape, PkgItem, PkgSpine,
};
use crate::html_book::safe_member_name;

pub const IMAGE_EXTENSIONS: [&str; 8] = ["jpg", "jpeg", "png", "gif", "webp", "bmp", "svg", "avif"];
const MAX_DEPTH: usize = 4;
/// Largest total size of page images read into memory.
const MAX_IMAGE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

pub fn is_image_ext(ext: &str) -> bool {
    IMAGE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

fn ext_of(name: &str) -> String {
    Path::new(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
}

pub struct ArchiveImage {
    /// Path of the page inside its (innermost) archive.
    pub name: String,
    pub ext: String,
    /// The nested archives the page was found in (empty for the top level).
    pub chain: Vec<String>,
    pub data: Vec<u8>,
}

impl ArchiveImage {
    fn sort_name(&self) -> String {
        let mut p = self.chain.join("/");
        if !p.is_empty() {
            p.push('/');
        }
        p.push_str(&self.name);
        p
    }
}

#[derive(Default)]
pub struct Scan {
    pub images: Vec<ArchiveImage>,
    pub nested: usize,
    /// Entries that are neither pages nor archives (ignored).
    pub other: Vec<String>,
}

fn collect<R: Read + Seek>(
    reader: R,
    chain: &[String],
    depth: usize,
    scan: &mut Scan,
    total: &mut u64,
) -> Result<()> {
    let mut zip = zip::ZipArchive::new(reader)?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        if entry.is_dir() {
            continue;
        }
        let Some(name) = safe_member_name(&entry.name()?)? else {
            continue;
        };
        let ext = ext_of(&name);
        let leaf = name.rsplit('/').next().unwrap_or(&name).to_ascii_lowercase();
        if leaf == "comicinfo.xml" {
            continue;
        }
        if is_image_ext(&ext) || ((ext == "zip" || ext == "cbz") && depth < MAX_DEPTH) {
            *total = total.saturating_add(entry.size());
            if *total > MAX_IMAGE_BYTES {
                bail!("Archive is too large to import");
            }
            let mut data = Vec::with_capacity(entry.size().min(64 * 1024 * 1024) as usize);
            (&mut entry).take(MAX_IMAGE_BYTES).read_to_end(&mut data)?;
            if is_image_ext(&ext) {
                scan.images.push(ArchiveImage {
                    name,
                    ext,
                    chain: chain.to_vec(),
                    data,
                });
            } else {
                scan.nested += 1;
                let mut next = chain.to_vec();
                next.push(name);
                collect(Cursor::new(data), &next, depth + 1, scan, total)?;
            }
        } else {
            scan.other.push(name);
        }
    }
    Ok(())
}

pub fn scan_image_archive(path: &Path) -> Result<Scan> {
    let file = std::fs::File::open(path)?;
    let mut scan = Scan::default();
    let mut total = 0u64;
    collect(file, &[], 0, &mut scan, &mut total)?;
    scan.images
        .sort_by(|a, b| natural_cmp(&a.sort_name(), &b.sort_name()));
    Ok(scan)
}

/// A ZIP/CBZ that holds page images (and nothing but archives, metadata and junk besides).
pub fn is_image_archive(path: &Path) -> bool {
    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(mut zip) = zip::ZipArchive::new(file) else {
        return false;
    };
    let mut images = 0usize;
    for i in 0..zip.len() {
        let Ok(e) = zip.by_index_raw(i) else {
            return false;
        };
        if e.is_dir() {
            continue;
        }
        let Ok(raw) = e.name() else {
            return false;
        };
        match safe_member_name(&raw) {
            Err(_) => return false,
            Ok(None) => {}
            Ok(Some(name)) => {
                let ext = ext_of(&name);
                if is_image_ext(&ext) {
                    images += 1;
                } else if ext != "zip" && ext != "cbz" && !name.to_ascii_lowercase().ends_with("comicinfo.xml") {
                    return false;
                }
            }
        }
    }
    images > 0
}

fn chapter_page(stem: &str) -> Option<(u64, u64)> {
    static SEP: OnceLock<Regex> = OnceLock::new();
    let sep = SEP.get_or_init(|| Regex::new(r"^(\d+)[_\-. ](\d+)$").unwrap());
    if let Some(c) = sep.captures(stem) {
        return Some((c[1].parse().ok()?, c[2].parse().ok()?));
    }
    if stem.len() >= 4 && stem.chars().all(|c| c.is_ascii_digit()) {
        let (ch, page) = stem.split_at(stem.len() - 3);
        return Some((ch.parse().ok()?, page.parse().ok()?));
    }
    None
}

/// Chapter groups from names like `581001.png` or `001_001.png`, or `None` when the names do not carry one.
fn filename_groups(images: &[&ArchiveImage]) -> Option<Vec<(String, Vec<usize>)>> {
    if images.len() < 3 {
        return None;
    }
    let mut groups: Vec<(u64, Vec<usize>)> = Vec::new();
    for (i, img) in images.iter().enumerate() {
        let stem = Path::new(&img.name)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (chapter, _) = chapter_page(&stem)?;
        match groups.iter_mut().find(|g| g.0 == chapter) {
            Some(g) => g.1.push(i),
            None => groups.push((chapter, vec![i])),
        }
    }
    if groups.len() < 2 {
        return None;
    }
    Some(
        groups
            .into_iter()
            .map(|(c, idx)| (format!("Chapter {c}"), idx))
            .collect(),
    )
}

/// Chapter titles with the indexes (into `scan.images`) of their pages.
fn image_groups(scan: &Scan) -> Vec<(String, Vec<usize>)> {
    let all: Vec<&ArchiveImage> = scan.images.iter().collect();
    if scan.nested == 0 {
        return filename_groups(&all)
            .unwrap_or_else(|| vec![("Images".to_string(), (0..all.len()).collect())]);
    }
    // one chapter group per top-level nested archive, loose pages together
    let mut keys: Vec<String> = Vec::new();
    for img in &scan.images {
        let key = img.chain.first().cloned().unwrap_or_default();
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let mut out = Vec::new();
    for key in keys {
        let idx: Vec<usize> = scan
            .images
            .iter()
            .enumerate()
            .filter(|(_, im)| im.chain.first().cloned().unwrap_or_default() == key)
            .map(|(i, _)| i)
            .collect();
        let members: Vec<&ArchiveImage> = idx.iter().map(|&i| &scan.images[i]).collect();
        if let Some(g) = filename_groups(&members) {
            for (title, local) in g {
                out.push((title, local.into_iter().map(|l| idx[l]).collect()));
            }
            continue;
        }
        let title = if key.is_empty() {
            "Images".to_string()
        } else {
            Path::new(&key)
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or(key.clone())
        };
        out.push((title, idx));
    }
    out
}

fn safe_internal_stem(name: &str, fallback: &str) -> String {
    let stem = Path::new(name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed: String = cleaned
        .trim_matches(|c| matches!(c, '.' | '_' | '-'))
        .chars()
        .take(80)
        .collect();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed
    }
}

/// Convert the archive to an EPUB with one XHTML chapter per group of pages. Returns the chapter count.
pub fn convert_image_archive_to_epub(
    archive: &Path,
    epub_out: &Path,
    title: Option<&str>,
) -> Result<usize> {
    if archive == epub_out {
        bail!("EPUB output must differ from the source archive.");
    }
    let scan = scan_image_archive(archive)?;
    if scan.images.is_empty() {
        bail!("Archive does not contain any supported images.");
    }
    let groups = image_groups(&scan);
    let book_title = title.map(String::from).unwrap_or_else(|| {
        archive
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Book".into())
    });

    let mut items = vec![PkgItem {
        name: "styles.css".into(),
        data: b"html, body { margin: 0; padding: 0; }\nbody { background: #fff; }\n.image-page { margin: 0; padding: 0; text-align: center; page-break-after: always; }\n.image-page img { max-width: 100%; height: auto; display: block; margin: 0 auto; }\n".to_vec(),
        media_type: "text/css".into(),
    }];
    let mut spine = Vec::new();
    let mut cover: Option<String> = None;
    let mut images_out: Vec<PkgItem> = Vec::new();
    for (ci, (group_title, idx)) in groups.iter().enumerate() {
        let n = ci + 1;
        let mut tags = String::new();
        for (pi, &img_i) in idx.iter().enumerate() {
            let img = &scan.images[img_i];
            let stem = safe_internal_stem(&img.name, &format!("image_{:04}", pi + 1));
            let name = format!("images/chapter_{n:04}_src_{:04}_{stem}.{}", pi + 1, img.ext);
            if cover.is_none() {
                cover = Some(name.clone());
            }
            tags.push_str(&format!(
                "    <img src=\"../{}\" alt=\"Image {}\"/>\n",
                xml_escape(&crate::epub_package::encode_href(&name)),
                pi + 1
            ));
            images_out.push(PkgItem {
                name,
                data: img.data.clone(),
                media_type: media_type_for_ext(&img.ext).unwrap_or("image/jpeg").to_string(),
            });
        }
        let chapter_name = format!("chapters/chapter_{n:04}.xhtml");
        let xhtml = format!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\" lang=\"und\" xml:lang=\"und\">\n<head><title>{}</title><link rel=\"stylesheet\" type=\"text/css\" href=\"../styles.css\"/></head>\n<body>\n  <section class=\"image-page\" id=\"chapter-{n:04}\">\n{tags}  </section>\n</body>\n</html>\n",
            xml_escape(group_title)
        );
        items.push(PkgItem {
            name: chapter_name.clone(),
            data: xhtml.into_bytes(),
            media_type: "application/xhtml+xml".into(),
        });
        spine.push(PkgSpine {
            name: chapter_name,
            title: group_title.clone(),
        });
    }
    items.extend(images_out);
    write_epub(epub_out, &book_title, "und", &items, &spine, cover.as_deref())?;
    Ok(spine.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn make_zip(path: &Path, names: &[&str]) {
        let f = std::fs::File::create(path).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let o = zip::write::SimpleFileOptions::default();
        for n in names {
            z.start_file(*n, o).unwrap();
            z.write_all(&[1, 2, 3]).unwrap();
        }
        z.finish().unwrap();
    }

    #[test]
    fn splits_chapters_by_file_name() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("manga.cbz");
        make_zip(&p, &["581001.png", "581002.png", "582001.png", "582002.png", "ComicInfo.xml"]);
        assert!(is_image_archive(&p));
        let out = tmp.path().join("m.epub");
        assert_eq!(convert_image_archive_to_epub(&p, &out, None).unwrap(), 2);
        let meta = crate::epub::inspect_epub(&out).unwrap();
        assert_eq!(meta.spine.len(), 2);
        assert!(meta.cover_path.is_some());
    }

    #[test]
    fn loose_pages_stay_in_one_chapter_and_html_zip_is_not_images() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("pages.zip");
        make_zip(&p, &["page1.jpg", "page2.jpg", "page10.jpg"]);
        let out = tmp.path().join("p.epub");
        assert_eq!(convert_image_archive_to_epub(&p, &out, Some("Pages")).unwrap(), 1);
        let h = tmp.path().join("h.zip");
        make_zip(&h, &["a.html", "b.png"]);
        assert!(!is_image_archive(&h));
    }
}
