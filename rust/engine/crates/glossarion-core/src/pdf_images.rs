//! The images embedded in a PDF (port of `extract_images_from_pdf` in `src/pdf_extractor.py`): every
//! image XObject a page draws (also inside its form XObjects) is saved as
//! `<images folder>/page_<page>_img_<index>.<ext>`, page and index counted from 1 as PyMuPDF does.
//!
//! JPEG (DCTDecode) images are saved as they are; images stored as raw samples (Flate, LZW, ASCII85,
//! RunLength or no filter) are turned into PNG: gray, RGB, CMYK, ICC-based, indexed and separation
//! colour spaces, 1 to 16 bits per component, image masks and inverted `/Decode` arrays. JPEG 2000,
//! JBIG2 and CCITT fax images (common in scans) are not decoded here; their pages are listed in
//! [`PageImages::undecodable`] so the import can render those pages with PDFium instead
//! (`pdf_render.rs`).

use lopdf::{Dictionary, Document, Object, ObjectId, Stream};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::Path;

/// Larger images are left out (a malformed size would otherwise ask for gigabytes).
const MAX_PIXELS: u64 = 120_000_000;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageImages {
    /// The saved file names (inside the images folder) of each page, page 1 first.
    pub files: Vec<Vec<String>>,
    /// 1-based pages that draw an image this module cannot decode (JPEG 2000, JBIG2, CCITT fax...).
    pub undecodable: Vec<usize>,
}

fn resolve<'a>(doc: &'a Document, obj: &'a Object) -> &'a Object {
    match obj {
        Object::Reference(id) => doc.get_object(*id).unwrap_or(obj),
        _ => obj,
    }
}

fn number(obj: &Object) -> Option<f64> {
    match obj {
        Object::Integer(i) => Some(*i as f64),
        Object::Real(r) => Some(*r as f64),
        _ => None,
    }
}

fn dict_number(doc: &Document, d: &Dictionary, key: &[u8]) -> Option<f64> {
    d.get(key).ok().map(|o| resolve(doc, o)).and_then(number)
}

fn name_of(obj: &Object) -> Option<&[u8]> {
    match obj {
        Object::Name(n) => Some(n.as_slice()),
        _ => None,
    }
}

/// The resources of a page, inherited from its page tree parents when the page has none.
fn page_resources(doc: &Document, page_id: ObjectId) -> Option<&Dictionary> {
    let mut cur = match doc.get_object(page_id).ok()? {
        Object::Dictionary(d) => d,
        _ => return None,
    };
    for _ in 0..64 {
        if let Ok(r) = cur.get(b"Resources") {
            if let Object::Dictionary(d) = resolve(doc, r) {
                return Some(d);
            }
        }
        let parent = match cur.get(b"Parent").ok()? {
            Object::Reference(id) => *id,
            _ => return None,
        };
        cur = match doc.get_object(parent).ok()? {
            Object::Dictionary(d) => d,
            _ => return None,
        };
    }
    None
}

/// The image XObjects a resource dictionary names, in order, with those of its form XObjects.
fn collect_images(doc: &Document, res: &Dictionary, depth: usize, seen: &mut HashSet<ObjectId>, out: &mut Vec<ObjectId>) {
    let Ok(xo) = res.get(b"XObject") else { return };
    let Object::Dictionary(xo) = resolve(doc, xo) else { return };
    for (_, v) in xo.iter() {
        let Object::Reference(id) = v else { continue };
        if !seen.insert(*id) {
            continue;
        }
        let Ok(Object::Stream(s)) = doc.get_object(*id) else { continue };
        let subtype = s.dict.get(b"Subtype").ok().and_then(name_of);
        if subtype == Some(&b"Image"[..]) {
            out.push(*id);
        } else if subtype == Some(&b"Form"[..]) && depth < 4 {
            if let Ok(r) = s.dict.get(b"Resources") {
                if let Object::Dictionary(d) = resolve(doc, r) {
                    collect_images(doc, d, depth + 1, seen, out);
                }
            }
        }
    }
}

fn filters(doc: &Document, dict: &Dictionary) -> Vec<Vec<u8>> {
    match dict.get(b"Filter").ok().map(|o| resolve(doc, o)) {
        Some(Object::Name(n)) => vec![n.clone()],
        Some(Object::Array(a)) => a.iter().filter_map(|o| name_of(resolve(doc, o)).map(|n| n.to_vec())).collect(),
        _ => Vec::new(),
    }
}

/// The stream data after its first `keep` filters (lopdf decodes Flate with predictors, LZW and
/// ASCII85; it refuses image streams, so the copy it decodes is not marked as one).
fn decode_first(stream: &Stream, all: &[Vec<u8>], keep: usize) -> Option<Vec<u8>> {
    if keep == 0 {
        return Some(stream.content.clone());
    }
    let mut copy = stream.clone();
    copy.dict.remove(b"Subtype");
    if keep < all.len() {
        copy.dict.set("Filter", Object::Array(all[..keep].iter().map(|n| Object::Name(n.clone())).collect()));
    }
    copy.decompressed_content().ok()
}

/// RunLengthDecode (lopdf does not handle it).
fn run_length_decode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 2);
    let mut i = 0usize;
    while i < data.len() {
        let len = data[i];
        i += 1;
        if len == 128 {
            break;
        } else if len < 128 {
            let n = len as usize + 1;
            let end = (i + n).min(data.len());
            out.extend_from_slice(&data[i..end]);
            i = end;
        } else if i < data.len() {
            out.extend(std::iter::repeat(data[i]).take(257 - len as usize));
            i += 1;
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
enum ColorSpace {
    Gray,
    Rgb,
    Cmyk,
    /// One tint component: 0 is no ink (white), the maximum is full ink.
    Separation,
    Indexed { base: Box<ColorSpace>, lookup: Vec<u8> },
}

impl ColorSpace {
    fn components(&self) -> usize {
        match self {
            ColorSpace::Gray | ColorSpace::Separation | ColorSpace::Indexed { .. } => 1,
            ColorSpace::Rgb => 3,
            ColorSpace::Cmyk => 4,
        }
    }
}

fn stream_bytes(doc: &Document, s: &Stream) -> Vec<u8> {
    let all = filters(doc, &s.dict);
    if all.is_empty() {
        s.content.clone()
    } else {
        decode_first(s, &all, all.len()).unwrap_or_default()
    }
}

fn color_space(doc: &Document, obj: &Object, depth: usize) -> Option<ColorSpace> {
    if depth > 4 {
        return None;
    }
    match resolve(doc, obj) {
        Object::Name(n) => match n.as_slice() {
            b"DeviceGray" | b"CalGray" | b"G" => Some(ColorSpace::Gray),
            b"DeviceRGB" | b"CalRGB" | b"RGB" => Some(ColorSpace::Rgb),
            b"DeviceCMYK" | b"CMYK" => Some(ColorSpace::Cmyk),
            _ => None,
        },
        Object::Array(a) => {
            let kind = name_of(resolve(doc, a.first()?))?;
            match kind {
                b"ICCBased" => {
                    let n = match resolve(doc, a.get(1)?) {
                        Object::Stream(s) => dict_number(doc, &s.dict, b"N").unwrap_or(3.0) as i64,
                        _ => 3,
                    };
                    match n {
                        1 => Some(ColorSpace::Gray),
                        3 => Some(ColorSpace::Rgb),
                        4 => Some(ColorSpace::Cmyk),
                        _ => None,
                    }
                }
                b"CalGray" => Some(ColorSpace::Gray),
                b"CalRGB" => Some(ColorSpace::Rgb),
                b"Separation" => Some(ColorSpace::Separation),
                b"Indexed" | b"I" => {
                    let base = color_space(doc, a.get(1)?, depth + 1)?;
                    if matches!(base, ColorSpace::Indexed { .. }) {
                        return None;
                    }
                    let lookup = match resolve(doc, a.get(3)?) {
                        Object::String(bytes, _) => bytes.clone(),
                        Object::Stream(s) => stream_bytes(doc, s),
                        _ => return None,
                    };
                    Some(ColorSpace::Indexed { base: Box::new(base), lookup })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn cmyk_to_rgb(c: u8, m: u8, y: u8, k: u8) -> [u8; 3] {
    let f = |v: u8| ((255 - v as u32) * (255 - k as u32) / 255) as u8;
    [f(c), f(m), f(y)]
}

/// The pixels of an image stored as raw samples, as PNG.
#[allow(clippy::too_many_arguments)]
fn samples_to_png(
    data: &[u8],
    width: usize,
    height: usize,
    bpc: usize,
    cs: Option<&ColorSpace>,
    image_mask: bool,
    inverted: bool,
) -> Option<Vec<u8>> {
    if !matches!(bpc, 1 | 2 | 4 | 8 | 16) {
        return None;
    }
    let comps = if image_mask { 1 } else { cs?.components() };
    let row_bytes = (width * comps * bpc).div_ceil(8);
    let maxv = ((1u32 << bpc.min(8)) - 1).max(1);
    let sample = |row: &[u8], k: usize| -> u32 {
        match bpc {
            8 => row.get(k).copied().unwrap_or(0) as u32,
            // the high byte of a 16-bit sample
            16 => row.get(2 * k).copied().unwrap_or(0) as u32,
            _ => {
                let bit = k * bpc;
                let byte = row.get(bit / 8).copied().unwrap_or(0) as u32;
                let shift = 8 - bpc - (bit % 8);
                (byte >> shift) & ((1 << bpc) - 1)
            }
        }
    };
    let to8 = |v: u32| (v * 255 / maxv) as u8;
    // a short stream (damaged file) is padded with zero samples
    let padded: Vec<u8>;
    let data: &[u8] = if data.len() < row_bytes * height {
        let mut p = data.to_vec();
        p.resize(row_bytes * height, 0);
        padded = p;
        &padded
    } else {
        data
    };
    let row_of = |y: usize| &data[y * row_bytes..(y + 1) * row_bytes];
    let gray = |value: u8| if inverted { 255 - value } else { value };
    let mut out = std::io::Cursor::new(Vec::new());
    if image_mask || matches!(cs, Some(ColorSpace::Gray) | Some(ColorSpace::Separation)) {
        let mut buf = Vec::with_capacity(width * height);
        for y in 0..height {
            let row = row_of(y);
            for x in 0..width {
                let v = to8(sample(row, x));
                let px = if image_mask {
                    // sample 0 paints (black) unless the Decode array is [1 0]
                    let painted = (v == 0) != inverted;
                    if painted { 0 } else { 255 }
                } else if matches!(cs, Some(ColorSpace::Separation)) {
                    255 - gray(v)
                } else {
                    gray(v)
                };
                buf.push(px);
            }
        }
        let img = image::GrayImage::from_raw(width as u32, height as u32, buf)?;
        img.write_to(&mut out, image::ImageFormat::Png).ok()?;
        return Some(out.into_inner());
    }
    let mut buf = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        let row = row_of(y);
        for x in 0..width {
            match cs? {
                ColorSpace::Rgb => {
                    for c in 0..3 {
                        buf.push(to8(sample(row, x * 3 + c)));
                    }
                }
                ColorSpace::Cmyk => {
                    let v: Vec<u8> = (0..4).map(|c| to8(sample(row, x * 4 + c))).collect();
                    buf.extend_from_slice(&cmyk_to_rgb(v[0], v[1], v[2], v[3]));
                }
                ColorSpace::Indexed { base, lookup } => {
                    let idx = sample(row, x) as usize;
                    let n = base.components();
                    let at = |c: usize| lookup.get(idx * n + c).copied().unwrap_or(0);
                    match base.as_ref() {
                        ColorSpace::Rgb => buf.extend_from_slice(&[at(0), at(1), at(2)]),
                        ColorSpace::Cmyk => buf.extend_from_slice(&cmyk_to_rgb(at(0), at(1), at(2), at(3))),
                        ColorSpace::Separation => {
                            let g = 255 - at(0);
                            buf.extend_from_slice(&[g, g, g]);
                        }
                        _ => {
                            let g = at(0);
                            buf.extend_from_slice(&[g, g, g]);
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    let img = image::RgbImage::from_raw(width as u32, height as u32, buf)?;
    img.write_to(&mut out, image::ImageFormat::Png).ok()?;
    Some(out.into_inner())
}

/// One image XObject as a file: (extension, bytes), or `None` when it cannot be decoded here.
fn decode_image(doc: &Document, stream: &Stream) -> Option<(&'static str, Vec<u8>)> {
    let d = &stream.dict;
    let width = dict_number(doc, d, b"Width").or_else(|| dict_number(doc, d, b"W"))? as i64;
    let height = dict_number(doc, d, b"Height").or_else(|| dict_number(doc, d, b"H"))? as i64;
    if width <= 0 || height <= 0 || (width as u64) * (height as u64) > MAX_PIXELS {
        return None;
    }
    let all = filters(doc, d);
    let last = all.last().map(|f| f.as_slice());
    match last {
        Some(b"DCTDecode") | Some(b"DCT") => {
            let jpeg = decode_first(stream, &all, all.len() - 1)?;
            (jpeg.len() > 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8).then_some(("jpg", jpeg))
        }
        Some(b"JPXDecode") | Some(b"JBIG2Decode") | Some(b"CCITTFaxDecode") | Some(b"CCF") => None,
        _ => {
            let raw = match last {
                Some(b"RunLengthDecode") | Some(b"RL") => run_length_decode(&decode_first(stream, &all, all.len() - 1)?),
                _ => decode_first(stream, &all, all.len())?,
            };
            let image_mask = matches!(d.get(b"ImageMask").ok().map(|o| resolve(doc, o)), Some(Object::Boolean(true)));
            let bpc = if image_mask { 1 } else { dict_number(doc, d, b"BitsPerComponent").unwrap_or(8.0) as usize };
            let cs = if image_mask {
                None
            } else {
                Some(color_space(doc, d.get(b"ColorSpace").ok()?, 0)?)
            };
            let inverted = match d.get(b"Decode").ok().map(|o| resolve(doc, o)) {
                Some(Object::Array(a)) if a.len() >= 2 => {
                    let lo = number(resolve(doc, &a[0])).unwrap_or(0.0);
                    let hi = number(resolve(doc, &a[1])).unwrap_or(1.0);
                    lo > hi
                }
                _ => false,
            };
            let png = samples_to_png(&raw, width as usize, height as usize, bpc, cs.as_ref(), image_mask, inverted)?;
            Some(("png", png))
        }
    }
}

/// Save the images of every page into `images_dir`.
pub fn extract_images(doc: &Document, images_dir: &Path) -> std::io::Result<PageImages> {
    let pages = doc.get_pages();
    let mut result = PageImages { files: Vec::with_capacity(pages.len()), undecodable: Vec::new() };
    let mut created = false;
    for (page_no, page_id) in pages.iter() {
        let mut ids = Vec::new();
        if let Some(res) = page_resources(doc, *page_id) {
            let mut seen = HashSet::new();
            collect_images(doc, res, 0, &mut seen, &mut ids);
        }
        let mut files = Vec::new();
        let mut unreadable = false;
        for (i, id) in ids.iter().enumerate() {
            let Ok(Object::Stream(s)) = doc.get_object(*id) else { continue };
            match decode_image(doc, s) {
                Some((ext, bytes)) => {
                    if !created {
                        std::fs::create_dir_all(images_dir)?;
                        created = true;
                    }
                    let name = format!("page_{page_no}_img_{}.{ext}", i + 1);
                    std::fs::write(images_dir.join(&name), &bytes)?;
                    files.push(name);
                }
                None => unreadable = true,
            }
        }
        if unreadable {
            result.undecodable.push(*page_no as usize);
        }
        result.files.push(files);
    }
    Ok(result)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use lopdf::dictionary;

    /// A PDF whose pages draw the given image streams (one page per entry).
    pub(crate) fn pdf_with_images(pages: Vec<Vec<Stream>>) -> Document {
        let mut doc = Document::with_version("1.5");
        let pages_id = doc.new_object_id();
        let mut kids = Vec::new();
        for images in pages {
            let mut xobjects = Dictionary::new();
            for (i, s) in images.into_iter().enumerate() {
                let id = doc.add_object(s);
                xobjects.set(format!("Im{}", i + 1), Object::Reference(id));
            }
            let content = doc.add_object(Stream::new(dictionary! {}, b"q 10 0 0 10 0 0 cm /Im1 Do Q".to_vec()));
            let page = doc.add_object(dictionary! {
                "Type" => "Page",
                "Parent" => pages_id,
                "Contents" => content,
                "Resources" => dictionary! { "XObject" => Object::Dictionary(xobjects) },
            });
            kids.push(Object::Reference(page));
        }
        let count = kids.len() as i64;
        doc.objects.insert(
            pages_id,
            Object::Dictionary(dictionary! {
                "Type" => "Pages",
                "Kids" => kids,
                "Count" => count,
                "MediaBox" => vec![Object::Integer(0), Object::Integer(0), Object::Integer(595), Object::Integer(842)],
            }),
        );
        let catalog = doc.add_object(dictionary! { "Type" => "Catalog", "Pages" => pages_id });
        doc.trailer.set("Root", catalog);
        doc
    }

    pub(crate) fn gray_image(width: i64, height: i64, pixels: Vec<u8>) -> Stream {
        Stream::new(
            dictionary! {
                "Type" => "XObject",
                "Subtype" => "Image",
                "Width" => width,
                "Height" => height,
                "ColorSpace" => "DeviceGray",
                "BitsPerComponent" => 8,
            },
            pixels,
        )
    }

    fn tiny_jpeg() -> Vec<u8> {
        let img = image::RgbImage::from_pixel(4, 3, image::Rgb([200, 10, 10]));
        let mut out = std::io::Cursor::new(Vec::new());
        img.write_to(&mut out, image::ImageFormat::Jpeg).unwrap();
        out.into_inner()
    }

    #[test]
    fn saves_jpeg_raw_and_unsupported_images_per_page() {
        let tmp = tempfile::tempdir().unwrap();
        let jpeg = tiny_jpeg();
        let dct = Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image", "Width" => 4, "Height" => 3,
                "ColorSpace" => "DeviceRGB", "BitsPerComponent" => 8, "Filter" => "DCTDecode",
            },
            jpeg.clone(),
        );
        let mut flate = gray_image(2, 2, vec![0, 255, 128, 64]);
        flate.compress().unwrap();
        let jbig2 = Stream::new(
            dictionary! {
                "Type" => "XObject", "Subtype" => "Image", "Width" => 8, "Height" => 8,
                "ColorSpace" => "DeviceGray", "BitsPerComponent" => 1, "Filter" => "JBIG2Decode",
            },
            vec![0u8; 16],
        );
        let doc = pdf_with_images(vec![vec![dct, flate], vec![], vec![jbig2]]);
        let found = extract_images(&doc, tmp.path()).unwrap();
        assert_eq!(found.files.len(), 3);
        assert_eq!(found.files[0], vec!["page_1_img_1.jpg".to_string(), "page_1_img_2.png".to_string()]);
        assert!(found.files[1].is_empty());
        assert!(found.files[2].is_empty());
        assert_eq!(found.undecodable, vec![3]);
        assert_eq!(std::fs::read(tmp.path().join("page_1_img_1.jpg")).unwrap(), jpeg);
        let png = image::open(tmp.path().join("page_1_img_2.png")).unwrap().to_luma8();
        assert_eq!(png.dimensions(), (2, 2));
        assert_eq!(png.into_raw(), vec![0, 255, 128, 64]);
    }

    #[test]
    fn masks_indexed_and_cmyk_samples_become_pixels() {
        // 1-bit image mask: 0 paints black
        let png = samples_to_png(&[0b0101_0000], 4, 1, 1, None, true, false).unwrap();
        let img = image::load_from_memory(&png).unwrap().to_luma8();
        assert_eq!(img.into_raw(), vec![0, 255, 0, 255]);
        // inverted gray
        let png = samples_to_png(&[0, 255], 2, 1, 8, Some(&ColorSpace::Gray), false, true).unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().to_luma8().into_raw(), vec![255, 0]);
        // 4-bit indexed RGB palette
        let cs = ColorSpace::Indexed { base: Box::new(ColorSpace::Rgb), lookup: vec![1, 2, 3, 250, 251, 252] };
        let png = samples_to_png(&[0x01], 2, 1, 4, Some(&cs), false, false).unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().to_rgb8().into_raw(), vec![1, 2, 3, 250, 251, 252]);
        // CMYK: no ink is white, full black ink is black
        let png = samples_to_png(&[0, 0, 0, 0, 0, 0, 0, 255], 2, 1, 8, Some(&ColorSpace::Cmyk), false, false).unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().to_rgb8().into_raw(), vec![255, 255, 255, 0, 0, 0]);
        // run length
        assert_eq!(run_length_decode(&[1, b'a', b'b', 254, b'z', 128]), b"abzzz".to_vec());
    }
}
