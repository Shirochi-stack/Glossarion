//! PDF pages drawn as images with PDFium (PySide6 renders them with PyMuPDF: `page.get_pixmap` in
//! `prepare_pdf_images_for_vision_ocr` and the "Page Images" render mode). PDFium is an optional
//! runtime download (the welcome screen's "PDF page renderer" row, `pdfium_deps.rs` in the translator
//! crate): never packaged, never linked. The library is opened here with `libloading` and used through
//! its C API, inside the PDF worker process (`pdf_book.rs`), so a crash in it only ends that process.

use anyhow::{anyhow, bail, Result};
use std::os::raw::{c_char, c_int, c_ulong, c_void};
use std::path::Path;

/// `PDF_IMAGE_RENDER_SCALE`'s default in `pdf_extractor.py`: pages are drawn at twice their size.
pub const DEFAULT_RENDER_SCALE: f32 = 2.0;

/// A page larger than this many pixels is drawn smaller (a malformed page size would otherwise ask
/// for gigabytes).
const MAX_PAGE_PIXELS: f32 = 40_000_000.0;

/// `FPDF_ANNOT`: draw annotations (form fields, stamps) as PyMuPDF does.
const FPDF_ANNOT: c_int = 0x01;

/// The file name of a rendered page (`page_{n}.png` in `pdf_extractor.py`).
pub fn page_image_name(page: usize) -> String {
    format!("page_{page}.png")
}

fn open_library(path: &Path) -> Result<libloading::Library> {
    // SAFETY: PDFium's initialisers only set up its own state; the library stays loaded until the
    // worker process exits.
    #[cfg(windows)]
    let lib = unsafe {
        libloading::os::windows::Library::load_with_flags(path, libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH)
            .map(libloading::Library::from)
    };
    #[cfg(not(windows))]
    let lib = unsafe { libloading::Library::new(path) };
    lib.map_err(|e| anyhow!("the PDF page renderer {} did not load: {e}", path.display()))
}

type Handle = *mut c_void;

/// Draw every page of the PDF in `bytes` into `out_dir` as `page_<n>.png`. Returns the file names,
/// page 1 first; a page that fails to draw has an empty name.
pub fn render_pages(library: &Path, bytes: &[u8], scale: f32, out_dir: &Path) -> Result<Vec<String>> {
    if bytes.len() > c_int::MAX as usize {
        bail!("the PDF is too large for the page renderer");
    }
    let scale = if scale.is_finite() { scale.clamp(0.5, 4.0) } else { DEFAULT_RENDER_SCALE };
    let lib = open_library(library)?;
    std::fs::create_dir_all(out_dir)?;
    // SAFETY: the signatures below are PDFium's public C API (fpdfview.h); handles are used only
    // while their document / page is open and every one is closed before returning.
    unsafe {
        macro_rules! sym {
            ($name:literal, $ty:ty) => {
                *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                    .map_err(|e| anyhow!("the PDF page renderer has no {}: {e}", $name))?
            };
        }
        let init: unsafe extern "C" fn() = sym!("FPDF_InitLibrary", unsafe extern "C" fn());
        let load_doc: unsafe extern "C" fn(*const c_void, c_int, *const c_char) -> Handle =
            sym!("FPDF_LoadMemDocument", unsafe extern "C" fn(*const c_void, c_int, *const c_char) -> Handle);
        let last_error: unsafe extern "C" fn() -> c_ulong = sym!("FPDF_GetLastError", unsafe extern "C" fn() -> c_ulong);
        let page_count: unsafe extern "C" fn(Handle) -> c_int = sym!("FPDF_GetPageCount", unsafe extern "C" fn(Handle) -> c_int);
        let load_page: unsafe extern "C" fn(Handle, c_int) -> Handle =
            sym!("FPDF_LoadPage", unsafe extern "C" fn(Handle, c_int) -> Handle);
        let page_w: unsafe extern "C" fn(Handle) -> f32 = sym!("FPDF_GetPageWidthF", unsafe extern "C" fn(Handle) -> f32);
        let page_h: unsafe extern "C" fn(Handle) -> f32 = sym!("FPDF_GetPageHeightF", unsafe extern "C" fn(Handle) -> f32);
        let bmp_create: unsafe extern "C" fn(c_int, c_int, c_int) -> Handle =
            sym!("FPDFBitmap_Create", unsafe extern "C" fn(c_int, c_int, c_int) -> Handle);
        let bmp_fill: unsafe extern "C" fn(Handle, c_int, c_int, c_int, c_int, c_ulong) -> c_int =
            sym!("FPDFBitmap_FillRect", unsafe extern "C" fn(Handle, c_int, c_int, c_int, c_int, c_ulong) -> c_int);
        let render: unsafe extern "C" fn(Handle, Handle, c_int, c_int, c_int, c_int, c_int, c_int) =
            sym!("FPDF_RenderPageBitmap", unsafe extern "C" fn(Handle, Handle, c_int, c_int, c_int, c_int, c_int, c_int));
        let bmp_buffer: unsafe extern "C" fn(Handle) -> *mut c_void =
            sym!("FPDFBitmap_GetBuffer", unsafe extern "C" fn(Handle) -> *mut c_void);
        let bmp_stride: unsafe extern "C" fn(Handle) -> c_int = sym!("FPDFBitmap_GetStride", unsafe extern "C" fn(Handle) -> c_int);
        let bmp_destroy: unsafe extern "C" fn(Handle) = sym!("FPDFBitmap_Destroy", unsafe extern "C" fn(Handle));
        let close_page: unsafe extern "C" fn(Handle) = sym!("FPDF_ClosePage", unsafe extern "C" fn(Handle));
        let close_doc: unsafe extern "C" fn(Handle) = sym!("FPDF_CloseDocument", unsafe extern "C" fn(Handle));

        init();
        let doc = load_doc(bytes.as_ptr() as *const c_void, bytes.len() as c_int, std::ptr::null());
        if doc.is_null() {
            bail!("the PDF page renderer could not open this PDF (error {})", last_error());
        }
        let count = page_count(doc).max(0) as usize;
        let mut names = Vec::with_capacity(count);
        for index in 0..count {
            let page = load_page(doc, index as c_int);
            if page.is_null() {
                names.push(String::new());
                continue;
            }
            let (w_pt, h_pt) = (page_w(page).max(1.0), page_h(page).max(1.0));
            let mut s = scale;
            if w_pt * h_pt * s * s > MAX_PAGE_PIXELS {
                s = (MAX_PAGE_PIXELS / (w_pt * h_pt)).sqrt();
            }
            let (w, h) = ((w_pt * s).round().max(1.0) as c_int, (h_pt * s).round().max(1.0) as c_int);
            let bmp = bmp_create(w, h, 0);
            if bmp.is_null() {
                close_page(page);
                names.push(String::new());
                continue;
            }
            bmp_fill(bmp, 0, 0, w, h, 0xFFFF_FFFF);
            render(bmp, page, 0, 0, w, h, 0, FPDF_ANNOT);
            let stride = bmp_stride(bmp).max(0) as usize;
            let buf = bmp_buffer(bmp) as *const u8;
            let (wu, hu) = (w as usize, h as usize);
            let mut rgb = Vec::with_capacity(wu * hu * 3);
            if !buf.is_null() && stride >= wu * 4 {
                let data = std::slice::from_raw_parts(buf, stride * hu);
                for y in 0..hu {
                    let row = &data[y * stride..y * stride + wu * 4];
                    for px in row.chunks_exact(4) {
                        // BGRx
                        rgb.extend_from_slice(&[px[2], px[1], px[0]]);
                    }
                }
            }
            bmp_destroy(bmp);
            close_page(page);
            let name = page_image_name(index + 1);
            let saved = image::RgbImage::from_raw(w as u32, h as u32, rgb)
                .map(|img| img.save_with_format(out_dir.join(&name), image::ImageFormat::Png).is_ok())
                .unwrap_or(false);
            names.push(if saved { name } else { String::new() });
        }
        close_doc(doc);
        // the library stays loaded: the worker process exits after the import
        std::mem::forget(lib);
        Ok(names)
    }
}

/// Open the library and look up the entry points [`render_pages`] uses (the installer's check).
pub fn check_library(library: &Path) -> Result<()> {
    let lib = open_library(library)?;
    for name in [
        "FPDF_InitLibrary",
        "FPDF_LoadMemDocument",
        "FPDF_GetPageCount",
        "FPDF_LoadPage",
        "FPDF_RenderPageBitmap",
        "FPDFBitmap_Create",
        "FPDFBitmap_GetBuffer",
    ] {
        // SAFETY: only the symbol's presence is checked; nothing is called.
        unsafe {
            lib.get::<unsafe extern "C" fn()>(format!("{name}\0").as_bytes())
                .map_err(|e| anyhow!("{} has no {name}: {e}", library.display()))?;
        }
    }
    std::mem::forget(lib);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_an_error_not_a_crash() {
        let tmp = tempfile::tempdir().unwrap();
        let err = render_pages(&tmp.path().join("no-pdfium.dll"), b"%PDF-1.4", 2.0, tmp.path()).unwrap_err();
        assert!(err.to_string().contains("did not load"), "{err}");
        assert!(check_library(&tmp.path().join("no-pdfium.so")).is_err());
        assert_eq!(page_image_name(3), "page_3.png");
    }
}
