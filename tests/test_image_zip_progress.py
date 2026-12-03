"""Image-only ZIPs: natural sort by default, the confirmed reading order saved as
``<book>.content.opf``, one Progress Manager row per image, the 'Pending translation'
status / legend, and parallel Vision OCR requests of a one-chapter book in batch mode."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import image_archive_epub as iae  # noqa: E402
import image_sort_core as isc  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOSSARION_LIBRARY_DIR", str(tmp_path / "_library"))
    monkeypatch.delenv("OUTPUT_DIRECTORY", raising=False)
    monkeypatch.delenv("OUTPUT_DIR", raising=False)
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _png_bytes(seed=0):
    from io import BytesIO

    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (8, 8), (seed * 40 % 255, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _image_zip(path, names):
    with zipfile.ZipFile(path, "w") as zf:
        for index, name in enumerate(names):
            zf.writestr(name, _png_bytes(index))
    return str(path)


NAMES = ["Vol 1/10.png", "Vol 1/2.png", "Vol 1/1.png", "Vol 1/cover.png"]


# ---------------------------------------------------------------------------
# natural sort default
# ---------------------------------------------------------------------------


def test_numeric_sort_is_natural_and_the_default():
    assert isc.sort_paths(["10.png", "2.png", "1.png"], "numeric") == ["1.png", "2.png", "10.png"]
    assert isc.sort_paths(["10.png", "2.png", "1.png"], "name") == ["1.png", "10.png", "2.png"]
    assert isc.sort_paths(["a", "b", "c"], "reverse") == ["c", "b", "a"]
    # Number starts sorted ascending (its next click reverses), like the manga Files list
    assert isc.INITIAL_SORT_ASCENDING == {"name": True, "numeric": False, "date": True}
    assert isc.sort_button_text("numeric", False) == ("↓ Number", "Sort numerically (10, 2, 1). Click to switch.")


def test_archive_default_order_is_natural(tmp_path):
    archive = _image_zip(tmp_path / "book.zip", NAMES)
    assert iae.archive_image_names(archive) == ["Vol 1/1.png", "Vol 1/2.png", "Vol 1/10.png", "Vol 1/cover.png"]


def test_manga_files_list_sorts_through_the_shared_helpers():
    """The manga tab's sort and the image ZIP dialog are one implementation."""
    import manga_files_core

    assert manga_files_core._natural_sort_key is isc.natural_sort_key
    source = (SRC_DIR / "manga_integration.py").read_text(encoding="utf-8")
    assert "build_sort_bar(" in source and "configure_order_list(" in source
    assert "apply_sort_button_text(" in source


# ---------------------------------------------------------------------------
# content.opf creation and reuse
# ---------------------------------------------------------------------------


def _convert(archive, out_dir, order=None):
    epub = iae.image_order_epub_path(archive, str(out_dir))
    os.makedirs(os.path.dirname(epub), exist_ok=True)
    iae.convert_image_archive_to_epub(archive, epub, image_order=order)
    return epub


def test_conversion_writes_the_order_file_in_natural_order(tmp_path):
    archive = _image_zip(tmp_path / "book.zip", NAMES)
    epub = _convert(archive, tmp_path / "conv")
    sidecar = iae.image_order_sidecar_path(epub)
    assert sidecar.endswith(".content.opf") and os.path.isfile(sidecar)
    saved = iae.read_image_order(sidecar)
    assert saved["order"] == ["Vol 1/1.png", "Vol 1/2.png", "Vol 1/10.png", "Vol 1/cover.png"]
    assert saved["sort"] == "numeric"
    assert not iae.image_order_needs_rebuild(epub)
    pages = iae.image_archive_epub_pages(epub)
    names = [image["name"] for page in pages for image in page["images"]]
    assert names == ["1.png", "2.png", "10.png", "cover.png"]


def test_confirmed_order_is_reused_and_a_changed_order_rebuilds(tmp_path):
    archive = _image_zip(tmp_path / "book.zip", NAMES)
    epub = iae.image_order_epub_path(archive, str(tmp_path / "conv"))
    os.makedirs(os.path.dirname(epub), exist_ok=True)
    custom = ["Vol 1/cover.png", "Vol 1/1.png", "Vol 1/2.png", "Vol 1/10.png"]
    # the dialog saves the order before the first conversion
    iae.write_image_order(iae.image_order_sidecar_path(epub), archive, custom, sort_label="custom")
    assert iae.needs_image_archive_group_rebuild(epub) or not os.path.exists(epub)
    iae.convert_image_archive_to_epub(archive, epub)  # no order passed: the saved one is used
    names = [i["name"] for p in iae.image_archive_epub_pages(epub) for i in p["images"]]
    assert names == ["cover.png", "1.png", "2.png", "10.png"]
    assert iae.read_image_order(iae.image_order_sidecar_path(epub))["sort"] == "custom"
    assert not iae.image_order_needs_rebuild(epub)

    # reopening the dialog changes the order -> the EPUB is rebuilt in the new order
    iae.write_image_order(iae.image_order_sidecar_path(epub), archive, list(reversed(custom)), sort_label="custom")
    assert iae.image_order_needs_rebuild(epub)
    iae.convert_image_archive_to_epub(archive, epub)
    names = [i["name"] for p in iae.image_archive_epub_pages(epub) for i in p["images"]]
    assert names == ["10.png", "2.png", "1.png", "cover.png"]
    assert not iae.image_order_needs_rebuild(epub)


def test_order_file_is_a_readable_opf(tmp_path):
    import xml.etree.ElementTree as ET

    archive = _image_zip(tmp_path / "book.zip", ["a b/1.png", "a b/2.png"])
    epub = _convert(archive, tmp_path / "conv")
    root = ET.parse(iae.image_order_sidecar_path(epub)).getroot()
    assert root.tag.endswith("package")
    spine = [el for el in root.iter() if el.tag.endswith("itemref")]
    assert len(spine) == 2


def test_first_run_dialog_only_when_no_order_is_saved(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import image_order_dialog as iod

    archive = _image_zip(tmp_path / "book.zip", NAMES)
    shown = []

    class FakeDialog:
        def __init__(self, parent, archive_path, names, dates=None, sort_label="numeric"):
            shown.append(list(names))
            self.sort_label = sort_label

        def exec(self):
            return 1

        def ordered_names(self):
            return list(reversed(shown[-1]))

        def deleteLater(self):
            pass

    monkeypatch.setattr(iod, "ImageOrderDialog", FakeDialog)
    conv = str(tmp_path / "conv")
    assert iod.confirm_image_zip_orders(None, [archive], conv) is True
    assert shown == [["Vol 1/1.png", "Vol 1/2.png", "Vol 1/10.png", "Vol 1/cover.png"]]
    saved = iae.read_image_order(iae.image_order_sidecar_path(iae.image_order_epub_path(archive, conv)))
    assert saved["order"] == ["Vol 1/cover.png", "Vol 1/10.png", "Vol 1/2.png", "Vol 1/1.png"]
    # later runs reuse the saved order without asking
    assert iod.confirm_image_zip_orders(None, [archive], conv) is True
    assert len(shown) == 1


def test_cancelled_dialog_does_not_start_the_run(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    import image_order_dialog as iod

    archive = _image_zip(tmp_path / "book.zip", NAMES)

    class Cancelled:
        def __init__(self, *a, **k):
            self.sort_label = "numeric"

        def exec(self):
            return 0

        def deleteLater(self):
            pass

    monkeypatch.setattr(iod, "ImageOrderDialog", Cancelled)
    conv = str(tmp_path / "conv")
    assert iod.confirm_image_zip_orders(None, [archive], conv) is False
    assert not os.path.exists(iae.image_order_sidecar_path(iae.image_order_epub_path(archive, conv)))


def test_order_dialog_sort_buttons_and_list(tmp_path):
    pytest.importorskip("PySide6")
    from parity import progress_legacy as pl

    app = pl.qapp()
    import image_order_dialog as iod
    from PySide6.QtWidgets import QAbstractItemView

    archive = _image_zip(tmp_path / "book.zip", NAMES)
    dialog = iod.ImageOrderDialog(None, archive, iae.archive_image_names(archive))
    try:
        assert dialog.ordered_names()[:3] == ["Vol 1/1.png", "Vol 1/2.png", "Vol 1/10.png"]
        assert dialog.listbox.dragDropMode() == QAbstractItemView.InternalMove
        dialog.sort_buttons["numeric"].click()  # Number starts ascending: next click reverses
        assert dialog.ordered_names()[:3] == ["Vol 1/cover.png", "Vol 1/10.png", "Vol 1/2.png"]
        assert dialog.sort_buttons["numeric"].text() == "↓ Number"
        dialog.sort_buttons["reverse"].click()
        assert dialog.ordered_names()[0] == "Vol 1/1.png"
        assert dialog.sort_label == "custom"
    finally:
        dialog.hide()
        dialog.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------------------
# Progress Manager rows and the Pending translation status
# ---------------------------------------------------------------------------


def _workspace(tmp_path, ocr_stems=(), chapter_status="in_progress"):
    import progress_core as pc

    archive = _image_zip(tmp_path / "book.zip", NAMES)
    out_root = tmp_path / "out"
    epub = _convert(archive, tmp_path / "conv")
    out = out_root / Path(epub).stem
    (out / "OCR" / "single").mkdir(parents=True)
    pages = iae.image_archive_epub_pages(epub)
    for idx, image in enumerate(pages[0]["images"], 1):
        stem = os.path.splitext(image["basename"])[0]
        if stem in ocr_stems or any(stem.endswith(s) for s in ocr_stems):
            (out / "OCR" / "single" / f"ch001_img{idx:02d}_{stem}.txt").write_text("text", encoding="utf-8")
    chapter_file = pages[0]["chapter_file"]
    progress = {
        "chapters": {
            "1": {
                "status": chapter_status,
                "actual_num": 1,
                "output_file": "response_" + os.path.basename(chapter_file).replace(".xhtml", ".html"),
                "original_basename": os.path.basename(chapter_file),
                "original_filename": chapter_file,
            }
        },
        "chapter_chunks": {},
        "version": "2.1",
    }
    if chapter_status == "completed":
        (out / progress["chapters"]["1"]["output_file"]).write_text("<p>translated</p>", encoding="utf-8")
    (out / "translation_progress.json").write_text(json.dumps(progress), encoding="utf-8")
    config = {"output_directory": str(out_root), "output_mode": "vision"}
    book = pc.build_book_progress(epub, config, fixed_output_dir=str(out))
    return pc, book, pages


def test_one_row_per_image_in_reading_order(tmp_path):
    pc, book, pages = _workspace(tmp_path)
    rows = [r for r in book.data["chapter_display_info"] if r.get("is_image_page")]
    assert [r["image_name"] for r in rows] == ["1.png", "2.png", "10.png", "cover.png"]
    assert [r["image_index"] for r in rows] == [1, 2, 3, 4]
    assert pc.progress_image_row_count(book.data["chapter_display_info"]) == 4
    assert book.stats.images == 4


def test_ocr_done_image_is_pending_translation(tmp_path):
    archive_stems = None
    pc, book, pages = _workspace(tmp_path, ocr_stems=("_1", "_2"))
    images = pages[0]["images"]
    archive_stems = [os.path.splitext(i["basename"])[0] for i in images]
    assert archive_stems[0].endswith("_1") and archive_stems[1].endswith("_2")
    rows = {r["image_name"]: r for r in book.data["chapter_display_info"] if r.get("is_image_page")}
    owner, data = book.owner, book.data
    statuses = {name: owner._progress_display_status(row, data) for name, row in rows.items()}
    assert statuses == {"1.png": "pending_translation", "2.png": "pending_translation",
                        "10.png": "pending", "cover.png": "pending"}
    assert pc.progress_pending_translation_count(owner, data["chapter_display_info"], data) == 2
    assert book.stats.pending_translation == 2
    labels = [text for text in (pc.PM_STATUS_LABELS.get("pending_translation"),) if text]
    assert labels == ["Pending translation"]
    assert "pending_translation" in pc.STATUS_GROUPS


def test_ocr_of_a_renamed_extracted_image_counts(tmp_path):
    """EPUB extraction renames images (image_rename_map.json); the OCR files use that name."""
    pc, book, pages = _workspace(tmp_path)
    out = Path(book.data["output_dir"])
    images = pages[0]["images"]
    mapping = {image["basename"]: f"chapter_0001_img_{i}.png" for i, image in enumerate(images, 1)}
    (out / "image_rename_map.json").write_text(json.dumps(mapping), encoding="utf-8")
    (out / "OCR" / "single" / "ch001_img03_chapter_0001_img_3.txt").write_text("text", encoding="utf-8")
    book = pc.refresh_book_progress(book, read_only=False, force=True)
    rows = {r["image_name"]: r for r in book.data["chapter_display_info"] if r.get("is_image_page")}
    statuses = {n: book.owner._progress_display_status(r, book.data) for n, r in rows.items()}
    assert statuses["10.png"] == "pending_translation"
    assert [n for n, s in statuses.items() if s == "pending_translation"] == ["10.png"]


def test_translated_chapter_marks_every_image_completed(tmp_path):
    pc, book, _pages = _workspace(tmp_path, ocr_stems=("_1",), chapter_status="completed")
    owner, data = book.owner, book.data
    rows = [r for r in data["chapter_display_info"] if r.get("is_image_page")]
    assert {owner._progress_display_status(r, data) for r in rows} == {"completed"}
    assert book.stats.pending_translation == 0


# ---------------------------------------------------------------------------
# parallel Vision OCR requests (batch mode, one chapter)
# ---------------------------------------------------------------------------


def test_one_chapter_gets_the_whole_batch_budget(monkeypatch):
    from image_translator import ImageTranslator

    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("BATCH_SIZE", "5")
    monkeypatch.delenv("VISION_OCR_BATCH_SIZE", raising=False)
    fake = object.__new__(ImageTranslator)
    monkeypatch.delenv("VISION_OCR_CHAPTER_WORKERS", raising=False)
    assert ImageTranslator._vision_ocr_batch_size(fake) == 1  # unknown chapter workers: as before
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", "1")  # an image-only ZIP is one chapter
    assert ImageTranslator._vision_ocr_batch_size(fake) == 5
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", "5")
    assert ImageTranslator._vision_ocr_batch_size(fake) == 1
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", "2")
    assert ImageTranslator._vision_ocr_batch_size(fake) == 2
    monkeypatch.setenv("BATCH_TRANSLATION", "0")
    assert ImageTranslator._vision_ocr_batch_size(fake) == 1


def test_text_only_chapters_do_not_take_ocr_budget():
    """An image ZIP EPUB has nav.xhtml + one image chapter: the image chapter gets every slot."""
    import TransateKRtoEN as tk

    nav = {"num": 0, "original_filename": "OEBPS/nav.xhtml", "has_images": False, "image_count": 0}
    images = {"num": 1, "original_filename": "OEBPS/chapters/chapter_0001.xhtml", "has_images": True,
              "image_count": 8}
    assert tk._vision_image_chapter_count([nav, images]) == 1
    assert tk._vision_image_chapter_count([(0, nav), (1, images)]) == 1
    assert tk._vision_image_chapter_count([{"num": 2}]) == 1  # no metadata: assume images
    assert tk._vision_image_chapter_count([nav]) == 0


class _FakeVision:
    """The image_translator surface the page OCR scheduler uses, with a recording vision call."""

    chunk_height = 10 ** 6

    def __init__(self, folder):
        from image_translator import ImageTranslator

        self.output_dir = str(folder)
        self.images_dir = str(folder / "images")
        self.client = object()
        self.calls = []
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self._batch_size = ImageTranslator._vision_ocr_batch_size.__get__(self)
        self._vision_ocr_batch_size_for_run = ImageTranslator._vision_ocr_batch_size_for_run.__get__(self)
        self._vision_ocr_chapter_workers = ImageTranslator._vision_ocr_chapter_workers
        self.vision_ocr_worker = ImageTranslator.vision_ocr_worker

    def _vision_ocr_batch_enabled(self):
        return True

    def _vision_ocr_batch_size(self):
        return self._batch_size()

    def _load_saved_ocr_text(self, **_kw):
        return None

    def preprocess_image_for_watermarks(self, path):
        return path

    def _image_to_bytes_with_compression(self, _img):
        return b"png"

    def _call_vision_ocr_api(self, _bytes, _context, _stop, image_basename=None, image_idx=None, chapter_num=None):
        start = time.monotonic()
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        time.sleep(0.4)
        with self._lock:
            self._active -= 1
            self.calls.append((image_idx, start, time.monotonic()))
        return f"text of image {image_idx}"

    def _process_image_chunks_ocr_first_combined(self, img, width, height, context, check_stop_fn,
                                                 translate_after=True, image_basename=None, image_idx=None,
                                                 chapter_num=None, image_path=None, combined_ocr_prefix=""):
        """The real method's chunk scheduler: min(chunks, _vision_ocr_batch_size()) parallel OCR calls."""
        from concurrent.futures import ThreadPoolExecutor

        num_chunks = max(1, -(-height // self.chunk_height))
        workers = min(num_chunks, self._vision_ocr_batch_size())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            texts = list(pool.map(
                lambda c: self._call_vision_ocr_api(b"", context, check_stop_fn, image_idx=image_idx),
                range(num_chunks)))
        return "\n".join(texts)

    def _translate_ocr_text(self, text, _prompt, _stop):
        return "translated: " + text

    def _is_ocr_no_response(self, _text):
        return False

    def __getattr__(self, name):  # progress / logging hooks
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *a, **k: None


def test_page_images_are_ocrd_in_parallel_in_batch_mode(tmp_path, monkeypatch):
    pytest.importorskip("bs4")
    from bs4 import BeautifulSoup

    import TransateKRtoEN as tk

    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("BATCH_SIZE", "5")
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", "1")
    monkeypatch.delenv("VISION_OCR_BATCH_SIZE", raising=False)
    monkeypatch.setenv("BATCHING_MODE", "aggressive")
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    names = [f"p{i}.png" for i in range(1, 9)]
    for i, name in enumerate(names):
        (images_dir / name).write_bytes(_png_bytes(i))
    html = "<html><body>" + "".join(f'<img src="images/{n}"/>' for n in names) + "</body></html>"
    soup = BeautifulSoup(html, "html.parser")
    images = [{"src": f"images/{n}", "alt": ""} for n in names]
    vision = _FakeVision(tmp_path)
    started = time.monotonic()
    out_html, translations = tk._process_chapter_images_vision_ocr_combined(soup, images, 1, vision)
    elapsed = time.monotonic() - started
    assert len(vision.calls) == 8
    assert vision.max_active == 5, vision.calls
    # 8 requests of 0.4 s with 5 slots: two waves, not eight
    assert elapsed < 8 * 0.4 * 0.6
    overlapping = sum(
        1 for i, a in enumerate(vision.calls) for b in vision.calls[i + 1:] if a[1] < b[2] and b[1] < a[2]
    )
    assert overlapping >= 10
    assert translations.get("__combined_vision_ocr__", "").startswith("translated:")
    # the combined text keeps the reading order
    combined = translations["__combined_vision_ocr__"]
    assert combined.index("image 1") < combined.index("image 2") < combined.index("image 8")



def test_tall_images_in_page_workers_stay_within_the_batch_budget(tmp_path, monkeypatch):
    """A tall image OCRs its chunks inside a page worker: 5 pages x 5 chunks must not make 25 requests."""
    pytest.importorskip("bs4")
    from bs4 import BeautifulSoup

    import TransateKRtoEN as tk

    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("BATCH_SIZE", "5")
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", "1")
    monkeypatch.delenv("VISION_OCR_BATCH_SIZE", raising=False)
    monkeypatch.setenv("BATCHING_MODE", "aggressive")
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    names = [f"p{i}.png" for i in range(1, 9)]
    for i, name in enumerate(names):
        (images_dir / name).write_bytes(_png_bytes(i))  # 8 px tall
    html = "<html><body>" + "".join(f'<img src="images/{n}"/>' for n in names) + "</body></html>"
    soup = BeautifulSoup(html, "html.parser")
    images = [{"src": f"images/{n}", "alt": ""} for n in names]
    vision = _FakeVision(tmp_path)
    vision.chunk_height = 2  # every image is 4 chunks
    tk._process_chapter_images_vision_ocr_combined(soup, images, 1, vision)
    assert len(vision.calls) == 8 * 4
    assert 1 < vision.max_active <= 5, vision.max_active


def test_text_chapters_share_the_batch_budget_with_ocr(tmp_path, monkeypatch):
    """1 image chapter + 4 text chapters with BATCH_SIZE 5: at most 5 requests at once."""
    pytest.importorskip("bs4")
    from concurrent.futures import ThreadPoolExecutor

    from bs4 import BeautifulSoup

    import TransateKRtoEN as tk

    assert tk._vision_ocr_batch_chapter_workers(5, 5) == 5
    assert tk._vision_ocr_batch_chapter_workers(5, 1) == 1
    assert tk._vision_ocr_batch_chapter_workers(5, 9) == 5
    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("BATCH_SIZE", "5")
    monkeypatch.delenv("VISION_OCR_BATCH_SIZE", raising=False)
    monkeypatch.setenv("BATCHING_MODE", "aggressive")
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", str(tk._vision_ocr_batch_chapter_workers(5, 5)))
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    names = [f"p{i}.png" for i in range(1, 9)]
    for i, name in enumerate(names):
        (images_dir / name).write_bytes(_png_bytes(i))
    html = "<html><body>" + "".join(f'<img src="images/{n}"/>' for n in names) + "</body></html>"
    vision = _FakeVision(tmp_path)

    def image_chapter():
        soup = BeautifulSoup(html, "html.parser")
        tk._process_chapter_images_vision_ocr_combined(
            soup, [{"src": f"images/{n}", "alt": ""} for n in names], 1, vision)

    def text_chapter(n):
        for _ in range(3):
            vision._call_vision_ocr_api(b"", None, None, image_idx=100 + n)

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(image_chapter)] + [pool.submit(text_chapter, n) for n in range(4)]
        for future in futures:
            future.result()
    assert vision.max_active <= 5, vision.max_active


def test_vision_ocr_worker_budget_is_per_thread(monkeypatch):
    from image_translator import ImageTranslator

    monkeypatch.setenv("BATCH_TRANSLATION", "1")
    monkeypatch.setenv("BATCH_SIZE", "5")
    monkeypatch.setenv("VISION_OCR_CHAPTER_WORKERS", "1")
    monkeypatch.delenv("VISION_OCR_BATCH_SIZE", raising=False)
    fake = object.__new__(ImageTranslator)
    assert fake._vision_ocr_batch_size() == 5
    inner = ImageTranslator.vision_ocr_worker(lambda: fake._vision_ocr_batch_size(), 2)
    assert inner() == 2
    assert fake._vision_ocr_batch_size() == 5  # restored after the worker returns


# ---------------------------------------------------------------------------
# Changing the order later (Progress Manager > Image Order)
# ---------------------------------------------------------------------------


def _ocr_reader(out_dir):
    from image_translator import ImageTranslator

    reader = object.__new__(ImageTranslator)
    reader.output_dir = str(out_dir)
    reader.ocr_dir = str(Path(out_dir) / "OCR")
    return reader


def test_reorder_does_not_reuse_old_pages_ocr_text(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from parity import progress_legacy as pl

    pl.qapp()
    import image_order_dialog as iod

    archive = _image_zip(tmp_path / "book.zip", NAMES)
    epub = _convert(archive, tmp_path / "conv")
    out = tmp_path / "out" / Path(epub).stem
    (out / "OCR" / "single").mkdir(parents=True)
    (out / "images").mkdir()
    rename = {}
    for idx, image in enumerate(iae.image_archive_epub_pages(epub)[0]["images"], 1):
        extracted = f"chapter_0001_img_{idx}.png"
        rename[image["basename"]] = extracted
        (out / "images" / extracted).write_bytes(b"png")
        (out / "OCR" / "single" / f"ch001_img{idx:02d}_chapter_0001_img_{idx}.txt").write_text(
            f"text of {image['name']}", encoding="utf-8")
    (out / "image_rename_map.json").write_text(json.dumps(rename), encoding="utf-8")
    (out / "OCR" / f"{Path(epub).stem}_OCR.epub").write_bytes(b"epub")
    (out / "translation_progress.json").write_text("{}", encoding="utf-8")
    reader = _ocr_reader(out)
    old_page3 = reader._load_saved_ocr_text(kind="single", image_basename="chapter_0001_img_3.png",
                                            image_idx=3, chapter_num=1)
    assert old_page3 == "text of 10.png"

    new_order = list(reversed(iae.read_image_order(iae.image_order_sidecar_path(epub))["order"]))

    class Reordered:
        def __init__(self, *a, **k):
            self.sort_label = "custom"

        def exec(self):
            return iod.QDialog.Accepted

        def ordered_names(self):
            return new_order

        def deleteLater(self):
            pass

    answers = []
    monkeypatch.setattr(iod, "ImageOrderDialog", Reordered)
    # declined: nothing changes
    monkeypatch.setattr(iod.QMessageBox, "question", lambda *a, **k: answers.append(a[2]) or iod.QMessageBox.No)
    resets = []
    assert iod.reopen_image_order(None, epub, str(out), lambda: resets.append(1)) is False
    assert answers and "page position" in answers[0]
    assert iae.read_image_order(iae.image_order_sidecar_path(epub))["order"] != new_order
    assert reader._load_saved_ocr_text(kind="single", image_basename="chapter_0001_img_3.png",
                                       image_idx=3, chapter_num=1) == "text of 10.png"
    # confirmed: the order is saved, position-keyed outputs are cleared and progress is reset
    monkeypatch.setattr(iod.QMessageBox, "question", lambda *a, **k: iod.QMessageBox.Yes)
    assert iod.reopen_image_order(None, epub, str(out), lambda: resets.append(1)) is True
    assert iae.read_image_order(iae.image_order_sidecar_path(epub))["order"] == new_order
    assert resets == [1]
    assert reader._load_saved_ocr_text(kind="single", image_basename="chapter_0001_img_3.png",
                                       image_idx=3, chapter_num=1) is None
    assert not (out / "image_rename_map.json").exists()
    assert not list((out / "images").iterdir())
    assert not (out / "OCR" / f"{Path(epub).stem}_OCR.epub").exists()
    assert (out / "translation_progress.json").exists()  # reset by the Progress Manager, not deleted


# ---------------------------------------------------------------------------
# Progress Manager actions on image rows
# ---------------------------------------------------------------------------


def test_image_rows_act_on_their_chapter_once(tmp_path):
    import progress_actions as pa

    pc, book, _pages = _workspace(tmp_path, chapter_status="completed")
    infos = book.data["chapter_display_info"]
    completed = [i for i, info in enumerate(infos)
                 if book.owner._progress_display_status(info, book.data) == "completed"
                 and not info.get("progress_key") == "__metadata__"
                 and (info.get("is_image_page") or info.get("original_filename", "").endswith("chapter_0001.xhtml"))]
    assert len(completed) == 5  # the chapter + its 4 image rows (Select Completed)
    plan = pa.plan_retranslation(book, completed)
    assert plan.mode == "retranslate"
    assert plan.count == 1
    one_image = [i for i in completed if infos[i].get("is_image_page")][:1]
    plan = pa.plan_retranslation(book, one_image)
    assert plan.count == 1 and not plan.selected_chapters[0].get("is_image_page")
    collapsed = pa.collapse_image_page_rows([infos[i] for i in completed], infos)
    assert len(collapsed) == 1 and not collapsed[0].get("is_image_page")


# ---------------------------------------------------------------------------
# Order dialog: right-click moves and archives with several folders
# ---------------------------------------------------------------------------


def test_move_helpers_match_the_manga_menu():
    assert [text for _d, text in isc.MOVE_ACTIONS] == [
        "↑ Move Up One", "↓ Move Down One", "⇈ Move to Top", "⇊ Move to Bottom"]
    assert isc.move_item(["a", "b", "c"], 2, "top") == (["c", "a", "b"], 0)
    assert isc.move_item(["a", "b", "c"], 0, "down") == (["b", "a", "c"], 1)
    assert isc.move_item(["a", "b", "c"], 0, "up") is None
    assert isc.move_item(["a", "b", "c"], 1, "bottom") == (["a", "c", "b"], 2)


def test_order_dialog_context_menu_moves(tmp_path):
    pytest.importorskip("PySide6")
    from parity import progress_legacy as pl

    app = pl.qapp()
    import image_order_dialog as iod
    from PySide6.QtWidgets import QMenu

    archive = _image_zip(tmp_path / "book.zip", NAMES)
    dialog = iod.ImageOrderDialog(None, archive, iae.archive_image_names(archive))
    menu = QMenu()
    try:
        actions = iod.add_move_actions(menu, 0, dialog.listbox.count(), lambda d: None)
        assert [a.text() for a in menu.actions()] == [t for _d, t in isc.MOVE_ACTIONS]
        assert not actions["up"].isEnabled() and not actions["top"].isEnabled()
        assert actions["down"].isEnabled() and actions["bottom"].isEnabled()
        assert dialog.move_row(3, "top")
        assert dialog.ordered_names()[0] == "Vol 1/cover.png"
        assert dialog.listbox.currentRow() == 0
        assert dialog.sort_label == "custom"
        assert dialog.move_row(0, "bottom")
        assert dialog.ordered_names()[-1] == "Vol 1/cover.png"
    finally:
        menu.deleteLater()
        dialog.hide()
        dialog.deleteLater()
        app.processEvents()


def test_nested_folders_sort_by_folder_and_show_it(tmp_path):
    pytest.importorskip("PySide6")
    from parity import progress_legacy as pl

    app = pl.qapp()
    import image_order_dialog as iod

    names = ["Vol2/001.png", "Vol1/002.png", "Vol1/001.png", "Vol2/002.png"]
    archive = _image_zip(tmp_path / "book.zip", names)
    dialog = iod.ImageOrderDialog(None, archive, ["Vol2/001.png", "Vol1/001.png", "Vol2/002.png", "Vol1/002.png"])
    try:
        assert dialog.listbox.item(0).text() == "Vol2/001.png"
        dialog.sort_buttons["name"].click()
        assert dialog.ordered_names() == ["Vol1/001.png", "Vol1/002.png", "Vol2/001.png", "Vol2/002.png"]
    finally:
        dialog.hide()
        dialog.deleteLater()
        app.processEvents()
    # a page moved into another folder's run stays with its folder; the saved order is what was built
    epub = str(tmp_path / "conv" / "book.epub")
    os.makedirs(os.path.dirname(epub), exist_ok=True)
    iae.convert_image_archive_to_epub(
        archive, epub, image_order=["Vol1/001.png", "Vol2/001.png", "Vol1/002.png", "Vol2/002.png"])
    saved = iae.read_image_order(iae.image_order_sidecar_path(epub))["order"]
    built = [img["source"] for page in iae.image_archive_epub_pages(epub) for img in page["images"]]
    assert saved == built
    assert not iae.image_order_needs_rebuild(epub)


# ---------------------------------------------------------------------------
# OCR file names
# ---------------------------------------------------------------------------


def test_ocr_stems_match_image_translator_names():
    from image_translator import ImageTranslator

    translator = object.__new__(ImageTranslator)
    for basename in ("chapter_0001_img_1.png", "page:1?.png", "x page..png"):
        for chapter, idx in ((1, 3), (None, None), (None, 2)):
            filename = translator._safe_ocr_stem(basename, image_idx=idx, chapter_num=chapter) + ".txt"
            assert iae.safe_ocr_stem(basename).lower() in iae.ocr_text_image_stems([filename]), filename
    # no chNNN_ prefix: 'chapter_' is part of the image name, not a chapter prefix
    stems = iae.ocr_text_image_stems(["chapter_0001_img_1.txt"])
    assert "chapter_0001_img_1" in stems and "0001_img_1" not in stems
