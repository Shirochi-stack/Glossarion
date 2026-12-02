"""The built-in reader applies a book's interactive style (Interactive_Images/glossarion_interactive.css) and
resolves the Interactive Images pictures from every entry point."""

import json
import sys
import zipfile
from pathlib import Path

import pytest

_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _SRC not in sys.path[:1]:
    sys.path.insert(0, _SRC)

import interactive_css_presets as icp  # noqa: E402
import reader_doc  # noqa: E402
from reader_overlay import make_epub_overlay_provider, reader_image_dirs  # noqa: E402
from workspace_reader import build_workspace_reader_manifest  # noqa: E402


def _write_style(output, preset="Halgakos Rose"):
    css = icp.BUILTIN_PRESETS[preset]
    path, _warnings = icp.write_book_stylesheet(str(output), css)
    return path


def _doc(epub="", **kwargs):
    return reader_doc.ReaderDocument(epub, theme="Dark", font_family="Georgia", **kwargs)


def _page(doc, paginated=False):
    return doc.wrap("<div class='glx-book'><p class='glx-reveal'>x</p></div>", paginated=paginated)


def _epub_with_style(tmp_path, css):
    epub = tmp_path / "book.epub"
    with zipfile.ZipFile(epub, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("OEBPS/css/glossarion_interactive.css", css)
    return epub


@pytest.mark.parametrize("paginated", [False, True])
def test_output_folder_style_comes_after_the_theme_rules(tmp_path, paginated):
    _write_style(tmp_path)
    doc = _doc(translated_css_dirs=[str(tmp_path / "Interactive_Images")])
    page = _page(doc, paginated)
    theme_rule = page.index("html, body {") if paginated else page.index("body { background:")
    for needle in ("@keyframes glx-sfx-shake", "@property --glx-line", "@supports (mask-size: 1lh)",
                   "prefers-reduced-motion", "html:root body"):
        assert needle in page, needle
    # the page rule (whole-page colors) and the style's rules sit after the reader's own html/body rule
    assert page.index("@keyframes glx-sfx-shake") > theme_rule
    assert page.rindex("html, body {") > theme_rule or not paginated
    assert page.index("</style>") > page.index("@keyframes glx-sfx-shake")


def test_style_is_found_beside_the_image_folders(tmp_path):
    _write_style(tmp_path)
    (tmp_path / "images").mkdir()
    doc = _doc(extra_image_dirs=[str(tmp_path / "images")])
    assert "@keyframes glx-sfx-shake" in doc._get_interactive_css()


def test_style_is_read_from_the_epub_it_is_linked_in(tmp_path):
    epub = _epub_with_style(tmp_path, ".glx-book { color: #123456; }")
    page = _page(_doc(str(epub)))
    assert ".glx-book { color: #123456; }" in page


def test_raw_view_and_plain_books_get_no_interactive_block(tmp_path):
    styled, other = tmp_path / "styled", tmp_path / "other"
    styled.mkdir()
    (other / "css").mkdir(parents=True)
    _write_style(styled)
    folder = str(styled / "Interactive_Images")
    assert _doc(translated_css_dirs=[folder], show_raw=True)._get_interactive_css() == ""
    plain = _doc(translated_css_dirs=[str(other / "css")])
    assert plain._get_interactive_css() == ""
    assert "glx-" not in _page(plain).split("</style>")[0]
    bare = tmp_path / "bare.epub"
    with zipfile.ZipFile(bare, "w") as zf:
        zf.writestr("OEBPS/css/style.css", "p { margin: 0; }")
    assert _doc(str(bare))._get_interactive_css() == ""


def test_style_text_cannot_close_the_page_style(tmp_path):
    epub = _epub_with_style(tmp_path, ".glx-book::after { content: '</style><script>x</script>'; }")
    page = _page(_doc(str(epub)))
    assert "</style><script>x" not in page


def test_rewritten_stylesheet_is_picked_up(tmp_path):
    path = _write_style(tmp_path)
    doc = _doc(translated_css_dirs=[str(tmp_path / "Interactive_Images")])
    assert "glx-sfx-shake" in doc._get_interactive_css()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(".glx-book { color: #fedcba; }" + " " * 40)
    assert doc._get_interactive_css().startswith(".glx-book { color: #fedcba; }")


def test_every_reader_entry_point_lists_the_interactive_pictures(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "Interactive_Images").mkdir()
    (tmp_path / "Interactive_Images" / "Glossarion_ch001_1.png").write_bytes(b"x")
    expected = [str(tmp_path / "images"), str(tmp_path / "Interactive_Images")]
    assert reader_image_dirs(tmp_path) == expected
    assert reader_image_dirs("") == []

    (tmp_path / "translation_progress.json").write_text(json.dumps({"chapters": {}}), encoding="utf-8")
    overlay, dirs = make_epub_overlay_provider(tmp_path, ["a.xhtml"])()
    assert dirs == expected

    manifest = build_workspace_reader_manifest(str(tmp_path))
    assert manifest["image_dirs"] == expected
