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


# ---- a book still translating: the style chosen for it (owner report on the in-progress reader) --------------

ROSE = {"interactive_images_auto_after_translation": True, "interactive_css_enabled": True,
        "interactive_css_preset": "Halgakos Rose"}


def _translating(tmp_path):
    """An output folder mid-translation: progress file, css/images folders, no Interactive_Images, no EPUB."""
    out = tmp_path / "Output" / "Novel"
    (out / "css").mkdir(parents=True)
    (out / "images").mkdir()
    (out / "translation_progress.json").write_text(json.dumps({"chapters": {}}), encoding="utf-8")
    return out


def test_pending_book_stylesheet_is_the_chosen_style_until_the_step_writes_one(tmp_path):
    out = _translating(tmp_path)
    expected = icp.stylesheet_text(icp.BUILTIN_PRESETS["Halgakos Rose"])[0]
    assert icp.pending_book_stylesheet(ROSE, str(out)) == expected
    assert icp.pending_book_stylesheet({**ROSE, "interactive_images_auto_after_translation": "false"}, str(out)) == ""
    assert icp.pending_book_stylesheet({**ROSE, "interactive_css_enabled": False}, str(out)) == ""
    assert icp.pending_book_stylesheet({}, str(out)) == "" and icp.pending_book_stylesheet(ROSE, "") == ""
    _write_style(out, "Classic Book")
    assert icp.pending_book_stylesheet(ROSE, str(out)) == ""  # the file the step wrote is the book's style


@pytest.mark.parametrize("paginated", [False, True])
def test_a_translating_book_shows_the_chosen_style_with_the_book_wrapper(tmp_path, paginated):
    out = _translating(tmp_path)
    doc = _doc(translated_css_dirs=[str(out / "css")], extra_image_dirs=[str(out / "images")], config=ROSE)
    page = doc.wrap("<p>Plain translated text</p>", paginated=paginated)
    assert "#f4b6bf" in page and "#1f1418" in page  # Halgakos Rose
    assert '<div class="glx-book" data-glx="book"><p>Plain translated text</p></div>' in page
    marked = doc.wrap("<div class='glx-book'><p>x</p></div>", paginated=paginated)
    assert 'data-glx="book"' not in marked  # a chapter the step already marked keeps its own wrapper


def test_a_translating_book_gets_no_style_when_none_will_be_applied(tmp_path):
    out = _translating(tmp_path)
    dirs = dict(translated_css_dirs=[str(out / "css")])
    assert _doc(**dirs, config={**ROSE, "interactive_images_auto_after_translation": False})._get_interactive_css() == ""
    assert _doc(**dirs, config=ROSE, show_raw=True)._get_interactive_css() == ""
    page = _doc(**dirs, config={})._wrap_html("<p>x</p>")
    assert 'class="glx-book"' not in page and "#f4b6bf" not in page


def test_a_finished_workspace_keeps_what_it_has(tmp_path):
    out = _translating(tmp_path)
    (out / "Novel.epub").write_bytes(b"PK")
    doc = _doc(translated_css_dirs=[str(out / "css")], workspace_mode=True, config=ROSE)
    assert doc._get_interactive_css() == ""


def test_the_desktop_reader_shows_the_chosen_style_on_a_translating_book(tmp_path, monkeypatch):
    """PySide6 ``EpubReaderDialog`` with the in-progress plan ``library_core`` gives it (raw EPUB + output folders)."""
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    out = _translating(tmp_path)
    raw = tmp_path / "raw.epub"
    with zipfile.ZipFile(raw, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    dialog = epub_library.EpubReaderDialog(str(raw), config=dict(ROSE), translated_css_dirs=[str(out / "css")],
                                           extra_image_dirs=[str(out / "images")], toc_output_dir=str(out))
    try:
        page = dialog._wrap_html("<p>Plain translated text</p>")
        assert "#f4b6bf" in page and '<div class="glx-book" data-glx="book">' in page
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


# ---- a preset forced over the book's own style (the readers' Interactive style choice) ------------------------

def _colours(name):
    return icp.page_colours(icp.preset_stylesheet({}, name))


def test_preset_stylesheet_is_what_a_book_would_hold_and_mobile_uses_it():
    assert icp.preset_stylesheet({}, "Halgakos Rose") == icp.stylesheet_text(icp.BUILTIN_PRESETS["Halgakos Rose"])[0]
    assert icp.preset_stylesheet({}, "") == "" and icp.preset_stylesheet({}, "No such style") == ""
    mine = {icp.USER_PRESETS_KEY: {"Mine": ".glx-book { background-color: #010203; color: #fefefe; }"}}
    assert "#010203" in icp.preset_stylesheet(mine, "Mine")
    model = (Path(_SRC) / "mobile" / "app" / "glossarion_mobile" / "ui" / "reader" / "model.py").read_text(encoding="utf-8")
    assert "_presets().preset_stylesheet(config, name)" in model


@pytest.mark.parametrize("paginated", [False, True])
def test_a_forced_preset_replaces_a_compiled_books_own_style(tmp_path, paginated):
    own = icp.preset_stylesheet({}, "Halgakos Rose")
    epub = _epub_with_style(tmp_path, own)
    with zipfile.ZipFile(epub, "a") as zf:
        zf.writestr("OEBPS/css/style.css", "p { text-indent: 1em; }")
    doc = _doc(str(epub))
    doc._font_family = "Embedded CSS"
    assert "#f4b6bf" in _page(doc, paginated)
    doc._style_preset = "Classic Book"
    page = _page(doc, paginated)
    bg, _fg = _colours("Classic Book")
    assert bg in page and "#f4b6bf" not in page  # the book's own style is out, embedded CSS and all
    assert "text-indent: 1em" in page  # the book's other CSS stays
    doc._style_preset = ""
    assert "#f4b6bf" in _page(doc, paginated)


def test_a_forced_preset_shows_on_a_book_still_translating(tmp_path):
    out = _translating(tmp_path)
    doc = _doc(translated_css_dirs=[str(out / "css")], config=ROSE)
    doc._style_preset = "Classic Book"
    page = doc.wrap("<div class='glx-book'><p>x</p></div>")
    assert _colours("Classic Book")[0] in page and "#f4b6bf" not in page
    _write_style(out)  # the step wrote the book's own: the forced preset still wins
    assert "#f4b6bf" not in doc.wrap("<div class='glx-book'><p>x</p></div>")


def test_a_forced_preset_is_never_in_the_raw_view_and_an_unknown_one_keeps_the_books(tmp_path):
    epub = _epub_with_style(tmp_path, ".glx-book { color: #123456; }")
    doc = _doc(str(epub), show_raw=True)
    doc._style_preset = "Classic Book"
    assert doc._get_interactive_css() == ""
    doc = _doc(str(epub))
    doc._style_preset = "Deleted preset"
    assert ".glx-book { color: #123456; }" in doc._get_interactive_css()


def test_the_desktop_reader_picks_an_interactive_style_from_its_settings_panel(tmp_path, monkeypatch):
    """PySide6 reader: the Aa panel's Interactive style row forces a preset, remembers it, and a colour theme pick
    goes back to the book's own (the mobile reader's theme pick)."""
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    epub = _epub_with_style(tmp_path, icp.preset_stylesheet({}, "Halgakos Rose"))
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_render_current", lambda self, *a, **k: None)
    monkeypatch.setattr(epub_library, "_persist_config_via_parent", lambda widget: None)
    config = {"epub_reader_style_preset": "Wuxia Ink"}
    dialog = epub_library.EpubReaderDialog(str(epub), config=config)
    try:
        combo = dialog._style_combo
        assert combo.window() is dialog._settings_panel
        assert combo.itemText(0) == "Book's own" and combo.currentData() == "Wuxia Ink"
        assert combo.count() == 1 + len(icp.preset_names(config))
        assert _colours("Wuxia Ink")[0] in dialog._get_interactive_css()

        index = combo.findData("Classic Book")
        combo.setCurrentIndex(index)
        combo.activated.emit(index)
        assert dialog._style_preset == "Classic Book" and config["epub_reader_style_preset"] == "Classic Book"
        assert _colours("Classic Book")[0] in dialog._get_interactive_css()

        dialog._theme_buttons[2].click()
        assert dialog._theme_index == 2 and dialog._theme_buttons[2].isChecked()
        assert not any(b.isChecked() for i, b in enumerate(dialog._theme_buttons) if i != 2)
        assert dialog._style_preset == "" and combo.currentData() == ""
        assert "#f4b6bf" in dialog._get_interactive_css()  # the book's own style again
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_the_desktop_reader_top_bar_follows_the_mobile_layout(tmp_path, monkeypatch):
    """Title, then Translate, Original / Translated, Aa, Chapters, ⋮; ⋮ holds the book TOC and Read aloud."""
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    epub = _epub_with_style(tmp_path, "")
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    dialog = epub_library.EpubReaderDialog(str(epub), config={})
    try:
        bar = dialog._toolbar_widget.layout()
        order = [bar.indexOf(w) for w in (dialog._translate_btn, dialog._raw_btn, dialog._settings_btn,
                                         dialog._toc_btn, dialog._more_btn)]
        assert -1 not in order and order == sorted(order)
        for name in ("_layout_combo", "_font_combo", "_spacing_combo", "_font_label", "_style_combo"):
            assert getattr(dialog, name).window() is dialog._settings_panel, name
        assert [a.text() for a in dialog._more_menu.actions()] == [
            "\U0001f4d1  Use the book's table of contents", "\U0001f50a  Read aloud"]
        assert dialog._native_toc_btn.isCheckable()

        dialog._toggle_settings_panel()
        assert dialog._settings_panel.isVisible()
        dialog._toggle_settings_panel()  # the second click closes it
        assert not dialog._settings_panel.isVisible()
        dialog._toggle_settings_panel()  # a click right after the popup closed itself does not reopen it
        assert not dialog._settings_panel.isVisible()
    finally:
        dialog._settings_panel.hide()
        dialog.close()
        dialog.deleteLater()
        app.processEvents()
