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


def test_the_desktop_reader_toolbar_keeps_its_buttons_and_gains_the_aa_panel(tmp_path, monkeypatch):
    """The toolbar keeps its own buttons (📑, 📑 TOC on the left; Translate, Raw, 🔊 on the right); the layout, font,
    size, spacing and theme controls moved into the Aa panel, which sits where the layout selector was."""
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    epub = _epub_with_style(tmp_path, "")
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    dialog = epub_library.EpubReaderDialog(str(epub), config={})
    try:
        bar = dialog._toolbar_widget.layout()
        order = [bar.indexOf(w) for w in (dialog._toc_btn, dialog._native_toc_btn, dialog._translate_btn,
                                         dialog._settings_btn, dialog._raw_btn, dialog._tts_btn)]
        assert -1 not in order and order == sorted(order)
        assert dialog._toc_btn.text() == "📑" and dialog._native_toc_btn.text() == "📑 TOC"
        assert dialog._raw_btn.text() == "\U0001f524  Raw" and dialog._raw_btn.isCheckable()
        assert not hasattr(dialog, "_more_btn") and not hasattr(dialog, "_more_menu")
        assert "background: #2a2a3e" in dialog._settings_btn.styleSheet()  # solid like the other buttons
        assert dialog._settings_btn.text() == "⚙  Aa" and dialog._settings_btn.height() == dialog._raw_btn.height()
        for name in ("_layout_combo", "_font_combo", "_spacing_combo", "_font_label", "_style_combo"):
            assert getattr(dialog, name).window() is dialog._settings_panel, name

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


# ---- Default Font: the interactive style's font first, else the book's embedded CSS ---------------------------

def test_page_font_is_the_book_rule_font():
    assert icp.page_font(icp.preset_stylesheet({}, "Wuxia Ink")) == "'Palatino Linotype', Georgia, serif"
    assert icp.page_font(".glx-book { color: red; }") == ""
    assert icp.page_font(".glx-book { font-family: x; } .glx-reveal { font-family: y; }") == "x"


@pytest.mark.parametrize("paginated", [False, True])
def test_default_font_takes_the_interactive_styles_font(tmp_path, paginated):
    out = _translating(tmp_path)
    doc = _doc(translated_css_dirs=[str(out / "css")], config={})
    doc._font_family = "Embedded CSS"
    doc._style_preset = "Wuxia Ink"
    page = doc.wrap("<p>x</p>", paginated=paginated)
    assert "font-family: 'Palatino Linotype', Georgia, serif; font-size" in page  # the reader's own font rule
    doc._style_preset = ""
    assert "font-family: 'Palatino Linotype', Georgia, serif; font-size" not in doc.wrap("<p>x</p>", paginated=paginated)
    doc._font_family = "Verdana"
    doc._style_preset = "Wuxia Ink"
    assert "font-family: 'Verdana'" in doc.wrap("<p>x</p>", paginated=paginated)


def test_the_font_dropdown_calls_embedded_css_default_font(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    epub = _epub_with_style(tmp_path, "")
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_render_current", lambda self, *a, **k: None)
    monkeypatch.setattr(epub_library, "_persist_config_via_parent", lambda widget: None)
    config = {"epub_reader_font_family": "Embedded CSS"}
    dialog = epub_library.EpubReaderDialog(str(epub), config=config)
    try:
        combo = dialog._font_combo
        assert combo.itemText(0) == "Default Font" and combo.currentText() == "Default Font"
        dialog._on_font_family_changed("Georgia")
        assert config["epub_reader_font_family"] == "Georgia"
        dialog._on_font_family_changed("Default Font")
        assert config["epub_reader_font_family"] == "Embedded CSS" and dialog._font_family == "Embedded CSS"
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


# ---- the interactive style colours the reader's own chrome (TOC, bars, Aa panel), like the mobile reader's bars ----

def test_reader_palette_comes_from_the_style_itself():
    pal = icp.reader_palette(icp.preset_stylesheet({}, "Wuxia Ink"))
    page, text = _colours("Wuxia Ink")
    assert pal["bg"] == icp.hex_colour(page) and pal["fg"] == icp.hex_colour(text) and pal["dark"] is False
    assert pal["accent"] == "#b3261e"  # its list-marker colour (no link colour)
    assert pal["bar"] == icp.bar_colour(pal["bg"]) == icp.mix(pal["bg"], 0, icp.BAR_SHIFT_LIGHT)
    assert pal["font"] == icp.page_font(icp.preset_stylesheet({}, "Wuxia Ink"))
    dark = icp.reader_palette(icp.preset_stylesheet({}, "Halgakos Rose"))
    assert dark["dark"] is True and dark["bar"] == icp.mix(dark["bg"], 255, icp.BAR_SHIFT_DARK)
    assert icp.reader_palette(".glx-book { color: #123456; }") is None  # no page colour: the reader theme stays
    assert icp.hex_colour("#ABC") == "#aabbcc" and icp.hex_colour("#11223344") == "#112233" and icp.hex_colour("red") == ""
    model = (Path(_SRC) / "mobile" / "app" / "glossarion_mobile" / "ui" / "reader" / "model.py").read_text(encoding="utf-8")
    assert "_presets().bar_colour(bg)" in model  # the mobile bars use the same shift


def test_the_desktop_reader_chrome_follows_the_interactive_style(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    epub = _epub_with_style(tmp_path, "")
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_render_current", lambda self, *a, **k: None)
    monkeypatch.setattr(epub_library, "_persist_config_via_parent", lambda widget: None)
    dialog = epub_library.EpubReaderDialog(str(epub), config={})
    try:
        dialog._apply_reader_style()
        plain = {name: getattr(dialog, name).styleSheet() for name in ("_toolbar_widget", "_raw_btn", "_prev_btn")}
        plain_toc = dialog._toc_list.styleSheet()
        dialog._on_style_preset_changed("Wuxia Ink")
        dialog._apply_reader_style()
        pal = icp.reader_palette(icp.preset_stylesheet({}, "Wuxia Ink"))
        assert pal["bar"] in dialog._toolbar_widget.styleSheet()
        assert pal["bg"] in dialog._toc_list.styleSheet() and pal["accent"] in dialog._toc_list.styleSheet()
        assert pal["font"] in dialog._toc_list.styleSheet()
        assert pal["bar"] in dialog._nav_bar.styleSheet()
        for name in ("_raw_btn", "_prev_btn", "_next_btn", "_settings_btn", "_style_combo"):
            assert pal["fg"] in getattr(dialog, name).styleSheet(), name
        assert dialog._settings_panel._card == pal["bar"]
        dialog._show_raw = True  # Raw view: no style, the reader's own look again
        dialog._apply_reader_style()
        assert {name: getattr(dialog, name).styleSheet() for name in plain} == plain
        assert dialog._toc_list.styleSheet() == plain_toc and dialog._settings_panel._card == "#252536"
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


# ---- the reader's own colour themes (shared with the mobile reader) and the style circle -----------------------

def test_custom_themes_are_one_model_for_both_readers():
    stored = [{"name": "Dark", "bg": "#ABC", "fg": "", "dark": False}, {"bg": "nope"}, {"name": "Mine", "bg": "#101010"}]
    themes = icp.theme_list(reader_doc.READER_THEMES, stored)
    assert len(themes) == len(reader_doc.READER_THEMES) + 2
    first, second = themes[-2:]
    assert first["name"] == "Dark 2" and first["bg"] == "#aabbcc" and first["fg"] == icp.contrast("#aabbcc")
    assert first["custom"] and first["dark"] is False and second["dark"] is True
    assert set(first) >= {"code_bg", "border", "link", "heading"}
    assert icp.stored_custom_themes(themes) == [
        {"name": "Dark 2", "bg": "#aabbcc", "fg": "#000000", "link": "#000000", "dark": False},
        {"name": "Mine", "bg": "#101010", "fg": "#ffffff", "link": "#ffffff", "dark": True}]
    model = (Path(_SRC) / "mobile" / "app" / "glossarion_mobile" / "ui" / "reader" / "model.py").read_text(encoding="utf-8")
    assert "return _presets().custom_themes(value, builtin_names)" in model
    assert "return _presets().theme_list(builtin, custom)" in model
    assert 'CUSTOM_THEMES_KEY = "epub_reader_custom_themes"' in model and icp.CUSTOM_THEMES_KEY == "epub_reader_custom_themes"
    assert f"MAX_CUSTOM_THEMES = {icp.MAX_CUSTOM_THEMES} " in model


def _reader(tmp_path, monkeypatch, config):
    from PySide6.QtWidgets import QApplication

    import epub_library

    app = QApplication.instance() or QApplication([])
    epub = _epub_with_style(tmp_path, "")
    monkeypatch.setattr(epub_library, "_HAS_WEBENGINE", False)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_start_loading", lambda self, preserve_shell=False: None)
    monkeypatch.setattr(epub_library.EpubReaderDialog, "_render_current", lambda self, *a, **k: None)
    monkeypatch.setattr(epub_library, "_persist_config_via_parent", lambda widget: None)
    return app, epub_library, epub_library.EpubReaderDialog(str(epub), config=config)


def test_the_desktop_reader_makes_edits_and_deletes_a_theme_of_your_own(tmp_path, monkeypatch):
    """⋯ opens the theme editor inside the Aa panel, under the Theme row (no separate window), and closes it again."""
    config = {"epub_reader_custom_themes": [{"name": "Old", "bg": "#222222", "fg": "#eeeeee", "dark": True}],
              "epub_reader_theme": 6}
    app, el, dialog = _reader(tmp_path, monkeypatch, config)
    editor = dialog._theme_editor
    try:
        assert editor.parentWidget() is dialog._settings_panel and editor.isHidden()
        builtin = len(reader_doc.READER_THEMES)
        assert len(dialog._theme_buttons) == builtin + 1 and dialog._theme_buttons[builtin].isChecked()
        assert dialog._get_theme()["name"] == "Old"  # epub_reader_theme indexes the list with the reader's own
        # a built-in theme in use: ⋯ opens a new one made from it; ⋯ again closes it
        dialog._on_theme_picked(1)
        dialog._custom_theme_btn.click()
        assert not editor.isHidden() and dialog._custom_theme_btn.isChecked() and editor.delete_btn.isHidden()
        dialog._custom_theme_btn.click()
        assert editor.isHidden() and not dialog._custom_theme_btn.isChecked()
        dialog._custom_theme_btn.click()
        editor.name_edit.setText("Paper")
        editor._colour_buttons["bg"].click()
        editor.set_colour("#fafafa")
        editor._colour_buttons["fg"].click()
        editor._swatch_buttons[1].click()  # a swatch sets the selected colour (Text)
        editor._colour_buttons["link"].click()
        editor.hex_edit.setText("#aa0000")
        editor.hex_edit.editingFinished.emit()
        editor.dark_check.setChecked(False)
        editor.save_btn.click()
        assert config["epub_reader_custom_themes"][1] == {
            "name": "Paper", "bg": "#fafafa", "fg": el._THEME_SWATCHES[1], "link": "#aa0000", "dark": False}
        assert editor.isHidden() and dialog._theme_index == builtin + 1 and dialog._get_theme()["bg"] == "#fafafa"
        assert len(dialog._theme_buttons) == builtin + 2 and dialog._theme_buttons[builtin + 1].isChecked()
        # one of your own in use: ⋯ edits it; Cancel keeps it; Delete removes it
        dialog._custom_theme_btn.click()
        assert not editor.delete_btn.isHidden() and editor.name_edit.text() == "Paper"
        editor.name_edit.setText("Paper 2")
        editor.cancel_btn.click()
        assert editor.isHidden() and config["epub_reader_custom_themes"][1]["name"] == "Paper"
        dialog._custom_theme_btn.click()
        editor.name_edit.setText("Paper 2")
        editor.save_btn.click()
        assert config["epub_reader_custom_themes"][1]["name"] == "Paper 2"
        dialog._custom_theme_btn.click()
        editor.delete_btn.click()
        assert [t["name"] for t in config["epub_reader_custom_themes"]] == ["Old"] and dialog._theme_index == 0
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_the_theme_circles_and_the_custom_button_share_one_row_and_the_panel_grows_in_place(tmp_path, monkeypatch):
    """Owner report: ⋯ wrapped onto a second row, and opened a separate window."""
    app, el, dialog = _reader(tmp_path, monkeypatch, {"epub_reader_style_preset": "Halgakos Rose"})
    panel = dialog._settings_panel
    try:
        dialog.resize(1000, 700)
        dialog.show()
        dialog._toggle_settings_panel()
        app.processEvents()
        circles = dialog._theme_buttons + [dialog._style_swatch, dialog._custom_theme_btn]
        assert len({b.y() for b in circles if not b.isHidden()}) == 1  # one row
        assert dialog._custom_theme_btn.geometry().right() <= dialog._themes_row.width()
        closed_height, right = panel.height(), panel.geometry().right()
        dialog._custom_theme_btn.click()
        app.processEvents()
        assert panel.isVisible() and not dialog._theme_editor.isHidden()  # the same popup, grown
        assert panel.height() > closed_height and panel.geometry().right() == right  # anchored under Aa
        assert dialog._theme_editor.y() > dialog._themes_row.y()  # under the Theme row
        dialog._custom_theme_btn.click()
        app.processEvents()
        assert panel.height() == closed_height and panel.isVisible()
    finally:
        panel.hide()
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_a_forced_style_selects_its_own_circle_and_books_own_gives_the_theme_back(tmp_path, monkeypatch):
    app, _el, dialog = _reader(tmp_path, monkeypatch, {"epub_reader_theme": 2})
    try:
        assert dialog._style_swatch.isHidden() and dialog._theme_buttons[2].isChecked()
        dialog._on_style_preset_changed("Halgakos Rose")
        pal = icp.reader_palette(icp.preset_stylesheet({}, "Halgakos Rose"))
        assert not dialog._style_swatch.isHidden() and dialog._style_swatch.isChecked()
        assert pal["bg"] in dialog._style_swatch.styleSheet() and pal["fg"] in dialog._style_swatch.styleSheet()
        assert not any(b.isChecked() for b in dialog._theme_buttons)
        dialog._on_style_preset_changed("")
        assert dialog._style_swatch.isHidden() and dialog._theme_buttons[2].isChecked() and dialog._theme_index == 2
    finally:
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_the_aa_panel_labels_are_full_contrast_and_its_rows_never_paint_black(tmp_path, monkeypatch):
    """Owner report: dimmed row labels and black strips behind the Size and Theme rows under an inherited sheet."""
    from PySide6.QtCore import Qt

    app, _el, dialog = _reader(tmp_path, monkeypatch, {"epub_reader_style_preset": "Halgakos Rose"})
    try:
        panel = dialog._settings_panel
        app.setStyleSheet("QWidget { background-color: #000000; }")  # a parent GUI's sheet reaching every widget
        dialog._apply_reader_style()
        pal = icp.reader_palette(icp.preset_stylesheet({}, "Halgakos Rose"))
        assert f"color: {pal['fg']}" in panel.styleSheet()  # the style's own text colour, not a muted grey
        for row in (dialog._themes_row, dialog._font_label.parentWidget()):
            assert row.property("role") == "rs-row" and row.testAttribute(Qt.WA_TranslucentBackground)
        assert 'QWidget[role="rs-row"] { background: transparent; }' in panel.styleSheet()
        dialog._show_raw = True  # no style: white labels
        dialog._apply_reader_style()
        assert "color: #ffffff" in panel.styleSheet()
    finally:
        app.setStyleSheet("")
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


def test_the_read_aloud_bar_takes_the_interactive_style_colours(tmp_path, monkeypatch):
    app, epub_library, dialog = _reader(tmp_path, monkeypatch, {})
    try:
        dialog._apply_reader_style()
        dialog._on_style_preset_changed("Classic Book")
        dialog._apply_reader_style()
        bar = dialog._tts_ensure()  # built after the style: coloured on creation
        pal = icp.reader_palette(icp.preset_stylesheet({}, "Classic Book"))
        assert pal["bar"] in bar.styleSheet()
        for name in ("_tts_prev", "_tts_play", "_tts_stop", "_tts_next", "_tts_speed", "_tts_auto", "_tts_keys_btn"):
            assert pal["fg"] in getattr(dialog, name).styleSheet(), name
        from PySide6.QtWidgets import QLabel
        assert dialog._tts_auto.isChecked()  # Auto-continue starts on, with the app's ticked checkbox
        assert icp.contrast(pal["accent"]) in dialog._tts_auto.findChild(QLabel).styleSheet()
        dialog._tts_set_status("Reading")
        assert dialog._tts_status_colour in dialog._tts_status.styleSheet()
        dialog._on_style_preset_changed("Dark Fantasy")  # a new style recolours the bar already built
        dialog._apply_reader_style()
        wuxia = icp.reader_palette(icp.preset_stylesheet({}, "Dark Fantasy"))
        assert wuxia["bar"] in bar.styleSheet() and wuxia["fg"] in dialog._tts_play.styleSheet()
        assert dialog._tts_status_colour in dialog._tts_status.styleSheet()
        dialog._show_raw = True  # no style: the bar's own dark look again
        dialog._apply_reader_style()
        assert wuxia["bar"] not in bar.styleSheet() and "#999" in dialog._tts_status.styleSheet()
    finally:
        try:
            dialog._tts_shutdown()
        except Exception:
            pass
        dialog.close()
        dialog.deleteLater()
        app.processEvents()


@pytest.mark.parametrize("style", ["Classic Book", "Dark Fantasy"])
def test_message_boxes_the_reader_opens_take_its_colours(tmp_path, monkeypatch, style):
    """Owner report: a box over a cream style was the page colour under the app's white text, unreadable."""
    from PySide6.QtGui import QColor
    from PySide6.QtWidgets import QLabel, QMessageBox, QWidget
    app, epub_library, dialog = _reader(tmp_path, monkeypatch, {})
    main = QWidget()
    main.setStyleSheet("QWidget { background-color: #1e1e1e; color: white; } QLabel { color: white; }")
    try:
        dialog._on_style_preset_changed(style)
        dialog._apply_reader_style()
        pal = icp.reader_palette(icp.preset_stylesheet({}, style))
        assert dialog.objectName() == "epubReaderDialog"
        box = QMessageBox(QMessageBox.Question, "Read aloud", "Download it now?", QMessageBox.Yes | QMessageBox.No, dialog)
        box.ensurePolished()
        label = next(w for w in box.findChildren(QLabel) if w.text() == "Download it now?")
        label.ensurePolished()
        assert label.palette().color(label.foregroundRole()) == QColor(pal["fg"])
        assert box.palette().color(box.backgroundRole()) == QColor(pal["bg"])
        box.deleteLater()
    finally:
        dialog.close()
        dialog.deleteLater()
        main.deleteLater()
        app.processEvents()
