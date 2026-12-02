"""Interactive Images content in the Reader.

1. "Open in reader" from a chat run builds an in-progress row, so the Reader shows the translation as an
   overlay over the raw EPUB. The overlay's picture folders (``reader_overlay``) did not list
   ``<output>/Interactive_Images``, so the ``Glossarion_chNNN_k`` figures of the chapters stayed
   unresolved there (the Library's compiled EPUB carries them inside the zip). Every entry point now takes
   its picture folders from the one shared list (``reader_overlay.reader_image_dirs``).
2. The page carries the book's own stylesheet (``Interactive_Images/glossarion_interactive.css``, or the
   copy inside the EPUB) after the reader's rules, and Aa's live style leaves the theme colours out of a
   book that has one, so the style's page colours and animations are not repainted.

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_reader_interactive_content.py
"""

from __future__ import annotations

import sys
from pathlib import Path

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from glossarion_mobile.ui.reader import model as rm  # noqa: E402
from test_reader import cores, novel  # noqa: E402,F401  (the Reader's own fixtures)

THEME = {"bg": "#111111", "fg": "#eeeeee", "heading": "#ffffff", "link": "#88aaff", "code_bg": "#222222",
         "border": "#444444"}
FIGURE = ('<figure class="glx-figure" data-glx="img"><img class="glx-illustration" '
          'src="Interactive_Images/Glossarion_ch001_1.png" alt=""/></figure>')


def _add_interactive_content(workspace, style=True):
    folder = workspace / "Interactive_Images"
    folder.mkdir()
    (folder / "Glossarion_ch001_1.png").write_bytes(b"\x89PNG\r\n\x1a\ninteractive")
    (workspace / "response_chapter0001.html").write_text(
        "<html><head><title>Ch One EN</title></head><body><div class='glx-book' data-glx='book'>"
        f"<h1>Ch One EN</h1><p class='glx-reveal'>The sword sang.</p>{FIGURE}</div></body></html>",
        encoding="utf-8")
    if style:
        import interactive_css_presets as icp

        icp.write_book_stylesheet(str(workspace), icp.BUILTIN_PRESETS["Halgakos Rose"])
    return folder


def _chat_book(workspace, raw):
    """The row ``ChatFeature.open_reader`` builds for a run's workspace."""
    name = workspace.name
    progress = workspace / "translation_progress.json"
    return {"name": name, "folder_name": name, "path": str(workspace), "output_folder": str(workspace),
            "type": "in_progress", "is_in_progress": True, "in_library": False,
            "progress_file": str(progress) if progress.is_file() else "", "raw_source_path": str(raw)}


def _session(book, tmp):
    from glossarion_mobile.ui.reader import session as rs

    engine = rs.DocEngine()
    session = rs.ReaderSession(rs.plan_open(book, engine=engine), engine=engine, cache_dir=str(tmp / "cache"))
    session.load()
    return session


def _build(session, registered):
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    builder = DocumentBuilder(session, lambda key, source=None: registered.append(str(key)) or "/t/img/x")
    built = builder.build(0, settings=rm.ReaderSettings(), layout=rm.LAYOUT_SCROLL, theme=THEME, doc_id="d1",
                          event_url="/t/__ev", hint={"fraction": 0.0})
    return builder, built


def test_open_in_reader_resolves_the_interactive_pictures(novel):
    folder = _add_interactive_content(novel.workspace)
    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    assert str(folder) in session.extra_image_dirs
    registered: list = []
    _builder, built = _build(session, registered)
    assert any("Glossarion_ch001_1.png" in key for key in registered), registered
    assert 'src="/t/img/x"' in built.html and "Interactive_Images/Glossarion_ch001_1.png" not in built.html


def test_library_row_and_chat_row_show_the_same_pictures(novel):
    """The Library row of the same in-progress book takes the same overlay path."""
    _add_interactive_content(novel.workspace)
    chat = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    library = _session(dict(novel.book), novel.tmp)
    assert chat.extra_image_dirs == library.extra_image_dirs
    assert any(p.endswith("Interactive_Images") for p in library.extra_image_dirs)


def test_page_carries_the_books_interactive_style(novel):
    _add_interactive_content(novel.workspace)
    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    builder, built = _build(session, [])
    page = built.html
    assert builder.has_book_style()
    for needle in ("@keyframes glx-sfx-shake", "@property --glx-line", "@supports (mask-size: 1lh)",
                   "html:root body"):
        assert needle in page, needle
    reader_rules = page.index("a { color: ")
    assert page.index("@keyframes glx-sfx-shake") > reader_rules
    live = page.split('<style id="glrdr-live">')[1].split("</style>")[0]
    assert "html, body" not in live and "color: #ffffff" not in live  # the theme leaves the style's colours alone
    assert "font-size" in live  # Aa's typography still applies


def test_book_without_a_style_keeps_the_themed_page(novel):
    _add_interactive_content(novel.workspace, style=False)
    session = _session(_chat_book(novel.workspace, novel.raw), novel.tmp)
    builder, built = _build(session, [])
    assert not builder.has_book_style()
    assert "glx-sfx-shake" not in built.html
    live = built.html.split('<style id="glrdr-live">')[1].split("</style>")[0]
    assert "html, body { background: #111111 !important; color: #eeeeee !important; }" in live
    assert "h1, h2, h3, h4, h5, h6 { color: #ffffff !important; }" in live


def test_override_css_book_style_drops_only_the_theme_colours():
    settings = rm.ReaderSettings()
    plain = rm.override_css(THEME, settings)
    styled = rm.override_css(THEME, settings, book_style=True)
    for gone in ("html, body {", "h1, h2, h3", "a { color", "code { background", "hr {"):
        assert gone in plain and gone not in styled
    assert "font-size" in styled and "glrdr-hit" in styled and "padding-left" in styled


def test_the_style_inside_the_epub_is_applied(tmp_path, cores):
    import zipfile

    import interactive_css_presets as icp
    from glossarion_mobile.diagnostics.fixtures import build_tiny_epub
    from glossarion_mobile.ui.reader import session as rs

    epub = build_tiny_epub(tmp_path / "Book.epub", chapters=2)
    css, _ = icp.scope_css(icp.BUILTIN_PRESETS["Halgakos Rose"])
    with zipfile.ZipFile(epub, "a") as zf:
        zf.writestr("OEBPS/css/glossarion_interactive.css", css)
    engine = rs.DocEngine()
    session = rs.ReaderSession(rs.plan_open({"name": "Book", "path": str(epub)}, engine=engine), engine=engine,
                               cache_dir=str(tmp_path / "cache"))
    session.load()
    builder, built = _build(session, [])
    assert builder.has_book_style() and "@keyframes glx-sfx-shake" in built.html
