"""The Reader on a book still translating shows the interactive style chosen for it.

Owner report: Halgakos Rose picked on the chat card (Interactive Images ON), an EPUB translating, the book opened in
the Reader: plain reader theme. The Reader only read ``Interactive_Images/glossarion_interactive.css`` (or the copy in
a compiled EPUB), which the Interactive Images step writes after the translation. A book still translating now shows
the chosen style (``interactive_css_presets.pending_book_stylesheet``, through the shared ``reader_doc``), with the
``glx-book`` wrapper the step will add, until the step writes the file.

Run from src/mobile (mobile venv):
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_reader_pending_style.py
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
from test_reader import cores, novel, DESKTOP_THEMES  # noqa: E402,F401  (the Reader's own fixtures)
from test_reader_interactive_content import _chat_book  # noqa: E402

ROSE = {"interactive_images_auto_after_translation": True, "interactive_css_enabled": True,
        "interactive_css_preset": "Halgakos Rose"}


def _builder(novel, config):
    from glossarion_mobile.ui.reader import session as rs
    from glossarion_mobile.ui.reader.document import DocumentBuilder

    engine = rs.DocEngine(config=config)
    session = rs.ReaderSession(rs.plan_open(_chat_book(novel.workspace, novel.raw), engine=engine), engine=engine,
                               cache_dir=str(novel.tmp / "cache"))
    session.load()
    builder = DocumentBuilder(session, lambda key, source=None: "/t/img/x")
    black = dict(DESKTOP_THEMES[0], bg="#000000", fg="#e0e0e0")

    def page(**settings):
        return builder.build(0, settings=rm.ReaderSettings(**settings), layout=rm.LAYOUT_SCROLL, theme=black,
                             doc_id="d1", event_url="/t/__ev", hint={"fraction": 0.0}).html

    return builder, page


def _live_css(html):
    return html.split('<style id="glrdr-live">')[1].split("</style>")[0]


def test_a_translating_book_shows_the_style_chosen_for_it(novel):
    builder, page = _builder(novel, ROSE)
    html = page()
    assert "#f4b6bf" in html and "#1f1418" in html  # Halgakos Rose's colours
    assert '<div class="glx-book" data-glx="book">' in html  # the wrapper the Interactive Images step will add
    assert "html, body { background: #000000" not in _live_css(html)  # the theme stays out
    assert builder.has_book_style() and builder.style_in_force()  # the Book circle is the chosen style
    assert rm.page_colours(builder.book_css())[0] == "#1f1418"


def test_the_readers_own_override_still_wins(novel):
    builder, page = _builder(novel, ROSE)
    forced = page(style_preset="Classic Book")
    assert "#fbf8f1" in forced and "#f4b6bf" not in forced
    assert builder.has_book_style()  # Book brings the chosen style back
    assert "#f4b6bf" in page(style_preset="")


def test_no_style_when_interactive_images_is_off_or_no_style_is_chosen(novel):
    for config in ({**ROSE, "interactive_images_auto_after_translation": False},
                   {**ROSE, "interactive_css_enabled": False}, {}):
        builder, page = _builder(novel, config)
        html = page()
        assert "#f4b6bf" not in html and 'class="glx-book"' not in html, config
        assert not builder.has_book_style()


def test_the_chosen_style_wins_over_the_stylesheet_the_step_wrote_while_styles_are_on(novel):
    """Owner report: Halgakos Rose chosen after the step wrote the default, the compiled book and the Reader's Book
    style still showed the default. A compile now writes the chosen style over the file
    (``interactive_css_presets.sync_book_stylesheet``), so the Reader shows it already; with interactive styles off
    the file the step wrote stays."""
    import interactive_css_presets as icp

    icp.write_book_stylesheet(str(novel.workspace), icp.BUILTIN_PRESETS["Classic Book"])
    _builder_, page = _builder(novel, ROSE)
    html = page()
    assert "#f4b6bf" in html and "#fbf8f1" not in html
    assert '<div class="glx-book" data-glx="book">' not in html  # the step marks the chapters itself
    _builder_, page = _builder(novel, {**ROSE, "interactive_css_enabled": False})
    html = page()
    assert "#fbf8f1" in html and "#f4b6bf" not in html


def test_the_raw_view_has_no_style(novel):
    builder, _page = _builder(novel, ROSE)
    doc = builder.document(rm.ORIGINAL)
    assert type(doc)._get_interactive_css(doc) == ""
