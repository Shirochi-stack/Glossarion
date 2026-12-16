"""Interactive Images on a book whose EPUB already has pictures: the shared count (cover excluded, found the way the
Library finds covers), the Continue / Cancel question of both desktop entry points (the ON / OFF switch, the
settings dialog's "Run after each translation" box, the Progress Manager's Build), and the character profile prompt
that no longer invents hair and eye colours."""
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import library_covers  # noqa: E402
import prompt_defaults  # noqa: E402

CONTAINER = ('<?xml version="1.0"?><container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
             '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
             '</rootfiles></container>')


def _epub(path, images, *, cover_meta=None, cover_prop=None, chapters=None):
    """A small EPUB: ``images`` are names under OEBPS/; ``cover_meta`` / ``cover_prop`` name the cover image."""
    items = []
    for index, name in enumerate(images):
        props = ' properties="cover-image"' if name == cover_prop else ''
        items.append(f'<item id="img{index}" href="{name}" media-type="image/png"{props}/>')
    meta = ''
    if cover_meta:
        meta = f'<meta name="cover" content="img{images.index(cover_meta)}"/>'
    opf = ('<?xml version="1.0"?><package xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata>'
           f'{meta}</metadata><manifest>{"".join(items)}</manifest></package>')
    with zipfile.ZipFile(path, 'w') as zf:
        zf.writestr('mimetype', 'application/epub+zip')
        zf.writestr('META-INF/container.xml', CONTAINER)
        zf.writestr('OEBPS/content.opf', opf)
        for name, html in (chapters or {}).items():
            zf.writestr(f'OEBPS/{name}', html)
        for name in images:
            zf.writestr(f'OEBPS/{name}', b'\x89PNG\r\n\x1a\n')
    return str(path)


@pytest.fixture(autouse=True)
def fresh_answers():
    core._EXISTING_IMAGES_CONFIRMED.clear()
    core._EXISTING_IMAGE_COUNTS.clear()
    yield
    core._EXISTING_IMAGES_CONFIRMED.clear()
    core._EXISTING_IMAGE_COUNTS.clear()


# ---- the shared count ------------------------------------------------------------------------------------------

def test_count_leaves_out_the_opf_cover(tmp_path):
    book = _epub(tmp_path / 'b.epub', ['images/front.png', 'images/p1.png', 'images/p2.png'],
                 cover_meta='images/front.png')
    assert core.epub_existing_image_count(book) == 2


def test_count_leaves_out_an_epub3_cover_image_and_a_file_named_cover(tmp_path):
    book = _epub(tmp_path / 'a.epub', ['art/x.png', 'art/y.png'], cover_prop='art/x.png')
    assert core.epub_existing_image_count(book) == 1
    named = _epub(tmp_path / 'n.epub', ['img/cover.png', 'img/map.png'])
    assert core.epub_existing_image_count(named) == 1


def test_a_book_with_only_a_cover_or_no_image_has_nothing_to_warn_about(tmp_path):
    only_cover = _epub(tmp_path / 'c.epub', ['images/cover.png'])
    no_images = _epub(tmp_path / 'e.epub', [], chapters={'ch1.xhtml': '<p>text</p>'})
    assert core.epub_existing_image_count(only_cover) == 0
    assert core.epub_existing_image_count(no_images) == 0
    assert core.existing_images_warning([only_cover, no_images]) == ''


def test_glossarions_own_interactive_images_are_not_counted(tmp_path):
    book = _epub(tmp_path / 'g.epub', ['cover.png', 'Interactive_Images/Glossarion_ch001_1.png',
                                       'images/Glossarion_ch002_1.png'])
    assert core.epub_existing_image_count(book) == 0


def test_not_an_epub_or_unreadable_counts_zero(tmp_path):
    text = tmp_path / 'b.txt'
    text.write_text('x', encoding='utf-8')
    broken = tmp_path / 'broken.epub'
    broken.write_bytes(b'not a zip')
    assert core.epub_existing_image_count(str(text)) == 0
    assert core.epub_existing_image_count(str(broken)) == 0
    assert core.epub_existing_image_count('') == 0
    assert core.epub_existing_image_count(str(tmp_path / 'missing.epub')) == 0


def test_cover_member_follows_the_library_cover_order(tmp_path):
    # no OPF cover and no "cover" file name: the first local <img> of a cover page wins over the first image
    book = _epub(tmp_path / 'p.epub', ['a.png', 'b.png'],
                 chapters={'titlepage_cover.xhtml': '<img src="b.png"/>', 'ch1.xhtml': '<img src="a.png"/>'})
    with zipfile.ZipFile(book) as zf:
        assert library_covers.find_epub_cover_member(zf) == 'OEBPS/b.png'
        assert library_covers.epub_image_members(zf) == ['OEBPS/a.png', 'OEBPS/b.png']
    assert core.epub_existing_image_count(book) == 1


def test_extract_cover_still_reads_the_opf_cover(tmp_path, monkeypatch):
    monkeypatch.setattr(library_covers, '_COVER_CACHE_DIR_OVERRIDE', str(tmp_path / 'cache'), raising=False)
    (tmp_path / 'cache').mkdir()
    book = _epub(tmp_path / 'x.epub', ['images/p1.png', 'images/front.png'], cover_meta='images/front.png')
    with zipfile.ZipFile(book, 'a') as zf:
        zf.writestr('OEBPS/images/front2.png', b'')
    cached = library_covers._extract_cover(book)
    assert cached and open(cached, 'rb').read() == b'\x89PNG\r\n\x1a\n'


def test_warning_names_the_book_and_count_and_is_asked_once(tmp_path):
    book = _epub(tmp_path / 'My Novel.epub', ['images/cover.png', 'images/p1.png', 'images/p2.png'])
    text = core.existing_images_warning([book])
    assert 'My Novel: 2 images besides the cover' in text and text.endswith('Continue?')
    core.confirm_existing_images([book])
    assert core.existing_images_warning([book]) == ''


# ---- the profile prompt ------------------------------------------------------------------------------------------

def test_profile_prompt_no_longer_asks_to_invent_looks():
    current = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert 'choose details' not in current
    assert 'Keep to what the passages and the glossary say.' in current and 'Write "unspecified"' in current


def test_a_saved_old_default_profile_prompt_is_upgraded_and_an_edited_one_kept():
    current = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    old = core.PRIOR_DEFAULT_PROFILE_PROMPT
    assert old.endswith('choose details that fit the character.')
    assert core.upgrade_old_profile_prompt(old) == current
    assert core.upgrade_old_profile_prompt('my own') == 'my own'
    # the one-paragraph default before the JSON one is upgraded too
    prose = core.PROSE_DEFAULT_PROFILE_PROMPT
    assert prose.endswith('Keep to what the passages and the glossary say.') and prose != current
    assert core.upgrade_old_profile_prompt(prose) == current and '"appearance"' in current
    assert core.settings_from_config({'interactive_images_profile_prompt': prose}).profile_prompt == current
    assert core.settings_from_config({'interactive_images_profile_prompt': old}).profile_prompt == current


# ---- desktop ---------------------------------------------------------------------------------------------------

def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qt_cleanup():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent

    app = _app()
    before = list(app.topLevelWidgets())
    yield
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _owner(selected=(), config=None):
    saves = []
    owner = SimpleNamespace(config=dict(config or {}), saves=saves, logs=[], selected_files=list(selected))
    owner.save_config = lambda show_message=False: saves.append(dict(owner.config)) or True
    owner.append_log = owner.logs.append
    return owner


def test_quick_switch_asks_and_cancel_leaves_it_off(tmp_path, monkeypatch, qt_cleanup):
    import interactive_images_gui as ixg

    _app()
    book = _epub(tmp_path / 'b.epub', ['images/cover.png', 'images/p1.png'])
    owner = _owner([book])
    asked = []
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append((title, text)) or False)
    widget = ixg.build_quick_controls(owner)
    widget.toggle_btn.click()
    assert asked and asked[0][0] == core.EXISTING_IMAGES_TITLE and '1 image besides the cover' in asked[0][1]
    assert not owner.config.get('interactive_images_auto_after_translation')
    assert widget.toggle_btn.text().endswith('OFF')

    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append((title, text)) or True)
    widget.toggle_btn.click()
    assert owner.config['interactive_images_auto_after_translation'] is True and len(asked) == 2
    widget.toggle_btn.click()      # off: no question
    widget.toggle_btn.click()      # on again: already confirmed for this book
    assert owner.config['interactive_images_auto_after_translation'] is True and len(asked) == 2


def test_quick_switch_does_not_ask_for_a_book_without_pictures(tmp_path, monkeypatch, qt_cleanup):
    import interactive_images_gui as ixg

    _app()
    book = _epub(tmp_path / 'b.epub', ['images/cover.png'])
    owner = _owner([book])
    monkeypatch.setattr(ixg, '_ask', lambda *a: pytest.fail('asked'))
    widget = ixg.build_quick_controls(owner)
    widget.toggle_btn.click()
    assert owner.config['interactive_images_auto_after_translation'] is True


def test_dialog_checkbox_cancel_unticks_it(tmp_path, monkeypatch, qt_cleanup):
    import interactive_images_gui as ixg

    _app()
    book = _epub(tmp_path / 'b.epub', ['images/cover.png', 'images/p1.png', 'images/p2.png'])
    owner = _owner([book])
    monkeypatch.setattr(ixg, '_ask', lambda *a: False)
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    dialog.auto_cb.setChecked(True)
    assert not dialog.auto_cb.isChecked()
    assert not owner.config.get('interactive_images_auto_after_translation')
    dialog.deleteLater()


def test_progress_manager_build_asks_for_its_source(tmp_path, monkeypatch, qt_cleanup):
    import interactive_images_gui as ixg

    _app()
    out = tmp_path / 'out'
    out.mkdir()
    book = _epub(tmp_path / 'b.epub', ['images/cover.png', 'images/p1.png'])
    owner = _owner()
    started = []
    monkeypatch.setattr(ixg, 'start_run', lambda *a, **k: started.append(a) or False)
    monkeypatch.setattr(ixg, '_ask', lambda *a: False)
    panel = ixg.ImagesFilePanel(owner, None, str(out), source_path=book)
    panel._build(None)
    assert started == []
    monkeypatch.setattr(ixg, '_ask', lambda *a: True)
    panel._build(None)
    assert len(started) == 1
    panel.deleteLater()
