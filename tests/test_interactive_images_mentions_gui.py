"""Interactive Images (desktop): Images per chapter = Auto with its limit, the "Skip chapters with no glossary"
checkbox on both pages (kept in sync), and "Generate all missing" making the characters added by hand."""
import os
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")

import interactive_images_core as core  # noqa: E402
from test_interactive_images_characters import CONFIG, PROFILE_REPLY, Fleet, book  # noqa: E402,F401
from test_interactive_images_characters_gui import (say_yes,   # noqa: E402,F401
    _app, _editor, _owner, _wait, delete_widgets_after_test)


def _dialog(book, **extra):
    import interactive_images_gui as ixg

    _app()
    owner = _owner(book, **extra)
    return owner, ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))


def test_images_per_chapter_offers_auto_and_the_limit_is_only_for_auto(book):
    owner, dialog = _dialog(book)
    combo, limit = dialog.per_chapter, dialog.auto_limit
    assert [combo.itemText(i) for i in range(combo.count())] == ['Auto'] + [str(n) for n in range(0, 11)]
    assert [limit.itemText(i) for i in range(limit.count())] == [str(n) for n in range(1, 11)]
    for widget in (combo, limit):                      # the house dropdown: Halgakos arrow, no mouse wheel
        assert "Halgakos.ico" in widget.styleSheet() and "width: 22px" in widget.styleSheet()
    assert combo.currentText() == '1' and limit.currentText() == '3' and not limit.isEnabled()
    combo.setCurrentText('Auto')
    assert limit.isEnabled()
    combo.setCurrentText('4')
    assert not limit.isEnabled()
    dialog.deleteLater()


def test_auto_and_its_limit_are_saved_with_the_profile_and_reach_the_run_settings(book):
    owner, dialog = _dialog(book)
    dialog.per_chapter.setCurrentText('Auto')
    dialog.auto_limit.setCurrentText('5')
    texts = dialog.editor_texts()
    assert texts['per_chapter'] == 'auto' and texts['auto_limit'] == '5'
    assert dialog._save_all() is None
    assert owner.config['interactive_images_per_chapter'] == 'auto' and owner.config['interactive_images_auto_limit'] == '5'
    settings = core.settings_from_config(owner.config)
    assert settings.per_chapter_auto and settings.auto_limit == 5
    assert core.describe_placeholder('images_per_chapter', owner.config, field='planner')['text'] == 'Auto (up to 5)'
    # a new window shows it again, with the limit enabled
    import interactive_images_gui as ixg
    again = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
    assert again.per_chapter.currentText() == 'Auto' and again.auto_limit.currentText() == '5' and again.auto_limit.isEnabled()
    # the built-in profiles keep their counts (and 3 as the limit)
    again.profile_combo.setCurrentText('Illustrated')
    again._select_profile('Illustrated')
    assert again.per_chapter.currentText() == '2' and again.auto_limit.currentText() == '3'
    dialog.deleteLater()
    again.deleteLater()


def test_the_skip_checkbox_is_on_both_pages_defaults_on_and_the_two_follow_each_other(book):
    owner, dialog = _dialog(book)
    owner._interactive_images_dialog = dialog          # what open_settings_dialog registers
    settings_box, characters_box = dialog.skip_cb, dialog.references.skip_cb
    assert settings_box.text() == characters_box.text() == "Skip chapters with no glossary"
    assert settings_box.isChecked() and characters_box.isChecked()
    characters_box.setChecked(False)
    assert owner.config['interactive_images_skip_without_glossary'] is False and not settings_box.isChecked()
    settings_box.setChecked(True)
    assert owner.config['interactive_images_skip_without_glossary'] is True and characters_box.isChecked()
    # the dialog's own Save writes the key too
    settings_box.setChecked(False)
    dialog._save_all()
    assert core.settings_from_config(owner.config).skip_without_glossary is False
    dialog.deleteLater()


@pytest.mark.usefixtures('say_yes')
def test_generate_all_missing_includes_the_characters_added_by_hand(book, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    owner, editor = _editor(book)
    fleet = Fleet()
    editor.client_factory = fleet.factory
    monkeypatch.setattr(QInputDialog, 'getText', staticmethod(lambda *_a, **_k: ('Zed Marrow', True)))
    editor.add_char_btn.click()
    assert 'Zed Marrow' in editor._card_names
    editor.generate_missing('both')
    _wait(editor)
    refs = core.load_references(str(book))
    assert refs['profiles']['Zed Marrow']['text'] == PROFILE_REPLY and refs['characters']['Zed Marrow']
    assert set(refs['profiles']) == {'Mira', 'Tomas', 'Hana', 'Zed Marrow'}          # the glossary three, then Zed


def test_parallel_image_requests_dropdown_is_auto_by_default_and_saves_the_key(book):
    owner, dialog = _dialog(book)
    combo = dialog.image_workers
    assert [combo.itemText(i) for i in range(combo.count())] == ['Auto'] + [str(n) for n in range(1, 17)]
    assert "Halgakos.ico" in combo.styleSheet() and "width: 22px" in combo.styleSheet()   # the house dropdown
    assert "batch size" in combo.toolTip() and "0 and -1 also mean Auto" in combo.toolTip()
    assert combo.currentText() == 'Auto'
    dialog.apply_settings()
    assert owner.config['interactive_images_image_workers'] == 'auto'
    assert core.settings_from_config(owner.config).image_workers is None
    combo.setCurrentText('3')
    dialog.apply_settings()
    assert owner.config['interactive_images_image_workers'] == '3'
    assert core.settings_from_config(owner.config).image_workers == 3
    assert dialog.run_config()['interactive_images_image_workers'] == '3'      # the Characters buttons use it unsaved
    assert dialog._save_all() is None
    dialog.deleteLater()
    # a window opened later shows the saved value; 0, -1 and junk show Auto, 99 shows the cap
    for stored, shown in (('3', '3'), (0, 'Auto'), (-1, 'Auto'), ('auto', 'Auto'), ('x', 'Auto'), (99, '16')):
        owner.config['interactive_images_image_workers'] = stored
        import interactive_images_gui as ixg
        again = ixg.InteractiveImagesDialog(owner, None, output_dir=str(book))
        assert again.image_workers.currentText() == shown, stored
        again.deleteLater()