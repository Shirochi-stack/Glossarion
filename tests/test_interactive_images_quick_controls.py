"""Interactive Images quick controls: the ON/OFF switch, Image Keys and the compact styles dropdown
(built once, shown on the main window and at the top of the Progress Manager's Images tab)."""
import os
import sys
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
pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def delete_widgets_after_test():
    """Close and delete every window a test built (Linux CI crashes at exit otherwise)."""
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


def _owner(config=None):
    saves = []
    owner = SimpleNamespace(config=dict(config or {}), saves=saves, logs=[])
    owner.save_config = lambda show_message=False: saves.append(dict(owner.config)) or True
    owner.append_log = owner.logs.append
    return owner


def _controls(owner):
    import interactive_images_gui as ixg
    _app()
    widget = ixg.build_quick_controls(owner)
    return widget


def test_switch_label_flips_and_writes_the_dialog_key():
    owner = _owner()
    widget = _controls(owner)
    assert widget.toggle_btn.text() == "Interactive Images ● OFF"
    off_sheet = widget.toggle_btn.styleSheet()
    widget.toggle_btn.click()
    assert widget.toggle_btn.text() == "Interactive Images ● ON"
    assert owner.config['interactive_images_auto_after_translation'] is True
    assert owner.saves and owner.saves[-1]['interactive_images_auto_after_translation'] is True
    assert widget.toggle_btn.styleSheet() != off_sheet and '#4080d0' in widget.toggle_btn.styleSheet()
    widget.toggle_btn.click()
    assert widget.toggle_btn.text().endswith("OFF")
    assert owner.config['interactive_images_auto_after_translation'] is False


def test_switch_reads_the_saved_key_and_stays_in_sync_with_the_settings_dialog(tmp_path):
    import interactive_images_gui as ixg

    owner = _owner({'interactive_images_auto_after_translation': True})
    widget = _controls(owner)
    assert widget.toggle_btn.text().endswith("ON")
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    owner._interactive_images_dialog = dialog
    assert dialog.auto_cb.isChecked()
    widget.toggle_btn.click()                                   # the quick switch unticks the dialog's checkbox
    assert not dialog.auto_cb.isChecked()
    dialog.auto_cb.setChecked(True)                             # the dialog's Save writes the key and tells the switch
    dialog._save_all()
    assert owner.config['interactive_images_auto_after_translation'] is True
    assert widget.toggle_btn.text().endswith("ON")
    dialog.deleteLater()


def test_two_copies_follow_each_other():
    owner = _owner()
    first, second = _controls(owner), _controls(owner)
    first.toggle_btn.click()
    assert second.toggle_btn.text().endswith("ON")
    second.choose('Halgakos Rose')
    assert first.combo.currentText() == 'Halgakos Rose'


def test_image_keys_button_targets_the_image_gen_pool(monkeypatch):
    import multi_api_key_manager as manager

    calls = []
    monkeypatch.setattr(manager, 'open_multi_api_key_pool_preview', lambda parent, owner, pool: calls.append(pool))
    widget = _controls(_owner())
    assert widget.keys_btn is not None and 'Image Keys' in widget.keys_btn.text()
    widget.keys_btn.click()
    assert calls == ['inpainter']


def test_styles_dropdown_defaults_to_a_grey_none_and_lists_halgakos_rose_first():
    import interactive_css_presets as presets

    owner = _owner()
    widget = _controls(owner)
    combo = widget.combo
    assert combo.currentText() == 'None' and combo.itemText(0) == 'None'
    assert '#8a94a6' in combo.styleSheet().split('QComboBox {')[1].split('}')[0]    # the closed box is greyed
    assert combo.itemText(1) == 'Halgakos Rose' == presets.preset_names(owner.config)[0]
    assert combo.itemText(combo.count() - 1).endswith('New style from prompt…')
    assert combo.count() == len(presets.preset_names(owner.config)) + 2
    assert combo.height() == 32 or combo.minimumHeight() == combo.maximumHeight() == 32
    assert 'down-arrow { image: none' in combo.styleSheet()                          # the glossary shortcut's look


def test_picking_a_style_writes_enabled_and_preset_and_none_turns_it_off():
    owner = _owner()
    widget = _controls(owner)
    combo = widget.combo
    combo.setCurrentIndex(combo.findText('Retro Terminal'))
    combo.activated.emit(combo.currentIndex())
    assert owner.config['interactive_css_enabled'] is True
    assert owner.config['interactive_css_preset'] == 'Retro Terminal'
    assert combo.currentText() == 'Retro Terminal'
    assert '#8a94a6' not in combo.styleSheet().split('QComboBox {')[1].split('}')[0]
    combo.setCurrentIndex(0)
    combo.activated.emit(0)
    assert owner.config['interactive_css_enabled'] is False
    assert owner.config['interactive_css_preset'] == 'Retro Terminal'                 # kept for later
    assert combo.currentText() == 'None'


def test_other_settings_rows_follow_the_dropdown_and_the_dropdown_follows_them():
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    import interactive_images_gui as ixg

    owner = _owner()
    host = QWidget()
    ixg.add_interactive_styles_rows(owner, QVBoxLayout(host), host)
    widget = _controls(owner)
    widget.choose('Classic Book')
    assert owner.interactive_css_enabled_checkbox.isChecked()
    assert owner.interactive_css_preset_combo.currentText() == 'Classic Book'
    owner.interactive_css_enabled_checkbox.setChecked(False)                             # Other Settings -> dropdown
    assert widget.combo.currentText() == 'None'
    owner.interactive_css_enabled_checkbox.setChecked(True)
    assert widget.combo.currentText() == 'Classic Book'
    owner.interactive_css_preset_combo.setCurrentText('Retro Terminal')
    assert widget.combo.currentText() == 'Retro Terminal'
    host.deleteLater()


def test_new_style_entry_calls_the_shared_function(monkeypatch):
    import interactive_images_gui as ixg

    owner = _owner()
    widget = _controls(owner)
    seen = []

    def fake(owner_arg, parent=None):
        seen.append((owner_arg, parent))
        owner_arg.config['interactive_css_user_presets'] = {'Pirate Map': '.glx-a { color: red; }'}
        return 'Pirate Map', []

    monkeypatch.setattr(ixg, 'new_style_from_prompt', fake)
    combo = widget.combo
    index = combo.count() - 1
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    assert seen and seen[0][0] is owner
    assert owner.config['interactive_css_preset'] == 'Pirate Map' and owner.config['interactive_css_enabled'] is True
    assert combo.currentText() == 'Pirate Map'
    # cancelled: the dropdown goes back to what it showed
    monkeypatch.setattr(ixg, 'new_style_from_prompt', lambda *_a, **_k: None)
    index = combo.count() - 1
    combo.setCurrentIndex(index)
    combo.activated.emit(index)
    assert combo.currentText() == 'Pirate Map'


def test_the_styles_dialog_uses_the_same_new_from_prompt_function(monkeypatch):
    import interactive_images_gui as ixg

    owner = _owner()
    dialog = ixg.InteractiveStylesDialog(owner, None, force_fallback=True)
    monkeypatch.setattr(ixg, 'new_style_from_prompt', lambda o, parent=None: ('Retro Terminal', ['x']))
    dialog._new_from_prompt()
    assert dialog.current_name() == 'Retro Terminal'
    dialog.deleteLater()


def test_progress_manager_images_tab_has_the_quick_controls_on_top(tmp_path):
    import interactive_images_gui as ixg

    _app()
    out = tmp_path / 'out'
    out.mkdir()
    owner = _owner()
    panel = ixg.ImagesFilePanel(owner, None, str(out))
    assert isinstance(panel.quick_controls, ixg.InteractiveQuickControls)
    assert panel.layout().indexOf(panel.quick_controls) == 0
    panel.quick_controls.toggle_btn.click()
    assert owner.config['interactive_images_auto_after_translation'] is True
    panel.deleteLater()
