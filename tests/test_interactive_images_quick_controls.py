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


def _blocking_client(monkeypatch, reply="```css\n.glx-callout { color: #ff0000; }\n```"):
    """The text model stubbed with a client that answers only once ``release`` is set."""
    import threading
    import interactive_images_runner as runner

    release, sent = threading.Event(), []

    class StubClient:
        def send(self, messages, **kwargs):
            sent.append(messages)
            release.wait(10)
            return reply

    monkeypatch.setattr(runner, '_default_client_factory', lambda *a, **k: StubClient())
    return release, sent


def _wait(app, condition, seconds=10):
    import time
    end = time.monotonic() + seconds
    while not condition() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)
    return condition()


def test_the_styles_dialog_writes_a_style_without_blocking_itself(monkeypatch):
    """Owner report: "Writing the style" was a modal window over Interactive Styles. The request now runs in the
    background: the dialog stays enabled and usable, only New from prompt waits, and the style is selected when it
    arrives."""
    import interactive_images_gui as ixg

    app = _app()
    release, sent = _blocking_client(monkeypatch)
    monkeypatch.setattr(ixg.QInputDialog, 'getMultiLineText', staticmethod(lambda *a, **k: ("red callouts", True)))
    owner = _owner({'model': 'stub-model'})
    dialog = ixg.InteractiveStylesDialog(owner, None, force_fallback=True)
    dialog.prompt_btn.click()
    assert _wait(app, lambda: sent)  # the request is out
    assert not dialog.request_row.isHidden() and not dialog.prompt_btn.isEnabled()
    assert dialog.isEnabled() and dialog.combo.isEnabled() and dialog.duplicate_btn.isEnabled()
    assert QApplication_modal() is None
    dialog.combo.setCurrentText('Retro Terminal')  # still usable while it waits
    assert dialog.current_name() == 'Retro Terminal'
    release.set()
    assert _wait(app, lambda: dialog.request_row.isHidden())
    name = dialog.current_name()
    assert name not in ('Retro Terminal', '') and '#ff0000' in owner.config['interactive_css_user_presets'][name]
    assert dialog.prompt_btn.isEnabled()
    dialog.deleteLater()


def test_cancel_drops_the_reply_and_frees_the_button(monkeypatch):
    import interactive_images_gui as ixg

    app = _app()
    release, sent = _blocking_client(monkeypatch)
    monkeypatch.setattr(ixg.QInputDialog, 'getMultiLineText', staticmethod(lambda *a, **k: ("red callouts", True)))
    owner = _owner({'model': 'stub-model'})
    dialog = ixg.InteractiveStylesDialog(owner, None, force_fallback=True)
    dialog.prompt_btn.click()
    assert _wait(app, lambda: sent)
    dialog.request_cancel_btn.click()
    assert dialog.request_row.isHidden() and dialog.prompt_btn.isEnabled()
    release.set()
    for _ in range(20):
        app.processEvents()
    assert not owner.config.get('interactive_css_user_presets')  # the late reply is dropped
    dialog.deleteLater()


def QApplication_modal():
    from PySide6.QtWidgets import QApplication
    return QApplication.activeModalWidget()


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


# ---- every direction stays in sync (the quick controls are a shortcut of the settings, never a copy) --------------

def test_dialog_run_after_checkbox_updates_the_quick_switch_at_once(tmp_path):
    import interactive_images_gui as ixg

    owner = _owner()
    widget = _controls(owner)
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    owner._interactive_images_dialog = dialog
    saves = len(owner.saves)
    dialog.auto_cb.setChecked(True)                    # no Save: the quick switch and the config follow now
    assert owner.config['interactive_images_auto_after_translation'] is True
    assert widget.toggle_btn.text().endswith("ON") and len(owner.saves) > saves
    dialog.auto_cb.setChecked(False)
    assert widget.toggle_btn.text().endswith("OFF")
    widget.toggle_btn.click()                          # and back: quick switch -> the open dialog's checkbox
    assert dialog.auto_cb.isChecked()
    dialog._save_all()                                 # Save writes the same value the checkbox shows
    assert owner.config['interactive_images_auto_after_translation'] is True and widget.toggle_btn.text().endswith("ON")
    dialog.deleteLater()


def test_styles_dialog_changes_reach_every_dropdown(monkeypatch):
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    import interactive_css_presets as presets
    import interactive_images_gui as ixg
    import review_dialog
    monkeypatch.setattr(review_dialog, 'confirm_prompt_profile_action', lambda *a, **k: True)

    owner = _owner()
    host = QWidget()
    ixg.add_interactive_styles_rows(owner, QVBoxLayout(host), host)
    first, second = _controls(owner), _controls(owner)
    dialog = ixg.InteractiveStylesDialog(owner, None, force_fallback=True)
    dialog.combo.setCurrentText('Retro Terminal')                       # picking a style in the dialog
    dialog._on_select('Retro Terminal')
    assert owner.interactive_css_preset_combo.currentText() == 'Retro Terminal'
    dialog._duplicate()                                                  # a new user style appears everywhere
    name = dialog.current_name()
    assert name not in presets.BUILTIN_PRESETS
    for combo in (first.combo, second.combo, owner.interactive_css_preset_combo):
        assert combo.findText(name) >= 0
    assert owner.interactive_css_preset_combo.currentText() == name
    owner.config['interactive_css_enabled'] = True
    ixg.notify_quick_controls(owner)
    assert first.combo.currentText() == name == second.combo.currentText()
    dialog._delete()                                                     # deleting the selected style falls back
    assert owner.config['interactive_css_preset'] == presets.DEFAULT_PRESET
    for combo in (first.combo, second.combo, owner.interactive_css_preset_combo):
        assert combo.findText(name) < 0 and combo.currentText() == presets.DEFAULT_PRESET
    dialog.deleteLater()
    host.deleteLater()


def test_quick_new_style_is_listed_in_other_settings_and_the_other_dropdown(monkeypatch):
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    import interactive_images_gui as ixg

    owner = _owner()
    host = QWidget()
    ixg.add_interactive_styles_rows(owner, QVBoxLayout(host), host)
    first, second = _controls(owner), _controls(owner)

    def fake_generate(config, request):
        return '.glx-a { color: red; }', []

    import interactive_images_runner
    monkeypatch.setattr(interactive_images_runner, 'generate_stylesheet', fake_generate)
    monkeypatch.setattr(ixg.QInputDialog, 'getMultiLineText', staticmethod(lambda *a, **k: ('Pirate map', True)))
    import qt_widget_helpers
    # the real signature: work(state, cancelled)
    monkeypatch.setattr(qt_widget_helpers, 'run_with_progress',
                        lambda parent, title, fn, **k: fn({'text': ''}, lambda: False))
    first.choose(ixg.NEW_STYLE_ENTRY)
    name = owner.config['interactive_css_preset']
    assert name in owner.config['interactive_css_user_presets']
    for combo in (first.combo, second.combo, owner.interactive_css_preset_combo):
        assert combo.findText(name) >= 0
    assert second.combo.currentText() == name and owner.interactive_css_enabled_checkbox.isChecked()
    host.deleteLater()


def test_unchecked_other_settings_box_is_none_in_the_dropdown_and_the_preset_is_kept():
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    import interactive_images_gui as ixg

    owner = _owner({'interactive_css_enabled': True, 'interactive_css_preset': 'Classic Book'})
    host = QWidget()
    ixg.add_interactive_styles_rows(owner, QVBoxLayout(host), host)
    widget = _controls(owner)
    assert widget.combo.currentText() == 'Classic Book'
    owner.interactive_css_enabled_checkbox.setChecked(False)
    assert widget.combo.currentText() == 'None' and owner.interactive_css_preset_combo.currentText() == 'Classic Book'
    widget.choose('Retro Terminal')                                      # quick dropdown -> checkbox and combo
    assert owner.interactive_css_enabled_checkbox.isChecked()
    assert owner.interactive_css_preset_combo.currentText() == 'Retro Terminal'
    widget.choose('None')
    assert not owner.interactive_css_enabled_checkbox.isChecked()
    assert owner.interactive_css_preset_combo.currentText() == 'Retro Terminal'
    host.deleteLater()


def test_quick_controls_re_read_a_wholesale_config_change_when_shown_again():
    owner = _owner()
    widget = _controls(owner)
    owner.config = {'interactive_images_auto_after_translation': True,    # a profile import / config reload
                    'interactive_css_enabled': True, 'interactive_css_preset': 'Retro Terminal'}
    assert widget.toggle_btn.text().endswith("OFF")                       # stale until something refreshes it
    import interactive_images_gui as ixg
    ixg.notify_quick_controls(owner)                                      # what the main window does on activation
    assert widget.toggle_btn.text().endswith("ON") and widget.combo.currentText() == 'Retro Terminal'
    owner.config = {}
    widget.show()
    widget.hide()                                                         # showEvent refreshes too
    assert widget.toggle_btn.text().endswith("OFF") and widget.combo.currentText() == 'None'


def test_main_window_refreshes_the_quick_controls_when_it_is_activated():
    source = (SRC / 'translator_gui.py').read_text(encoding='utf-8')
    body = source.split('def changeEvent(self, event):', 1)[1].split('def closeEvent', 1)[0]
    assert 'ActivationChange' in body and 'notify_quick_controls(self)' in body


def test_new_style_from_prompt_runs_for_real_against_a_stub_client(monkeypatch):
    """The real function, the real progress window and generate_stylesheet: only the prompt box and the client are
    stubbed (run_with_progress calls work(state, cancelled); a zero-argument lambda broke it before any request)."""
    import interactive_images_gui as ixg
    import interactive_images_runner as runner

    _app()
    sent = []

    class StubClient:
        def send(self, messages, **kwargs):
            sent.append(messages)
            return "```css\n.glx-callout { color: #ff0000; }\n```"

    monkeypatch.setattr(runner, '_default_client_factory', lambda *a, **k: StubClient())
    monkeypatch.setattr(ixg.QInputDialog, 'getMultiLineText', staticmethod(lambda *a, **k: ("red callouts", True)))
    warnings_shown = []
    monkeypatch.setattr(ixg.QMessageBox, 'warning', staticmethod(lambda *a, **k: warnings_shown.append(a)))
    owner = _owner({'model': 'stub-model'})
    result = ixg.new_style_from_prompt(owner, None)
    assert not warnings_shown, warnings_shown
    assert sent, "no request reached the client"
    assert result is not None
    name, _warnings = result
    assert owner.config['interactive_css_preset'] == name
    assert '#ff0000' in owner.config['interactive_css_user_presets'][name]
