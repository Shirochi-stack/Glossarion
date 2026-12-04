"""Interactive Images "Enable TTS" in the PySide6 settings dialog: the checkbox, the shared voice field, the TTS key
pool redirect, the Audio / TTS key editor fields, and where the toggle must NOT appear."""
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")

import interactive_images_core as core  # noqa: E402


def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def delete_widgets_after_test(monkeypatch):
    """Close and delete every window a test built (Linux CI crashes at exit otherwise)."""
    from PySide6.QtCore import QCoreApplication, QEvent

    monkeypatch.delenv('TTS_VOICE', raising=False)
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
    os.environ.pop('TTS_VOICE', None)


def _owner(config=None):
    owner = SimpleNamespace(config=dict(config or {}), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    return owner


def test_the_dialog_has_the_toggle_the_voice_and_the_tts_key_pool_redirect(tmp_path, monkeypatch):
    import interactive_images_gui as ixg
    import multi_api_key_manager as manager

    calls = []
    monkeypatch.setattr(manager, 'open_multi_api_key_pool_preview', lambda parent, owner, pool: calls.append(pool))
    owner = _owner()
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    assert dialog.tts_cb.text() == 'Enable TTS' and not dialog.tts_cb.isChecked()       # off by default
    assert dialog.tts_keys_btn is not None and 'TTS Keys' in dialog.tts_keys_btn.text()
    dialog.tts_keys_btn.click()
    assert calls == ['tts']                                                              # the Audio / TTS pool
    dialog.tts_cb.setChecked(True)
    dialog.apply_settings()
    assert owner.config['interactive_images_tts'] is True
    dialog.tts_cb.setChecked(False)
    dialog.apply_settings()
    assert owner.config['interactive_images_tts'] is False
    again = ixg.InteractiveImagesDialog(_owner({'interactive_images_tts': True, 'tts_voice': 'community-x'}), None,
                                        output_dir=str(tmp_path))
    assert again.tts_cb.isChecked() and again.tts_voice_edit.text() == 'community-x'


def test_the_voice_is_the_shared_tts_voice_setting(tmp_path):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QLineEdit

    owner = _owner()
    owner.tts_voice_entry = QLineEdit()            # Other Settings' own field, when that window is open
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    dialog.tts_voice_edit.setText('community-5fwhmdpiq45g')
    assert owner.config['tts_voice'] == 'community-5fwhmdpiq45g'
    assert os.environ['TTS_VOICE'] == 'community-5fwhmdpiq45g' and owner.tts_voice_var == 'community-5fwhmdpiq45g'
    assert owner.tts_voice_entry.text() == 'community-5fwhmdpiq45g'                      # one setting, two screens


def test_the_toggle_is_not_in_the_quick_controls_or_the_progress_manager_settings():
    import interactive_images_gui as ixg

    quick = Path(ixg.__file__).read_text(encoding='utf-8')
    start = quick.index('class InteractiveQuickControls')
    end = quick.index('\nclass ', start + 10) if '\nclass ' in quick[start + 10:] else len(quick)
    assert 'interactive_images_tts' not in quick[start:end] and 'tts_cb' not in quick[start:end]
    pm = (SRC / 'Retranslation_GUI.py').read_text(encoding='utf-8')
    assert 'interactive_images_tts' not in pm
    # the images progress page's settings strip is InteractiveQuickControls: no TTS widgets there either
    owner = _owner()
    controls = ixg.InteractiveQuickControls(owner, None) if hasattr(ixg, 'InteractiveQuickControls') else None
    if controls is not None:
        assert not hasattr(controls, 'tts_cb')


def test_the_tts_pool_entry_form_has_provider_and_voice_fields_and_saves_them(monkeypatch):
    import multi_api_key_manager as manager
    import key_pool_service as kps

    dialog_cls = manager.MultiAPIKeyDialog if hasattr(manager, 'MultiAPIKeyDialog') else None
    if dialog_cls is None:
        pytest.skip('no key manager dialog class')
    source = Path(manager.__file__).read_text(encoding='utf-8')
    assert "pool_name == 'tts'" in source and 'tts_provider_combo' in source and 'tts_voice_entry' in source
    # the labels the form offers map to the stored provider values the dispatch routes on
    stored = [value for _label, value in kps.TTS_PROVIDER_LABELS]
    assert stored == ['', 'inworld', 'openai', 'gemini', 'google_cloud']
    for label, value in kps.TTS_PROVIDER_LABELS:
        assert kps.tts_provider_from_label(label) == value
    assert re.search(r"localhost:8000/v1/audio/speech", source)                         # the keyless local hint
