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
    assert stored == ['', 'inworld', 'openai', 'gemini', 'google_cloud', 'halgakos_local']
    for label, value in kps.TTS_PROVIDER_LABELS:
        assert kps.tts_provider_from_label(label) == value
    assert re.search(r"localhost:8000/v1/audio/speech", source)                         # the keyless local hint


def _tts_book(tmp_path):
    import json

    import interactive_images_progress_core as ipc

    out = tmp_path / 'tts_book'
    out.mkdir()
    (out / core.INTERACTIVE_FOLDER).mkdir()
    chapters = {}
    for n in (1, 2, 3):
        name = f'response_00{n}_c.html'
        (out / name).write_text(f'<html><body><p>Chapter {n} text.</p></body></html>', encoding='utf-8')
        chapters[str(n)] = {'actual_num': n, 'output_file': name, 'status': 'completed'}
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': chapters}), encoding='utf-8')
    audio = out / core.INTERACTIVE_FOLDER / core.AUDIO_SUBFOLDER
    audio.mkdir()
    (audio / 'Glossarion_ch001.mp3').write_bytes(b'ID3frame')
    ipc.set_tts(core.progress_path(str(out)), 'response_001_c.html',
                {'tts_status': 'tts_completed', 'tts_file': 'audio/Glossarion_ch001.mp3'})
    ipc.set_tts(core.progress_path(str(out)), 'response_002_c.html',
                {'tts_status': 'failed', 'tts_error': 'provider down'})
    return out


def test_the_progress_manager_has_a_separate_tts_tab_with_reset_and_redo(tmp_path, monkeypatch):
    """Review finding: the TTS tab was missing. Rows / stats come from the shared core; Reset TTS Selected and Redo
    use ``reset_tts`` and a narration-only run; the image rows stay in their own tab."""
    import interactive_images_gui as ixg
    import interactive_images_progress_core as ipc

    _app()
    out = _tts_book(tmp_path)
    runs = []
    monkeypatch.setattr(ixg, 'start_run', lambda owner, folder, keys=None, tts_only=False: runs.append((keys, tts_only)) or True)
    import review_dialog
    monkeypatch.setattr(review_dialog, 'confirm_prompt_profile_action', lambda *a, **k: True, raising=False)
    owner = _owner({'interactive_images_tts': False})
    panel = ixg.ImagesFilePanel(owner, None, str(out))
    assert [panel.tabs.tabText(i) for i in range(panel.tabs.count())] == ['🖼 Images', '🔊 TTS']
    assert panel.tabs.widget(0) is panel.list                                    # the image rows keep their tab
    assert [r.status for r in panel._tts_rows] == ['tts_completed', 'failed', 'pending']
    assert panel.tts_list.count() == 3 and 'TTS done' in panel.tts_list.item(0).text()
    assert 'Done: 1' in panel.tts_stats_label.text() and 'Failed: 1' in panel.tts_stats_label.text()
    assert 'Enable TTS' in panel.tts_hint.text()          # points at the setting; the tab has no toggle of its own
    assert 'interactive_images_tts' not in Path(ixg.__file__).read_text(encoding='utf-8').split('class ImagesFilePanel')[1]
    # Generate: the selected rows, else every chapter without narration; a narration-only run
    panel.tts_list.item(2).setSelected(True)
    panel.tts_generate_btn.click()
    assert runs[-1] == (['response_003_c.html'], True)
    # Reset TTS Selected: the record, the audio file and the player are gone
    panel.tts_list.clearSelection()
    panel.tts_list.item(0).setSelected(True)
    panel.tts_reset_btn.click()
    assert not (out / core.INTERACTIVE_FOLDER / core.AUDIO_SUBFOLDER / 'Glossarion_ch001.mp3').exists()
    assert ipc.tts_rows(ipc.open_progress(str(out)))[0].status == 'pending'
    assert panel._tts_rows[0].status == 'pending'
    # Redo: reset, then a narration run for the same chapters
    panel.tts_list.clearSelection()
    panel.tts_list.item(1).setSelected(True)
    panel.tts_redo_btn.click()
    assert runs[-1] == (['response_002_c.html'], True)
    assert panel._tts_rows[1].status == 'pending'
    panel.deleteLater()


def test_the_enable_tts_row_has_model_and_format_bound_to_the_shared_tts_settings(tmp_path, monkeypatch):
    """Review finding: model / format next to the toggle, in the Audio mode's own settings (env TTS_MODEL /
    TTS_AUDIO_FORMAT), saved with the dialog."""
    import interactive_images_gui as ixg

    monkeypatch.delenv('TTS_MODEL', raising=False)
    monkeypatch.delenv('TTS_AUDIO_FORMAT', raising=False)
    owner = _owner({'tts_model': 'inworld-tts-2', 'tts_audio_format': 'wav'})
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    assert dialog.tts_model.text() == 'inworld-tts-2' and dialog.tts_format.currentText() == 'wav'
    dialog.tts_model.setText('inworld-tts-2-flash')
    dialog.tts_format.setCurrentText('mp3')
    assert owner.config['tts_model'] == 'inworld-tts-2-flash' and owner.config['tts_audio_format'] == 'mp3'
    assert os.environ['TTS_MODEL'] == 'inworld-tts-2-flash' and os.environ['TTS_AUDIO_FORMAT'] == 'mp3'
    dialog.tts_model.setText('')
    assert 'TTS_MODEL' not in os.environ
    dialog.tts_model.setText('kokoro')
    dialog.apply_settings()
    assert owner.config['tts_model'] == 'kokoro' and owner.config['tts_audio_format'] == 'mp3'
    os.environ.pop('TTS_MODEL', None)
    os.environ.pop('TTS_AUDIO_FORMAT', None)
