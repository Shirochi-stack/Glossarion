"""Interactive Images and the Stop buttons: a job of the Progress Manager or the Characters page is a running process
of the main window (Run Translation is its Stop, Extract Glossary / QA Scan wait), its own buttons turn into their
Stop while it runs, and every Stop reaches it (its own event, the window's stop latch, the process-wide hard Stop
flags), including a request that a Stop cancelled in flight."""
import os
import sys
import threading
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

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import CONFIG, PROFILE_REPLY, Fleet, _png, book  # noqa: E402,F401
from test_interactive_images_characters_gui import (_app, _editor, _owner, _wait, _wait_run,  # noqa: E402,F401
                                                    delete_widgets_after_test, say_yes)


@pytest.fixture(autouse=True)
def clean_stop_state(monkeypatch):
    """No hard Stop left over from another test, and none left behind."""
    monkeypatch.delenv('TRANSLATION_CANCELLED', raising=False)
    client = sys.modules.get('unified_api_client')
    if client is not None:
        client.set_stop_flag(False)
    yield
    os.environ.pop('TRANSLATION_CANCELLED', None)
    client = sys.modules.get('unified_api_client')
    if client is not None:
        client.set_stop_flag(False)


class _CancellingFleet(Fleet):
    """The first request is cancelled by a Stop while in flight: the Stop is set, then the client raises the way
    UnifiedClient does for a cancelled request."""

    def __init__(self, stop):
        super().__init__()
        self.stop = stop

    def factory(self, kind, model, config, output_dir):
        client = super().factory(kind, model, config, output_dir)
        send = client.send
        fleet = self

        def cancelling_send(messages, temperature=None, max_tokens=None, context=None):
            if not fleet.stop.is_set():
                fleet.stop.set()
                with fleet.lock:
                    fleet.sent.append({'kind': kind, 'context': context, 'messages': messages, 'ratio': None})
                raise RuntimeError("AuthGPT: Translation stopped by user")
            return send(messages, temperature, max_tokens, context)

        client.send = cancelling_send
        return client


# ---- the stop object -------------------------------------------------------------------------------------------

def test_owner_stop_follows_its_event_the_window_latch_and_the_hard_stop_flags(monkeypatch):
    owner = SimpleNamespace(stop_requested=False)
    stop = runner.OwnerStop(owner)
    assert not stop.is_set()
    owner.stop_requested = True                       # Stop Translation (graceful or not)
    assert stop.is_set()
    owner.stop_requested = False
    monkeypatch.setenv('TRANSLATION_CANCELLED', '1')  # an immediate Stop anywhere in the window
    assert stop.is_set() and runner.global_stop_requested()
    monkeypatch.delenv('TRANSLATION_CANCELLED')
    import unified_api_client
    unified_api_client.set_stop_flag(True)
    assert stop.is_set()
    unified_api_client.set_stop_flag(False)
    assert not stop.is_set()
    stop.set()                                        # its own Stop button
    assert stop.is_set() and not runner.OwnerStop(owner).is_set()


# ---- a request a Stop cancelled is the stop, not a failure ---------------------------------------------------------

def test_a_reference_request_cancelled_by_stop_ends_the_step_without_a_failure(book):
    stop = threading.Event()
    fleet, logs = _CancellingFleet(stop), []
    result = runner.build_character_references(dict(CONFIG), str(book), client_factory=fleet.factory,
                                               log=logs.append, stop_event=stop)
    assert result.stopped and result.failed == 0 and not result.errors
    assert len(fleet.sent) == 1                                          # nothing after the cancelled request
    assert not any('failed:' in line for line in logs)                   # no "profile of Mira failed: ..."


def test_a_chapter_request_cancelled_by_stop_leaves_the_chapter_pending(book):
    stop = threading.Event()
    fleet = _CancellingFleet(stop)
    config = dict(CONFIG, interactive_images_reference_auto=False)       # straight to the planner request
    result = runner.run_interactive_images(config, str(book), client_factory=fleet.factory, log=lambda *_a: None,
                                           stop_event=stop)
    assert result.stopped and result.failed == 0 and len(fleet.sent) == 1
    chapters = ipc.read_progress_file(core.progress_path(str(book)))['chapters']
    assert [entry['status'] for entry in chapters.values()] == ['pending']
    assert [entry.get('error') for entry in chapters.values()] == ['stopped']


# ---- one job at a time, and none while the window runs something else ----------------------------------------------

def test_no_job_starts_while_the_window_runs_another_process(book, monkeypatch):
    import interactive_images_gui as ixg

    calls = []
    monkeypatch.setattr(runner, 'build_character_references', lambda *a, **k: calls.append(1))
    monkeypatch.setattr(runner, 'run_interactive_images', lambda *a, **k: calls.append(1))
    owner, editor = _editor(book)
    owner._is_any_process_running = lambda: True      # a translation, a glossary extraction, a QA scan...
    assert ixg.start_run(owner, str(book)) is False
    assert ixg.start_references(owner, str(book), ('profile',)) is False
    assert editor.generate_missing() is False and 'Another job is running' in editor.status.text()
    assert not calls and ixg.current_run(owner) is None
    editor._sync_idle()
    assert not editor.generate_all_btn.isEnabled() and not editor._cards['Mira'].profile_btn.isEnabled()
    owner._is_any_process_running = lambda: False
    editor._sync_idle()
    assert editor.generate_all_btn.isEnabled() and editor._cards['Mira'].profile_btn.isEnabled()


# ---- the Progress Manager: the button that started the job is its Stop ---------------------------------------------

@pytest.mark.usefixtures('say_yes')
def test_build_pending_is_the_stop_while_it_builds(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    gate, seen = threading.Event(), {}

    def fake_run(config, output_dir, keys=None, *, stop_event=None, **kwargs):
        seen['stop'] = stop_event
        gate.wait(10)
        return runner.RunResult(stopped=stop_event.is_set())

    monkeypatch.setattr(runner, 'run_interactive_images', fake_run)
    owner = _owner(book)
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    panel.build_btn.click()
    run = ixg.current_run(owner)
    assert run is not None and run['kind'] == 'build'
    assert panel.build_btn.text() == '⏹ Stop building' and panel.build_btn.isEnabled()
    assert not panel.references_split.isEnabled()
    panel.build_btn.click()
    assert run['stop'].is_set() and panel.build_btn.text() == 'Stopping…'
    gate.set()
    _wait_run(owner)
    assert panel.build_btn.text() == '▶ Build pending' and panel.build_btn.isEnabled()
    assert panel.references_split.isEnabled()
    assert not runner.global_stop_requested()          # the Stop's hard flags are cleared when the job ends
    panel.deleteLater()


# ---- the main window: its run buttons follow the job and its Stop reaches it ---------------------------------------

def _window_owner(book):
    """The parts of the main window the jobs use: Stop Translation (it latches ``stop_requested``), the run buttons
    refresh and the idle stop reset."""
    owner = _owner(book)
    owner.stop_requested = False
    owner.button_updates = []
    owner.resets = []
    owner.stop_translation = lambda: setattr(owner, 'stop_requested', True)
    owner.update_run_button = lambda: owner.button_updates.append(ixg_busy(owner))
    owner._reset_stop_flags_if_idle = lambda: (owner.resets.append(1), setattr(owner, 'stop_requested', False))
    return owner


def ixg_busy(owner):
    import interactive_images_gui as ixg
    return ixg.busy(owner)


@pytest.mark.usefixtures('say_yes')
def test_a_job_drives_the_window_run_buttons_and_stop_translation_stops_it(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    gate, started = threading.Event(), threading.Event()

    def fake(config, output_dir, names=None, *, stop_event=None, **kwargs):
        started.set()
        while not stop_event.is_set() and not gate.is_set():
            gate.wait(0.02)
        return runner.ReferenceBuildResult(stopped=stop_event.is_set())

    monkeypatch.setattr(runner, 'build_character_references', fake)
    owner = _window_owner(book)
    owner.stop_requested = True                        # left from an earlier Stop: cleared when the job starts
    panel = ixg.ImagesFilePanel(owner, None, str(book))
    panel.references_split.main.click()
    assert started.wait(10) and owner.stop_requested is False
    assert owner.button_updates and owner.button_updates[-1] is True      # Run Translation shows Stop Translation
    panel.references_split.main.click()                # ⏹ Stop generating = the window's Stop
    assert owner.stop_requested is True
    _wait_run(owner)
    assert owner.button_updates[-1] is False and owner.resets           # back to Run Translation, Stop cleared
    assert owner.stop_requested is False
    panel.deleteLater()


def _characters_thread_alive():
    return any(t.name == 'interactive-images-characters' and t.is_alive() for t in threading.enumerate())


def test_closing_the_characters_window_mid_job_keeps_it_running_in_the_background(book, monkeypatch):
    """Owner 2026-12-19: "regenerate art is bugged, it did not replace the current art". The settings window was
    closed while Regenerate art ran: closing set the job's stop, which cancelled the image request in flight, so the
    new picture was thrown away. Now the job keeps running; a reopened window waits for it, the book's open views
    show the new pictures when it ends, and Stop Translation is given back (owner 2026-12-18)."""
    import interactive_images_gui as ixg
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QVBoxLayout

    _app()
    started, release = threading.Event(), threading.Event()
    seen_stop = []

    def fake(config, output_dir, names=None, *, stop_event=None, **kwargs):
        started.set()
        release.wait(10)
        seen_stop.append(stop_event.is_set())
        return runner.ReferenceBuildResult(images=1)

    monkeypatch.setattr(runner, 'build_character_references', fake)
    changed = []
    real_changed = ixg.pictures_changed
    monkeypatch.setattr(ixg, 'pictures_changed', lambda owner, output_dir, source=None: (
        changed.append((output_dir, source)), real_changed(owner, output_dir, source)))
    owner = _window_owner(book)

    def make():   # the settings window: the Characters page inside a window that is deleted when it closes
        window = QDialog()
        window.references = ixg.ReferencesEditor(owner, output_dir=str(book), parent=window)
        QVBoxLayout(window).addWidget(window.references)
        return window

    def delete_closed():
        for _ in range(3):
            QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
            _app().processEvents()

    window = ixg.toggle_window(owner, '_interactive_images_dialog', make)
    window.references._cards['Mira'].art_btn.click()
    assert started.wait(10) and ixg.busy(owner) and owner.button_updates[-1] is True   # Stop Translation
    window.close()
    delete_closed()
    assert owner._interactive_images_dialog is None
    QTest.qWait(50)
    assert _characters_thread_alive() and ixg.busy(owner), "closing the window stopped the job"
    assert not owner._interactive_images_characters_job['stop'].is_set()
    assert any('keeps running in the background' in str(line) for line in owner.logs)

    # a reopened window waits for it: its buttons are off and it starts nothing
    again = ixg.toggle_window(owner, '_interactive_images_dialog', make)
    editor = again.references
    assert editor._others_running()
    assert not editor._cards['Mira'].art_btn.isEnabled()
    assert editor._start(['Mira'], True, ('art',)) is False

    release.set()
    waited = 0
    while _characters_thread_alive() and waited < 10000:
        QTest.qWait(20)
        waited += 20
    QTest.qWait(100)
    assert not _characters_thread_alive() and not ixg.busy(owner)
    assert seen_stop == [False]                                          # never stopped, so its picture was kept
    assert owner.button_updates[-1] is False, "Stop Translation stayed red after the job ended"
    assert owner.stop_requested is False
    assert (str(book), None) in changed                                 # the open views show the new picture
    assert editor._cards['Mira'].art_btn.isEnabled()                    # the reopened window is free again
    again.close()
    delete_closed()


def test_stop_translation_reaches_a_characters_job_whose_window_is_gone(book, monkeypatch):
    import interactive_images_gui as ixg

    _app()
    gate = threading.Event()
    owner = _window_owner(book)
    stop = runner.OwnerStop(owner)
    thread = threading.Thread(target=gate.wait, args=(5,), name='interactive-images-characters')
    owner._interactive_images_characters_job = {'thread': thread, 'stop': stop, 'done': False, 'editor': None}
    thread.start()
    try:
        assert ixg.busy(owner) and ixg.stop_jobs(owner) and stop.is_set()
    finally:
        gate.set()
        thread.join()
    assert not ixg.busy(owner)


def test_the_window_counts_a_job_as_running_and_keeps_its_stop_latched(book, monkeypatch):
    import interactive_images_gui as ixg
    import translator_gui

    _app()
    hold = threading.Event()
    owner = SimpleNamespace(translation_thread=None, translation_future=None, stop_requested=True,
                            graceful_stop_active=False, _reset_stop_flags_if_idle=lambda: None)
    assert not translator_gui._interactive_images_busy(owner)
    owner._interactive_images_run = {'thread': threading.Thread(target=hold.wait, args=(5,)),
                                     'stop': threading.Event(), 'output_dir': str(book)}
    owner._interactive_images_run['thread'].start()
    try:
        assert translator_gui._interactive_images_busy(owner) and ixg.busy(owner)
        later = []
        monkeypatch.setattr(translator_gui.QTimer, 'singleShot', lambda ms, fn: later.append(fn))
        translator_gui.TranslatorGUI._reset_stop_flags_if_idle(owner)
        assert owner.stop_requested is True and later         # still running: checked again later
    finally:
        hold.set()
        owner._interactive_images_run['thread'].join()
    translator_gui.TranslatorGUI._reset_stop_flags_if_idle(owner)
    assert owner.stop_requested is False
