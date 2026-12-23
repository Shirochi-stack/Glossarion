"""The Update Manager's Packages tab (update_manager.PackagesPanel) on a fake runtime_packages backend.

One row per package with its own Install / Update / Remove (like the Flet and Rust lists), the shared question
before a download (runtime_packages.install_question), the progress bar with Cancel on the row being installed and
the shared notes. Real Qt widgets and event loop; status, the plan and the "downloads" run on worker threads
(asserted). Every dialog and widget is deleted at the end of its test (Linux CI crashes at exit otherwise)."""
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGroupBox, QLabel, QMainWindow, QPushButton, QRadioButton, QTabWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_packages as rp
import update_manager
from fake_runtime_packages import FOLDER, FakeBackend


def pump_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert condition(), 'the Packages tab did not finish in time'


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make_panel(app):
    made = []

    def make(backend):
        panel = update_manager.PackagesPanel(backend=backend)
        panel.resize(900, 700)
        panel.show()  # the first show reads the state
        made.append(panel)
        pump_until(lambda: panel._job is None and panel._rows)
        return panel

    yield make
    for panel in made:
        panel.close()
        panel.deleteLater()
    app.processEvents()


def group_ids(panel, group):
    box = panel.findChild(QGroupBox, f'packages_group_{group}')
    return [] if box is None else [s.id for s in (r.status for r in panel._rows.values()) if s.group == group]


def text_of(panel, name):
    return panel.findChild(QLabel, name).text()


def button(panel, kind, package_id):
    return panel.findChild(QPushButton, f'package_{kind}_{package_id}')


def wait_reloaded(panel, condition):
    pump_until(lambda: panel._job is None and condition())


def test_rows_are_grouped_with_purpose_state_size_and_their_own_buttons(make_panel):
    backend = FakeBackend(states={'pytorch': 'built_in', 'argos': 'installed', 'qa_truncation': 'unavailable'})
    panel = make_panel(backend)
    main = threading.get_ident()
    assert backend.calls and all(thread != main for name, thread, _ in backend.calls if name == 'statuses')
    assert group_ids(panel, 'mandatory') == ['app']
    assert group_ids(panel, 'recommended') == ['manga', 'pytorch', 'gpu']
    assert group_ids(panel, 'optional') == ['huggingface', 'qa_truncation', 'argos', 'local_voice', 'ffmpeg']
    titles = [panel.findChild(QGroupBox, f'packages_group_{g}').title() for g in rp.GROUPS]
    assert titles == ['Mandatory', 'Recommended', 'Optional']
    assert text_of(panel, 'packages_intro') == rp.PACKAGES_INTRO
    # the app itself and what is built in: a state, no button
    assert text_of(panel, 'package_title_app') == 'Glossarion' and text_of(panel, 'package_state_app') == 'Built in'
    assert not panel._rows['app'].buttons and not panel._rows['pytorch'].buttons
    assert text_of(panel, 'package_state_pytorch') == 'Built in'
    # not installed: size and Install
    assert text_of(panel, 'package_state_manga') == rp.STATE_LABELS['missing'] == 'Not installed'
    assert text_of(panel, 'package_size_manga') == rp.format_size(sum(w.size for w in backend._wheels('manga')))
    assert list(panel._rows['manga'].buttons) == ['install'] and button(panel, 'install', 'manga').text() == 'Install'
    # installed: no size, Remove
    assert text_of(panel, 'package_state_argos') == 'Installed' and text_of(panel, 'package_size_argos') == ''
    assert list(panel._rows['argos'].buttons) == ['remove']
    # not available here: the reason, no button
    assert text_of(panel, 'package_state_qa_truncation') == 'Not available here'
    assert text_of(panel, 'package_reason_qa_truncation') == rp.ERR_PLATFORM.format(title='QA truncation check')
    assert not panel._rows['qa_truncation'].buttons
    purposes = [label.text() for label in panel.findChildren(QLabel, 'package_purpose')]
    assert rp.get_package('manga').purpose in purposes
    assert FOLDER in panel.folder_label.text()
    assert panel.loading.isHidden()
    assert not any(isinstance(w, QPushButton) and w.text() == 'Install selected' for w in panel.findChildren(QPushButton))


def test_pytorch_is_one_entry_with_a_cpu_or_gpu_choice_cpu_by_default(make_panel):
    panel = make_panel(FakeBackend(nvidia='NVIDIA GeForce RTX 4070'))
    radio = lambda i: panel.findChild(QRadioButton, f'package_radio_{i}')
    assert text_of(panel, 'package_choice_title_pytorch') == 'PyTorch'
    assert radio('none').text() == 'None'
    assert radio('pytorch').text() == 'PyTorch (CPU)' and radio('gpu').text() == 'PyTorch (GPU)'
    # the card is named on its own line below the choice, but CPU stays chosen
    assert text_of(panel, 'package_gpu_found_pytorch') == 'NVIDIA GeForce RTX 4070 found'
    entry = panel._choice_rows[0]
    found = panel.findChild(QLabel, 'package_gpu_found_pytorch')
    assert found.parentWidget() is entry and found.y() > radio('gpu').y()
    assert radio('pytorch').isChecked() and not radio('gpu').isChecked() and not radio('none').isChecked()
    assert panel._rows['pytorch'].isVisibleTo(panel) and not panel._rows['gpu'].isVisibleTo(panel)
    assert button(panel, 'install', 'pytorch').isVisibleTo(panel)
    # choosing GPU shows its row: its size and Install
    radio('gpu').setChecked(True)
    assert panel._rows['gpu'].isVisibleTo(panel) and not panel._rows['pytorch'].isVisibleTo(panel)
    assert button(panel, 'install', 'gpu').isVisibleTo(panel)
    plain = make_panel(FakeBackend())
    assert plain.findChild(QLabel, 'package_gpu_found_pytorch') is None
    # None with no build here: no row, nothing to install or remove
    plain.findChild(QRadioButton, 'package_radio_none').setChecked(True)
    assert not any(r.isVisibleTo(plain) for r in plain._choice_rows[0].rows.values())
    assert plain._choice_rows[0].none_row is None
    # where there is no GPU build (macOS) the entry is PyTorch (CPU) alone
    mac = make_panel(FakeBackend(states={'gpu': 'unavailable'}))
    assert mac.findChild(QRadioButton, 'package_radio_gpu') is None and 'gpu' not in mac._rows
    assert text_of(mac, 'package_title_pytorch') == 'PyTorch (CPU)'


def test_none_offers_the_remove_of_the_build_that_is_here_and_asks_first(make_panel, monkeypatch):
    backend = FakeBackend(states={'pytorch': 'installed'})
    panel = make_panel(backend)
    radio = lambda i: panel.findChild(QRadioButton, f'package_radio_{i}')
    assert radio('pytorch').isChecked()
    asked = []
    monkeypatch.setattr(panel, '_confirm', lambda title, text, action: asked.append((title, action)) or False)
    radio('none').setChecked(True)
    entry = panel._choice_rows[0]
    assert not any(r.isVisibleTo(panel) for r in entry.rows.values())
    assert entry.none_row.isVisibleTo(panel) and list(entry.none_row.buttons) == ['remove']
    # the radio removes nothing by itself; Remove asks the usual question
    assert not asked and not any(c[0] == 'remove' for c in backend.calls)
    QTest.mouseClick(panel.findChild(QPushButton, 'package_remove_none_pytorch'), Qt.LeftButton)
    assert asked == [(rp.remove_question('pytorch', panel._title)[0], 'Remove')]
    assert not any(c[0] == 'remove' for c in backend.calls)
    # choosing CPU again hides the None row
    radio('pytorch').setChecked(True)
    assert not entry.none_row.isVisibleTo(panel) and entry.rows['pytorch'].isVisibleTo(panel)


def test_the_entry_opens_on_the_build_that_is_here(make_panel):
    panel = make_panel(FakeBackend(states={'gpu': 'installed'}))
    assert panel.findChild(QRadioButton, 'package_radio_gpu').isChecked()
    assert list(panel._rows['gpu'].buttons) == ['remove']
    # PyTorch (CPU) is part of the GPU build: no Install beside it
    assert not panel._rows['pytorch'].buttons


def test_install_asks_with_what_comes_with_it_then_shows_progress_on_its_row(make_panel, monkeypatch):
    backend = FakeBackend()
    panel = make_panel(backend)
    asked, changes = [], []
    monkeypatch.setattr(panel, '_confirm', lambda title, text, action: asked.append((title, text, action)) or True)
    panel.changed.connect(changes.append)
    backend.step_gate.clear()
    QTest.mouseClick(button(panel, 'install', 'huggingface'), Qt.LeftButton)
    pump_until(backend.in_install.is_set)
    plan = FakeBackend().plan_install(['huggingface'])  # the same plan, not on the panel's backend
    assert asked == [(*rp.install_question(plan), 'Install')]
    title, text, _ = asked[0]
    assert title == 'Install Hugging Face models?'
    assert text == (f'Downloads {plan.total_text}. Hugging Face models needs PyTorch (CPU), so that is installed '
                    'too.')
    row = panel._rows['huggingface']
    pump_until(lambda: row.progress.isVisible() and row.progress.cancel_button.isVisible())
    assert not panel._rows['manga'].progress.isVisible()
    assert all(not b.isEnabled() for r in panel._rows.values() for b in r.buttons.values())
    backend.step_gate.set()
    wait_reloaded(panel, lambda: changes and panel._rows['huggingface'].status.state == 'installed')
    assert changes[0].installed == ['pytorch', 'huggingface']
    assert panel.notice.text() == 'PyTorch (CPU), Hugging Face models installed.'
    assert text_of(panel, 'package_state_huggingface') == 'Installed'
    assert list(panel._rows['huggingface'].buttons) == ['remove']
    assert all(b.isEnabled() for r in panel._rows.values() for b in r.buttons.values())
    main = threading.get_ident()
    assert all(thread != main for name, thread, _ in backend.calls)


def test_progress_line_is_the_shared_progress_text(make_panel, monkeypatch):
    backend = FakeBackend(steps=3)
    panel = make_panel(backend)
    monkeypatch.setattr(panel, '_confirm', lambda *a: True)
    seen = []
    original = panel._show_progress
    monkeypatch.setattr(panel, '_show_progress',
                        lambda p: (original(p), seen.append((p.text, panel._rows['manga'].progress.label.text(),
                                                             panel._rows['manga'].progress.bar.value()))))
    backend.step_gate.clear()
    panel.install('manga')
    pump_until(backend.in_install.is_set)
    backend.step_gate.set()
    wait_reloaded(panel, lambda: panel._rows['manga'].status.state == 'installed')
    assert seen and seen[0][0] == seen[0][1] and seen[0][0].startswith('Manga translation: ')
    assert 0 < seen[0][2] < 100


def test_cancel_keeps_the_partial_download_and_says_it_resumes(make_panel, monkeypatch):
    backend = FakeBackend()
    panel = make_panel(backend)
    monkeypatch.setattr(panel, '_confirm', lambda *a: True)
    backend.step_gate.clear()
    panel.install('manga')
    pump_until(backend.in_install.is_set)
    progress = panel._rows['manga'].progress
    pump_until(progress.cancel_button.isEnabled)
    QTest.mouseClick(progress.cancel_button, Qt.LeftButton)
    assert progress.label.text() == 'Cancelling…'
    backend.step_gate.set()
    pump_until(lambda: panel._job is None and panel.notice.text())
    assert panel.notice.text() == rp.ERR_CANCELLED
    assert backend.state['manga'] == 'missing'


def test_declining_the_question_downloads_nothing(make_panel, monkeypatch):
    backend = FakeBackend()
    panel = make_panel(backend)
    monkeypatch.setattr(panel, '_confirm', lambda *a: False)
    panel.install('argos')
    pump_until(lambda: panel._job is None and any(name == 'plan_install' for name, _t, _a in backend.calls))
    QTest.qWait(50)
    assert not any(name == 'install' for name, _t, _a in backend.calls)
    assert button(panel, 'install', 'argos').isEnabled() and not panel._rows['argos'].progress.isVisible()


def test_update_button_for_an_outdated_package(make_panel, monkeypatch):
    backend = FakeBackend(states={'pytorch': 'installed'})
    backend.outdated.add('pytorch')
    panel = make_panel(backend)
    asked = []
    monkeypatch.setattr(panel, '_confirm', lambda title, text, action: asked.append(title) or True)
    assert set(panel._rows['pytorch'].buttons) == {'update', 'remove'}
    assert button(panel, 'update', 'pytorch').text() == 'Update'
    QTest.mouseClick(button(panel, 'update', 'pytorch'), Qt.LeftButton)
    wait_reloaded(panel, lambda: list(panel._rows['pytorch'].buttons) == ['remove'])
    assert asked == ['Install PyTorch (CPU)?']
    assert backend.state['pytorch'] == 'installed' and not backend.outdated


def test_restart_to_finish_when_the_package_is_in_use(make_panel, monkeypatch):
    backend = FakeBackend()
    backend.restart = True
    panel = make_panel(backend)
    monkeypatch.setattr(panel, '_confirm', lambda *a: True)
    panel.install('manga')
    pump_until(lambda: panel._job is None and panel.notice.text())
    assert panel.notice.text() == rp.RESTART_NOTE == 'Restart Glossarion to finish.'


def test_a_row_waiting_for_a_restart_says_so(make_panel):
    backend = FakeBackend(states={'argos': 'installed', 'pytorch': 'installed'})
    backend.pending.add('argos')
    panel = make_panel(backend)
    assert text_of(panel, 'package_reason_argos') == rp.RESTART_NOTE
    assert panel.notice.text() == rp.RESTART_NOTE


def test_errors_are_shown_as_runtime_packages_words_them(make_panel, monkeypatch):
    backend = FakeBackend()
    backend.plan_error = rp.ManifestError(rp.ERR_NO_MANIFEST)
    panel = make_panel(backend)
    panel.install('manga')
    pump_until(lambda: panel._job is None and panel.notice.text())
    assert panel.notice.text() == rp.ERR_NO_MANIFEST


def test_remove_an_installed_package(make_panel, monkeypatch):
    backend = FakeBackend(states={'argos': 'installed', 'pytorch': 'installed'})
    panel = make_panel(backend)
    asked = []
    monkeypatch.setattr(panel, '_confirm', lambda title, text, action: asked.append((title, text, action)) or True)
    QTest.mouseClick(button(panel, 'remove', 'argos'), Qt.LeftButton)
    wait_reloaded(panel, lambda: backend.state['argos'] == 'missing' and panel._rows['argos'].status.state == 'missing')
    assert asked == [('Remove Offline translator?', rp.REMOVE_TEXT, 'Remove')]
    assert panel.notice.text() == 'Offline translator removed.'
    assert list(panel._rows['argos'].buttons) == ['install']


def test_update_manager_opens_on_the_packages_tab_without_release_data(app, tmp_path, monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(update_manager, '_packages_backend', lambda b=None: backend)
    gui = QMainWindow()
    gui.config = {}
    gui.save_config = lambda **kw: None
    changes = []
    gui._on_runtime_packages_changed = changes.append
    gui.setWindowTitle('Glossarion v9.16.0')
    manager = update_manager.UpdateManager(gui, str(tmp_path))
    manager.show_packages()
    dialog = manager._update_dialog
    try:
        tabs = dialog.findChild(QTabWidget)
        assert tabs.tabText(tabs.currentIndex()) == 'Packages'
        panel = manager.packages_panel
        assert tabs.currentWidget() is panel
        pump_until(lambda: panel._job is None and panel._rows)
        result = rp.InstallResult(installed=['manga'], live=['manga'])
        panel.changed.emit(result)
        assert changes == [result]
        assert dialog.findChild(QPushButton, 'update_download_btn') is None  # no release: nothing to update
    finally:
        dialog.close()
        dialog.deleteLater()
        gui.deleteLater()
        app.processEvents()


def test_release_dialog_keeps_its_release_tabs_and_adds_packages_last(app, tmp_path, monkeypatch):
    backend = FakeBackend()
    monkeypatch.setattr(update_manager, '_packages_backend', lambda b=None: backend)
    gui = QMainWindow()
    gui.config = {}
    gui.save_config = lambda **kw: None
    manager = update_manager.UpdateManager(gui, str(tmp_path))
    release = {'tag_name': 'v9.16.0', 'body': 'notes', 'assets': []}
    manager.latest_release, manager.all_releases = release, [release]
    manager.show_update_dialog()
    dialog = manager._update_dialog
    try:
        tabs = dialog.findChild(QTabWidget)
        assert [tabs.tabText(i) for i in range(tabs.count())] == ['v9.16.0 (Latest)', 'Packages']
        assert tabs.currentIndex() == 0
        assert not backend.calls  # the Packages tab reads nothing until it is shown
        tabs.setCurrentIndex(1)
        pump_until(lambda: manager.packages_panel._rows)
    finally:
        dialog.close()
        dialog.deleteLater()
        gui.deleteLater()
        app.processEvents()


def test_a_failed_update_check_still_reaches_the_packages(app, tmp_path, monkeypatch):
    gui = QMainWindow()
    gui.config = {}
    gui.save_config = lambda **kw: None
    manager = update_manager.UpdateManager(gui, str(tmp_path))
    opened = []
    monkeypatch.setattr(manager, 'show_packages', lambda: opened.append(True))

    def press_packages(box):
        button = next(b for b in box.buttons() if b.text() == 'Packages')
        button.click()
        return 0

    monkeypatch.setattr(update_manager.QMessageBox, 'exec', press_packages)

    class Worker:
        silent = False
        result_state = {}

        class _cancel_event:
            @staticmethod
            def is_set():
                return False

    manager.worker = Worker()
    try:
        manager._on_update_error('offline')
        assert opened == [True]
    finally:
        manager.worker = None
        gui.deleteLater()
        app.processEvents()
