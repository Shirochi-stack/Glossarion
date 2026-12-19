"""The manga panel's download screen (update_manager.MangaPackagesGate, like the Flet and Rust MangaDepsGate) and its
wiring in translator_gui, on a fake runtime_packages backend and a fake manga_models registry.

The screen lists what runtime_packages.manga_needs works out from the manga settings (the "Manga translation"
package and the local models), with the shared words, one bar for the package install and the model downloads,
Cancel, the error / cancelled notes and the restart note. Every dialog is deleted at the end of its test."""
import os
from pathlib import Path
import sys
import threading
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QWidget

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import runtime_packages as rp
import update_manager
from fake_runtime_packages import FOLDER, MANGA_WHEELS, MB, MODELS_ROOT, FakeBackend, FakeModels

MANGA_SIZE = sum(w.size for w in MANGA_WHEELS)


def pump_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert condition(), 'the manga download screen did not finish in time'


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def make_gate(app):
    made = []

    def make(backend, models=None, **kwargs):
        models = FakeModels() if models is None else models
        gate = update_manager.MangaPackagesGate(backend=backend, models=models, **kwargs)
        gate.show()
        made.append(gate)
        pump_until(lambda: gate._job is None and (gate.needs is not None or gate.notice.text()))
        return gate

    yield make
    for gate in made:
        try:
            gate._job = None
            gate.close()
            gate.deleteLater()
        except RuntimeError:
            pass
    app.processEvents()


def item_texts(gate):
    """``[(name, size)]`` of the listed items (their description rows left out)."""
    layout = gate.items_layout
    rows = {}
    for index in range(layout.count()):
        row, column, _rs, _cs = layout.getItemPosition(index)
        rows.setdefault(row, {})[column] = layout.itemAt(index).widget().text()
    return [(cells[0], cells[1]) for _row, cells in sorted(rows.items()) if 1 in cells]


def test_lists_the_package_and_the_models_the_settings_need_with_sizes_and_the_total(make_gate):
    backend = FakeBackend()
    models = FakeModels()
    gate = make_gate(backend, models)
    main = threading.get_ident()
    assert all(thread != main for _name, thread, _args in backend.calls)
    assert item_texts(gate) == [('Manga translation', f'~{rp.format_size(MANGA_SIZE)}'),
                                ('RT-DETR v4-S INT8', '~11 MB'), ('AOT ONNX', '~22 MB')]
    texts = [label.text() for label in gate.findChildren(QLabel)]
    assert rp.get_package('manga').purpose in texts and 'Fast, light inpainting model.' in texts
    assert gate.intro.text() == rp.manga_gate_intro(MANGA_SIZE + 33 * MB)
    assert gate.intro.text().startswith('Your current manga settings run these on this computer.')
    assert gate.hint.text() == rp.MANGA_GATE_HINT and gate.hint.isVisible()
    assert gate.folder_label.text() == f'Packages: {FOLDER} · Models: {MODELS_ROOT}'
    assert gate.download_button.isVisible() and gate.download_button.text().endswith('Download dependencies')
    assert gate.findChildren(QLabel)[0].text() == 'Manga Studio'
    assert any(t.endswith(rp.MANGA_GATE_TITLE) for t in texts)
    assert not gate.options_button.isVisible()  # no Manga Options without a way to open them


def test_installed_items_say_so_and_cloud_settings_need_no_model(make_gate):
    models = FakeModels()
    models.installed.add('rtdetr_v4_s_int8')
    gate = make_gate(FakeBackend(), models)
    assert ('RT-DETR v4-S INT8', 'Installed') in item_texts(gate)
    assert gate.needs.download_bytes == MANGA_SIZE + 22 * MB
    cloud = make_gate(FakeBackend(), FakeModels(), config={'cloud': True})
    assert [name for name, _size in item_texts(cloud)] == ['Manga translation']


def test_manga_options_stay_reachable(make_gate):
    opened = []
    gate = make_gate(FakeBackend(), open_options=opened.append)
    assert gate.options_button.isVisible() and gate.options_button.text() == 'Manga Options'
    QTest.mouseClick(gate.options_button, Qt.LeftButton)
    assert opened == [gate]


def test_download_installs_the_package_then_the_models_and_cancel_then_resume(make_gate):
    backend = FakeBackend()
    models = FakeModels()
    gate = make_gate(backend, models)
    results = []
    gate.installed.connect(results.append)
    models.gate.clear()
    QTest.mouseClick(gate.download_button, Qt.LeftButton)
    pump_until(models.in_download.is_set)
    assert backend.state['manga'] == 'installed'  # the package first
    assert gate.progress.isVisible() and gate.progress.cancel_button.isVisible()
    assert not gate.download_button.isVisible() and not gate.options_button.isEnabled()
    pump_until(lambda: gate.progress.label.text() == 'Downloading RT-DETR v4-S INT8')
    QTest.mouseClick(gate.progress.cancel_button, Qt.LeftButton)
    models.gate.set()
    pump_until(lambda: gate._job is None and gate.notice.text())
    assert gate.notice.text() == rp.MANGA_GATE_STOPPED
    assert gate.notice.text() == 'Download cancelled. Finished files are kept; the download resumes where it stopped.'
    assert not results and gate.isVisible() and gate.download_button.isVisible()
    assert ('Manga translation', 'Installed') in item_texts(gate)  # listed again: what finished is here
    main = threading.get_ident()
    assert all(thread != main for _key, thread in models.downloads)
    QTest.mouseClick(gate.download_button, Qt.LeftButton)
    pump_until(lambda: results)
    assert results[0].live == ['manga'] and not results[0].restart_required  # the package install of this screen
    assert models.installed == {'rtdetr_v4_s_int8', 'aot_onnx'}
    assert gate.result() == QDialog.Accepted and not gate.isVisible()


def test_progress_names_the_item_and_counts_the_whole_download(make_gate):
    backend = FakeBackend(steps=2)
    gate = make_gate(backend, FakeModels())
    seen = []
    original = gate._show_progress

    def spy(report):
        original(report)
        seen.append((gate.progress.label.text(), gate.progress.numbers.text(), gate.progress.bar.value()))

    gate._show_progress = spy
    backend.step_gate.clear()
    gate.download()
    pump_until(backend.in_install.is_set)
    backend.step_gate.set()
    pump_until(lambda: gate._job is None)
    label, numbers, value = seen[0]
    assert label == 'Downloading Manga translation'
    assert numbers.endswith(f' / {rp.format_size(MANGA_SIZE + 33 * MB)} ({value}%)') and 0 < value < 100
    assert {'Downloading RT-DETR v4-S INT8', 'Downloading AOT ONNX'} <= {s[0] for s in seen}


def test_a_failed_package_download_says_finished_files_are_kept(make_gate):
    backend = FakeBackend(steps=1)
    backend.install_error = rp.PackageError(rp.ERR_CHECKSUM.format(filename=MANGA_WHEELS[0].filename))
    gate = make_gate(backend)
    gate.download()
    pump_until(lambda: gate._job is None and gate.notice.text())
    assert gate.notice.text() == (rp.ERR_CHECKSUM.format(filename=MANGA_WHEELS[0].filename)
                                  + ' Finished files are kept; the download resumes where it stopped.')
    assert gate.isVisible() and gate.download_button.isEnabled()


def test_a_failed_model_download_says_why(make_gate):
    models = FakeModels()
    models.fail = 'AOT ONNX: HTTP 503'
    gate = make_gate(FakeBackend(steps=1), models)
    gate.download()
    pump_until(lambda: gate._job is None and gate.notice.text())
    assert gate.notice.text() == 'AOT ONNX: HTTP 503 ' + rp.MANGA_GATE_KEPT
    assert gate.isVisible() and gate.download_button.isVisible()


def test_restart_needed_keeps_the_screen_open_with_the_note(make_gate):
    backend = FakeBackend(steps=1)
    backend.restart = True
    gate = make_gate(backend, False)
    results = []
    gate.installed.connect(results.append)
    gate.download()
    pump_until(lambda: results)
    assert gate.notice.text() == 'Restart Glossarion to finish.'
    assert gate.isVisible() and not gate.download_button.isVisible()


def test_a_failed_check_shows_the_reason(make_gate, monkeypatch):
    backend = FakeBackend()

    def broken():
        raise rp.ManifestError(rp.ERR_NO_MANIFEST)

    backend.statuses = broken
    gate = make_gate(backend)
    assert gate.notice.text() == rp.ERR_NO_MANIFEST


def test_packages_present_but_manga_broken_shows_the_load_error(make_gate):
    gate = make_gate(FakeBackend(states={'manga': 'installed'}), load_error='DLL load failed while importing cv2')
    assert gate.notice.text() == ('The manga packages are here, but manga translation could not load: '
                                  'DLL load failed while importing cv2')
    assert not gate.download_button.isVisible()


# ---- translator_gui: the Manga button opens the screen, a live install opens the panel ---------------------

@pytest.fixture
def gui_module(app, monkeypatch):
    import translator_gui
    backend = FakeBackend(steps=1)
    monkeypatch.setattr(update_manager, '_packages_backend', lambda b=None: backend)
    monkeypatch.setattr(translator_gui, 'MANGA_SUPPORT', False)
    monkeypatch.setattr(translator_gui, 'MangaTranslationTab', None)
    monkeypatch.setattr(translator_gui, 'MANGA_IMPORT_LOADING', False)
    monkeypatch.setattr(translator_gui, 'MANGA_IMPORT_FUTURE', None)
    monkeypatch.setattr(translator_gui, 'MANGA_IMPORT_ERROR', None)
    monkeypatch.setattr(translator_gui, '_MANGA_SCRIPTS_BUNDLED', [True])
    monkeypatch.setitem(sys.modules, 'manga_models', FakeModels())  # the screen's model registry
    return translator_gui, backend


class _Host(QWidget):
    def __init__(self, module):
        super().__init__()
        self.config = {}
        self.base_dir = str(ROOT / 'src')
        self.opened = []
        self.saved = []
        cls = module.TranslatorGUI
        for name in ('open_manga_translator', '_open_manga_packages_gate', '_open_manga_options_from_gate',
                     '_on_runtime_packages_changed', '_on_manga_packages_installed', '_open_manga_when_loaded'):
            setattr(self, name, getattr(cls, name).__get__(self))

    def _open_manga_translator_direct(self):
        self.opened.append(True)

    def _refresh_manga_import_button_state(self):
        pass

    def save_config(self, show_message=False):
        self.saved.append(show_message)


def test_manga_button_opens_the_download_screen_and_the_panel_after_a_live_install(gui_module, monkeypatch, app):
    module, backend = gui_module
    import QA_Scanner_GUI
    monkeypatch.setattr(QA_Scanner_GUI, '_truncation_deps_probe_result', ['sentence-transformers'])
    started = []

    def fake_import():
        started.append(True)
        module._apply_manga_support(object)
        return None

    monkeypatch.setattr(module, '_start_manga_import_background', fake_import)
    host = _Host(module)
    try:
        host.open_manga_translator()
        gate = host._manga_packages_gate
        assert isinstance(gate, update_manager.MangaPackagesGate) and gate.isVisible()
        assert not host.opened
        host.open_manga_translator()  # a second click raises the same screen
        assert host._manga_packages_gate is gate
        pump_until(lambda: gate._job is None and gate.items_layout.count())
        gate.download()
        pump_until(lambda: host.opened)
        assert started == [True] and module.MANGA_SUPPORT
        assert QA_Scanner_GUI._truncation_deps_probe_result is None  # the QA probe runs again
        pump_until(lambda: getattr(host, '_manga_packages_gate', None) is None)
    finally:
        gate = getattr(host, '_manga_packages_gate', None)
        if gate is not None:
            gate.close()
        host.deleteLater()
        app.processEvents()


def test_restart_needed_install_does_not_open_the_panel(gui_module, monkeypatch, app):
    module, backend = gui_module
    backend.restart = True
    monkeypatch.setattr(module, '_start_manga_import_background', lambda: pytest.fail('nothing is live yet'))
    host = _Host(module)
    try:
        host.open_manga_translator()
        gate = host._manga_packages_gate
        pump_until(lambda: gate._job is None and gate.items_layout.count())
        gate.download()
        pump_until(lambda: gate.notice.text() == 'Restart Glossarion to finish.')
        assert not host.opened and gate.isVisible()
    finally:
        gate = getattr(host, '_manga_packages_gate', None)
        if gate is not None:
            gate.close()
        host.deleteLater()
        app.processEvents()


def test_builds_without_the_manga_panel_keep_the_old_message(gui_module, monkeypatch, app):
    module, _backend = gui_module
    monkeypatch.setattr(module, '_MANGA_SCRIPTS_BUNDLED', [False])
    warnings = []
    monkeypatch.setattr(module.QMessageBox, 'warning', lambda *a: warnings.append(a[2]))
    host = _Host(module)
    try:
        host.open_manga_translator()
        assert warnings == ['Manga translation modules not found.']
        assert getattr(host, '_manga_packages_gate', None) is None
    finally:
        host.deleteLater()
        app.processEvents()


def test_manga_options_open_from_the_screen(gui_module, monkeypatch, app):
    module, _backend = gui_module
    import manga_settings_dialog
    made = []

    class FakeSettings:
        def __init__(self, parent, main_gui, config, callback):
            made.append((parent, main_gui, config))
            callback({'x': 1})

    monkeypatch.setattr(manga_settings_dialog, 'MangaSettingsDialog', FakeSettings)
    host = _Host(module)
    try:
        host.open_manga_translator()
        gate = host._manga_packages_gate
        pump_until(lambda: gate._job is None and gate.items_layout.count())
        QTest.mouseClick(gate.options_button, Qt.LeftButton)
        assert made == [(gate, host, host.config)] and host.saved == [False]
    finally:
        gate = getattr(host, '_manga_packages_gate', None)
        if gate is not None:
            gate.close()
        host.deleteLater()
        app.processEvents()
