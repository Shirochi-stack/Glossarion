import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope='module')
def gui_methods():
    tree = ast.parse((Path(__file__).parents[1] / 'src/translator_gui.py').read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TranslatorGUI')
    names = {'_refresh_auth_account_arrows', '_get_authgpt_account_id', '_authgpt_pool_route_requested', '_authgem_vertex_control_model', '_get_authgem_account_id', '_update_authgem_login_status', '_on_auth_acct_combo_changed', '_reserve_auth_account_slot'}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'_AUTHGROK_ADD_ACCOUNT_SENTINEL': 'new'}
    exec(compile(ast.Module(body=methods, type_ignores=[]), '<gui methods>', 'exec'), ns)
    return ns


@pytest.mark.parametrize('model,visible,slot', [
    ('authgpt/m', False, 0), ('authgpt0/m', True, 3),
    ('authgpt0', True, 3), ('authgpt1/m', False, 1),
    ('authgpt3/m', False, 3), ('authgrok0/m', False, 0),
])
def test_authgpt_only_pool_shows_selector(gui_methods, monkeypatch, tmp_path, model, visible, slot):
    import authgpt_auth
    monkeypatch.setattr(authgpt_auth, '_DEFAULT_TOKEN_DIR', str(tmp_path))
    class Combo:
        def __init__(self): self.items = []; self.visible = False
        def blockSignals(self, value): pass
        def clear(self): self.items.clear()
        def addItem(self, text, data): self.items.append((text, data))
        def setCurrentIndex(self, index): self.index = index
        def show(self): self.visible = True
        def hide(self): self.visible = False
    combo = Combo()
    gui = SimpleNamespace(
        model_var=model, config={}, authgpt_acct_combo=combo,
        authgpt_login_btn=SimpleNamespace(isVisible=lambda: False),
        _auth_account_ids={'authgpt': [0, 3]}, _auth_account_idx={'authgpt': 1},
        _collect_auth_account_ids_from_pools=lambda: {'authgpt': {0, 3}, 'authgrok': set(), 'authcd': set(), 'authgem': set()},
        _authgrok_pool_route_requested=lambda model: False,
        _authgem_vertex_control_model=lambda: '',
    )
    gui._authgpt_pool_route_requested = lambda model: gui_methods['_authgpt_pool_route_requested'](gui, model)
    assert gui_methods['_get_authgpt_account_id'](gui) == slot
    gui_methods['_refresh_auth_account_arrows'](gui)
    assert combo.visible == visible
    if visible:
        assert combo.items == [('#0', 0), ('#3', 3), ('+ N', '__authgpt_add_account__')]


def test_manager_hint_and_saved_pool_reveal_authgpt_controls(gui_methods):
    gui = SimpleNamespace(model_var='other/model', config={},
                          _multi_key_manager_authgpt_pool_hint=True,
                          _iter_enabled_key_pool_models=lambda: iter([]))
    requested = gui_methods['_authgpt_pool_route_requested']
    assert requested(gui)
    gui._multi_key_manager_authgpt_pool_hint = False
    assert not requested(gui)
    gui._iter_enabled_key_pool_models = lambda: iter([('glossary_keys', 'use_glossary_keys', 'authgpt0/model')])
    assert requested(gui)


@pytest.mark.parametrize('route,visible,slot', [
    ('authgem-vertex', False, 0), ('authgem-vertex/model', False, 0),
    ('authgem-vertex0/', True, 3), ('authgem-vertex0', True, 3),
    ('authgem-vertex1/model', False, 1), ('authgem-vertex3/model', False, 3),
])
@pytest.mark.parametrize('in_manager', [False, True])
def test_vertex_only_zero_shows_account_selector(gui_methods, monkeypatch, tmp_path, route, visible, slot, in_manager):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    class Combo:
        def blockSignals(self, value): pass
        def clear(self): pass
        def addItem(self, text, data): pass
        def setCurrentIndex(self, index): pass
        def show(self): self.visible = True
        def hide(self): self.visible = False
    combo = Combo()
    gui = SimpleNamespace(
        model_var='other/model' if in_manager else route, config={},
        _multi_key_manager_authgem_vertex_model_hint=route if in_manager else '',
        _iter_enabled_key_pool_models=lambda: iter([]),
        authgem_acct_combo=combo, authgem_login_btn=SimpleNamespace(isVisible=lambda: False),
        _auth_account_ids={'authgem': [0, 3]}, _auth_account_idx={'authgem': 1},
        _collect_auth_account_ids_from_pools=lambda: {'authgem': {0, 3}, 'authgrok': set(), 'authcd': set(), 'authgpt': set()},
        _authgrok_pool_route_requested=lambda model: False,
        _authgpt_pool_route_requested=lambda model: False,
    )
    gui._authgem_vertex_control_model = lambda: gui_methods['_authgem_vertex_control_model'](gui)
    assert gui_methods['_get_authgem_account_id'](gui) == slot
    gui_methods['_refresh_auth_account_arrows'](gui)
    assert combo.visible == visible


@pytest.mark.parametrize('in_manager', [False, True])
@pytest.mark.parametrize('state,prefix,ending', [(None, '⏳', ''), (True, '✅', ''), (False, '🔐', ' Login')])
def test_gemini_numbered_label_during_and_after_account_load(gui_methods, in_manager, state, prefix, ending):
    class Button:
        def setText(self, text): self.text = text
        def setToolTip(self, text): pass
        def setStyleSheet(self, style): pass
    button = Button()
    gui = SimpleNamespace(
        model_var='other/model' if in_manager else 'authgem-vertex1/model', config={},
        _multi_key_manager_authgem_vertex_model_hint='authgem-vertex1/' if in_manager else '',
        _iter_enabled_key_pool_models=lambda: iter([]),
        authgem_login_btn=button,
        _auth_status_snapshot=lambda provider: None if state is None else SimpleNamespace(has_tokens=state, account_info={}),
    )
    gui._authgem_vertex_control_model = lambda: gui_methods['_authgem_vertex_control_model'](gui)
    gui._get_authgem_account_id = lambda: gui_methods['_get_authgem_account_id'](gui)
    gui_methods['_update_authgem_login_status'](gui)
    assert button.text == prefix + ' Gemini #1' + ending


def test_vertex_add_account_keeps_slot_and_opens_login(gui_methods, monkeypatch, tmp_path):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    token_dir = tmp_path / '.glossarion'
    token_dir.mkdir()
    (token_dir / 'authgem_tokens_4.json').write_text('{}')
    class Combo:
        def __init__(self): self.items = []
        def blockSignals(self, value): pass
        def clear(self): self.items.clear()
        def addItem(self, text, data): self.items.append((text, data))
        def setCurrentIndex(self, index): self.index = index
        def itemData(self, index): return self.items[index][1]
        def show(self): pass
        def hide(self): pass
    combo = Combo()
    logged_in = []
    gui = SimpleNamespace(
        model_var='authgem-vertex0/model', config={}, authgem_acct_combo=combo,
        authgem_login_btn=SimpleNamespace(isVisible=lambda: False),
        _authgem_vertex_control_model=lambda: 'authgem-vertex0/model',
        _authgrok_pool_route_requested=lambda model: False,
        _authgpt_pool_route_requested=lambda model: False,
        _collect_auth_account_ids_from_pools=lambda: {p: set() for p in ('authgpt', 'authgrok', 'authgem', 'authcd')},
    )
    gui._refresh_auth_account_arrows = lambda: gui_methods['_refresh_auth_account_arrows'](gui)
    gui._reserve_auth_account_slot = lambda *args: gui_methods['_reserve_auth_account_slot'](gui, *args)
    gui._authgem_login_clicked = lambda: logged_in.append(gui_methods['_get_authgem_account_id'](gui))
    monkeypatch.setitem(gui_methods, 'QTimer', SimpleNamespace(singleShot=lambda delay, callback: callback()))
    gui._refresh_auth_account_arrows()
    assert combo.items == [('#0', 0), ('#4', 4), ('+ N', '__authgem_add_account__')]
    for expected in (5, 6):
        gui_methods['_on_auth_acct_combo_changed'](gui, 'authgem', len(combo.items) - 1)
        assert combo.itemData(combo.index) == expected
        assert logged_in[-1] == expected
        gui._refresh_auth_account_arrows()
        assert combo.itemData(combo.index) == expected
        assert gui.model_var == 'authgem-vertex0/model'
    assert gui._authgem_pending_account_ids == {5, 6}


# Shared local Ollama settings and model-field controls.
@pytest.fixture(scope="module")
def ollama_qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _ollama_test_translator():
    from PySide6.QtWidgets import QWidget

    class Translator(QWidget):
        def __init__(self):
            super().__init__()
            self.config = {}
            self.saved = 0

        def save_config(self, show_message=True):
            self.saved += 1
            return True

    return Translator()


def test_ollamapull_model_name_and_defaults():
    from ollama_settings_dialog import (
        _reported_parameter_defaults, normalize_ollama_settings,
        is_ollamapull_route, ollamapull_model_name,
    )

    assert is_ollamapull_route("ollamapull")
    assert is_ollamapull_route("ollamapull/")
    assert is_ollamapull_route("OLLAMAPULL/llama3.2")
    assert not is_ollamapull_route("ollama/llama3.2")
    assert ollamapull_model_name("ollamapull/llama3.2:latest") == "llama3.2:latest"
    assert ollamapull_model_name("OLLAMAPULL/custom/model") == "custom/model"
    assert ollamapull_model_name("ollama/llama3.2") == ""
    assert normalize_ollama_settings(None) == {"auto_update": True, "models": {}}
    assert _reported_parameter_defaults({
        "parameters": 'num_ctx 8192\nPARAMETER temperature 0.4\nstop "<end>"',
    }) == {"num_ctx": "8192", "temperature": "0.4", "stop": '"<end>"'}


def test_ollamapull_settings_persist_native_options(ollama_qapp, monkeypatch):
    from ollama_settings_dialog import OllamaSettingsDialog

    monkeypatch.setattr(OllamaSettingsDialog, "refresh_status", lambda self: None)
    translator = _ollama_test_translator()
    translator.config["ollama_settings"] = {
        "models": {"other-model": {"options": {"seed": 4}}},
        "future_key": "keep",
    }
    dialog = OllamaSettingsDialog(translator, "ollamapull/llama3.2")
    # Named options are _OptionEditor rows ("Model default" box + slider, or a
    # mode combo + spin box) and the advanced fields are editable combo boxes.
    num_ctx = dialog.option_fields["num_ctx"][0]
    num_ctx.default.setChecked(False)
    num_ctx.slider.setValue(8192)
    draft = dialog.option_fields["draft_num_predict"][0]
    draft.mode.setCurrentIndex(2)  # "On (MTP if supported)"
    draft.control.setValue(4)
    dialog.extra_options_edit.setPlainText('{"future_option": 123}')
    dialog.extra_request_edit.setPlainText('{"logprobs": true}')
    dialog.think_field.setCurrentText("high")
    dialog.keep_alive_field.setCurrentText("10m")
    dialog.format_field.setCurrentText("json")
    dialog.auto_update_checkbox.setChecked(False)
    dialog.save_settings()

    saved = translator.config["ollama_settings"]
    assert saved["auto_update"] is False
    assert saved["future_key"] == "keep"
    assert saved["models"]["other-model"]["options"] == {"seed": 4}
    selected = saved["models"]["llama3.2"]
    assert selected["options"] == {
        "future_option": 123, "num_ctx": 8192, "draft_num_predict": 4,
    }
    assert selected["request"] == {"logprobs": True}
    assert selected["think"] == "high"
    assert selected["keep_alive"] == "10m"
    assert selected["format"] == "json"
    assert translator.saved == 1
    assert json.loads(os.environ["OLLAMA_SETTINGS_JSON"]) == saved


def test_ollama_script_ban_switches_sync_with_other_settings(ollama_qapp, monkeypatch):
    from PySide6.QtWidgets import QCheckBox
    from ollama_settings_dialog import OllamaSettingsDialog

    monkeypatch.setattr(OllamaSettingsDialog, "refresh_status", lambda self: None)
    monkeypatch.setenv("OLLAMA_SETTINGS_JSON", "{}")
    monkeypatch.setenv("BLOCK_OTHER_SCRIPTS", "0")
    monkeypatch.setenv("SCRIPT_BAN_ALLOW_KAOMOJI", "1")
    monkeypatch.setenv("SCRIPT_BAN_WHITELIST_SOURCE", "0")
    translator = _ollama_test_translator()
    # what Other Settings holds: its variables and open checkboxes
    translator.block_other_scripts_var = False
    translator.script_ban_allow_kaomoji_var = True
    translator.block_other_scripts_checkbox = QCheckBox()
    translator.script_ban_allow_kaomoji_checkbox = QCheckBox()
    translator.script_ban_allow_kaomoji_checkbox.setChecked(True)

    dialog = OllamaSettingsDialog(translator, "ollamapull/llama3.2")
    assert not dialog.block_other_scripts_checkbox.isChecked()
    assert dialog.script_ban_allow_kaomoji_checkbox.isChecked()
    dialog.block_other_scripts_checkbox.setChecked(True)
    dialog.script_ban_allow_kaomoji_checkbox.setChecked(False)
    dialog.save_settings()

    assert translator.config["block_other_scripts"] is True
    assert translator.config["script_ban_allow_kaomoji"] is False
    assert translator.block_other_scripts_var is True and translator.script_ban_allow_kaomoji_var is False
    assert translator.block_other_scripts_checkbox.isChecked()
    assert not translator.script_ban_allow_kaomoji_checkbox.isChecked()
    assert os.environ["BLOCK_OTHER_SCRIPTS"] == "1" and os.environ["SCRIPT_BAN_ALLOW_KAOMOJI"] == "0"
    assert translator.config["script_ban_whitelist_source"] is False  # the third switch saves the same way
    # the next opening shows the setting, from the variable or (before Other Settings exists) the config
    translator.block_other_scripts_var = False
    assert not OllamaSettingsDialog(translator, "ollamapull/llama3.2").block_other_scripts_checkbox.isChecked()
    del translator.block_other_scripts_var
    assert OllamaSettingsDialog(translator, "ollamapull/llama3.2").block_other_scripts_checkbox.isChecked()


def test_ollamapull_advanced_fields_validate_input(ollama_qapp, monkeypatch):
    from ollama_settings_dialog import OllamaSettingsDialog

    monkeypatch.setattr(OllamaSettingsDialog, "refresh_status", lambda self: None)
    dialog = OllamaSettingsDialog(_ollama_test_translator(), "ollamapull/test")
    dialog.extra_options_edit.setPlainText("[]")
    with pytest.raises(ValueError, match="JSON object"):
        dialog._collect_model_settings()
    dialog.extra_options_edit.setPlainText("{}")
    dialog.extra_request_edit.setPlainText('{"model": "other"}')
    with pytest.raises(ValueError, match="cannot override"):
        dialog._collect_model_settings()
    dialog.extra_request_edit.setPlainText("{}")
    dialog.extra_options_edit.setPlainText('{"num_ctx": 0}')
    with pytest.raises(ValueError, match="duplicate a named field: num_ctx"):
        dialog._collect_model_settings()
    dialog.extra_options_edit.setPlainText("{}")
    # The context slider cannot reach zero, so num_ctx 0 is never collected.
    num_ctx = dialog.option_fields["num_ctx"][0]
    num_ctx.default.setChecked(False)
    num_ctx.slider.setValue(0)
    assert num_ctx.slider.minimum() == 1
    assert dialog._collect_model_settings()["options"]["num_ctx"] == 1
    stop = dialog.option_fields["stop"][0]
    stop.default.setChecked(False)
    stop.control.setText('"<end>"')
    with pytest.raises(ValueError, match="stop: enter a JSON array of strings"):
        dialog._collect_model_settings()


def test_bare_ollamapull_route_opens_global_settings(ollama_qapp, monkeypatch):
    from ollama_settings_dialog import OllamaSettingsDialog

    monkeypatch.setattr(OllamaSettingsDialog, "refresh_status", lambda self: None)
    translator = _ollama_test_translator()
    dialog = OllamaSettingsDialog(translator, "ollamapull/")
    assert dialog.model_name == ""
    assert not dialog.tabs.isTabEnabled(0)
    dialog.auto_update_checkbox.setChecked(False)
    dialog.save_settings()
    assert translator.config["ollama_settings"]["auto_update"] is False
    assert translator.config["ollama_settings"]["models"] == {}


def test_ollama_auto_update_checkbox_shows_styled_checkmark(ollama_qapp, monkeypatch):
    from PySide6.QtWidgets import QLabel
    from ollama_settings_dialog import OllamaSettingsDialog

    monkeypatch.setattr(OllamaSettingsDialog, "refresh_status", lambda self: None)
    dialog = OllamaSettingsDialog(_ollama_test_translator(), "ollamapull/")
    dialog.show()
    ollama_qapp.processEvents()

    checkbox = dialog.auto_update_checkbox
    checkmark = next(label for label in checkbox.findChildren(QLabel) if label.text() == "✓")
    assert checkbox.isChecked()
    assert checkmark.isVisible()
    assert "QCheckBox::indicator:checked" in checkbox.styleSheet()

    checkbox.setChecked(False)
    ollama_qapp.processEvents()
    assert not checkmark.isVisible()
    checkbox.setChecked(True)
    ollama_qapp.processEvents()
    assert checkmark.isVisible()
    dialog.close()


def test_ollama_status_separates_downloaded_and_loaded(ollama_qapp, monkeypatch):
    from ollama_settings_dialog import OllamaSettingsDialog

    monkeypatch.setattr(OllamaSettingsDialog, "refresh_status", lambda self: None)
    dialog = OllamaSettingsDialog(_ollama_test_translator(), "ollamapull/qwen3")
    status = {"installed": True, "server_running": True,
              "model_installed": True, "model_loaded": False}
    dialog._on_job_finished((1, "status", {"status": status}, None))
    assert dialog.status_labels["model_installed"].text() == "Downloaded"
    assert dialog.status_labels["model_loaded"].text() == "Not loaded"

    status["model_loaded"] = True
    dialog._on_job_finished((2, "status", {"status": status}, None))
    assert dialog.status_labels["model_loaded"].text() == "Loaded"
    assert "does not show whether" in dialog.status_labels["model_loaded"].toolTip()
    dialog.close()


def test_multi_key_ollamapull_button_follows_model_field(ollama_qapp, monkeypatch):
    from PySide6.QtWidgets import QComboBox, QDialog, QPushButton
    from multi_api_key_manager import MultiAPIKeyDialog
    from ollama_settings_dialog import OllamaRouteButtonController

    monkeypatch.setattr(OllamaRouteButtonController, "_check_installation_passively", lambda self: None)

    manager = QDialog()
    manager.translator_gui = _ollama_test_translator()
    combo = QComboBox()
    combo.setEditable(True)
    container = MultiAPIKeyDialog._wrap_model_with_ollama_settings(manager, combo)
    button = combo._ollama_settings_button
    assert container.layout().itemAt(0).widget() is combo
    assert isinstance(button, QPushButton)
    assert button.isHidden()
    combo.setCurrentText("ollamapull")
    assert not button.isHidden()
    assert button.text() == "🦙 Load Ollama"
    combo.setCurrentText("ollamapull/")
    assert not button.isHidden()
    combo.setCurrentText("ollamapull/qwen3")
    assert not button.isHidden()
    combo.setCurrentText("ollama/llama3.2")
    assert button.isHidden()
    combo.setCurrentText("lmstudio/model-id")
    assert button.isHidden()
    combo.setCurrentText("openai/gpt-4.1")
    assert button.isHidden()


def test_main_ollamapull_button_follows_model_field(ollama_qapp):
    from PySide6.QtWidgets import QComboBox, QPushButton
    from translator_gui import TranslatorGUI

    fake = type("ModelView", (), {})()
    fake.ollama_settings_btn = QPushButton("Ollama Settings")
    fake.model_combo = QComboBox()
    fake.model_combo.setEditable(True)
    TranslatorGUI._update_ollama_settings_button(fake, "ollamapull")
    assert not fake.ollama_settings_btn.isHidden()
    TranslatorGUI._update_ollama_settings_button(fake, "ollamapull/")
    assert not fake.ollama_settings_btn.isHidden()
    TranslatorGUI._update_ollama_settings_button(fake, "ollamapull/gemma3")
    assert not fake.ollama_settings_btn.isHidden()
    TranslatorGUI._update_ollama_settings_button(fake, "ollama/llama3.2")
    assert fake.ollama_settings_btn.isHidden()
    TranslatorGUI._update_ollama_settings_button(fake, "lmstudio/model-id")
    assert fake.ollama_settings_btn.isHidden()
    TranslatorGUI._update_ollama_settings_button(fake, "authgpt/gpt-6-luna")
    assert fake.ollama_settings_btn.isHidden()


@pytest.mark.parametrize("model,provider", [
    ("ollama/llama3.2", "ollama"),
    ("lmstudio/model-id", "lmstudio"),
])
def test_local_route_auto_poll_skips_stopped_server_without_logging(
    monkeypatch, model, provider,
):
    import translator_gui

    checked = []
    monkeypatch.setattr(
        translator_gui, "local_catalog_available",
        lambda value: checked.append(value) or False,
    )
    logs = []
    gui = SimpleNamespace(
        model_combo=SimpleNamespace(currentText=lambda: model),
        api_key_entry=SimpleNamespace(text=lambda: ""),
        config={},
        _normalize_custom_prefix_routes=lambda routes: routes,
        append_log=logs.append,
    )

    assert not translator_gui.TranslatorGUI._start_provider_model_catalog_refresh(
        gui, automatic=True,
    )
    assert checked == [provider]
    assert logs == []


def test_ollamapull_button_rechecks_then_installs_or_opens_settings(ollama_qapp, monkeypatch):
    import ollama_settings_dialog as module
    from PySide6.QtWidgets import QPushButton

    monkeypatch.setattr(module.OllamaRouteButtonController, "_check_installation_passively", lambda self: None)
    translator = _ollama_test_translator()
    route = ["ollamapull/"]
    button = QPushButton()
    controller = module.OllamaRouteButtonController(button, translator, lambda: route[0], translator)
    controller.update_model()
    assert button.text() == "🦙 Load Ollama"
    operations = []
    monkeypatch.setattr(controller, "_start_job", lambda operation, fn: operations.append(operation))
    monkeypatch.setattr(controller, "_begin_install", lambda: operations.append("install"))
    controller._on_clicked()
    assert operations == ["click_status"]
    controller._on_job_finished((1, "click_status", {"installed": False}, None))
    assert operations[-1] == "install"

    controller._busy = False
    route[0] = "ollamapull/qwen3"
    opened = []
    monkeypatch.setattr(module, "open_ollama_settings", lambda *args: opened.append(args))
    controller.update_model()
    controller._on_clicked()
    controller._on_job_finished((2, "click_status", {"installed": True}, None))
    assert opened and opened[0][1] == "ollamapull/qwen3"
    assert button.text() == "🦙 Ollama Settings"


def test_ollamapull_button_status_runs_in_background(ollama_qapp, monkeypatch):
    import time
    import ollamapull
    from PySide6.QtWidgets import QPushButton
    from ollama_settings_dialog import OllamaRouteButtonController

    monkeypatch.setattr(ollamapull, "get_status", lambda _model="": {"installed": True})
    translator = _ollama_test_translator()
    button = QPushButton()
    controller = OllamaRouteButtonController(
        button, translator, lambda: "ollamapull", translator,
    )
    controller.update_model()
    assert button.text() == "🦙 Load Ollama"
    deadline = time.monotonic() + 3
    while button.text() != "🦙 Ollama Settings" and time.monotonic() < deadline:
        ollama_qapp.processEvents()
        time.sleep(0.01)
    assert button.text() == "🦙 Ollama Settings"
    assert not controller._jobs


def test_ollama_job_finishing_after_signal_source_is_deleted_is_quiet(ollama_qapp):
    # Closing the app while a status check or install still runs on the pool
    # deletes the job's signal source; the job used to raise
    # "Signal source has been deleted" twice from the worker thread.
    import shiboken6
    from ollama_settings_dialog import _OllamaJob

    finished = []
    job = _OllamaJob("passive_status", lambda _progress: {"installed": True})
    job.signals.finished.connect(finished.append)
    job.run()
    assert finished == [(id(job), "passive_status", {"installed": True}, None)]

    for function in (lambda _progress: {"installed": True}, lambda progress: progress("step")):
        job = _OllamaJob("passive_status", function)
        shiboken6.delete(job.signals)
        job.run()  # must not raise


def test_ollama_install_error_is_suppressed_when_server_is_ready(ollama_qapp, monkeypatch):
    import ollama_settings_dialog as module
    import ollamapull
    from PySide6.QtWidgets import QPushButton

    monkeypatch.setattr(module.OllamaRouteButtonController, "_check_installation_passively", lambda self: None)

    def installer(*_args, **_kwargs):
        raise RuntimeError("Ollama server exited (code 1).")

    statuses = []

    def status(_model=""):
        statuses.append(True)
        return {"installed": True, "server_running": True}

    monkeypatch.setattr(ollamapull, "ensure_ready", installer)
    monkeypatch.setattr(ollamapull, "get_status", status)
    warnings = []
    monkeypatch.setattr(module.QMessageBox, "warning", lambda *args: warnings.append(args))

    translator = _ollama_test_translator()
    button = QPushButton()
    controller = module.OllamaRouteButtonController(
        button, translator, lambda: "ollamapull/", translator,
    )
    jobs = []
    monkeypatch.setattr(controller, "_start_job", lambda operation, task: jobs.append((operation, task)))
    controller._busy = True
    controller._begin_install()
    assert jobs[0][0] == "install"
    result = jobs[0][1](lambda _progress: None)
    controller._on_job_finished((1, "install", result, None))

    assert statuses
    assert button.text() == "🦙 Ollama Settings"
    assert warnings == []


def test_ollama_install_error_is_reported_when_server_is_stopped(ollama_qapp, monkeypatch):
    import ollama_settings_dialog as module
    import ollamapull
    from PySide6.QtWidgets import QPushButton

    monkeypatch.setattr(module.OllamaRouteButtonController, "_check_installation_passively", lambda self: None)

    def installer(*_args, **_kwargs):
        raise RuntimeError("Ollama server exited (code 1).")

    monkeypatch.setattr(ollamapull, "ensure_ready", installer)
    monkeypatch.setattr(ollamapull, "get_status", lambda _model="": {"installed": True, "server_running": False})
    warnings = []
    monkeypatch.setattr(module.QMessageBox, "warning", lambda *args: warnings.append(args))

    translator = _ollama_test_translator()
    button = QPushButton()
    controller = module.OllamaRouteButtonController(
        button, translator, lambda: "ollamapull/", translator,
    )
    jobs = []
    monkeypatch.setattr(controller, "_start_job", lambda operation, task: jobs.append((operation, task)))
    controller._busy = True
    controller._begin_install()
    with pytest.raises(RuntimeError, match="server exited"):
        jobs[0][1](lambda _progress: None)
    controller._on_job_finished((1, "install", None, "Ollama server exited (code 1)."))

    assert button.text() == "🦙 Load Ollama"
    assert len(warnings) == 1


@pytest.mark.parametrize("failure", ["cancelled", "unrelated", "stop_flag"])
def test_ollama_install_error_is_not_cleared_by_old_running_server(
    ollama_qapp, monkeypatch, failure,
):
    import ollama_settings_dialog as module
    import ollamapull
    from PySide6.QtWidgets import QPushButton

    monkeypatch.setattr(module.OllamaRouteButtonController, "_check_installation_passively", lambda self: None)
    error = (
        ollamapull.OllamaPullCancelled("Ollama operation cancelled")
        if failure == "cancelled" else
        ollamapull.OllamaPullError("Ollama update failed")
        if failure == "unrelated" else
        ollamapull.OllamaPullError("Ollama server exited (code 1).")
    )

    def installer(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(ollamapull, "ensure_ready", installer)
    status_calls = []
    monkeypatch.setattr(
        ollamapull, "get_status",
        lambda _model="": status_calls.append(True) or {"installed": True, "server_running": True},
    )
    warnings = []
    monkeypatch.setattr(module.QMessageBox, "warning", lambda *args: warnings.append(args))

    translator = _ollama_test_translator()
    controller = module.OllamaRouteButtonController(
        QPushButton(), translator, lambda: "ollamapull/", translator,
    )
    jobs = []
    monkeypatch.setattr(controller, "_start_job", lambda operation, task: jobs.append((operation, task)))
    controller._busy = True
    controller._begin_install()
    if failure == "stop_flag":
        controller._stop_event.set()

    with pytest.raises(type(error)) as raised:
        jobs[0][1](lambda _progress: None)
    assert str(raised.value) == str(error)
    controller._on_job_finished((1, "install", None, str(error)))

    assert status_calls == []
    assert len(warnings) == 1
