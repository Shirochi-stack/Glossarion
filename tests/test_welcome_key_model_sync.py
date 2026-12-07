"""Manage Models > Connect (the welcome screen's model page): the API key panel follows the Model field (owner
2026-12-07: "why is the model name not in sync with the model field??")."""
import os
import sys
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")


def test_the_api_key_panel_follows_the_model_field():
    from PySide6.QtWidgets import QApplication, QComboBox

    from welcome_model_page import WelcomeModelPage

    QApplication.instance() or QApplication([])
    models = ["authgpt/gpt-6-luna", "gpt-5.6-luna", "gpt-6-luna"]
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItems(models)
    combo.setCurrentText("authgpt/gpt-6-luna")
    owner = types.SimpleNamespace(config={}, model_combo=combo, _model_all_values=models)
    page = WelcomeModelPage(owner)
    try:
        if "openai" not in page._provider_models:
            pytest.skip("no OpenAI models in this catalog")
        # a routed model shows as the same model through the provider's API
        assert page.provider_combo.currentData() == "openai"
        assert page.key_model_combo.currentText() == "gpt-6-luna"
        combo.setCurrentText("gpt-5.6-luna")
        assert page.key_model_combo.currentText() == "gpt-5.6-luna"
    finally:
        page._status_timer.stop()
        page.deleteLater()
        combo.deleteLater()


def test_multiple_keys_in_a_normal_window_is_owned_by_the_main_window(monkeypatch):
    # an owned window stays above its owner: Manage Models must not own the key manager (owner 2026-12-07)
    import multi_api_key_manager
    from PySide6.QtWidgets import QApplication, QDialog, QVBoxLayout, QWidget

    from welcome_model_page import WelcomeModelPage

    QApplication.instance() or QApplication([])
    calls = []
    monkeypatch.setattr(multi_api_key_manager.MultiAPIKeyDialog, "show_dialog",
                        staticmethod(lambda parent, gui, *a, **k: calls.append(parent)))
    main = QWidget()
    main.config = {}
    main.model_var = ""
    for modal in (False, True):
        dialog = QDialog(main)
        dialog.setModal(modal)
        page = WelcomeModelPage(main)
        QVBoxLayout(dialog).addWidget(page)
        try:
            page.open_multi_keys()
            assert calls[-1] is (dialog if modal else main)
        finally:
            page._status_timer.stop()
            dialog.deleteLater()
    main.deleteLater()


def test_a_signed_in_provider_shows_its_models_instead_of_signing_out():
    # owner 2026-12-07: "why is the sign in section here missing the models field ... it just opts for sign out"
    from PySide6.QtWidgets import QApplication, QComboBox, QPushButton

    from welcome_model_page import WelcomeModelPage

    QApplication.instance() or QApplication([])
    models = ["authgpt/gpt-6-luna", "authgpt/gpt-5.6-luna", "authgrok/grok-5", "gpt-6-luna"]
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItems(models)
    combo.setCurrentText("gpt-6-luna")
    clicks = []
    signed = QPushButton("✅ ChatGPT")
    signed.clicked.connect(lambda: clicks.append("authgpt"))
    owner = types.SimpleNamespace(config={}, model_combo=combo, _model_all_values=models,
                                  authgpt_login_btn=signed, _authgpt_login_clicked=lambda: clicks.append("handler"))
    page = WelcomeModelPage(owner)
    try:
        assert not page.sign_in_model_combo.isEnabled()  # no sign-in route picked yet
        assert page.sign_in("authgpt")
        assert clicks == []  # signed in: no sign-in (the main window's button would sign out)
        items = [page.sign_in_model_combo.itemText(i) for i in range(page.sign_in_model_combo.count())]
        assert items == ["authgpt/gpt-6-luna", "authgpt/gpt-5.6-luna"]
        assert page.sign_in_buttons["authgpt"].property("picked") == "true"
        page.sign_in_model_combo.setCurrentText("authgpt/gpt-5.6-luna")
        assert page.use_sign_in_model() == "authgpt/gpt-5.6-luna" == combo.currentText()
        # the picker follows the Model field
        combo.setCurrentText("authgrok/grok-5")
        assert page.sign_in_model_combo.currentText() == "authgrok/grok-5"
        assert page.sign_in_buttons["authgrok"].property("picked") == "true"
        assert page.sign_in_buttons["authgpt"].property("picked") == "false"
    finally:
        page._status_timer.stop()
        page.deleteLater()
        combo.deleteLater()
        signed.deleteLater()


def test_web_chat_and_ai_mode_show_the_login_they_reuse():
    # owner 2026-12-07: "web chat and google ai mode both support login, why are they not green ... they reuse the
    # login of authgpt/ and authgem/ respectively"
    from PySide6.QtWidgets import QApplication, QComboBox, QPushButton

    from welcome_model_page import WelcomeModelPage

    QApplication.instance() or QApplication([])
    combo = QComboBox()
    combo.setEditable(True)
    clicks = []
    gpt = QPushButton("✅ ChatGPT")
    gem = QPushButton("🔐 Gemini")
    owner = types.SimpleNamespace(config={}, model_combo=combo, _model_all_values=[], authgpt_login_btn=gpt,
                                  search_gemini_login_btn=gem,
                                  _authgpt_login_clicked=lambda: clicks.append("authgpt"),
                                  _search_gemini_login_clicked=lambda: clicks.append("google"))
    page = WelcomeModelPage(owner)
    try:
        page._mirror_sign_ins()
        web, ai_mode = page.keyless_buttons["authchatgpt/"], page.keyless_buttons["search/gemini"]
        assert web.property("signed") == "true" and web.text().startswith("✓")
        assert ai_mode.property("signed") != "true" and not ai_mode.text().startswith("✓")
        assert "log out" in web.toolTip() and "sign in" in ai_mode.toolTip()
        gem.setText("✅ Gemini")
        page._mirror_sign_ins()
        assert ai_mode.property("signed") == "true"
        # log out runs the main window's own handler (it asks first); a signed-out login is left alone
        gpt.setText("🔐 ChatGPT")
        assert not page.log_out("authgpt")
        assert page.log_out("google") and clicks == ["google"]
    finally:
        page._status_timer.stop()
        page.deleteLater()
        combo.deleteLater()
        gpt.deleteLater()
        gem.deleteLater()


def test_tooltips_wrap_and_poll_polls_the_picked_provider(monkeypatch):
    import multi_api_key_manager
    from PySide6.QtWidgets import QApplication, QComboBox

    from welcome_model_page import WelcomeModelPage, wrap_tip

    QApplication.instance() or QApplication([])
    assert wrap_tip("a <b>").startswith("<qt>") and "&lt;b&gt;" in wrap_tip("a <b>")
    assert wrap_tip("<qt>x</qt>") == "<qt>x</qt>"
    polled = []
    monkeypatch.setattr(multi_api_key_manager.MultiAPIKeyDialog, "_refresh_model_field_catalog",
                        staticmethod(lambda owner, target: polled.append(target) or True))
    combo = QComboBox()
    combo.setEditable(True)
    owner = types.SimpleNamespace(config={}, model_combo=combo, _model_all_values=["authgrok/grok-5"])
    page = WelcomeModelPage(owner)
    try:
        assert page.sign_in_buttons["authgrok"].toolTip().startswith("<qt>")
        assert not page.sign_in_poll_button.isEnabled()  # nothing picked yet
        page.select_route("authgrok/")
        assert page.sign_in_poll_button.isEnabled()
        page.sign_in_poll_button.click()
        assert polled == [page.sign_in_model_combo]
    finally:
        page._status_timer.stop()
        page.deleteLater()
        combo.deleteLater()
