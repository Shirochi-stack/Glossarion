"""Manage Models > Connect (the welcome screen's model page): each model box lists only its provider's models, and
picking a provider polls it before a model is chosen (owner 2026-12-15: "why do the dropdowns not narrow down to the
specific provider selection for sign in and api key? also why does an unpolled model get selected as the default, it
should first do a poll attempt before selecting the model, and it should say polling, and only select another model
as a fallback. just ensure waiting for logins or the api key being filled before auto polling is trigger though.
only authnd/ doesn't need a login or api key")."""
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

MODELS = ["authnd/z-ai/glm-5.3-flash", "authnd/deepseek-ai/deepseek-v4-flash-0731", "authgrok/grok-5",
          "authgrok/grok-4", "gpt-6-luna", "gpt-5.6-luna", "claude-opus-5", "authgpt/gpt-6-luna"]


class Owner(types.SimpleNamespace):
    """The main window as the page uses it: a Model field and a catalog poll that is started by hand."""

    def _start_provider_model_catalog_refresh(self, **kwargs):
        self.polls.append(kwargs)
        return True


def _page(monkeypatch, polled=(), hide_unpolled=False, **owner_attrs):
    import multi_api_key_manager
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication, QComboBox

    from welcome_model_page import WelcomeModelPage

    QApplication.instance() or QApplication([])
    state = {"polled": {m.casefold() for m in polled}}
    monkeypatch.setattr(multi_api_key_manager.MultiAPIKeyDialog, "_current_model_poll_state",
                        staticmethod(lambda owner: (set(state["polled"]), QIcon(), hide_unpolled)))
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItems(MODELS)
    combo.setCurrentText("claude-opus-5")
    owner = Owner(config={}, model_combo=combo, _model_all_values=list(MODELS), polls=[], **owner_attrs)
    page = WelcomeModelPage(owner)
    return page, owner, combo, state


def _close(page, combo):
    page._status_timer.stop()
    page.deleteLater()
    combo.deleteLater()


def _items(combo):
    return [combo.itemText(i) for i in range(combo.count())]


def _search_values(combo):
    return list(combo._model_completer_proxy._base_model_values)


def test_authnd_polls_first_and_picks_a_polled_model(monkeypatch):
    page, owner, combo, state = _page(monkeypatch)
    try:
        assert page.use_keyless("authnd/") is None  # nothing picked before the poll
        assert owner.polls and owner.polls[0]["only_provider"] == "authnd" and owner.polls[0]["automatic"]
        assert combo.currentText() == "claude-opus-5"
        assert "Polling NVIDIA free models…" in page.current_label.text()
        assert page.sign_in_model_combo.lineEdit().placeholderText() == "Polling…"
        # only the route's models, in the box and in its search popup
        assert _items(page.sign_in_model_combo) == MODELS[:2]
        assert _search_values(page.sign_in_model_combo) == MODELS[:2]
        state["polled"] = {MODELS[1].casefold()}  # the poll confirmed the second one
        page._refresh_model_catalog_choices()
        assert combo.currentText() == MODELS[1]
        assert page.sign_in_model_combo.currentText() == MODELS[1]
        assert "Polling" not in page.current_label.text()
    finally:
        _close(page, combo)


def test_a_failed_poll_falls_back_to_an_unpolled_model_and_says_so(monkeypatch):
    page, owner, combo, _state = _page(monkeypatch)
    try:
        page.use_keyless("authnd/")
        page._resolve_pending(finished=True)  # the poll ended and confirmed none
        assert combo.currentText() == MODELS[0]
        assert "no polled model" in page.current_label.text()
        polls = len(owner.polls)
        page.use_keyless("authnd/")  # no second poll for a route whose poll found none
        assert len(owner.polls) == polls and combo.currentText() == MODELS[0]
    finally:
        _close(page, combo)


def test_a_route_with_a_polled_model_needs_no_poll(monkeypatch):
    page, owner, combo, _state = _page(monkeypatch, polled=[MODELS[1]])
    try:
        assert page.use_keyless("authnd/") == MODELS[1]
        assert combo.currentText() == MODELS[1]
        assert all(p.get("only_provider") != "authnd" or not p.get("active_model") == "authnd/" for p in owner.polls)
    finally:
        _close(page, combo)


def test_a_sign_in_route_polls_only_after_the_login(monkeypatch):
    from PySide6.QtWidgets import QPushButton

    login = QPushButton("🔐 Grok")
    page, owner, combo, state = _page(monkeypatch, authgrok_login_btn=login,
                                      _authgrok_login_clicked=lambda: login.setText("⏳ Grok"))
    try:
        page.sign_in("authgrok")
        assert owner.polls == []  # not signed in yet: no poll
        assert "Sign in to Grok" in page.current_label.text()
        assert _items(page.sign_in_model_combo) == ["authgrok/grok-5", "authgrok/grok-4"]
        assert combo.currentText() == "claude-opus-5"
        login.setText("✅ Grok")
        page._mirror_sign_ins()
        assert owner.polls and owner.polls[0]["only_provider"] == "authgrok"
        state["polled"] = {"authgrok/grok-4"}
        page._refresh_model_catalog_choices()
        assert combo.currentText() == "authgrok/grok-4"
    finally:
        _close(page, combo)
        login.deleteLater()


def test_the_api_key_box_lists_only_the_provider_and_polls_once_a_key_is_typed(monkeypatch):
    page, owner, combo, state = _page(monkeypatch)
    try:
        index = page.provider_combo.findData("openai")
        if index < 0:
            pytest.skip("no OpenAI models in this catalog")
        page.key_edit.setText("")
        page.provider_combo.setCurrentIndex(index)
        openai = page._provider_models["openai"]
        assert _items(page.key_model_combo) == openai
        assert _search_values(page.key_model_combo) == openai
        assert not any(m.startswith("authgpt/") for m in _search_values(page.key_model_combo))
        assert page.key_model_combo.currentText() == ""  # no unpolled default
        assert owner.polls == []  # waits for the key
        page.key_edit.setText("sk-test")
        page._key_typed("sk-test")
        page._advance_pending()
        assert owner.polls and owner.polls[-1]["only_provider"] == "openai"
        assert owner.polls[-1]["active_api_key"] == "sk-test"
        state["polled"] = {"gpt-5.6-luna"}
        page._refresh_model_catalog_choices()
        assert page.key_model_combo.currentText() == "gpt-5.6-luna"
    finally:
        _close(page, combo)

def test_hide_unpolled_never_leaves_a_provider_s_dropdown_empty(monkeypatch):
    # owner 2026-12-16: "the dropdown here is broken" - "Hide unpolled models" on and no OpenAI model polled: the
    # OpenAI box opened empty. A box with no polled model lists its unpolled ones; one with polled models hides the rest.
    page, owner, combo, state = _page(monkeypatch, hide_unpolled=True)
    try:
        index = page.provider_combo.findData("openai")
        if index < 0:
            pytest.skip("no OpenAI models in this catalog")
        page.provider_combo.setCurrentIndex(index)
        box = page.key_model_combo
        openai = page._provider_models["openai"]
        assert box._model_completer_proxy.stringList() == sorted(openai, key=str.lower)
        assert not any(box.view().isRowHidden(i) for i in range(box.count()))
        state["polled"] = {"gpt-5.6-luna"}
        page._refresh_model_catalog_choices()
        assert box._model_completer_proxy.stringList() == ["gpt-5.6-luna"]
        assert [box.itemText(i) for i in range(box.count()) if not box.view().isRowHidden(i)] == ["gpt-5.6-luna"]
    finally:
        _close(page, combo)
