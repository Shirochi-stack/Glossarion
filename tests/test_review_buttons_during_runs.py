"""Start Review / Review all Files stay disabled while a main-window run is going.

The main window's Stop (translation, glossary, QA...) also stops a review, so the review
dialog must not start one during such a run, and its own re-enable paths (fade-in, review
done, delete) must not turn the buttons back on.
"""
import types

import pytest

pytest.importorskip("PySide6")
review_dialog = pytest.importorskip("review_dialog")
ReviewDialog = review_dialog.ReviewDialog


class _Button:
    def __init__(self):
        self.enabled = True

    def setEnabled(self, value):
        self.enabled = bool(value)

    def isEnabled(self):
        return self.enabled


def _dialog(running):
    gui = types.SimpleNamespace(_is_any_process_running=lambda: running["on"])
    dlg = types.SimpleNamespace(translator_gui=gui, start_btn=_Button(), generate_all_btn=_Button(),
                                _review_thread=None)
    dlg._main_run_active = types.MethodType(ReviewDialog._main_run_active, dlg)
    dlg._enable_start_buttons = types.MethodType(ReviewDialog._enable_start_buttons, dlg)
    return dlg


def test_buttons_stay_disabled_while_a_run_is_going():
    running = {"on": True}
    dlg = _dialog(running)
    dlg._enable_start_buttons()
    assert not dlg.start_btn.isEnabled()
    assert not dlg.generate_all_btn.isEnabled()

    running["on"] = False
    dlg._enable_start_buttons()
    assert dlg.start_btn.isEnabled()
    assert dlg.generate_all_btn.isEnabled()


def test_an_explicit_disable_wins_when_nothing_runs():
    dlg = _dialog({"on": False})
    dlg._enable_start_buttons(False)
    assert not dlg.start_btn.isEnabled()
    assert not dlg.generate_all_btn.isEnabled()


@pytest.mark.parametrize("handler", ["_on_start_review", "_on_generate_all"])
def test_clicks_during_a_run_start_nothing(handler):
    dlg = _dialog({"on": True})
    # Any attribute the handler reads past the guard would raise AttributeError here.
    getattr(ReviewDialog, handler)(dlg)
    assert not dlg.start_btn.isEnabled()
    assert not dlg.generate_all_btn.isEnabled()


def test_a_main_window_without_the_check_never_blocks():
    dlg = _dialog({"on": False})
    dlg.translator_gui = types.SimpleNamespace()
    assert dlg._main_run_active() is False
