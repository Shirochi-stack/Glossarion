"""Welcome dialog, Choose Your AI Model page: the page is as tall as the tab it shows (owner 2026-12-07: "the sign in
page clearly has a shit ton of bottom empty space"), and it tells the dialog when a tab switch changes its height."""
import os
import sys
import types
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")
pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_the_page_is_as_tall_as_the_tab_it_shows():
    from welcome_model_page import WelcomeModelPage

    _app()
    owner = types.SimpleNamespace(config={}, model_var="authgpt/gpt-6-luna")
    page = WelcomeModelPage(owner)
    try:
        signals = []
        page.size_changed.connect(lambda: signals.append(page.stack.currentIndex()))
        heights = {}
        for index in range(page.stack.count()):
            page.show_tab(index)
            heights[index] = page.stack.sizeHint().height()
            assert heights[index] == page.stack.currentWidget().sizeHint().height()
        assert signals == [0, 1, 2]
        shortest = min(heights, key=heights.get)
        page.show_tab(shortest)
        # the stack no longer takes its tallest tab's height for a short tab
        assert page.stack.sizeHint().height() == heights[shortest] < max(heights.values())
    finally:
        page._status_timer.stop()
        page.deleteLater()


def test_a_short_page_lets_its_window_shrink():
    # the welcome dialog's page stack: a plain QStackedWidget kept the tallest page's minimum height
    from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

    from welcome_model_page import CurrentPageStack

    _app()
    dialog = QDialog()
    try:
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("header"))
        stack = CurrentPageStack()
        tall = QWidget()
        tall.setMinimumHeight(900)
        short = QLabel("short page")
        stack.addWidget(tall)
        stack.addWidget(short)
        layout.addWidget(stack, 1)
        assert dialog.minimumSizeHint().height() >= 900
        stack.setCurrentIndex(1)
        assert dialog.minimumSizeHint().height() < 200
        dialog.resize(400, 150)
        assert dialog.height() < 200
    finally:
        dialog.deleteLater()


def test_a_tall_word_wrapped_page_does_not_set_the_layout_height_for_width():
    # QStackedLayout's height-for-width is the largest over every page, and the parent layout asks it directly: the
    # Sign in page sat in a window sized for the tallest page's wrapped text and Windows refused to shrink it
    from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout

    from welcome_model_page import CurrentPageStack

    _app()
    dialog = QDialog()
    try:
        layout = QVBoxLayout(dialog)
        stack = CurrentPageStack()
        tall = QLabel("long wrapped text " * 400)
        tall.setWordWrap(True)
        stack.addWidget(tall)
        stack.addWidget(QLabel("short page"))
        layout.addWidget(stack, 1)
        stack.setCurrentIndex(1)
        assert not layout.hasHeightForWidth()
        assert dialog.minimumSizeHint().height() < 200
    finally:
        dialog.deleteLater()


def test_the_welcome_dialog_uses_the_work_area_and_refits_on_a_tab_switch():
    source = (SRC / "translator_gui.py").read_text(encoding="utf-8")
    body = source[source.index('dialog.setWindowTitle("Welcome to Glossarion")') - 600:
                  source.index("def _show_direct_text_glossary_approval")]
    assert ".availableGeometry()" in body and "primaryScreen().geometry()" not in body
    assert "page4.size_changed.connect(_fit_model_tab)" in body and "stack = CurrentPageStack()" in body
    assert "_keep_in_work_area()" in body and "QTimer.singleShot(0, _keep_in_work_area)" in body


def test_no_account_row_offers_authnd():
    # owner 2026-12-15: 'authnd/ is missing from here entirely on pyside6' (Connect tab + welcome)
    from welcome_model_page import WelcomeModelPage

    _app()
    owner = types.SimpleNamespace(config={}, model_var="authgpt/gpt-6-luna")
    page = WelcomeModelPage(owner)
    try:
        button = page.keyless_buttons["authnd/"]
        assert button.text() == "NVIDIA free models"
        page._keyless_menu("authnd/", None, None)  # no login: right-click does nothing
        page._mirror_sign_ins()
        assert button.property("signed") != "true"
        page.use_keyless("authnd/")
        assert page._sign_in_route == "authnd/"
    finally:
        page._status_timer.stop()
        page.deleteLater()
