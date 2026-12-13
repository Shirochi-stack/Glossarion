# -*- coding: utf-8 -*-
"""Progress Manager write buttons follow the job state (owner 2026-12-13: "can you disable/enable the
associated buttons"): greyed out with the "Process Running" tooltip while a job runs, back on when it ends."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PySide6.QtWidgets import QApplication, QPushButton, QWidget  # noqa: E402

import progress_core  # noqa: E402
import Retranslation_GUI as rg  # noqa: E402


class _Owner:
    running = False

    def _is_any_process_running(self):
        return self.running


def test_buttons_are_disabled_while_a_job_runs_and_enabled_after():
    app = QApplication.instance() or QApplication([])
    owner = _Owner()
    parent = QWidget()
    retranslate = QPushButton("Retranslate Selected", parent)
    retranslate.setStyleSheet("QPushButton { background-color: #d39e00; color: white; }")
    remove_qa = QPushButton("Remove QA Failed Mark", parent)
    remove_qa.setToolTip("own tip")
    try:
        timer = rg._follow_job_state(owner, parent, [retranslate, remove_qa], interval_ms=10_000)
        assert retranslate.isEnabled() and remove_qa.isEnabled()
        owner.running = True
        timer.timeout.emit()
        assert not retranslate.isEnabled() and not remove_qa.isEnabled()
        assert remove_qa.toolTip() == progress_core.PROCESS_RUNNING_MESSAGE
        # and they look disabled (owner 2026-12-14: "still look the same while disabled")
        assert "QPushButton:disabled" in retranslate.styleSheet() and "#3a3a3a" in remove_qa.styleSheet()
        owner.running = False
        timer.timeout.emit()
        assert retranslate.isEnabled() and remove_qa.isEnabled()
        assert remove_qa.toolTip() == "own tip"
        timer.stop()
    finally:
        parent.deleteLater()
        app.processEvents()
        del parent, retranslate, remove_qa


def test_an_owner_without_the_check_never_disables():
    app = QApplication.instance() or QApplication([])
    parent = QWidget()
    button = QPushButton("Delete Selected", parent)
    try:
        timer = rg._follow_job_state(object(), parent, [button], interval_ms=10_000)
        timer.timeout.emit()
        assert button.isEnabled()
        timer.stop()
    finally:
        parent.deleteLater()
        app.processEvents()
        del parent, button
