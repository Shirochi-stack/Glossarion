"""Glossary Editor columns: the header shows the resize cursor on column borders and a drag resizes the column.

The Qt part runs in its own process: timers other test files leave queued would fire inside this event loop."""
import os
import subprocess
import sys
import textwrap

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")

CHECK = textwrap.dedent("""
    import sys
    sys.path.insert(0, sys.argv[1])
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QTreeWidget
    from qt_widget_helpers import HeaderResizeCursor

    app = QApplication([])
    tree = QTreeWidget()
    tree.setColumnCount(4)
    tree.setHeaderLabels(["#", "Raw Name", "Translated Name", "Description"])
    header = tree.header()
    header.setSectionsClickable(True)
    HeaderResizeCursor(header)
    tree.resize(800, 300)
    tree.show()
    QTest.qWaitForWindowExposed(tree)
    for column, width in enumerate([80, 150, 150]):
        tree.setColumnWidth(column, width)
    viewport = header.viewport()
    y = header.height() // 2
    border = header.sectionViewportPosition(1) + header.sectionSize(1) - 1

    QTest.mouseMove(viewport, QPoint(border - 40, y))
    app.processEvents()
    assert viewport.cursor().shape() == Qt.PointingHandCursor, viewport.cursor().shape()
    QTest.mouseMove(viewport, QPoint(border, y))
    app.processEvents()
    assert viewport.cursor().shape() == Qt.SplitHCursor, viewport.cursor().shape()

    clicked = []
    header.sectionClicked.connect(clicked.append)
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, QPoint(border, y))
    for dx in range(5, 65, 5):
        QTest.mouseMove(viewport, QPoint(border + dx, y))
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, QPoint(border + 60, y))
    assert tree.columnWidth(1) > 150, tree.columnWidth(1)
    assert clicked == [], clicked
    tree.close()
    del tree
    print("OK")
""")


def test_column_borders_show_the_resize_cursor_and_drag_resizes():
    pytest.importorskip("PySide6")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    done = subprocess.run([sys.executable, "-c", CHECK, SRC], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0 and "OK" in done.stdout, done.stdout + done.stderr
