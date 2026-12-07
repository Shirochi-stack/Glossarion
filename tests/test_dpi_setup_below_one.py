"""dpi_setup: a GUI scale below 1.0 keeps Qt's device pixel ratio at 1.0 and shrinks the fonts instead (a ratio under
1.0 made the whole PySide6 GUI blurry); scales whose ratio stays at or above 1.0 are unchanged."""
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import dpi_setup  # noqa: E402


def _configure(monkeypatch, factor, system, platform="win32"):
    for name in ("QT_SCALE_FACTOR", "QT_ENABLE_HIGHDPI_SCALING", "QTWEBENGINE_CHROMIUM_FLAGS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(dpi_setup, "_configured", False)
    monkeypatch.setattr(dpi_setup, "_layout_scale", 1.0)
    monkeypatch.setattr(dpi_setup, "_qgui_application_exists", lambda: False)
    monkeypatch.setattr(dpi_setup, "_read_scale_factor", lambda: factor)
    monkeypatch.setattr(dpi_setup, "_get_system_dpi_scale", lambda: system)
    monkeypatch.setattr(dpi_setup.sys, "platform", platform)
    dpi_setup.configure()
    import os
    return float(os.environ["QT_SCALE_FACTOR"]), dpi_setup._layout_scale


@pytest.mark.parametrize("factor,system", [(0.7, 1.0), (0.85, 1.0), (0.9, 1.25), (0.7, 1.5)])
def test_a_scale_below_one_keeps_the_pixel_ratio_and_shrinks_the_fonts(monkeypatch, factor, system):
    qt_scale, layout = _configure(monkeypatch, factor, system)
    assert qt_scale * system == pytest.approx(1.0, abs=1e-3)
    assert layout == pytest.approx(factor, abs=1e-3)


@pytest.mark.parametrize("factor,system", [(1.0, 1.0), (1.15, 1.0), (1.7, 1.5), (1.0, 1.0)])
def test_a_scale_at_or_above_one_is_unchanged(monkeypatch, factor, system):
    qt_scale, layout = _configure(monkeypatch, factor, system)
    assert qt_scale * system == pytest.approx(factor, abs=1e-3)
    assert layout == 1.0


def test_retina_scales_below_one_keep_their_sharp_ratio(monkeypatch):
    # a 0.7 scale on a 2x backing display is a 1.4 ratio: still above 1.0, nothing moves to the fonts
    qt_scale, layout = _configure(monkeypatch, 0.7, 2.0, platform="darwin")
    assert qt_scale == pytest.approx(0.7) and layout == 1.0
    qt_scale, layout = _configure(monkeypatch, 0.8, 1.0, platform="darwin")
    assert qt_scale == pytest.approx(1.0) and layout == pytest.approx(0.8)


def test_the_font_scale_carries_the_shrink(monkeypatch):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(dpi_setup, "_target_scale", None)
    monkeypatch.setattr(dpi_setup, "_read_font_scale", lambda: 1.0)
    monkeypatch.setattr(dpi_setup, "_layout_scale", 0.7)
    had = getattr(app, "_glossarion_base_font_point_size", None)
    base = had or app.font().pointSizeF()
    try:
        assert dpi_setup.apply_font_scale(app) == pytest.approx(0.7)
        # whole pixels, never below 9 px (6.75 pt), fully hinted ("fonts not being sharp")
        pixels = max(round(base * 0.7 * 4 / 3), min(9, round(base * 4 / 3)))
        assert app.font().pointSizeF() == pytest.approx(pixels * 0.75)
        from PySide6.QtGui import QFont
        assert app.font().hintingPreference() == QFont.PreferFullHinting
    finally:
        monkeypatch.setattr(dpi_setup, "_layout_scale", 1.0)
        dpi_setup.apply_font_scale(app)


# Owner 2026-12-07, 768p at a 0.7 GUI scale: "can we make our dpi scale factor affect button size as well? it seems
# pyside6 buttons all bypass it". Pixel sizes now take the same shrink as the fonts.

def test_stylesheet_paddings_and_sizes_shrink_but_borders_stay(monkeypatch):
    monkeypatch.setattr(dpi_setup, "_layout_scale", 0.7)
    style = ("QPushButton { border:1px solid #566171; border-radius:5px; padding:5px 9px; min-height: 28px; "
             "font-size: 10pt; margin: -2px; border-width: 2px; } QScrollBar:vertical { width: 12px; } "
             "QLabel { font-size: 11px; } QLabel#tiny { font-size: 7px; } QLabel#big { font-size: 14pt; }")
    scaled = dpi_setup._scale_stylesheet(style, 0.7, 0.7)
    assert "border:1px solid" in scaled and "border-width: 2px" in scaled and "margin: -2px" in scaled
    assert "border-radius:4px" in scaled and "padding:4px 6px" in scaled and "min-height: 20px" in scaled
    assert "width: 8px" in scaled
    # fonts: whole pixels, not below 9 px unless they were smaller already
    assert "QPushButton { border:1px" in scaled and "font-size: 6.75pt" in scaled  # 10pt*0.7 = 9.33 px -> 9 px
    assert "font-size: 9px" in scaled and "font-size: 7px" in scaled  # 11px*0.7 = 7.7 -> floor 9; 7px stays
    assert "font-size: 9.75pt" in scaled  # 14pt*0.7 = 13.07 px -> 13 px = 9.75 pt
    assert dpi_setup._scale_stylesheet(style, 1.0, 1.0) == style


class _Probe:
    ROW_H = 30

    def __init__(self):
        self.calls = []

    def setFixedHeight(self, *args):
        frame = sys._getframe(1)
        self.calls.append(dpi_setup._call_args_are_constants(frame.f_code, frame.f_lasti, "setFixedHeight",
                                                             frame.f_globals))

    def setIconSize(self, *args):
        frame = sys._getframe(1)
        self.calls.append(dpi_setup._call_args_are_constants(frame.f_code, frame.f_lasti, "setIconSize",
                                                             frame.f_globals))


BUTTON_HEIGHT = 32


def _calls(probe, measured, given):
    from PySide6.QtCore import QSize

    height = 40
    probe.setFixedHeight(28)
    probe.setFixedHeight(height)
    probe.setFixedHeight(probe.ROW_H)
    probe.setFixedHeight(BUTTON_HEIGHT)
    probe.setFixedHeight(height + 4)
    probe.setIconSize(QSize(20, 20))
    probe.setFixedHeight(measured.height())  # measured: already carries the shrink
    probe.setFixedHeight(given)  # a parameter: could be anything
    probe.setFixedHeight(int(28 * 0.5))
    probe.setFixedHeight(max(36, measured.height()))


def test_only_design_constants_are_scaled():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QSize

    probe = _Probe()
    _calls(probe, QSize(10, 10), 12)
    assert probe.calls == [True, True, True, True, True, True, False, False, False, False]


def test_buttons_and_layouts_shrink_with_the_gui_scale(monkeypatch):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget

    app = QApplication.instance() or QApplication([])
    host = QWidget()
    try:
        dpi_setup._install_pixel_scale_patch(0.7)
        button = QPushButton("Go")
        button.setFixedHeight(40)
        assert button.height() == 28
        other = QPushButton("Other")
        other.setFixedHeight(button.height())  # a measured size is not shrunk twice
        assert other.height() == 28
        label = QLabel("A long label that needs its width")
        label.setFixedWidth(400)
        need = label.minimumSizeHint().width()
        label.setFixedWidth(50)  # a size the text never fitted in stays as given
        assert label.width() == 50
        label.setFixedWidth(1000)  # shrunk, but never below the text
        assert label.width() == 700
        label.setFont(app.font())
        label.setText("W" * 80)
        need = label.minimumSizeHint().width()
        assert need > 700
        label.setFixedWidth(1000)
        assert label.width() == need
        layout = QVBoxLayout(host)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 20, 10, 0)
        assert layout.spacing() == 7
        margins = layout.contentsMargins()
        assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (7, 14, 7, 0)
        checkmark = QLabel("✓", host)  # the ✓ overlay on styled checkboxes ("did not scale with the dpi")
        checkmark.setGeometry(2, 1, 14, 14)
        assert (checkmark.x(), checkmark.y(), checkmark.width(), checkmark.height()) == (1, 1, 10, 10)
        dpi_setup._install_pixel_scale_patch(1.0)
        button.setFixedHeight(40)
        assert button.height() == 40  # back at 1.0 nothing is touched
        for widget in (button, other, label):
            widget.deleteLater()
    finally:
        dpi_setup._install_pixel_scale_patch(1.0)
        host.deleteLater()
        app.processEvents()


def test_icon_pictures_shrink_with_their_label():
    # owner: "i can see halgakos.png getting cropped as the button resizes"
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QLabel

    app = QApplication.instance() or QApplication([])
    try:
        dpi_setup._install_pixel_scale_patch(0.7)
        before = QLabel()
        before.setPixmap(QPixmap(26, 26))  # picture first, then the box
        before.setFixedSize(32, 32)
        assert (before.width(), before.height()) == (22, 22)
        assert before.pixmap().width() == 18
        before.setPixmap(QPixmap(26, 26))  # a new frame (the spinner) shrinks too
        assert before.pixmap().width() == 18
        after = QLabel()
        after.setFixedSize(90, 90)  # box first, then the picture
        after.setPixmap(QPixmap(90, 90))
        assert after.width() == 63 and after.pixmap().width() == 63
        plain = QLabel()
        plain.setPixmap(QPixmap(40, 40))  # no shrunk box: the picture is left alone
        assert plain.pixmap().width() == 40
        for widget in (before, after, plain):
            widget.deleteLater()
    finally:
        dpi_setup._install_pixel_scale_patch(1.0)
        app.processEvents()


def test_grid_row_minimums_and_code_set_fonts_follow_the_scale(monkeypatch):
    # owner: "our watch dog height doesn't scale, as empty vertical space is left at 0.7" (setRowMinimumHeight(r, 18)
    # in a loop) and "the font is almost as sharp ... but still not as sharp" (fonts set in code skipped the snap)
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication, QGridLayout, QLabel, QWidget

    app = QApplication.instance() or QApplication([])
    host = QWidget()
    monkeypatch.setattr(dpi_setup, "_stylesheet_scale_factor", 0.7)
    monkeypatch.setattr(dpi_setup, "_layout_scale", 0.7)
    try:
        dpi_setup._install_pixel_scale_patch(0.7)
        grid = QGridLayout(host)
        for row in range(3):
            grid.setRowMinimumHeight(row, 18)
        assert [grid.rowMinimumHeight(row) for row in range(3)] == [13, 13, 13]
        assert dpi_setup.px(28) == 20

        font = QFont()
        font.setPointSize(12)  # a fixed size: 12 pt * 0.7 = 11.2 px -> 11 px
        assert font.pointSizeF() == pytest.approx(8.25)
        assert font.hintingPreference() == QFont.PreferFullHinting
        measured = font.pointSizeF() + 1.05  # computed (8.25 + 1.05 = 9.3 pt)
        font.setPointSizeF(measured)  # a computed size is only snapped: 12.4 px -> 12 px
        assert font.pointSizeF() == pytest.approx(9.0)
        label = QLabel("x", host)
        loose = QFont()
        loose.setHintingPreference(QFont.PreferNoHinting)
        QFont.setPointSizeF._glossarion_original(loose, 6.3)
        label.setFont(loose)  # 8.4 px -> 8 px (smaller than 9 px already, so no floor), fully hinted
        assert label.font().pointSizeF() == pytest.approx(6.0)
        assert label.font().hintingPreference() == QFont.PreferFullHinting
    finally:
        dpi_setup._install_pixel_scale_patch(1.0)
        host.deleteLater()
        app.processEvents()


def test_spin_boxes_keep_their_number_beside_the_arrows():
    # owner: "the width of spinboxes is not affected by dpi scaling" (the 1.00 was cut off at 0.7)
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QDoubleSpinBox

    app = QApplication.instance() or QApplication([])
    try:
        dpi_setup._install_pixel_scale_patch(0.7)
        spin = QDoubleSpinBox()
        spin.setDecimals(2)
        spin.setFixedWidth(400)
        assert spin.width() == 280  # shrinks...
        need = spin.minimumSizeHint().width()
        spin.setFixedWidth(80)
        assert spin.width() == max(56, min(80, need))  # ...but never below what its number and arrows need
        spin.deleteLater()
    finally:
        dpi_setup._install_pixel_scale_patch(1.0)
        app.processEvents()


def test_default_layout_spacing_comes_from_a_scaled_style(monkeypatch):
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QStyle

    app = QApplication.instance() or QApplication([])
    previous_style = app.style().name()
    monkeypatch.setattr(dpi_setup, "_scaled_style", None)
    plain = app.style().pixelMetric(QStyle.PM_LayoutHorizontalSpacing)
    try:
        dpi_setup._install_pixel_scale_patch(0.5)
        dpi_setup._install_scaled_style(app, 0.5)
        assert app.style().pixelMetric(QStyle.PM_LayoutHorizontalSpacing) == dpi_setup._scale_length(plain, 0.5)
    finally:
        dpi_setup._install_pixel_scale_patch(1.0)
        app.setStyle(previous_style)


class _Screen:
    def __init__(self, ratio):
        self.ratio = ratio

    def devicePixelRatio(self):
        return self.ratio


class _App:
    def __init__(self, ratio):
        self.screen = _Screen(ratio)

    def primaryScreen(self):
        return self.screen


@pytest.mark.parametrize("target,ratio,expected", [(0.7, 1.0, 0.7), (1.7, 2.0, 0.85), (1.7, 1.7, 1.0), (1.0, 2.0, 0.5),
                                                   (1.5, 1.0, 1.5)])
def test_linux_checks_the_ratio_qt_really_chose(monkeypatch, target, ratio, expected):
    # Wayland, GDK_SCALE and KDE's screen factors are invisible before Qt starts: the difference goes to fonts and pixels
    monkeypatch.setattr(dpi_setup.sys, "platform", "linux")
    monkeypatch.setattr(dpi_setup, "_target_scale", target)
    assert dpi_setup._runtime_layout_scale(_App(ratio)) == pytest.approx(expected)
    monkeypatch.setattr(dpi_setup.sys, "platform", "win32")
    monkeypatch.setattr(dpi_setup, "_layout_scale", 1.0)
    assert dpi_setup._runtime_layout_scale(_App(ratio)) == 1.0  # Windows already knows its scale


def test_linux_wayland_and_gdk_scale_never_lower_the_ratio(monkeypatch):
    monkeypatch.setattr(dpi_setup.sys, "platform", "linux")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setenv("GDK_SCALE", "2")  # Qt never reads it
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert dpi_setup._get_system_dpi_scale() == 1.0
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    monkeypatch.delenv("WAYLAND_DISPLAY")
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    import subprocess

    def fake_xrdb(*args, **kwargs):
        raise FileNotFoundError("xrdb")

    monkeypatch.setattr(subprocess, "check_output", fake_xrdb)
    assert dpi_setup._get_system_dpi_scale() == 1.0  # GDK_SCALE=2 no longer halves the UI
