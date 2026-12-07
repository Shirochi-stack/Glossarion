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
    monkeypatch.setattr(dpi_setup, "_read_font_scale", lambda: 1.0)
    monkeypatch.setattr(dpi_setup, "_layout_scale", 0.7)
    had = getattr(app, "_glossarion_base_font_point_size", None)
    base = had or app.font().pointSizeF()
    try:
        assert dpi_setup.apply_font_scale(app) == pytest.approx(0.7)
        assert app.font().pointSizeF() == pytest.approx(max(6.0, base * 0.7))
    finally:
        monkeypatch.setattr(dpi_setup, "_layout_scale", 1.0)
        dpi_setup.apply_font_scale(app)
