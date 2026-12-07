# dpi_setup.py — Cross-platform DPI-scaling bootstrap for PySide6
#
# Call  dpi_setup.configure()  ONCE, **before** importing any PySide6 modules.
# Safe to call multiple times (idempotent). Works on Windows, macOS, and Linux.
#
# What this does:
#   1. Sets QT_ENABLE_HIGHDPI_SCALING=1  → enables Qt6 native high-DPI rendering
#      (text is rasterised at the correct resolution → sharp glyphs)
#   2. Detects the OS-level DPI scale (e.g. 1.5× on a 150 % Windows display)
#   3. Sets QT_SCALE_FACTOR = desired / system_scale so the user's configured
#      factor represents the *total* scale, not an additional multiplier.
#
# The scale factor is read from config.json ("gui_scale_factor" key).
# If the file is missing or unreadable a resolution-based default is used.

import json
import os
import sys

# Force UTF-8 console output to prevent UnicodeEncodeError on Windows cp1252
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

_configured = False
_stylesheet_patch_installed = False
_stylesheet_scale_factor = 1.0
_qt_message_filter_installed = False
_previous_qt_message_handler = None
#: The part of a below-1.0 GUI scale that configure() hands to the fonts instead of Qt's device pixel ratio.
_layout_scale = 1.0
#: The total GUI scale configure() aimed for; on Linux apply_font_scale compares it with the ratio Qt really chose.
_target_scale = None
#: The pixel part of that shrink: stylesheet paddings and sizes, constant widget sizes, layout spacing (1.0 = off).
_pixel_scale = 1.0
_pixel_patch_installed = False

# Default scale factor when config.json has no value
DEFAULT_SCALE_FACTOR = 1.0
DEFAULT_FONT_SCALE = 1.0

# Chromium (used by QtWebEngine) logs noisy "Unsupported scale factor"
# warnings for arbitrary fractional device scales such as 0.92, even though
# normal Qt widgets can render at that effective scale.
_CHROMIUM_SUPPORTED_SCALE_FACTORS = (
    1.0,
    1.25,
    1.3333,
    1.4,
    1.5,
    1.8,
    2.0,
    2.5,
    3.0,
)


def _ensure_dpi_aware():
    """Make the process DPI-aware on Windows (idempotent, no-op on other platforms)."""
    # Let Qt set the Windows DPI awareness context. Calling the native Windows
    # APIs here can make Qt's later SetProcessDpiAwarenessContext call fail
    # with "Access is denied" because awareness can only be set once.
    return


def _mac_get_backing_scale_factor():
    """Return the macOS backing scale factor using CoreGraphics (ctypes).

    Uses CGMainDisplayID + backingScaleFactor via Cocoa/ObjC runtime.
    Falls back to pixel-density heuristic, then system_profiler as last resort.
    This avoids shelling out to system_profiler which can hang or crash on
    Hackintosh / non-Apple hardware (AMD CPUs, non-standard GPU kexts).

    Returns 2.0 for Retina, 1.0 for standard displays.
    """
    # ── Method 1: Cocoa NSScreen.mainScreen.backingScaleFactor via ObjC runtime ──
    try:
        import ctypes
        import ctypes.util
        objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library('objc'))

        # objc_getClass / sel_registerName / objc_msgSend
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        NSScreen = objc.objc_getClass(b'NSScreen')
        if NSScreen:
            sel_main = objc.sel_registerName(b'mainScreen')
            main_screen = objc.objc_msgSend(NSScreen, sel_main)
            if main_screen:
                sel_scale = objc.sel_registerName(b'backingScaleFactor')
                # backingScaleFactor returns CGFloat (double on 64-bit)
                objc.objc_msgSend.restype = ctypes.c_double
                scale = objc.objc_msgSend(main_screen, sel_scale)
                # Reset restype for safety
                objc.objc_msgSend.restype = ctypes.c_void_p
                if scale >= 1.0:
                    return float(scale)
    except Exception:
        pass

    # ── Method 2: CoreGraphics pixel density heuristic ──────────────────────
    try:
        import ctypes
        import ctypes.util
        cg_path = ctypes.util.find_library('CoreGraphics')
        if cg_path:
            cg = ctypes.cdll.LoadLibrary(cg_path)
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            display_id = cg.CGMainDisplayID()
            cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
            cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
            pixel_w = cg.CGDisplayPixelsWide(display_id)
            # CGDisplayScreenSize returns CGSize (two doubles: width, height in mm)
            class CGSize(ctypes.Structure):
                _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]
            cg.CGDisplayScreenSize.restype = CGSize
            cg.CGDisplayScreenSize.argtypes = [ctypes.c_uint32]
            phys = cg.CGDisplayScreenSize(display_id)
            if phys.width > 0:
                dpi = (pixel_w / phys.width) * 25.4  # mm → inches
                if dpi > 170:  # Retina threshold (~220 DPI typical)
                    return 2.0
    except Exception:
        pass

    # ── Method 3: system_profiler as last resort (shorter timeout) ──────────
    try:
        import subprocess, re as _re
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"],
            timeout=3, stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="replace")
        if _re.search(r"Resolution:.*Retina", out, _re.IGNORECASE):
            return 2.0
    except Exception:
        pass

    return 1.0


def _mac_get_screen_resolution():
    """Return (width, height) of the main macOS display using CoreGraphics.

    Uses CGMainDisplayID + CGDisplayPixelsWide/High which are reliable on all
    macOS-compatible hardware including Hackintosh / AMD CPU systems.
    Falls back to system_profiler as last resort.
    """
    # ── Method 1: CoreGraphics (fast, no subprocess, Hackintosh-safe) ──────
    try:
        import ctypes
        import ctypes.util
        cg_path = ctypes.util.find_library('CoreGraphics')
        if cg_path:
            cg = ctypes.cdll.LoadLibrary(cg_path)
            cg.CGMainDisplayID.restype = ctypes.c_uint32
            display_id = cg.CGMainDisplayID()
            cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
            cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
            cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
            cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
            width = cg.CGDisplayPixelsWide(display_id)
            height = cg.CGDisplayPixelsHigh(display_id)
            if width > 0 and height > 0:
                return (int(width), int(height))
    except Exception:
        pass

    # ── Method 2: system_profiler as last resort (shorter timeout) ──────────
    try:
        import subprocess, re as _re
        out = subprocess.check_output(
            ["system_profiler", "SPDisplaysDataType"],
            timeout=3, stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="replace")
        m = _re.search(r"Resolution:\s+(\d+)\s*x\s*(\d+)", out)
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except Exception:
        pass

    return (0, 0)


def _win_get_current_display_mode_resolution():
    """Return the primary Windows display mode in physical pixels."""
    try:
        import ctypes
        from ctypes import wintypes

        CCHDEVICENAME = 32
        CCHFORMNAME = 32
        ENUM_CURRENT_SETTINGS = -1

        class DEVMODEW(ctypes.Structure):
            _fields_ = [
                ("dmDeviceName", wintypes.WCHAR * CCHDEVICENAME),
                ("dmSpecVersion", wintypes.WORD),
                ("dmDriverVersion", wintypes.WORD),
                ("dmSize", wintypes.WORD),
                ("dmDriverExtra", wintypes.WORD),
                ("dmFields", wintypes.DWORD),
                ("dmOrientation", wintypes.SHORT),
                ("dmPaperSize", wintypes.SHORT),
                ("dmPaperLength", wintypes.SHORT),
                ("dmPaperWidth", wintypes.SHORT),
                ("dmScale", wintypes.SHORT),
                ("dmCopies", wintypes.SHORT),
                ("dmDefaultSource", wintypes.SHORT),
                ("dmPrintQuality", wintypes.SHORT),
                ("dmColor", wintypes.SHORT),
                ("dmDuplex", wintypes.SHORT),
                ("dmYResolution", wintypes.SHORT),
                ("dmTTOption", wintypes.SHORT),
                ("dmCollate", wintypes.SHORT),
                ("dmFormName", wintypes.WCHAR * CCHFORMNAME),
                ("dmLogPixels", wintypes.WORD),
                ("dmBitsPerPel", wintypes.DWORD),
                ("dmPelsWidth", wintypes.DWORD),
                ("dmPelsHeight", wintypes.DWORD),
                ("dmDisplayFlags", wintypes.DWORD),
                ("dmDisplayFrequency", wintypes.DWORD),
                ("dmICMMethod", wintypes.DWORD),
                ("dmICMIntent", wintypes.DWORD),
                ("dmMediaType", wintypes.DWORD),
                ("dmDitherType", wintypes.DWORD),
                ("dmReserved1", wintypes.DWORD),
                ("dmReserved2", wintypes.DWORD),
                ("dmPanningWidth", wintypes.DWORD),
                ("dmPanningHeight", wintypes.DWORD),
            ]

        user32 = ctypes.windll.user32
        devmode = DEVMODEW()
        devmode.dmSize = ctypes.sizeof(DEVMODEW)
        try:
            user32.EnumDisplaySettingsW.argtypes = [
                wintypes.LPCWSTR,
                wintypes.DWORD,
                ctypes.POINTER(DEVMODEW),
            ]
            user32.EnumDisplaySettingsW.restype = wintypes.BOOL
        except Exception:
            pass

        if user32.EnumDisplaySettingsW(None, ENUM_CURRENT_SETTINGS, ctypes.byref(devmode)):
            width = int(devmode.dmPelsWidth)
            height = int(devmode.dmPelsHeight)
            if width > 0 and height > 0:
                return (width, height)
    except Exception:
        pass
    return (0, 0)


def _linux_wayland_session():
    platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if platform.startswith("xcb"):
        return False
    if platform.startswith("wayland"):
        return True
    return bool(os.environ.get("WAYLAND_DISPLAY")) or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"


def _get_system_dpi_scale():
    """Return the OS-level DPI scale factor (e.g. 1.0, 1.25, 1.5, 2.0).

    Windows  → GetDpiForSystem / GetDeviceCaps
    macOS    → CoreGraphics backing scale (Hackintosh-safe, no system_profiler)
    Linux    → Xrdb / GDK_SCALE / xrandr DPI
    Fallback → 1.0
    """
    # ── Windows ────────────────────────────────────────────────────────────
    if sys.platform == "win32":
        _ensure_dpi_aware()
        try:
            import ctypes

            # Before Qt creates the application, this process may still be DPI
            # unaware. In that state GetDpiForSystem can report 96 DPI even when
            # Windows is scaling the desktop. Compare the real display mode with
            # the DPI-virtualized screen size first so QT_SCALE_FACTOR is divided
            # by the scale Qt will later apply natively.
            try:
                user32 = ctypes.windll.user32
                physical_w, physical_h = _win_get_current_display_mode_resolution()
                logical_w = int(user32.GetSystemMetrics(0))
                logical_h = int(user32.GetSystemMetrics(1))
                if physical_w > 0 and physical_h > 0 and logical_w > 0 and logical_h > 0:
                    scale_w = physical_w / logical_w
                    scale_h = physical_h / logical_h
                    scale = max(scale_w, scale_h)
                    if 1.01 <= scale <= 4.0 and abs(scale_w - scale_h) < 0.05:
                        return scale
            except Exception:
                pass

            # GetDpiForSystem (Windows 10 1607+)
            try:
                dpi = ctypes.windll.user32.GetDpiForSystem()
                if dpi > 0:
                    return dpi / 96.0
            except Exception:
                pass
            # Fallback: GetDeviceCaps(LOGPIXELSX)
            hdc = ctypes.windll.user32.GetDC(0)
            if hdc:
                dpi = ctypes.windll.gdi32.GetDeviceCaps(hdc, 88)  # LOGPIXELSX
                ctypes.windll.user32.ReleaseDC(0, hdc)
                if dpi > 0:
                    return dpi / 96.0
        except Exception:
            pass

    # ── macOS ──────────────────────────────────────────────────────────────
    elif sys.platform == "darwin":
        return _mac_get_backing_scale_factor()

    # ── Linux / X11 / Wayland ──────────────────────────────────────────────
    else:
        # Qt never reads GDK_SCALE, and on Wayland it takes the scale from the compositor, not from Xft.dpi: guessing
        # from those made the ratio too small (blurry, too large or too small UI). Report 1.0 there, so configure()
        # never pushes the ratio below the screen's own; apply_font_scale then measures the ratio Qt chose and moves
        # the difference into the fonts and pixel sizes.
        if _linux_wayland_session():
            return 1.0

        # Xft.dpi from xrdb: what Qt's X11 backend scales by
        try:
            import subprocess, re as _re
            out = subprocess.check_output(
                ["xrdb", "-query"],
                timeout=5, stderr=subprocess.DEVNULL,
            ).decode("utf-8", errors="replace")
            m = _re.search(r"Xft\.dpi:\s*(\d+)", out)
            if m:
                dpi = int(m.group(1))
                if dpi > 0:
                    return dpi / 96.0
        except Exception:
            pass

    return 1.0


def _get_screen_resolution():
    """Return (width, height) of the primary monitor using stdlib only.

    Windows  → ctypes + GetSystemMetrics
    macOS    → CoreGraphics (Hackintosh-safe, no system_profiler)
    Linux    → subprocess + xrandr
    Returns (0, 0) on failure.
    """
    width, height = 0, 0

    # ── Windows ────────────────────────────────────────────────────────────
    if sys.platform == "win32":
        _ensure_dpi_aware()
        try:
            import ctypes
            user32 = ctypes.windll.user32
            width, height = _win_get_current_display_mode_resolution()

            if width <= 0 or height <= 0:
                width = user32.GetSystemMetrics(0)
                height = user32.GetSystemMetrics(1)
        except Exception:
            pass

    # ── macOS ──────────────────────────────────────────────────────────────
    elif sys.platform == "darwin":
        width, height = _mac_get_screen_resolution()
        # CGDisplayPixelsWide/High returns logical points on Retina;
        # multiply by backing scale factor to get physical pixel count
        # so the auto-scaler correctly recognises high-DPI displays.
        backing = _mac_get_backing_scale_factor()
        width = int(width * backing)
        height = int(height * backing)

    # ── Linux / X11 ────────────────────────────────────────────────────────
    else:
        try:
            import subprocess, re as _re
            out = subprocess.check_output(
                ["xrandr", "--current"],
                timeout=5, stderr=subprocess.DEVNULL,
            ).decode("utf-8", errors="replace")
            # Match the *connected primary* line first, fall back to any connected
            m = _re.search(r"connected primary\s+(\d+)x(\d+)", out)
            if not m:
                m = _re.search(r"connected\s+(\d+)x(\d+)", out)
            if m:
                width, height = int(m.group(1)), int(m.group(2))
        except Exception:
            pass

    return width, height


def _get_default_scale_for_resolution():
    """Return a sensible default scale factor based on the primary monitor's resolution.

    Works on Windows, macOS, and Linux (no PySide6 needed).
    Falls back to DEFAULT_SCALE_FACTOR if detection fails.
    """
    try:
        width, height = _get_screen_resolution()
        if width <= 0 or height <= 0:
            return DEFAULT_SCALE_FACTOR

        if 1600 <= width < 1920:
            return 0.85
        if 1366 <= width < 1600:
            return 0.7

        # Choose scale factor based on horizontal resolution
        if width >= 3840:       # 4K (3840×2160)
            return 1.7
        elif width >= 2560:     # 1440p / QHD (2560×1440)
            return 1.15
        elif width >= 1920:     # 1080p (1920×1080)
            return 1.0
        elif width >= 900:     # 900p (1600×900)
            return 0.85            
        elif width >= 1366:     # 768p / common laptops
            return 0.7
        else:                   # 720p or lower
            return 0.62
    except Exception:
        return DEFAULT_SCALE_FACTOR


def _read_scale_factor():
    """Read gui_scale_factor from config.json (stdlib only, no PySide6)."""
    try:
        # In frozen (PyInstaller) builds, __file__ points to _MEIPASS temp dir.
        # config.json lives next to the executable, not inside the bundle.
        if getattr(sys, 'frozen', False) and hasattr(sys, 'executable'):
            base_dir = os.path.dirname(os.path.abspath(sys.executable))
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(base_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            # If auto DPI scaling is enabled, use resolution-based default
            if cfg.get("auto_dpi_scale", True):
                return _get_default_scale_for_resolution()
            val = cfg.get("gui_scale_factor", None)
            if val is None:
                return _get_default_scale_for_resolution()
            factor = float(val)
            # Clamp to sane range
            if factor < 0.5:
                factor = 0.5
            elif factor > 3.0:
                factor = 3.0
            return factor
    except Exception:
        pass
    return _get_default_scale_for_resolution()


def _read_font_scale():
    """Read gui_font_scale from config.json (stdlib only; no auto behavior)."""
    try:
        if getattr(sys, 'frozen', False) and hasattr(sys, 'executable'):
            base_dir = os.path.dirname(os.path.abspath(sys.executable))
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        cfg_path = os.path.join(base_dir, "config.json")
        if os.path.isfile(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            factor = float(cfg.get("gui_font_scale", DEFAULT_FONT_SCALE))
            if factor < 0.5:
                factor = 0.5
            elif factor > 1.5:
                factor = 1.5
            return factor
    except Exception:
        pass
    return DEFAULT_FONT_SCALE


#: Below a 1.0 GUI scale text is never made smaller than this (8 px Segoe UI was hard to read: "fonts not sharp").
_MIN_SHRUNK_FONT_PX = 9


def _shrunk_font_px(pixels, original_pixels):
    """Whole pixels (a fractional size such as 8.4 px set glyphs unevenly), and no smaller than 9 px unless the
    original size was already smaller."""
    return max(int(round(pixels)), min(_MIN_SHRUNK_FONT_PX, int(round(original_pixels))), 1)


def _format_scaled_font_size(value, unit, factor):
    scaled = max(1.0, float(value) * factor)
    if _layout_scale < 1.0:
        if unit.lower() == "px":
            return str(_shrunk_font_px(scaled, float(value)))
        pixels = _shrunk_font_px(scaled * 4 / 3, float(value) * 4 / 3)  # 96 dpi: 1 pt = 4/3 px at ratio 1.0
        return f"{pixels * 0.75:.2f}".rstrip("0").rstrip(".")
    if unit.lower() == "px":
        scaled = round(scaled)
        return str(int(scaled))
    text = f"{scaled:.2f}".rstrip("0").rstrip(".")
    return text or "1"


def _scale_stylesheet_font_sizes(style, factor):
    if not style or factor == 1.0:
        return style
    try:
        import re

        def repl(match):
            prefix, value, unit = match.groups()
            return f"{prefix}{_format_scaled_font_size(value, unit, factor)}{unit}"

        return re.sub(r"(font-size\s*:\s*)([0-9]+(?:\.[0-9]+)?)(pt|px)", repl, style, flags=re.IGNORECASE)
    except Exception:
        return style


_PIXEL_PROPERTIES = (r"(?:padding|margin)(?:-(?:top|right|bottom|left))?|(?:min-|max-)?(?:width|height)|spacing"
                     r"|border(?:-(?:top|bottom)-(?:left|right))?-radius")


def _scale_length(value, factor):
    """A pixel length times *factor*: 0, negatives and Qt's "no limit" sizes stay, a positive length stays >= 1."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 or value >= 10000:
        return value
    return max(1, int(round(value * factor)))


def _scale_stylesheet_pixels(style, factor):
    """Scale the px lengths of paddings, margins, sizes, spacing and corner radii (never border widths)."""
    if not style or factor == 1.0:
        return style
    try:
        import re

        def px(match):
            return f"{_scale_length(float(match.group(1)), factor)}px"

        def declaration(match):
            return match.group(1) + re.sub(r"(?<![\w.#-])(\d+(?:\.\d+)?)px\b", px, match.group(2), flags=re.IGNORECASE)

        return re.sub(r"((?<![\w-])(?:" + _PIXEL_PROPERTIES + r")\s*:)([^;{}]*)", declaration, style, flags=re.IGNORECASE)
    except Exception:
        return style


def _scale_stylesheet(style, font_factor, pixel_factor):
    return _scale_stylesheet_pixels(_scale_stylesheet_font_sizes(style, font_factor), pixel_factor)


def font_scale_factor():
    """The factor fonts are scaled by now (GUI font scale times the font part of the GUI scale), for code that sets
    point sizes itself."""
    return _stylesheet_scale_factor


def _install_stylesheet_font_scale_patch(factor):
    """Scale future QWidget stylesheets that hardcode font-size values (and pixel lengths, see _pixel_scale)."""
    global _stylesheet_patch_installed, _stylesheet_scale_factor
    _stylesheet_scale_factor = factor
    if _stylesheet_patch_installed:
        return
    try:
        from PySide6.QtWidgets import QWidget

        original_set_stylesheet = QWidget.setStyleSheet

        def scaled_set_stylesheet(widget, style):
            try:
                base_style = style or ""
                widget.setProperty("_glossarion_base_stylesheet", base_style)
                style = _scale_stylesheet(base_style, _stylesheet_scale_factor, _pixel_scale)
            except Exception:
                pass
            return original_set_stylesheet(widget, style)

        QWidget._glossarion_original_setStyleSheet = original_set_stylesheet
        QWidget.setStyleSheet = scaled_set_stylesheet
        _stylesheet_patch_installed = True
    except Exception:
        pass


def _rescale_existing_widget_styles(app, factor):
    """Reapply stylesheets already set before the font-scale patch was installed."""
    try:
        from PySide6.QtWidgets import QWidget

        original_set_stylesheet = getattr(QWidget, "_glossarion_original_setStyleSheet", QWidget.setStyleSheet)
        for widget in app.allWidgets():
            try:
                base_style = widget.property("_glossarion_base_stylesheet")
                if base_style is None:
                    base_style = widget.styleSheet()
                    if base_style:
                        widget.setProperty("_glossarion_base_stylesheet", base_style)
                if base_style:
                    original_set_stylesheet(widget, _scale_stylesheet(base_style, factor, _pixel_scale))
            except Exception:
                pass
    except Exception:
        pass


# ── Pixel sizes ────────────────────────────────────────────────────────────
# With the ratio held at 1.0, sizes written in pixels (button heights, fixed widths, paddings, layout spacing) would
# keep their full size while the fonts shrink. These calls get the same shrink, but only when the caller passes a
# design constant (a number, a local set to a number, an UPPER_CASE constant): sizes measured from a widget, a font
# or the screen already carry the shrink and are left alone. Buttons and labels never get smaller than their text.

_PIXEL_METHODS = ("setFixedWidth", "setFixedHeight", "setFixedSize", "setMinimumWidth", "setMinimumHeight",
                  "setMinimumSize", "setMaximumWidth", "setMaximumHeight", "setMaximumSize", "setContentsMargins",
                  "setSpacing", "setHorizontalSpacing", "setVerticalSpacing", "addSpacing", "setIconSize",
                  "setGeometry",  # setGeometry(2, 1, 14, 14): the ✓ overlays on styled checkboxes
                  "setRowMinimumHeight", "setColumnMinimumWidth", "insertSpacing")
#: Their first argument is a row, column or position, not a length: it is neither checked nor scaled.
_INDEX_FIRST_METHODS = {"setRowMinimumHeight", "setColumnMinimumWidth", "insertSpacing"}
_PIXEL_CLASSES = ("QWidget", "QLayout", "QBoxLayout", "QHBoxLayout", "QVBoxLayout", "QGridLayout", "QFormLayout",
                  "QStackedLayout", "QAbstractButton", "QPushButton", "QToolButton", "QCheckBox", "QRadioButton")
_NEUTRAL_OPS = {"PUSH_NULL", "CACHE", "PRECALL", "NOP", "EXTENDED_ARG", "BINARY_OP", "UNARY_NEGATIVE"}
_code_facts = {}
_constant_calls = {}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _code_facts_for(code):
    facts = _code_facts.get(code)
    if facts is None:
        import dis

        instructions = list(dis.get_instructions(code))
        params = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 4) + bool(code.co_flags & 8)
        stores = {}
        for index, ins in enumerate(instructions):
            if not ins.opname.startswith("STORE_FAST"):
                continue
            names = ins.argval if isinstance(ins.argval, tuple) else (ins.argval,)
            before = instructions[index - 1] if index else None
            constant = (ins.opname == "STORE_FAST" and before is not None
                        and before.opname in ("LOAD_CONST", "LOAD_SMALL_INT") and _is_number(before.argval))
            for name in names:
                stores[name] = stores.get(name, True) and constant
        const_locals = {name for name, ok in stores.items() if ok} - set(code.co_varnames[:params])
        facts = (instructions, [ins.offset for ins in instructions], const_locals)
        _code_facts[code] = facts
    return facts


def _call_args_are_constants(code, lasti, method, globals_):
    import bisect

    instructions, offsets, const_locals = _code_facts_for(code)
    # f_lasti can point at the call's inline cache entries, which dis does not list: take the instruction they follow
    index = bisect.bisect_right(offsets, lasti) - 1
    if index < 0 or instructions[index].opname not in ("CALL", "CALL_METHOD"):
        return False
    span = []
    j = index - 1
    while j >= 0 and index - j <= 40:
        ins = instructions[j]
        if ins.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR") and ins.argval == method:
            break
        span.append(ins)
        j -= 1
    else:
        return False
    span.reverse()
    if method in _INDEX_FIRST_METHODS:
        # the index (a loop variable, a number, an attribute) is one simple load: skip it
        if not span or not span[0].opname.startswith(("LOAD_FAST", "LOAD_CONST", "LOAD_SMALL_INT", "LOAD_GLOBAL",
                                                      "LOAD_DEREF", "LOAD_NAME")):
            return False
        if span[0].opname in ("LOAD_FAST_LOAD_FAST",):
            return False  # index and length fused into one load: the length is a variable
        span = span[1:]
    values = 0
    sized = False  # an inner call is only allowed for QSize(...) / QMargins(...)
    for k, ins in enumerate(span):
        op, arg = ins.opname, ins.argval
        following = span[k + 1] if k + 1 < len(span) else None
        if op in ("LOAD_CONST", "LOAD_SMALL_INT"):
            if not _is_number(arg):
                return False
            values += 1
        elif op.startswith("LOAD_FAST"):
            names = arg if isinstance(arg, tuple) else (arg,)
            if all(name in const_locals for name in names):
                values += 1
            elif names in (("QSize",), ("QMargins",)):
                sized = True
            elif (len(names) == 1 and following is not None and following.opname == "LOAD_ATTR"
                    and str(following.argval).isupper()):
                continue  # self.ROW_HEIGHT and the like: the UPPER_CASE attribute is the value
            else:
                return False
        elif op in ("LOAD_GLOBAL", "LOAD_NAME"):
            if arg in ("QSize", "QMargins"):
                sized = True
            elif str(arg).isupper() and _is_number(globals_.get(arg)):
                values += 1
            else:
                return False
        elif op == "LOAD_ATTR":
            if not str(arg).isupper():
                return False
            values += 1
        elif op == "CALL":
            if not sized:
                return False
        elif op not in _NEUTRAL_OPS:
            return False
    return values > 0


def _caller_passes_constants(frame, method):
    code = frame.f_code
    key = (code, frame.f_lasti, method)
    known = _constant_calls.get(key)
    if known is None:
        try:
            known = _call_args_are_constants(code, frame.f_lasti, method, frame.f_globals)
        except Exception:
            known = False
        _constant_calls[key] = known
    return known


def _keep_contents_visible(widget, method, original, scaled):
    """A button or label never shrinks below its text or picture (or below the size it was given)."""
    from PySide6.QtCore import QSize
    from PySide6.QtWidgets import QAbstractButton, QAbstractSpinBox, QLabel

    if not isinstance(widget, (QAbstractButton, QLabel, QAbstractSpinBox)):
        return scaled  # (a spin box's native arrows keep their size: its number must still fit beside them)
    if isinstance(widget, QLabel) and (widget.wordWrap() or not widget.pixmap().isNull()):
        return scaled  # a picture shrinks with its label (_scale_label_pixmap)
    hint = widget.minimumSizeHint()

    def floor(given, small, needed):
        if not (_is_number(given) and _is_number(small)) or small == given:
            return small
        return max(small, min(given, needed))

    if method.endswith("Width"):
        return (floor(original[0], scaled[0], hint.width()),)
    if method.endswith("Height"):
        return (floor(original[0], scaled[0], hint.height()),)
    if len(scaled) == 2:
        return (floor(original[0], scaled[0], hint.width()), floor(original[1], scaled[1], hint.height()))
    if isinstance(scaled[0], QSize):
        return (QSize(floor(original[0].width(), scaled[0].width(), hint.width()),
                      floor(original[0].height(), scaled[0].height(), hint.height())),)
    return scaled


def _scaled_args(widget, method, args, factor):
    from PySide6.QtCore import QMargins, QSize

    if method in _INDEX_FIRST_METHODS:
        return (args[0],) + tuple(_scale_length(value, factor) for value in args[1:])
    scaled = []
    for value in args:
        if isinstance(value, QSize):
            scaled.append(QSize(_scale_length(value.width(), factor), _scale_length(value.height(), factor)))
        elif isinstance(value, QMargins):
            scaled.append(QMargins(*(_scale_length(v, factor) for v in
                                     (value.left(), value.top(), value.right(), value.bottom()))))
        else:
            scaled.append(_scale_length(value, factor))
    scaled = tuple(scaled)
    if factor < 1.0 and method.startswith(("setFixed", "setMinimum")):
        scaled = _keep_contents_visible(widget, method, args, scaled)
    return scaled


def _scaled_pixmap(pixmap, factor):
    from PySide6.QtCore import Qt

    ratio = pixmap.devicePixelRatio()
    scaled = pixmap.scaled(max(1, int(round(pixmap.width() * factor))), max(1, int(round(pixmap.height() * factor))),
                           Qt.KeepAspectRatio, Qt.SmoothTransformation)
    scaled.setDevicePixelRatio(ratio)
    return scaled


def _set_scaled_label_pixmap(label, pixmap, original_set_pixmap):
    scaled = _scaled_pixmap(pixmap, _pixel_scale)
    result = original_set_pixmap(label, scaled)
    label.setProperty("_glossarion_scaled_pixmap", scaled.cacheKey())
    return result


def _scale_label_pixmap(widget):
    """A label whose box was shrunk from a design constant shrinks its picture the same way (icons were cropped)."""
    from PySide6.QtWidgets import QLabel

    if not isinstance(widget, QLabel):
        return
    widget.setProperty("_glossarion_scaled_box", True)
    pixmap = widget.pixmap()
    if pixmap.isNull() or pixmap.cacheKey() == widget.property("_glossarion_scaled_pixmap"):
        return
    original = getattr(QLabel.setPixmap, "_glossarion_original", QLabel.setPixmap)
    _set_scaled_label_pixmap(widget, pixmap, original)


def _make_set_pixmap_wrapper(original):
    def scaled_set_pixmap(self, pixmap, *args, **kwargs):
        try:
            if (_pixel_scale != 1.0 and not args and not kwargs and self.property("_glossarion_scaled_box")
                    and pixmap is not None and not pixmap.isNull()):
                return _set_scaled_label_pixmap(self, pixmap, original)
        except Exception:
            pass
        return original(self, pixmap, *args, **kwargs)

    scaled_set_pixmap.__name__ = "setPixmap"
    scaled_set_pixmap._glossarion_original = original
    return scaled_set_pixmap


def _make_pixel_wrapper(original, method):
    resizes = method.startswith(("setFixed", "setMinimum", "setMaximum", "setGeometry"))

    def scaled_call(self, *args, **kwargs):
        scaled = None
        if _pixel_scale != 1.0 and args and not kwargs:
            try:
                if _caller_passes_constants(sys._getframe(1), method):
                    scaled = _scaled_args(self, method, args, _pixel_scale)
            except Exception:
                scaled = None
        result = original(self, *(args if scaled is None else scaled), **kwargs)
        if scaled is not None and resizes:
            try:
                _scale_label_pixmap(self)
            except Exception:
                pass
        return result

    scaled_call.__name__ = method
    scaled_call._glossarion_original = original
    return scaled_call


def px(value):
    """A design length in pixels at the current GUI scale, for code that computes positions itself (closures and
    arithmetic the automatic scaling does not see). Sizes made with it are not scaled a second time."""
    return _scale_length(value, _pixel_scale)


def _snapped_point_size(points, original_points):
    """Below 1.0 the ratio is 1.0: a font is drawn in whole screen pixels, so give it a whole-pixel size."""
    return _shrunk_font_px(points * 4 / 3, original_points * 4 / 3) * 0.75


def _make_point_size_wrapper(original_set_point_size_f, method):
    def scaled_point_size(self, size, *args, **kwargs):
        if _layout_scale < 1.0 and not args and not kwargs and _is_number(size) and size > 0:
            try:
                original = float(size)
                if _caller_passes_constants(sys._getframe(1), method):
                    size = original * _stylesheet_scale_factor  # a fixed size follows the GUI scale like the rest
                from PySide6.QtGui import QFont
                self.setHintingPreference(QFont.PreferFullHinting)
                return original_set_point_size_f(self, _snapped_point_size(float(size), original))
            except Exception:
                pass
        return _point_size_originals[method](self, size, *args, **kwargs)

    scaled_point_size.__name__ = method
    scaled_point_size._glossarion_original = _point_size_originals[method]
    return scaled_point_size


_point_size_originals = {}


def _make_set_font_wrapper(original):
    def sharp_set_font(self, font, *args, **kwargs):
        if _layout_scale < 1.0 and not args and not kwargs:
            try:
                from PySide6.QtGui import QFont
                points = font.pointSizeF()
                font = QFont(font)
                font.setHintingPreference(QFont.PreferFullHinting)
                if points > 0:
                    QFont.setPointSizeF._glossarion_original(font, _snapped_point_size(points, points))
            except Exception:
                pass
        return original(self, font, *args, **kwargs)

    sharp_set_font.__name__ = "setFont"
    sharp_set_font._glossarion_original = original
    return sharp_set_font


def _install_font_patch():
    """Fonts that code sets itself (QFont.setPointSize, widget.setFont) skipped the GUI scale, the whole-pixel snap
    and full hinting below 1.0 ("the font is almost as sharp ... but still not as sharp")."""
    try:
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QWidget

        for method in ("setPointSizeF", "setPointSize"):
            original = QFont.__dict__.get(method)
            if original is None or getattr(original, "_glossarion_original", None) is not None:
                continue
            _point_size_originals[method] = original
        original_f = _point_size_originals.get("setPointSizeF")
        if original_f is not None:
            for method in tuple(_point_size_originals):
                setattr(QFont, method, _make_point_size_wrapper(original_f, method))
        original = QWidget.__dict__.get("setFont")
        if original is not None and getattr(original, "_glossarion_original", None) is None:
            QWidget.setFont = _make_set_font_wrapper(original)
    except Exception:
        pass


def _install_pixel_scale_patch(factor):
    global _pixel_scale, _pixel_patch_installed
    _pixel_scale = factor
    if _pixel_patch_installed or factor == 1.0:
        return
    _install_font_patch()
    try:
        from PySide6 import QtWidgets

        for class_name in _PIXEL_CLASSES:
            cls = getattr(QtWidgets, class_name, None)
            for method in _PIXEL_METHODS:
                original = cls.__dict__.get(method) if cls is not None else None
                if original is None or getattr(original, "_glossarion_original", None) is not None:
                    continue
                setattr(cls, method, _make_pixel_wrapper(original, method))
        original = QtWidgets.QLabel.__dict__.get("setPixmap")
        if original is not None and getattr(original, "_glossarion_original", None) is None:
            QtWidgets.QLabel.setPixmap = _make_set_pixmap_wrapper(original)
        _pixel_patch_installed = True
    except Exception:
        pass


_scaled_style = None


def _install_scaled_style(app, factor):
    """Layouts that never set their spacing or margins take them from the Qt style (as do check-box indicators and
    small icons): a proxy style scales those metrics too ("vertical and horizontal spacing is not affected by DPI")."""
    global _scaled_style
    if factor == 1.0 or _scaled_style is not None:
        return
    try:
        from PySide6.QtWidgets import QProxyStyle, QStyle, QStyleFactory

        names = ("PM_LayoutLeftMargin", "PM_LayoutTopMargin", "PM_LayoutRightMargin", "PM_LayoutBottomMargin",
                 "PM_LayoutHorizontalSpacing", "PM_LayoutVerticalSpacing", "PM_IndicatorWidth", "PM_IndicatorHeight",
                 "PM_ExclusiveIndicatorWidth", "PM_ExclusiveIndicatorHeight", "PM_SmallIconSize",
                 "PM_ButtonIconSize", "PM_ToolBarIconSize", "PM_ListViewIconSize", "PM_TabBarIconSize",
                 "PM_ScrollBarExtent", "PM_CheckBoxLabelSpacing", "PM_RadioButtonLabelSpacing")
        scaled_metrics = {getattr(QStyle, name) for name in names if hasattr(QStyle, name)}

        class _ScaledStyle(QProxyStyle):
            def pixelMetric(self, metric, option=None, widget=None):
                value = super().pixelMetric(metric, option, widget)
                if metric in scaled_metrics and _pixel_scale != 1.0:
                    return _scale_length(value, _pixel_scale)
                return value

        base = QStyleFactory.create(app.style().name())
        if base is None:
            return
        style = _ScaledStyle(base)
        app.setStyle(style)
        _scaled_style = style  # the application does not own a Python-made style: keep it alive
    except Exception:
        pass


def _runtime_layout_scale(app):
    """On Linux, compare the ratio Qt really chose with the scale configure() aimed for (Wayland, GDK_SCALE and KDE's
    per-screen factors are not visible before Qt starts) and give the difference to fonts and pixel sizes."""
    if not sys.platform.startswith("linux") or not _target_scale:
        return _layout_scale
    try:
        ratio = float(app.primaryScreen().devicePixelRatio())
    except Exception:
        return _layout_scale
    if ratio <= 0:
        return _layout_scale
    scale = _target_scale / ratio
    if abs(scale - 1.0) < 0.03:
        return 1.0
    return max(0.4, min(2.0, scale))


def apply_font_scale(app=None):
    """Apply the configured GUI font scale (and the pixel part of a GUI scale) after QApplication exists."""
    global _layout_scale
    try:
        from PySide6.QtGui import QFont
        from PySide6.QtWidgets import QApplication

        if app is None:
            app = QApplication.instance()
        if app is None:
            return DEFAULT_FONT_SCALE

        _layout_scale = _runtime_layout_scale(app)
        _install_pixel_scale_patch(_layout_scale)
        factor = _read_font_scale() * _layout_scale
        font = app.font()
        base_size = getattr(app, "_glossarion_base_font_point_size", None)
        if not base_size:
            base_size = font.pointSizeF()
            if base_size <= 0:
                base_size = float(font.pointSize() or 9)
            setattr(app, "_glossarion_base_font_point_size", base_size)

        size = max(6.0, base_size * factor)
        if _layout_scale < 1.0:
            # the ratio stays at 1.0 here, so text is drawn in whole screen pixels: snap to them and hint fully
            size = _shrunk_font_px(size * 4 / 3, base_size * _read_font_scale() * 4 / 3) * 0.75
            font.setHintingPreference(QFont.PreferFullHinting)
        else:
            font.setHintingPreference(QFont.PreferDefaultHinting)
        font.setPointSizeF(size)
        app.setFont(font)
        _install_scaled_style(app, _layout_scale)
        _install_stylesheet_font_scale_patch(factor)
        _rescale_existing_widget_styles(app, factor)
        return factor
    except Exception:
        return DEFAULT_FONT_SCALE


def _qgui_application_exists():
    """Best-effort check without importing PySide unless it is already loaded."""
    try:
        if "PySide6.QtGui" not in sys.modules and "PySide6.QtWidgets" not in sys.modules:
            return False
        from PySide6.QtGui import QGuiApplication
        return QGuiApplication.instance() is not None
    except Exception:
        return False


def _nearest_chromium_scale_factor(scale):
    """Return a Chromium-friendly device scale factor near *scale*."""
    try:
        scale = float(scale)
    except (TypeError, ValueError):
        return 1.0
    if scale <= 0:
        return 1.0
    return min(
        _CHROMIUM_SUPPORTED_SCALE_FACTORS,
        key=lambda candidate: abs(candidate - scale),
    )


def _format_chromium_scale_factor(scale):
    text = f"{float(scale):.4f}".rstrip("0").rstrip(".")
    return text or "1"


def _append_qtwebengine_chromium_flag(flag):
    """Append a QtWebEngine Chromium flag without clobbering user flags."""
    try:
        existing = os.environ.get("QTWEBENGINE_CHROMIUM_FLAGS", "").strip()
        parts = existing.split() if existing else []
        name = flag.split("=", 1)[0]
        if any(part == flag or part.startswith(name + "=") for part in parts):
            return
        parts.append(flag)
        os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = " ".join(parts)
    except Exception:
        pass


def _is_unsupported_scale_factor_message(message: object) -> bool:
    text = str(message or "").strip()
    return (
        text.startswith("Unsupported scale factor (")
        and ") detected on Display" in text
    )


def install_qt_message_filter():
    """Silence only Qt's noisy WebEngine unsupported-scale warning."""
    global _qt_message_filter_installed, _previous_qt_message_handler
    if _qt_message_filter_installed:
        return
    if os.environ.get(
            "GLOSSARION_SHOW_UNSUPPORTED_SCALE_WARNINGS", "").strip():
        return
    try:
        from PySide6.QtCore import qInstallMessageHandler

        def _handler(mode, context, message):
            if _is_unsupported_scale_factor_message(message):
                return
            previous = _previous_qt_message_handler
            if callable(previous):
                try:
                    previous(mode, context, message)
                    return
                except Exception:
                    pass
            try:
                sys.stderr.write(str(message) + "\n")
                sys.stderr.flush()
            except Exception:
                pass

        _previous_qt_message_handler = qInstallMessageHandler(_handler)
        _qt_message_filter_installed = True
    except Exception:
        pass


def _configure_qtwebengine_scale(qt_scale):
    """Keep Chromium away from unsupported fractional display scales."""
    safe_scale = _nearest_chromium_scale_factor(qt_scale)
    if abs(float(qt_scale) - safe_scale) < 0.01:
        return
    _append_qtwebengine_chromium_flag(
        "--force-device-scale-factor="
        + _format_chromium_scale_factor(safe_scale)
    )


def _configure_windows_d3d_vblank_thread():
    """Disable Qt's D3D vblank helper thread that can warn on shutdown."""
    if sys.platform != "win32":
        return
    if os.environ.get(
            "GLOSSARION_ENABLE_QT_D3D_VBLANK_THREAD", "").strip():
        return
    os.environ.setdefault("QT_D3D_NO_VBLANK_THREAD", "1")


def configure():
    """Enable Qt6 native high-DPI rendering and apply the user's scale factor.

    Must be called *before* importing any PySide6/Qt modules.
    Idempotent — subsequent calls are harmless no-ops.
    """
    global _configured
    if _configured:
        return
    _configured = True
    # Glossarion Mobile has no Qt display to configure; never probe displays
    # there (xrandr / system_profiler are subprocesses, unavailable on iOS/Android).
    try:
        import mobile_runtime
        if mobile_runtime.is_mobile():
            return
    except Exception:
        pass

    if _qgui_application_exists():
        # Qt's scale-factor policy and scale env vars are pre-QGuiApplication
        # only. If another entry point already created the app, leave it alone.
        return

    # ── Enable Qt6 native high-DPI scaling (sharp text rendering) ─────────
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"
    _configure_windows_d3d_vblank_thread()

    # Do NOT set QT_FONT_DPI — let Qt derive font DPI from the device pixel
    # ratio so glyphs are rasterised at the correct resolution (not 96 DPI
    # stretched up, which causes blurriness).
    os.environ.pop("QT_FONT_DPI", None)

    # ── Apply user-configured scale factor ────────────────────────────────
    # The user's factor is the desired *total* scale.  Qt will auto-detect
    # the system DPI (e.g. 1.5× on a 150 % Windows display), so we divide
    # out the system scale to keep the total correct.
    global _layout_scale, _target_scale
    factor = _read_scale_factor()
    system_scale = _get_system_dpi_scale()
    _target_scale = None if sys.platform == "darwin" else factor
    if sys.platform == "darwin":
        # Qt 6 handles Retina 2.0x scaling natively via
        # QT_ENABLE_HIGHDPI_SCALING; dividing by the backing factor
        # would double-downscale the UI, making it unreadably small.
        qt_scale = factor
    else:
        qt_scale = factor / system_scale if system_scale > 0.5 else factor
    qt_scale = max(0.25, min(4.0, qt_scale))
    # Qt multiplies QT_SCALE_FACTOR by the screen's own scale (Windows/Linux DPI, the macOS backing factor)
    native = system_scale if system_scale > 0.5 else 1.0
    # Below a device pixel ratio of 1.0 Qt draws on fewer pixels than the screen has: 1 px lines fall between
    # pixels, glyphs lose hinting and pixmaps are resampled, so the whole UI turns blurry. Keep the ratio at 1.0
    # there and make the rest of the shrink with fonts and pixel sizes (apply_font_scale, the stylesheet patch and the
    # pixel-size patch).
    device_ratio = qt_scale * native
    _layout_scale = 1.0
    if device_ratio < 1.0:
        _layout_scale = max(0.5, device_ratio)
        qt_scale = 1.0 / native
    os.environ["QT_SCALE_FACTOR"] = str(round(qt_scale, 4))
    _configure_qtwebengine_scale(qt_scale)

    layout_note = f", font and pixel shrink={_layout_scale:.2f}" if _layout_scale != 1.0 else ""
    print(f"✅ DPI scaling configured (target={factor}, system={system_scale:.2f}, QT_SCALE_FACTOR={qt_scale:.4f}"
          f"{layout_note})")
