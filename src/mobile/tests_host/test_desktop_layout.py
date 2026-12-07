"""Desktop windows use the extra space (owner, 2026-12-04): larger size classes, density tokens, capped and
centred bodies, the compact settings look, desktop shortcuts and right-click menus, the remembered window.

One UI codebase: every screen adapts through the shared size class and density tokens; no desktop copies of
screens. Phones and foldables keep their layouts (the phone / large-phone / tablet values are pinned here).
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
UI_DIR = APP_DIR / "glossarion_mobile" / "ui"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from glossarion_mobile import desktop_window  # noqa: E402
from glossarion_mobile.ui import responsive, tokens  # noqa: E402
from glossarion_mobile.ui.responsive import SizeClass  # noqa: E402


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


needs_flet = pytest.mark.skipif(not (_has("flet") and _has("msgpack")), reason="flet/msgpack not installed")

_UF_SPEC = importlib.util.spec_from_file_location("_glossarion_uf_helpers_desktop",
                                                  Path(__file__).with_name("test_ui_foundations.py"))
_UF = importlib.util.module_from_spec(_UF_SPEC)
_UF_SPEC.loader.exec_module(_UF)
storage = _UF.storage
app_env = _UF.app_env

#: phone, foldable (the tablet class: an unfolded foldable / small tablet), large (desktop), extra large
WIDTHS = {"phone": 412, "foldable": 1000, "large": 1300, "extra_large": 1800}


@pytest.fixture(autouse=True)
def _reset_current_class():
    yield
    responsive.set_current_size_class(SizeClass.PHONE)
    for name in responsive.PANE_LIMITS:  # dragged pane widths are per process: never leak into the next test
        responsive.set_pane_width(name, None)


# ==========================================================================
# Size classes and density tokens
# ==========================================================================


@pytest.mark.parametrize("width, expected", [
    (0, SizeClass.PHONE), (599, SizeClass.PHONE), (600, SizeClass.LARGE_PHONE), (899, SizeClass.LARGE_PHONE),
    (900, SizeClass.TABLET), (1199, SizeClass.TABLET), (1200, SizeClass.WIDE), (1599, SizeClass.WIDE),
    (1600, SizeClass.EXTRA_WIDE), (3840, SizeClass.EXTRA_WIDE),
])
def test_size_class_thresholds_follow_material_3(width, expected):
    # wide = Material 3 "large" (1200-1599), extra wide = "extra-large" (>= 1600)
    assert responsive.size_class_for(width) is expected
    assert responsive.EXTRA_WIDE_MIN == 1600 and responsive.WIDE_MIN == 1200


def test_wide_and_extra_wide_share_the_desktop_behaviour():
    for cls in (SizeClass.WIDE, SizeClass.EXTRA_WIDE):
        assert cls.wide and cls.persistent_sidebar and responsive.is_wide(cls) and responsive.is_wide(cls.value)
    for cls in (SizeClass.PHONE, SizeClass.LARGE_PHONE, SizeClass.TABLET):
        assert not cls.wide and not responsive.is_wide(cls.value)
    assert not responsive.is_wide(None) and not responsive.is_wide("nonsense")


def test_phone_and_foldable_layouts_are_unchanged():
    phone, large, tablet = (responsive.layout_for(w) for w in (412, 700, 1000))
    assert (phone.gutter, large.gutter, tablet.gutter) == (12, 16, 24)
    assert (phone.chat_max_width, large.chat_max_width, tablet.chat_max_width) == (None, 760, 860)
    assert tablet.sidebar_width == 300 and tablet.side_panel_width == 380 and not tablet.wide
    assert phone.content_max_width is None and large.content_max_width is None and tablet.content_max_width is None
    wide = responsive.layout_for(1300)
    # desktop windows: the chat fills the main area (owner 2026-12-06: it "doesn't fully expand on desktop")
    assert wide.sidebar_width == 320 and wide.chat_max_width is None and wide.output_row == "full"


def test_extra_wide_layout_uses_more_room():
    xl = responsive.layout_for(1800)
    assert xl.size_class is SizeClass.EXTRA_WIDE and xl.wide and xl.persistent_sidebar
    assert xl.sidebar_width == tokens.SIZES["sidebar_extra_wide"] == 340
    assert xl.chat_max_width is None and xl.chat_width > responsive.layout_for(1300).chat_width
    assert xl.gutter == 32 and xl.output_row == "full"
    # screen bodies fill the main area on every class (owner 2026-12-06: Tools "doesn't fully expand")
    assert responsive.content_max_width(SizeClass.WIDE) is None
    assert responsive.content_max_width("extra_wide") is None
    assert responsive.content_max_width(SizeClass.TABLET) is None
    assert responsive.master_width(SizeClass.WIDE) < responsive.master_width(SizeClass.EXTRA_WIDE)


def test_density_tokens_per_size_class():
    names = {cls: tokens.density(cls).name for cls in SizeClass}
    assert names == {SizeClass.PHONE: "touch", SizeClass.LARGE_PHONE: "touch", SizeClass.TABLET: "medium",
                     SizeClass.WIDE: "desktop", SizeClass.EXTRA_WIDE: "desktop"}
    for cls in SizeClass:
        dens = cls.density
        assert dens is tokens.DENSITY[cls.value]
        # readable everywhere (the compact reference: ~14 px body, ~12 px descriptions); rows stay touchable
        assert dens.body_size == 14 and dens.desc_size == 12 and dens.row_min >= 48
    phone, tablet, wide = (tokens.density(c) for c in ("phone", "tablet", "wide"))
    # phones are the tightest, the foldable sits in between, desktop windows get the widest padding
    assert phone.row_v <= tablet.row_v <= wide.row_v and phone.row_h < tablet.row_h < wide.row_h
    assert phone.card_gap < tablet.card_gap < wide.card_gap
    assert phone.nav_row >= 48 > wide.nav_row  # touch targets on phones; a dense nav list on desktop
    assert tokens.SIZES["hit_target"] == 48  # icon buttons keep their touch target on every class
    assert tokens.density("unknown") is tokens.DENSITY["phone"]


def test_current_density_follows_the_live_size_class():
    assert responsive.set_current_size_class("extra_wide") is SizeClass.EXTRA_WIDE
    assert responsive.current_size_class() is SizeClass.EXTRA_WIDE and responsive.current_density().name == "desktop"
    responsive.set_current_size_class(SizeClass.TABLET)
    assert responsive.current_density().name == "medium"
    assert responsive.set_current_size_class("bogus") is SizeClass.PHONE


# ==========================================================================
# One UI codebase: no desktop copies of screens
# ==========================================================================

#: ``desktop_import.py`` is the "Import from the desktop app" Settings page (it reads the PySide app's config),
#: not a desktop variant of a screen.
_ALLOWED_DESKTOP_NAMES = {"desktop_import.py"}


def test_no_desktop_only_screen_modules():
    offenders = [str(p.relative_to(UI_DIR)) for p in UI_DIR.rglob("*.py")
                 if re.search(r"desktop|_wide\b|tablet_", p.stem, re.I) and p.name not in _ALLOWED_DESKTOP_NAMES]
    assert not offenders, f"desktop / tablet copies of UI modules (adapt the shared screen instead): {offenders}"


def test_no_platform_forks_of_screens():
    """Screens adapt through the size class and density, never through a per-platform screen class."""
    pattern = re.compile(r"class\s+\w*(Desktop|Windows|MacOS|Linux)\w*(Screen|View|Page)\b")
    offenders = [str(p.relative_to(UI_DIR)) for p in UI_DIR.rglob("*.py")
                 if p.name not in _ALLOWED_DESKTOP_NAMES and pattern.search(p.read_text("utf-8"))]
    assert not offenders, offenders


def test_shared_heading_and_dialog_builders_replace_the_copies():
    """The section heading / titled card / dialog width builders live once in ui/components."""
    copies = []
    for path in UI_DIR.rglob("*.py"):
        text = path.read_text("utf-8")
        rel = str(path.relative_to(UI_DIR)).replace("\\", "/")
        if rel in ("components/section_card.py", "components/dialogs.py"):
            continue
        if re.search(r'ft\.Text\([^()]*TITLE_SMALL, color=ft\.Colors\.PRIMARY', text):
            copies.append(f"{rel}: heading")
        if 'width=tokens.SIZES["dialog_max"], content=' in text:
            copies.append(f"{rel}: dialog width")
    # one dynamic heading (the plan card's chapter count, updated in place) keeps its own Text
    assert copies == ["chat/plan_card.py: heading"], copies


# ==========================================================================
# Shared components: MaxWidthBox, SectionCard, context menus
# ==========================================================================


@needs_flet
def test_max_width_box_caps_and_centres():
    import flet as ft

    from glossarion_mobile.ui.components.content_width import MaxWidthBox, refit

    body = ft.Text("body")
    box = MaxWidthBox(body, 1000, available=900)
    assert not box.capped and box.inner.expand and box.inner.width is None
    assert box.control.alignment == ft.MainAxisAlignment.CENTER and box.inner.content is body
    assert box.fit(1400, push=False) and box.capped and box.inner.width == 1000 and not box.inner.expand
    assert not box.fit(1500, push=False)  # still capped: nothing to do
    detail = MaxWidthBox(ft.Text("detail"), 880, available=1460, offset=300)  # a detail pane beside a master
    assert detail.capped
    refit(main=1000)
    assert not box.capped and not detail.capped  # 1000 - 300 dp is narrower than the page
    card = MaxWidthBox(ft.Text("welcome"), 880, room="page", available=1800, card=True)
    assert card.capped and card.inner.border is not None and card.inner.border_radius == tokens.RADII["card"]
    assert card.fit(900, push=False) and card.inner.border is None  # the margins no longer fit: a full column


@needs_flet
def test_capped_body_only_caps_on_desktop_widths():
    import flet as ft

    from glossarion_mobile.ui.screens.base import Screen, capped_body

    class Plain(Screen):
        def build_body(self):
            return ft.Text("plain")

    class Full(Plain):
        content_width = "full"

    class Card(Plain):
        content_width = 880
        content_card = True

    assert isinstance(capped_body(Plain(), 412, None), ft.Text)  # phones / foldables: no cap
    plain = Plain()
    wrapped = capped_body(plain, 1460, tokens.SIZES["content_max_extra_wide"])
    assert isinstance(wrapped, ft.Row) and plain.width_box.capped
    assert isinstance(capped_body(Full(), 1460, 1240), ft.Text)
    card = Card()
    capped_body(card, 1800, None, room="page")
    assert card.width_box.capped and card.width_box.card and card.width_box.max_width == 880


@needs_flet
def test_section_card_compact_look_divided_rows_and_flat_mode():
    import flet as ft

    from glossarion_mobile.ui.components.section_card import SectionCard, divided, section_heading, section_title

    rows = [ft.Text("a"), ft.Text("b"), ft.Text("c")]
    card = SectionCard(title="Models", children=rows, divided=True)
    assert card.border is not None and card.border_radius == tokens.RADII["card"] and card.padding == 0
    header, line, body = card.content.controls
    # the softened look (owner, 2026-12-05): no line under the header, a faint inset separator between rows
    assert header.visible and not line.visible and card.title_text.weight == ft.FontWeight.W_600
    assert body.controls[1].leading_indent == 16 and body.controls[1].trailing_indent == 16
    assert [type(c).__name__ for c in body.controls] == ["Text", "Divider", "Text", "Divider", "Text"]
    # the desktop categories list keeps the soft card: surface, edge and separators (owner 2026-12-07)
    assert card.set_flat(True) and card.border is not None and card.bgcolor is not None and not line.visible
    assert all(c.visible is not False for c in body.controls if isinstance(c, ft.Divider))
    assert card.set_flat(False) and card.border is not None and not card.set_flat(False)
    untitled = SectionCard(children=[ft.Text("x")])
    assert not untitled.header.visible and not untitled.header_divider.visible
    assert len(divided([ft.Text("1"), ft.Text("2")])) == 3
    assert section_title("T").color == ft.Colors.PRIMARY and section_heading("T").content.value == "T"


@needs_flet
def test_density_drives_the_shared_card_and_setting_rows():
    from glossarion_mobile.ui.components.section_card import SectionCard

    paddings = {}
    for cls in ("phone", "tablet", "extra_wide"):
        responsive.set_current_size_class(cls)
        card = SectionCard(title="T", children=[])
        paddings[cls] = card.header.padding.left
    assert paddings == {"phone": 12, "tablet": 16, "extra_wide": 20}


@needs_flet
def test_right_click_opens_the_long_press_menu():
    import flet as ft

    from glossarion_mobile.ui.components.context_menu import context_menu

    calls = []
    content = ft.Text("row")
    wrapped = context_menu(content, lambda e: calls.append(e))
    assert isinstance(wrapped, ft.GestureDetector) and wrapped.content is content
    assert wrapped.on_secondary_tap is not None and wrapped.on_tap is None and wrapped.on_long_press is None
    wrapped.on_secondary_tap("event")
    assert calls == ["event"]
    assert context_menu(content, None) is content


def test_long_press_rows_are_wired_for_right_click():
    wired = {
        "shell/drawer.py": "self._long_press(c)",  # chats in the sidebar
        "library/book_card.py": "self._long",  # Library cards and rows
        "chat/messages.py": "on_long_press(self)",  # chat messages and attachment cards
        "glossary/home.py": "self.open_row_sheet(r)",  # glossary list rows
        "settings/tiles.py": "self._on_long_press",  # settings rows
    }
    for rel, handler in wired.items():
        text = (UI_DIR / rel).read_text("utf-8")
        assert "context_menu(" in text and handler in text, rel


# ==========================================================================
# Desktop shortcuts
# ==========================================================================


def test_desktop_shortcut_commands():
    from glossarion_mobile.ui.keyboard import command_for

    assert command_for("F", ctrl=True) == "search" and command_for("f", meta=True) == "search"
    assert command_for(",", ctrl=True) == "settings" and command_for("Comma", meta=True) == "settings"
    assert command_for("Escape") == "escape"
    assert command_for("F") is None and command_for("F", ctrl=True, alt=True) is None
    assert command_for("F", ctrl=True, shift=True) is None and command_for("Escape", ctrl=True) is None


def test_shortcuts_run_against_what_is_on_screen():
    from glossarion_mobile.ui.keyboard import KeyboardShortcuts

    navigated, searched = [], []

    class Panel:
        is_open, pinned = True, False

        def close(self):
            self.is_open = False

    top = types.SimpleNamespace(keyboard_search=lambda: searched.append("screen"))
    drawer = types.SimpleNamespace(keyboard_search=lambda: searched.append("chats"))
    shell = types.SimpleNamespace(top_screen=None, drawer=drawer, side_panel=Panel(), current_route="/")
    app = types.SimpleNamespace(shell=shell, navigate_to=lambda name: navigated.append(name))
    keys = KeyboardShortcuts(app)
    ev = lambda key, **mods: types.SimpleNamespace(key=key, ctrl=mods.get("ctrl", False), meta=False,  # noqa: E731
                                                   alt=False, shift=False)
    assert keys.on_keyboard_event(ev("F", ctrl=True)) == "search" and searched == ["chats"]
    shell.top_screen = top
    keys.on_keyboard_event(ev("F", ctrl=True))
    assert searched == ["chats", "screen"]
    assert keys.on_keyboard_event(ev(",", ctrl=True)) == "settings" and navigated == ["settings"]
    shell.current_route = "/settings"
    assert keys.on_keyboard_event(ev(",", ctrl=True)) is None and navigated == ["settings"]
    assert keys.on_keyboard_event(ev("Escape")) == "escape" and not shell.side_panel.is_open
    assert keys.on_keyboard_event(ev("Escape")) is None  # nothing left to close (dialogs close themselves)
    assert keys.on_keyboard_event(ev("=", ctrl=True)) is None  # zoom: no Reader / chat target here


def test_screens_answer_ctrl_f():
    for rel, cls in (("settings/settings_home.py", "SettingsHome"), ("library/home.py", "LibraryScreen"),
                     ("reader/reader_view.py", "ReaderScreen"), ("shell/drawer.py", "ChatDrawer")):
        text = (UI_DIR / rel).read_text("utf-8")
        assert "def keyboard_search(self)" in text, rel


# ==========================================================================
# The window: 1280 x 800 on first launch, size / position / maximised remembered
# ==========================================================================


def _page(platform):
    return types.SimpleNamespace(platform=types.SimpleNamespace(value=platform), web=False)


def test_first_window_is_1280_by_800_centred_and_clamped(tmp_path, monkeypatch):
    monkeypatch.setenv("FLET_PLATFORM", "windows")
    plan = desktop_window.window_plan(_page("windows"), tmp_path, screen=(2560, 1400))
    assert (plan["width"], plan["height"], plan["center"]) == (1280, 800, True) and "left" not in plan
    small = desktop_window.window_plan(_page("windows"), tmp_path, screen=(1024, 700))
    assert small["width"] == 1024 - desktop_window.SCREEN_MARGIN and small["height"] == 700 - desktop_window.SCREEN_MARGIN


def test_window_size_position_and_maximised_state_are_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("FLET_PLATFORM", "windows")
    desktop_window._LAST_WRITE[:] = [0.0, None]
    assert desktop_window.remember(tmp_path, 1500, 900, left=120, top=80, maximized=False, force=True)
    plan = desktop_window.window_plan(_page("windows"), tmp_path, screen=(2560, 1400))
    assert (plan["width"], plan["height"], plan["left"], plan["top"]) == (1500, 900, 120, 80)
    assert "center" not in plan and not plan.get("maximized")
    # maximised: the restored size and spot stay what they were
    assert desktop_window.remember(tmp_path, 2560, 1400, left=0, top=0, maximized=True, force=True)
    state = json.loads((tmp_path / desktop_window.STATE_FILE).read_text("utf-8"))
    assert state == {"width": 1500, "height": 900, "left": 120, "top": 80, "maximized": True}
    plan = desktop_window.window_plan(_page("windows"), tmp_path, screen=(2560, 1400))
    assert plan["maximized"] and plan["width"] == 1500
    # a saved spot on a monitor that is gone: centred instead
    assert desktop_window.remember(tmp_path, 1400, 850, left=5000, top=80, maximized=False, force=True)
    plan = desktop_window.window_plan(_page("windows"), tmp_path, screen=(2560, 1400))
    assert plan["center"] and "left" not in plan
    assert desktop_window.saved_size(tmp_path) == (1400, 850)


# ==========================================================================
# The real app at phone, foldable, large and extra-large widths
# ==========================================================================


def _width_box(screen):
    box = getattr(screen, "width_box", None)
    return bool(box is not None and box.capped)


@needs_flet
@pytest.mark.parametrize("name", list(WIDTHS))
def test_shell_and_chat_at_each_width(app_env, name):
    async def scenario():
        width = WIDTHS[name]
        _m, conn, session, page, app = await _UF._start("android", width=width)
        try:
            shell = app.shell
            assert responsive.current_size_class() is shell.size_class
            await _UF._wait(lambda: app.chat_view.bound)
            chat = shell.chat_layout()
            # desktop windows: the chat fills the main area (no 860 / 960 dp column)
            expected = {"phone": (False, 412.0), "foldable": (True, 700.0), "large": (True, None),
                        "extra_large": (True, None)}[name]
            assert shell.tablet == expected[0]
            if expected[1] is None:
                assert chat.chat_max_width is None and chat.chat_width > 860
            else:
                assert chat.chat_width == expected[1]
            if shell.tablet:
                assert shell.sidebar.width == {"foldable": 300, "large": 320, "extra_large": 340}[name]
                assert shell.side_panel.pin_button.visible == (name in ("large", "extra_large"))
            else:
                assert page.views[0].drawer is not None  # phones: the modal drawer
        finally:
            await _UF._stop(app)

    asyncio.run(scenario())


@needs_flet
@pytest.mark.parametrize("name", list(WIDTHS))
def test_settings_at_each_width(app_env, name):
    async def scenario():
        _m, conn, session, page, app = await _UF._start("android", width=WIDTHS[name])
        try:
            await app.navigate("/settings")
            home = app.shell.top_screen
            assert type(home).__name__ == "SettingsHome" and home.content_width == "full"
            wide = name in ("large", "extra_large")
            assert home.md.two_pane == wide
            cards = home.group_cards()
            assert cards and all(card.flat == wide for card in cards)  # desktop: a categories sidebar
            assert all(card.divided and card.padding == 0 for card in cards)
            if wide:  # the categories pane takes its share of the main area (Flet Mini: no fat third column)
                main = app.shell._main_available_width()
                assert home.md.master_width == responsive.master_width(app.shell.size_class, main)
                assert home.md.master_width >= responsive.master_width(app.shell.size_class)
            if not home.section_tiles:
                pytest.skip("settings schema not available")
            section_id = next(iter(home.section_tiles))
            home.open_section(section_id)
            if wide:
                assert home.md.footer.visible and home.footer_status.value == "Auto-saved"
                box = home.detail_box  # the section's cards stay centred, 880 dp growing with a wide pane
                assert box is not None
                assert tokens.SIZES["settings_page_max"] <= box.max_width <= tokens.SIZES["settings_page_max_wide"]
                room = WIDTHS[name] - app.shell.layout.sidebar_width - home.md.master_width
                assert box.capped == (room > box.max_width) and box.capped == (name == "extra_large")
            else:
                assert await _UF._wait(lambda: app.shell.current_route == f"/settings/s/{section_id}")
                page_screen = app.shell.top_screen
                cards = [c for c in page_screen.list_view.controls if type(c).__name__ == "SectionCard"]
                assert cards and all(c.divided for c in cards)  # the settings rows sit in bordered cards
        finally:
            await _UF._stop(app)

    asyncio.run(scenario())


@needs_flet
@pytest.mark.parametrize("name", list(WIDTHS))
def test_library_and_welcome_at_each_width(app_env, name):
    async def scenario():
        _m, conn, session, page, app = await _UF._start("android", width=WIDTHS[name])
        try:
            await app.navigate("/library")
            library = app.shell.top_screen
            assert type(library).__name__ == "LibraryScreen"
            # the Library fills the main area on every width (no content max any more)
            assert not _width_box(library)
            await app.navigate("/welcome")
            welcome = app.shell.top_screen
            if type(welcome).__name__ != "WelcomeScreen":
                pytest.skip("welcome flow not installed")
            # a centred column on desktop windows, on the page background (no card); the phone column elsewhere
            assert _width_box(welcome) == (name in ("foldable", "large", "extra_large"))
            if _width_box(welcome):  # 70 % of the window, never below 880 dp, no upper cap
                from glossarion_mobile.ui.screens import welcome as W

                assert not welcome.width_box.card
                expected = max(W.WELCOME_CARD_MIN, min(W.WELCOME_CARD_MAX, WIDTHS[name] * W.WELCOME_CARD_SHARE))
                assert welcome.width_box.max_width == pytest.approx(expected)
        finally:
            await _UF._stop(app)

    asyncio.run(scenario())


@needs_flet
def test_resizing_switches_layouts_live(app_env):
    async def scenario():
        _m, conn, session, page, app = await _UF._start("android", width=900)
        try:
            await app.navigate("/settings")
            home = app.shell.top_screen
            assert not home.md.two_pane
            for width, cls, two in ((1300, SizeClass.WIDE, True), (1800, SizeClass.EXTRA_WIDE, True),
                                    (1000, SizeClass.TABLET, False), (412, SizeClass.PHONE, False),
                                    (1700, SizeClass.EXTRA_WIDE, True)):
                await session.dispatch_event(page._i, "resize", {"width": width, "height": 800})
                assert app.shell.size_class is cls and responsive.current_size_class() is cls
                assert home.md.two_pane == two and all(c.flat == two for c in home.group_cards())
            assert app.shell.sidebar.width == 340
            await app.navigate("/library")
            library = app.shell.top_screen
            assert not _width_box(library)  # screen bodies fill the main area on desktop windows
            await session.dispatch_event(page._i, "resize", {"width": 1250, "height": 800})  # inside the wide class
            assert not _width_box(library)
        finally:
            await _UF._stop(app)

    asyncio.run(scenario())


# ==========================================================================
# Flet Mini on a desktop display (owner, v9.15.26 draft): the window's room is used, no sideways scroll bars
# ==========================================================================


def test_master_width_grows_with_the_main_area():
    """Problem 6: the Settings categories pane stayed 300 / 340 dp while the section pane took every extra dp
    ("a fat 3rd column"); with the main area it now takes its share, between the base width and master_max."""
    wide, extra = SizeClass.WIDE, SizeClass.EXTRA_WIDE
    assert responsive.master_width(wide) == tokens.SIZES["master_wide"]  # no room given: the base, as before
    assert responsive.master_width(wide, 960) == tokens.SIZES["master_wide"]  # a 1280 dp window: 30 % < base
    assert responsive.master_width(wide, 1280) == int(1280 * responsive.MASTER_SHARE)  # a 1600 dp window
    assert responsive.master_width(extra, 1580) == tokens.SIZES["master_max"]  # 1920 dp: capped
    assert responsive.master_width(extra, 1300) == int(1300 * responsive.MASTER_SHARE)
    assert responsive.master_width(extra, 900) == tokens.SIZES["master_extra_wide"]
    widths = [responsive.master_width(extra, room) for room in range(1200, 2600, 100)]
    assert widths == sorted(widths)  # grows (never shrinks) as the window grows


@needs_flet
def test_fluid_cap_and_callable_offset():
    import flet as ft

    from glossarion_mobile.ui.components.content_width import FluidCap, MaxWidthBox, refit

    cap = FluidCap(880, 0.7, 1240)
    assert cap(600) == 880 and cap(1400) == pytest.approx(980) and cap(3000) == 1240 and float(cap) == 880
    card = MaxWidthBox(ft.Text("welcome"), cap, room="page", available=1280, card=True)
    assert card.capped and card.max_width == 880 and card.inner.width == 880
    assert card.fit(1920, push=False) and card.inner.width == 1240  # a larger window: the card grows
    assert card.fit(1600, push=False) and card.inner.width == pytest.approx((1600 - 48) * 0.7)
    assert card.fit(900, push=False) and not card.capped and card.inner.expand  # phone column again
    master = {"width": 300.0}
    detail = MaxWidthBox(ft.Text("detail"), 880, available=1300, offset=lambda: master["width"])
    assert detail.capped  # 1300 - 300 > 880
    master["width"] = 440.0
    refit(main=1300)
    assert not detail.capped  # the offset followed the master pane: 1300 - 440 < 880


@needs_flet
def test_fluid_master_detail_follows_refit():
    import flet as ft

    from glossarion_mobile.ui.components.content_width import refit
    from glossarion_mobile.ui.components.master_detail import MasterDetail

    responsive.set_current_size_class(SizeClass.EXTRA_WIDE)
    md = MasterDetail(ft.Text("list"), two_pane=True, master_width=340, fluid=True)
    fixed = MasterDetail(ft.Text("list"), two_pane=True, master_width=340)
    refit(main=1400)
    assert md.master_width == int(1400 * responsive.MASTER_SHARE) and md.master_pane.width == md.master_width
    assert fixed.master_width == 340  # not fluid: as before
    refit(main=2400)
    assert md.master_width == tokens.SIZES["master_max"]
    md.set_two_pane(False)
    refit(main=1300)
    assert md.master_width == tokens.SIZES["master_max"]  # single pane: nothing to fit


@needs_flet
def test_flow_rows_wrap_from_the_tablet_class_and_scroll_on_phones():
    """Problem 7: chip rows scrolled sideways everywhere, so a desktop window drew a horizontal scroll bar under
    them (Settings' Modified · Locked · Advanced · Save · Backup · Move, the Log's filters in a job's details)."""
    import flet as ft

    from glossarion_mobile.ui.components import flow_row as F

    assert not F.wraps(SizeClass.PHONE) and not F.wraps(SizeClass.LARGE_PHONE)
    assert F.wraps(SizeClass.TABLET) and F.wraps(SizeClass.WIDE) and F.wraps("extra_wide")
    responsive.set_current_size_class(SizeClass.PHONE)
    row = F.flow_row([ft.Chip(label=ft.Text("a")), ft.Chip(label=ft.Text("b"))], spacing=4)
    assert not row.wrap and row.scroll == ft.ScrollMode.AUTO and row.run_spacing == 4
    assert F.reflow(SizeClass.WIDE) >= 1 and row.wrap and row.scroll is None
    assert F.reflow(SizeClass.EXTRA_WIDE) == 0 or row.wrap  # already wrapping: unchanged
    F.reflow(SizeClass.PHONE)
    assert not row.wrap and row.scroll == ft.ScrollMode.AUTO
    responsive.set_current_size_class(SizeClass.WIDE)
    assert F.flow_row([]).wrap


@needs_flet
def test_log_console_and_settings_chip_rows_are_flow_rows():
    from glossarion_mobile.services.dispatcher import LogBuffer
    from glossarion_mobile.ui.components import flow_row as F
    from glossarion_mobile.ui.components.log_console import LogConsole

    responsive.set_current_size_class(SizeClass.WIDE)
    console = LogConsole(buffer=LogBuffer(10, name="t"), dispatcher=None, list_height=200)
    assert console.filter_row in F.live_rows() and console.filter_row.wrap and console.filter_row.scroll is None
    responsive.set_current_size_class(SizeClass.PHONE)
    phone = LogConsole(buffer=LogBuffer(10, name="t2"), dispatcher=None, list_height=200)
    assert not phone.filter_row.wrap and phone.filter_row.scroll is not None  # phones: sideways, as before
    src = (UI_DIR / "settings" / "search.py").read_text(encoding="utf-8")
    assert "flow_row(list(self.filter_chips.values())" in src
    for rel in ("screens/keys.py", "sheets/model_sheet.py", "screens/model_manager.py"):
        assert "flow_row(" in (UI_DIR / rel).read_text(encoding="utf-8"), rel


@needs_flet
def test_model_picker_field_fills_its_row():
    """Problem 4: Welcome page 1's Model field kept the TextField's intrinsic width (half the row) on a desktop
    window, beside a full-width API key field."""
    import flet as ft

    from glossarion_mobile.ui.sheets.model_sheet import ModelPicker

    picker = ModelPicker(value="gpt-4o", label="Model")
    assert picker.field.expand and isinstance(picker.content.controls[0], ft.Row)
    assert picker.content.controls[0].controls == [picker.field]


@needs_flet
def test_settings_panes_follow_a_resize_inside_the_class(app_env):
    async def scenario():
        _m, conn, session, page, app = await _UF._start("android", width=1300)
        try:
            await app.navigate("/settings")
            home = app.shell.top_screen
            if not home.section_tiles:
                pytest.skip("settings schema not available")
            home.open_section(next(iter(home.section_tiles)))
            seen = []
            for width in (1300, 1600, 1920, 2400, 1600):
                await session.dispatch_event(page._i, "resize", {"width": width, "height": 1000})
                main = app.shell._main_available_width()
                assert home.md.master_width == responsive.master_width(app.shell.size_class, main)
                box = home.detail_box
                assert box.offset == home.md.master_width
                assert box.capped == (main - home.md.master_width > box.max_width)
                seen.append(home.md.master_width)
            assert seen[0] < seen[1] < seen[2] <= seen[3] and seen[4] == seen[1]
            # the chip row under the search field wraps on desktop windows (no sideways scroll bar)
            assert home.quick_row.wrap and home.quick_row.scroll is None
            await session.dispatch_event(page._i, "resize", {"width": 412, "height": 900})
            assert not home.quick_row.wrap and home.quick_row.scroll is not None  # phones: as before
        finally:
            await _UF._stop(app)

    asyncio.run(scenario())


@needs_flet
def test_reader_text_column_is_capped_only_on_wide_windows():
    from glossarion_mobile.ui.reader.fallback_view import TEXT_COLUMN_MAX, FallbackPage

    noop = lambda *a: None  # noqa: E731
    page = FallbackPage(on_tap_zone=noop, on_pinch=noop, on_pinch_end=noop, on_paragraph=noop, on_scroll=noop)
    page.set_size(840, 900)  # an unfolded foldable: the margins only, as before
    assert page.side_padding() == 16 and page.list_view.padding.left == 16
    page.text_max = TEXT_COLUMN_MAX
    page.set_size(1400, 900)  # a desktop window: the column stays TEXT_COLUMN_MAX wide and centred
    assert page.list_view.padding.left == page.list_view.padding.right == (1400 - TEXT_COLUMN_MAX) / 2
    page.set_size(700, 900)  # narrower than the cap: back to the margins
    assert page.list_view.padding.left == 16


# ==========================================================================
# Resizable panes (owner 2026-12-07, Flet Mini on desktop): drag the sidebar and the SidePanel; the Chat settings
# panel is wider on a full-screen window. Shared code: phones keep the modal drawer and no SidePanel.
# ==========================================================================


def test_side_panel_grows_with_a_desktop_window_and_stays_380_on_tablets():
    assert responsive.layout_for(1000).side_panel_width == 380  # tablet / foldable: unchanged
    assert responsive.layout_for(1300).side_panel_width == 380  # keeps a 600 dp chat column beside it
    assert responsive.layout_for(1600).side_panel_width == 480  # extra wide: 30 % of the window
    assert responsive.layout_for(1920).side_panel_width == 576
    assert responsive.layout_for(3840).side_panel_width == responsive.SIDE_PANEL_DEFAULT_MAX
    full = responsive.layout_for(1920, side_panel=True)
    assert full.chat_width == 1920 - full.sidebar_width - full.side_panel_width


def test_dragged_pane_widths_are_clamped_and_used_by_the_layout():
    responsive.set_pane_width("sidebar", 9999)
    responsive.set_pane_width("side_panel", 10)
    assert responsive.pane_widths() == {"sidebar": 560, "side_panel": 320}
    xl = responsive.layout_for(1920, side_panel=True)
    assert (xl.sidebar_width, xl.side_panel_width) == (560, 320)
    assert xl.chat_width == 1920 - 560 - 320
    # a small window caps a pane at its share of the window, so the main area keeps its room
    tablet = responsive.layout_for(1000)
    assert tablet.sidebar_width == 400
    assert responsive.layout_for(412).size_class is SizeClass.PHONE  # phones: no persistent panes at all
    responsive.set_pane_width("sidebar", None)
    assert responsive.layout_for(1920).sidebar_width == 340


@needs_flet
def test_panes_resize_by_dragging_and_the_widths_are_remembered(app_env):
    import flet as ft

    async def scenario():
        _m, conn, session, page, app = await _UF._start("android", width=1920)
        try:
            shell = app.shell
            await _UF._wait(lambda: app.chat_view.bound)
            side_handle = shell.side_panel.resize_handle
            sidebar_handle = shell.sidebar_handle
            assert shell.sidebar.content.controls == [shell.sidebar_body, sidebar_handle]
            for handle in (side_handle, sidebar_handle):
                assert isinstance(handle, ft.GestureDetector)
                assert handle.mouse_cursor == ft.MouseCursor.RESIZE_LEFT_RIGHT
            shell.side_panel.open("Chat settings", ft.Text("x"))
            assert shell.side_panel.control.width == 576  # the wider default on a full-screen window
            # drag the sidebar's right edge 60 dp right, the panel's left edge 100 dp left
            sidebar_handle.on_horizontal_drag_update(types.SimpleNamespace(primary_delta=60.0))
            side_handle.on_horizontal_drag_update(types.SimpleNamespace(primary_delta=-100.0))
            assert shell.sidebar.width == 400 and shell.layout.sidebar_width == 400
            assert shell.side_panel.control.width == 676
            # with the pointer's window x the edge lands under the pointer (throttled updates drop moves)
            at = lambda x: types.SimpleNamespace(primary_delta=1.0, global_position=types.SimpleNamespace(x=x))
            side_handle.on_horizontal_drag_update(at(1920 - 700))
            assert shell.side_panel.control.width == 700
            side_handle.on_horizontal_drag_update(at(1920 - 676))
            sidebar_handle.on_horizontal_drag_update(at(1900))  # past the sidebar's limit: clamped
            assert shell.sidebar.width == 560
            sidebar_handle.on_horizontal_drag_update(at(400))
            assert shell.side_panel.control.width == 676 and shell.sidebar.width == 400
            assert shell._main_available_width() == 1920 - 400 - 676
            assert shell.chat_layout().chat_width == 1920 - 400 - 676
            side_handle.on_horizontal_drag_end(None)
            assert app.prefs.get("pane_widths") == {"sidebar": 400, "side_panel": 676}
            # a resize inside the class keeps the dragged widths (clamped to the window)
            await session.dispatch_event(page._i, "resize", {"width": 1700, "height": 1000})
            assert shell.sidebar.width == 400 and shell.side_panel.control.width == 676
            # the next start restores them from Prefs
            for name in responsive.PANE_LIMITS:
                responsive.set_pane_width(name, None)
            shell.use_prefs(app.prefs)
            assert shell.sidebar.width == 400 and shell.side_panel.control.width == 676
            # a double click on a handle puts that pane back to its default
            sidebar_handle.on_double_tap(None)
            assert shell.sidebar.width == 340
            assert app.prefs.get("pane_widths") == {"side_panel": 676}
        finally:
            await _UF._stop(app)

    asyncio.run(scenario())