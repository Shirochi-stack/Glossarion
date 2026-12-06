"""Owner 2026-12-06 (Flet Mini on Windows): "flet mini on desktop welcome screen is still restricted to a narrow area
and a scroll bar overlapping its text area. the allow notifications button also still doesn't do anything".

1. The Welcome column takes 70 % of the window with no upper cap (the old 1240 dp cap kept it narrower on a
   large display) and sits on the page background, no card ("blend with the background on desktop"); a desktop
   page keeps a gutter on the right for its always-visible scrollbar (inside the scrolling view). Phones keep the
   plain scrolling column.
3. The window is centred (or put back) from source too: Flet's own client is a child process whose window the
   placement never found ("window placed: None").
2. "Allow notifications": a request asks the set-up again after a failed try (it answered the cached False);
   Flet Mini run from source (launch_Flet_Mini: Flet's stock window, no Dart side of the extension) says it
   cannot show notifications; a request that leaves notifications off without a reason says so, with
   "Open system settings".
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
for entry in (str(MOBILE_DIR / "app"), str(MOBILE_DIR.parent)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

ft = pytest.importorskip("flet")

from glossarion_mobile.services import platform_caps  # noqa: E402
from glossarion_mobile.ui.router import parse_route  # noqa: E402
from glossarion_mobile.ui.screens import welcome as W  # noqa: E402
from glossarion_mobile.ui.screens.welcome import WelcomeScreen  # noqa: E402


def walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        for name in ("controls", "content"):
            child = getattr(node, name, None)
            if isinstance(child, list):
                stack.extend(c for c in child if isinstance(c, ft.Control))
            elif isinstance(child, ft.Control):
                stack.append(child)


@pytest.fixture
def desktop():
    saved = platform_caps.desktop_platform()
    platform_caps.configure("windows")
    yield
    platform_caps.configure(saved)


def keys(root) -> set:
    return {getattr(c, "key", None) for c in walk(root)}


# ---- 1. layout ----------------------------------------------------------------------------------------------


def test_the_column_takes_70_percent_of_any_window_and_blends_in():
    cap = WelcomeScreen.content_width
    assert cap(800) == W.WELCOME_CARD_MIN  # a small window: the phone column
    assert cap(1500) == pytest.approx(1500 * 0.7)
    assert cap(3800) == pytest.approx(3800 * 0.7)  # a large display: still 70 % (was capped at 1240 dp)
    assert WelcomeScreen.content_card is False


def test_the_window_lookup_takes_child_processes(monkeypatch):
    """Flet Mini from source: the window belongs to Flet's client, a child of the Python process."""
    import os

    from glossarion_mobile import desktop_window

    me = os.getpid()
    tree = {me: 1, 4242: me, 4343: 4242, 999: 1}  # flet.exe is a child; its helper a grandchild; 999 is not ours
    monkeypatch.setattr(desktop_window, "_process_parents", lambda: tree)
    assert desktop_window.window_pids() == {me, 4242, 4343}


def test_the_process_snapshot_reads_this_process():
    import os

    from glossarion_mobile import desktop_window

    if os.name != "nt":
        pytest.skip("Windows only")
    parents = desktop_window._process_parents()
    assert parents.get(os.getpid()) == os.getppid()


def test_desktop_pages_keep_a_gutter_for_the_scrollbar(desktop):
    page = WelcomeScreen._scroll_page([ft.Text("a"), ft.Text("b")], spacing=6)
    assert page.scroll == ft.ScrollMode.AUTO
    gutter = page.controls[0]
    assert gutter.key == "welcome-scroll-gutter" and gutter.padding.right == W.SCROLLBAR_GUTTER
    assert [c.value for c in gutter.content.controls] == ["a", "b"] and gutter.content.spacing == 6


def test_phone_pages_scroll_without_a_gutter():
    assert not platform_caps.is_desktop()
    page = WelcomeScreen._scroll_page([ft.Text("a")], spacing=10)
    assert page.scroll == ft.ScrollMode.AUTO and [c.value for c in page.controls] == ["a"]


def test_every_scrolling_welcome_page_has_the_gutter_on_a_desktop(desktop):
    screen = WelcomeScreen(parse_route("/welcome"))
    screen.get_body()
    for step in ("sign_in", "language_glossary", "permissions"):
        screen.go(step)
        assert "welcome-scroll-gutter" in keys(screen.page_area.content), step


def test_settings_list_takes_the_whole_width_until_a_section_opens():
    """Owner 2026-12-06: Settings kept an empty "Choose a section" pane beside the categories."""
    from glossarion_mobile.ui.components.master_detail import MasterDetail

    md = MasterDetail(ft.Text("categories"), two_pane=True, master_width=420, collapse_empty=True)
    assert md.collapsed and not md.detail_pane.visible
    assert md.master_pane.width is None and md.master_pane.expand
    md.show_detail("Appearance", ft.Text("page"))
    assert not md.collapsed and md.detail_pane.visible and md.master_pane.width == 420
    md.set_master_width(440)
    assert md.master_pane.width == 440
    md.clear_detail()
    assert md.collapsed and md.master_pane.width is None
    plain = MasterDetail(ft.Text("list"), two_pane=True, master_width=420)  # other screens keep the placeholder
    assert not plain.collapsed and plain.detail_pane.visible and plain.master_pane.width == 420


def test_desktop_bodies_and_chat_fill_the_main_area():
    """Owner 2026-12-06: Tools and the chat "don't fully expand on desktop"."""
    from glossarion_mobile.ui import responsive
    from glossarion_mobile.ui.responsive import SizeClass

    for width in (1300, 1800, 3000):
        layout = responsive.layout_for(width)
        assert layout.content_max_width is None and layout.chat_max_width is None
        assert layout.chat_width == width - layout.sidebar_width
    assert responsive.layout_for(1000).chat_max_width == 860  # a tablet keeps its column
    assert responsive.content_max_width(SizeClass.EXTRA_WIDE) is None


# ---- 2. Allow notifications ---------------------------------------------------------------------------------


class _Native:
    def __init__(self, answers):
        self.answers = list(answers)
        self.notification_error = ""
        self.calls = 0

    async def init_notifications(self):
        self.calls += 1
        return self.answers.pop(0)


def test_a_request_asks_the_set_up_again_after_it_failed():
    from glossarion_mobile.services.notifications import JobNotifications

    native = _Native([False, True])
    notes = JobNotifications(native)
    assert asyncio.run(notes.ensure_init()) is False
    assert asyncio.run(notes.ensure_init()) is False and native.calls == 1  # a post keeps the answer
    assert asyncio.run(notes.ensure_init(retry=True)) is True and native.calls == 2  # the button asks again


def test_flet_mini_from_source_says_it_cannot_show_notifications(monkeypatch):
    from glossarion_mobile import desktop_window
    from glossarion_mobile.services import native as N

    asked = []

    class _Ext:
        is_stub = False

        async def init_notifications(self, *a, **kw):
            asked.append(kw)
            return False

    bridge = N.NativeBridge(native=_Ext())
    monkeypatch.setattr(N.NativeBridge, "desktop", property(lambda self: True))
    monkeypatch.setattr(desktop_window, "is_source_run", lambda page: True)
    assert asyncio.run(bridge.init_notifications()) is False
    assert bridge.notification_error == N.NOTIFICATIONS_NEED_BUILD and asked == []  # the stock window is not asked


def test_is_source_run_only_for_the_launcher_without_a_build(monkeypatch):
    from glossarion_mobile import desktop_window

    monkeypatch.setattr(desktop_window, "desktop_platform", lambda page: "windows")
    monkeypatch.delenv("FLET_PLATFORM", raising=False)
    monkeypatch.setenv("GLOSSARION_FLET_MINI", "1")
    assert desktop_window.is_source_run(None)
    monkeypatch.setenv("FLET_PLATFORM", "windows")  # the built app
    assert not desktop_window.is_source_run(None)
    monkeypatch.delenv("GLOSSARION_FLET_MINI")
    monkeypatch.delenv("FLET_PLATFORM")
    assert not desktop_window.is_source_run(None)  # flet run: no Flet Mini at all


def _permissions_screen(status, opened):
    screen = WelcomeScreen(parse_route("/welcome"))
    screen.get_body()
    screen._permissions_asked = True  # no automatic first-visit ask in these checks
    asked = []

    async def request():
        asked.append(1)

    async def permission_status():
        return dict(status)

    screen.on_request_notifications = request
    screen.on_permission_status = permission_status
    screen.on_open_settings["notifications"] = lambda: opened.append(1)
    screen.go("permissions")
    screen._permission_check = None
    return screen, asked


def _ask(status, opened):
    """Build step 4 and press "Allow notifications" on one loop (the page schedules its status check)."""
    async def scenario():
        screen, asked = _permissions_screen(status, opened)
        await asyncio.sleep(0)
        await screen._ask_permission(screen.on_request_notifications, "notifications")
        return screen, asked

    return asyncio.run(scenario())


def test_a_request_that_leaves_notifications_off_says_so_with_the_settings(desktop):
    opened = []
    screen, asked = _ask({"notifications": False}, opened)
    assert asked == [1]
    assert screen.permission_state["notifications_error"] == W.PERMISSION_STILL_OFF["notifications"]
    found = {c.key: c for c in walk(screen.page_area.content) if getattr(c, "key", None)}
    assert found["welcome-error-notifications"].value == W.PERMISSION_STILL_OFF["notifications"]
    found["welcome-settings-notifications"].on_click(None)
    assert opened == [1]


def test_a_reason_from_the_system_is_kept(desktop):
    from glossarion_mobile.services.native import NOTIFICATIONS_NEED_BUILD

    screen, _asked = _ask({"notifications": False, "notifications_error": NOTIFICATIONS_NEED_BUILD}, [])
    assert screen.permission_state["notifications_error"] == NOTIFICATIONS_NEED_BUILD


def test_a_granted_request_shows_the_tick(desktop):
    screen, _asked = _ask({"notifications": True}, [])
    assert "notifications_error" not in screen.permission_state
    assert "welcome-granted-notifications" in keys(screen.page_area.content)
