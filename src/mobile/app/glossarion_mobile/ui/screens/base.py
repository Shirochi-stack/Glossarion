"""Screen base, placeholder screens and simple hub screens.

A ``Screen`` provides a title, optional app-bar actions and a body control.
``AppShell`` wraps it in a pushed ``View`` with an app bar (phone) or places
the body in the tablet main area under a title bar.

Every whitelisted route already has a surface in U1: real screens where the
milestone has shipped (Logs & diagnostics), hubs that list their child routes
(Settings, Tools) and a ``PlaceholderScreen`` naming the milestone that ships
the rest (nothing silently missing, UI_SPEC §0 item 6).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.empty_state import EmptyState
from glossarion_mobile.ui.components.reason_chip import ReasonChip, reason_subtitle
from glossarion_mobile.ui.router import ROUTES, ROUTES_BY_NAME, RouteMatch, RouteSpec

__all__ = ["HubScreen", "PlaceholderScreen", "Screen", "SHIPPED_MILESTONES", "ROUTE_ICONS", "build_screen_view", "capped_body",
           "intercepts_back", "NOT_IN_BUILD", "unavailable_reason"]

log = logging.getLogger("glossarion.ui")

# Milestones whose surfaces exist in this build.
SHIPPED_MILESTONES = frozenset({"U0", "U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8", "U9", "U10"})
#: Reason for a route of a shipped milestone that nothing implements (its feature failed to install;
#: the app's ``_install_*`` wrapper logged why).
NOT_IN_BUILD = "Not available in this build"


def unavailable_reason(spec: RouteSpec) -> str:
    """ReasonChip text for a route without a screen: its milestone while that has not shipped,
    otherwise ``NOT_IN_BUILD`` (every milestone U0-U9 has shipped, so nothing "arrives" any more)."""
    return NOT_IN_BUILD if spec.milestone in SHIPPED_MILESTONES else f"Arrives in {spec.milestone}"

ROUTE_ICONS = {
    "library": "LOCAL_LIBRARY",
    "jobs": "WORK_HISTORY",
    "glossary": "SPELLCHECK",
    "tools": "HANDYMAN",
    "settings": "SETTINGS",
    "reader": "AUTO_STORIES",
    "welcome": "WAVING_HAND",
    "chat": "CHAT_BUBBLE_OUTLINE",
    "series": "COLLECTIONS_BOOKMARK",
}


def _route_icon(spec: RouteSpec) -> str:
    head = spec.name.split(".", 1)[0]
    return ROUTE_ICONS.get(head, "CONSTRUCTION")


class Screen:
    """Base class: override ``build_body`` (and optionally ``actions``/``dispose``)."""

    title = ""
    #: The title Text the shell built for this screen (phone app bar / tablet main-area bar); a screen
    #: whose title changes while it is shown sets its ``value`` and updates it.
    app_bar_title: Optional[ft.Text] = None
    #: Set by the phone shell on the screen's View: ``(on)`` hides / shows its app bar and the JobStrip under it
    #: (``set_immersive``). None on a tablet and outside the app.
    immersive_handler: Optional[Callable[[bool], Any]] = None
    #: How wide the body grows on desktop windows (``components.content_width``): ``"capped"`` (default)
    #: stops at ``responsive.content_max_width`` in the main area from the wide class on and stays centred;
    #: ``"full"``: the screen lays the width out itself (master-detail: Settings, Book page, Manga); a number:
    #: that cap on every size class, also for a full-screen View (the Welcome flow's centred card).
    content_width: Any = "capped"
    #: With a numeric ``content_width``: draw the capped body as a centred bordered card.
    content_card: bool = False

    def __init__(self, match: Optional[RouteMatch] = None) -> None:
        self.match = match
        self.body: Optional[ft.Control] = None

    @property
    def route(self) -> str:
        return self.match.route if self.match is not None else "/"

    def build_body(self) -> ft.Control:
        raise NotImplementedError

    def get_body(self) -> ft.Control:
        if self.body is None:
            self.body = self.build_body()
        return self.body

    def actions(self) -> list[ft.Control]:
        return []

    def set_immersive(self, on: bool) -> None:
        """Full screen while ``on``: no app bar and no JobStrip on a phone (the SDLXLIFF Notepad layout, mobile
        hotfix 4); the screen gives its own way back. Nothing happens on a tablet or outside the app."""
        handler = self.immersive_handler
        if handler is not None:
            handler(bool(on))

    def did_show(self) -> None:
        """Called after the screen's View/body is on the page."""

    def did_cover(self) -> None:
        """Called when another screen opened over this one (it stays in the stack, hidden): a screen that set
        app-wide state for itself (the Reader's status bar style) gives it back here; ``did_show`` follows when
        it is on top again (``did_uncover`` after a pop)."""

    def did_uncover(self) -> None:
        """Called when the screen above this one was popped and this one is on top again (after ``did_cover``)."""

    def app_resumed(self) -> None:
        """Called when the app comes back to the foreground (lifecycle "resume") while this screen is
        on top: a screen showing system state the user may have changed meanwhile (the notification
        permission in the system settings) reads it again here."""

    def dispose(self) -> None:
        """Called when the screen leaves the stack."""

    def apply_size_class(self, size_class: Any) -> None:
        """The window changed size class while the screen is open (``responsive.SizeClass``).
        Master-detail screens (Settings, Book page, Manga: two panes at >= 1200 dp, UI_SPEC §1.1)
        re-arrange their body here; the default keeps it."""

    def handle_back(self) -> bool:
        """Android back on this screen: True when the screen consumed it (UI_SPEC §1.6 rule 2:
        back leaves selection mode before it leaves the screen). A screen that overrides this
        gets a View that asks before popping (``can_pop=False`` + ``on_confirm_pop``)."""
        return False

    # A screen holding unsaved work may define ``async def confirm_leave(self) -> bool``: the app awaits
    # it before a navigation disposes the screen (drawer / sidebar destination, chat row, a link from
    # outside the app, a View popped below it); False cancels that navigation (GlossaryScreen).


def intercepts_back(screen: Any) -> bool:
    """Whether ``screen`` overrides ``Screen.handle_back``."""
    handler = getattr(type(screen), "handle_back", None)
    return handler is not None and handler is not Screen.handle_back


def _confirm_pop_handler(screen: Screen, view: ft.View) -> Callable[[Any], Any]:
    async def on_confirm_pop(e: Any = None) -> None:
        try:
            consumed = bool(screen.handle_back())
        except Exception:
            log.exception("back handler of %s failed", type(screen).__name__)
            consumed = False
        try:
            await view.confirm_pop(not consumed)
        except Exception as exc:  # no client (host tests) / the View already left
            log.debug("confirm_pop failed: %s", exc)

    return on_confirm_pop


class PlaceholderScreen(Screen):
    def __init__(self, match: RouteMatch) -> None:
        super().__init__(match)
        self.spec = match.spec
        self.title = self.spec.title

    def build_body(self) -> ft.Control:
        return EmptyState(
            icon=_route_icon(self.spec),
            title=self.spec.title,
            body=(f"This screen arrives in {self.spec.milestone}. Its settings and data are kept untouched until then."
                  if self.spec.milestone not in SHIPPED_MILESTONES else
                  "This screen is not available in this build (its feature did not load; Settings › Logs & "
                  "diagnostics has the details). Its settings and data are kept untouched."),
            key=f"placeholder-{self.spec.name}",
        )


class HubScreen(Screen):
    """Lists the static child routes of a route (Settings, Tools)."""

    def __init__(self, match: RouteMatch, *, navigate: Callable[[str], Any], intro: Optional[str] = None) -> None:
        super().__init__(match)
        self.spec = match.spec
        self.title = self.spec.title
        self.navigate = navigate
        self.intro = intro
        self.tiles: dict[str, ft.ListTile] = {}

    def children(self) -> Sequence[RouteSpec]:
        return [s for s in ROUTES if s.parent == self.spec.name and s.is_static and s.alias_of is None]

    def build_body(self) -> ft.Control:
        controls: list[ft.Control] = []
        if self.intro:
            controls.append(
                ft.Container(
                    padding=ft.Padding.symmetric(horizontal=16, vertical=8),
                    content=ft.Text(self.intro, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
                )
            )
        for child in self.children():
            shipped = child.milestone in SHIPPED_MILESTONES
            tile = ft.ListTile(
                title=ft.Text(child.title),
                subtitle=None if shipped else reason_subtitle(ReasonChip(reason=f"Arrives in {child.milestone}")),
                leading=ft.Icon(ft.Icons.CHEVRON_RIGHT if shipped else ft.Icons.SCHEDULE),
                on_click=lambda e, name=child.name: self.navigate(name),
                min_height=tokens.SIZES["hit_target"],
                key=f"hub-{child.name}",
            )
            self.tiles[child.name] = tile
            controls.append(tile)
        return ft.ListView(controls=controls, expand=True, padding=ft.Padding.symmetric(vertical=8))


def capped_body(screen: Screen, available: Optional[float], default_max: Optional[float] = None, *,
                room: str = "main") -> ft.Control:
    """``screen``'s body, centred in a ``MaxWidthBox`` when a cap applies (its own numeric ``content_width``,
    else ``default_max``: the layout's content max on desktop windows); the bare body otherwise (phones and
    foldables keep their layouts, ``"full"`` screens lay the width out themselves)."""
    body = screen.get_body()
    wanted = getattr(screen, "content_width", "capped")
    if wanted == "full":
        return body
    numeric = isinstance(wanted, (int, float)) and not isinstance(wanted, bool)
    # a number, or a cap that grows with the room (``content_width.FluidCap``: the Welcome card)
    cap = wanted if numeric or callable(wanted) else default_max
    if not cap:
        return body
    from glossarion_mobile.ui.components.content_width import MaxWidthBox

    box = MaxWidthBox(body, cap, room=room, available=available, card=bool(getattr(screen, "content_card", False)))
    screen.width_box = box
    return box.control


def build_screen_view(screen: Screen, route: str, available: Optional[float] = None) -> ft.View:
    """A pushed phone View: app bar with the implied back arrow + the screen body.

    ``available``: the window width, for a screen with its own numeric ``content_width`` (a full-screen View
    on a desktop window centres it).

    A screen with its own ``build_view(route)`` (the full-screen Reader: no app bar, edge to
    edge, its chapters drawer and back handling) builds the View itself; its first control
    holds the ``content`` the shell wraps with the JobStrip footer, like the SafeArea here.
    """
    custom = getattr(screen, "build_view", None)
    if callable(custom):
        return custom(route)
    title = ft.Text(screen.title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600)
    screen.app_bar_title = title
    view = ft.View(
        route=route,
        appbar=ft.AppBar(
            title=title,
            actions=screen.actions() or None,
            bgcolor=ft.Colors.SURFACE,
            elevation_on_scroll=0,
            toolbar_height=tokens.SIZES["app_bar"],
            center_title=False,
        ),
        padding=0,
        spacing=0,
        controls=[ft.SafeArea(content=capped_body(screen, available, room="page"), expand=True)],
    )
    if intercepts_back(screen):
        view.can_pop = False
        view.on_confirm_pop = _confirm_pop_handler(screen, view)
    return view


def spec_for(name: str) -> RouteSpec:
    return ROUTES_BY_NAME[name]
