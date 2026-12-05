"""The Plan card's Interactive Images row: an ON / OFF button, "Image keys" and a compact styles chip.

* ``Interactive Images ● OFF|ON`` flips ``interactive_images_auto_after_translation`` (the Tools screen's
  "Run after each translation" switch; ``coerce_setting`` + ``ctx.set_cfg``). It is a button whose text and colour
  change, in the theme accent's Material roles (primary container when on, the surface variant when off).
* ``Image keys`` opens Settings › Keys › the Image Gen / Edit pool (the Tools screen's "🔑 Image keys" button).
* ``🎨 <style>`` / ``🎨 None`` (greyed) opens ``StyleSheet`` like the glossary chip's short sheet
  (``drag_sheet.preview_sheet``; the ordinary sheet off the phone app): the selected style with a small live
  preview in the header, under a swipe up None, the presets and ＋ New style from prompt… (the Interactive Images
  screen's own job flow, ``interactive_images.request_css_job``). The choice is written through
  ``interactive_css_presets.style_choice_updates``.

No config key is added: all of them are the desktop's.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui.glossary.common import SheetHost, sheet

__all__ = ["AUTO_KEY", "EnvToolsContext", "PlanImagesControls", "StyleSheet", "toggle_text"]

log = logging.getLogger("glossarion.chat.plan_images")

AUTO_KEY = "interactive_images_auto_after_translation"
KEYS_ROUTE = ("settings.keys.pool", {"pool": "inpainter"})
NEW_STYLE_LABEL = "＋ New style from prompt…"


def _core() -> Any:
    import interactive_images_core

    return interactive_images_core


def _presets() -> Any:
    import interactive_css_presets

    return interactive_css_presets


def config_keys() -> tuple:
    """The config keys the row shows (the switch, the style on/off, the style, the user styles): a change of any
    of them, from the Tools screen or Settings, refreshes the row (``ChatView._on_plan_images_config``)."""
    presets = _presets()
    return (AUTO_KEY, presets.ENABLED_KEY, presets.PRESET_KEY, presets.USER_PRESETS_KEY)


def toggle_text(on: bool) -> str:
    return "Interactive Images ● " + ("ON" if on else "OFF")


class EnvToolsContext:
    """The few ``ToolsContext`` members the row needs, over the chat's ``ChatEnv`` (when the Tools feature is not
    installed): config, say / go / spawn / push; no job service and no WebView."""

    mono = "monospace"

    def __init__(self, env: Any) -> None:
        self.env = env
        self.page = getattr(env, "page", None)

    def config_snapshot(self) -> dict:
        store = getattr(self.env, "store", None)
        try:
            return dict(store.snapshot() or {}) if store is not None else {}
        except Exception:
            return {}

    def set_cfg(self, key: str, value: Any) -> None:
        self.env.config_set_many({key: value})

    def say(self, message: str, *args: Any, **kwargs: Any) -> None:
        self.env.say(message, *args, **kwargs)

    def go(self, route_name: str, params: Optional[dict] = None, *a: Any, **kw: Any) -> Any:
        return self.env.go(route_name, params, *a, **kw)

    def spawn(self, coro: Any) -> Any:
        return self.env.spawn(coro)

    def push(self, *controls: Any) -> None:
        self.env.push(*controls)

    def has_kind(self, kind: str) -> bool:
        return False

    def webview_ok(self) -> bool:
        return False

    @property
    def extras(self) -> dict:
        extras = getattr(self.env, "extras", None)
        return extras if isinstance(extras, dict) else {}

    def show(self, dialog: Any) -> None:
        """A dialog (the Continue / Cancel question) on the chat's page."""
        shower = getattr(self.env, "show_dialog", None)
        if callable(shower):
            shower(dialog)
        elif self.page is not None:
            self.page.show_dialog(dialog)


class PlanImagesControls:
    """The three controls (``controls``, a wrapping row) of one Plan card.

    ``ctx``: a ToolsContext (or ``EnvToolsContext``): config, navigation (``go``), jobs. ``show_sheet``: opens a
    ``StyleSheet`` (a test replaces it)."""

    def __init__(self, ctx: Any, *, key: str = "plan-images", navigate: Optional[Callable[..., Any]] = None,
                 show_sheet: Optional[Callable[["PlanImagesControls"], Any]] = None) -> None:
        self.ctx = ctx
        self.navigate = navigate if navigate is not None else ctx.go
        self.key = key
        self._show_sheet = show_sheet
        self.sheet: Optional["StyleSheet"] = None
        self.last_css_job: Optional[str] = None
        self.watch: Any = None
        #: the Plan card's file (set at each card build): turning the switch on asks first when its EPUB already
        #: has pictures besides the cover
        self.source_path = ""
        self.toggle = ft.Chip(label=ft.Text(""), on_click=lambda e: self.ctx.spawn(self.flip_checked()),
                              key=f"{key}-toggle",
                              show_checkmark=False, shape=ft.StadiumBorder())
        self.keys = ft.Chip(label=ft.Text("Image keys"), leading=ft.Icon(ft.Icons.KEY, size=16),
                            on_click=lambda e: self.open_keys(), key=f"{key}-keys")
        self.style = ft.Chip(label=ft.Text(""), on_click=lambda e: self.open_styles(), key=f"{key}-style")
        self.controls = ft.Row([self.toggle, self.keys, self.style], wrap=True, spacing=6, run_spacing=6,
                               key=f"{key}-row")
        self.refresh(push=False)

    # ---- state -----------------------------------------------------------------------------------------

    def config(self) -> dict:
        """The config as the context sees it ({} when it cannot be read)."""
        try:
            return dict(self.ctx.config_snapshot() or {})
        except Exception:
            return {}

    @property
    def enabled(self) -> bool:
        return bool(_core().coerce_setting(AUTO_KEY, self.config().get(AUTO_KEY, False)))

    @property
    def choice(self) -> str:
        """The style in use: its name, '' for None."""
        return _presets().style_choice(self.config())

    def refresh(self, *, push: bool = True) -> None:
        on = self.enabled
        # the theme accent's Material roles: primary (container) when on, the quiet surface variant when off
        self.toggle.label = ft.Text(
            spans=[ft.TextSpan("Interactive Images "),
                   ft.TextSpan("●", style=ft.TextStyle(color=ft.Colors.PRIMARY if on else ft.Colors.OUTLINE)),
                   ft.TextSpan(" ON" if on else " OFF")],
            color=ft.Colors.ON_PRIMARY_CONTAINER if on else ft.Colors.ON_SURFACE_VARIANT,
            weight=ft.FontWeight.W_600 if on else None)
        self.toggle.data = toggle_text(on)
        self.toggle.bgcolor = ft.Colors.PRIMARY_CONTAINER if on else ft.Colors.SURFACE_CONTAINER_HIGHEST
        self.toggle.border_side = ft.BorderSide(1, ft.Colors.PRIMARY if on else ft.Colors.OUTLINE_VARIANT)
        choice = self.choice
        self.style.label = ft.Text(f"🎨 {choice or _presets().NO_STYLE}",
                                   color=None if choice else ft.Colors.ON_SURFACE_VARIANT,
                                   opacity=1.0 if choice else 0.6)
        self.style.data = choice or _presets().NO_STYLE
        if push:
            self.ctx.push(self.toggle, self.style)

    # ---- actions ---------------------------------------------------------------------------------------

    def flip(self) -> bool:
        """The button: the global "run after each translation" switch (Tools › Interactive Images)."""
        value = bool(_core().coerce_setting(AUTO_KEY, not self.enabled))
        self.ctx.set_cfg(AUTO_KEY, value)
        self.refresh()
        return value

    async def flip_checked(self) -> bool:
        """The button's click: :meth:`flip`, but turning it on for a Plan card file whose EPUB already has pictures
        besides the cover asks Continue / Cancel first (Cancel leaves it off). The value now stored."""
        if not self.enabled:
            from glossarion_mobile.ui.tools.interactive_images import confirm_existing_images

            if not await confirm_existing_images(self.ctx, [self.source_path]):
                return False
        return self.flip()

    def open_keys(self) -> Any:
        return self.navigate(*KEYS_ROUTE)

    def open_styles(self) -> Any:
        if self._show_sheet is not None:
            return self._show_sheet(self)
        self.sheet = StyleSheet(self.ctx, choice=self.choice, config=self.ctx.config_snapshot,
                                on_choose=self.choose, on_new=self.new_style)
        return self.sheet.show()

    def choose(self, name: str) -> dict:
        """None / a preset picked: the writes of ``style_choice_updates``, each through ``ctx.set_cfg``."""
        updates = _presets().style_choice_updates(name)
        for key, value in updates.items():
            self.ctx.set_cfg(key, value)
        self.refresh()
        return updates

    async def new_style(self) -> Optional[str]:
        """＋ New style from prompt…: the Interactive Images screen's job; its stylesheet is stored and chosen
        when the job ends."""
        from glossarion_mobile.ui.tools.common import JobWatch
        from glossarion_mobile.ui.tools.interactive_images import request_css_job

        job_id = await request_css_job(self.ctx)
        if job_id:
            self.last_css_job = job_id
            if self.watch is None:
                self.watch = JobWatch(self.ctx, self._on_job_end, None)
            self.watch.watch(job_id)
        return job_id

    def _on_job_end(self, snap: Any) -> Optional[str]:
        from glossarion_mobile.ui.tools.interactive_images import generated_style_name, save_css_preset

        result = dict(getattr(snap, "result", None) or {})
        css = result.get("interactive_css")
        if not isinstance(css, dict) or getattr(snap, "id", None) != self.last_css_job:
            if css is None and getattr(snap, "error", None):
                self.ctx.say(str(snap.error))
            return None
        stored = save_css_preset(self.ctx, generated_style_name(self.ctx, css), str(css.get("css") or ""))
        if stored is None:
            return None
        self.choose(stored[0])
        self.ctx.say(f"Style “{stored[0]}” added")
        return stored[0]

    def dispose(self) -> None:
        if self.watch is not None:
            self.watch.stop()


class StyleSheet:
    """The styles chip's sheet: ``None``, the presets (built-ins, then the user's) and ＋ New style from prompt…
    as rows; the header shows the selected style with a small preview. On the phone app it opens short on the
    header (``preview_sheet``), the list under a swipe up."""

    PREVIEW_HEIGHT = 72
    #: the sample page drawn at this size, so the short slot shows the heading and the first lines
    PREVIEW_SCALE = 0.5

    def __init__(self, ctx: Any, *, choice: str, config: Callable[[], dict], on_choose: Callable[[str], Any],
                 on_new: Callable[[], Any]) -> None:
        self.ctx = ctx
        self.host = SheetHost(ctx)
        self.config = config
        self.on_choose = on_choose
        self.on_new = on_new
        self.choice = choice
        self.native = False
        presets = _presets()
        self.title = "Interactive style"
        self.selected_text = ft.Text("", weight=ft.FontWeight.W_600, key="ps-selected")
        self.preview: Any = None
        self.preview_slot: Optional[ft.Control] = None
        try:
            webview_ok = bool(ctx.webview_ok())
        except Exception:
            webview_ok = False
        if webview_ok:
            from glossarion_mobile.ui.tools.interactive_images import StylePreview

            self.preview = StylePreview(ctx, key="ps-preview", scale=self.PREVIEW_SCALE)
            self.preview.slot.height = self.PREVIEW_HEIGHT
            self.preview_slot = self.preview.control
        self.classes_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                    visible=self.preview is None, key="ps-classes")
        self.names = [presets.NO_STYLE, *presets.preset_names(config())]
        self.tiles: dict = {}
        rows: list = []
        for name in self.names:
            tile = ft.ListTile(title=ft.Text(name), key=f"ps-style-{name}", dense=True,
                               on_click=lambda e, n=name: self.pick(n))
            self.tiles[name] = tile
            rows.append(tile)
        self.new_tile = ft.ListTile(leading=ft.Icon(ft.Icons.AUTO_AWESOME), title=ft.Text(NEW_STYLE_LABEL),
                                    key="ps-new", dense=True, on_click=lambda e: self.new())
        rows.append(self.new_tile)
        self.rows = rows
        self.done_button = ft.TextButton(content="Done", on_click=lambda e: self.host.close(), key="ps-done")
        # the short phone sheet draws this title; the ordinary sheet has its own, so it is hidden there (show)
        self.header_title = ft.Text(self.title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                                    visible=False)
        self.header_box = ft.Column(
            [self.header_title,
             ft.Row([ft.Text("🎨"), self.selected_text], spacing=6),
             *([self.preview_slot] if self.preview_slot is not None else []), self.classes_text],
            spacing=6, tight=True)
        self.dialog = sheet(self.title, [self.header_box, *rows], actions=[self.done_button], key="ps-sheet")
        self.select(choice, push=False)

    def css_of(self, name: str) -> str:
        presets = _presets()
        if not name or name == presets.NO_STYLE:
            return ""
        return presets.preset_css(self.config(), name) or ""

    def select(self, choice: str, *, push: bool = True) -> None:
        """The header and the ticks show ``choice`` ('' = None)."""
        presets = _presets()
        self.choice = choice or ""
        shown = self.choice or presets.NO_STYLE
        self.selected_text.value = shown
        self.selected_text.color = None if self.choice else ft.Colors.ON_SURFACE_VARIANT
        css = self.css_of(self.choice)
        classes = presets.defined_classes(css) if css else []
        self.classes_text.value = ("Classes: " + ", ".join(classes)) if classes else (
            "No interactive style is used" if not self.choice else "")
        for name, tile in self.tiles.items():
            on = name == shown
            tile.trailing = ft.Icon(ft.Icons.CHECK, color=ft.Colors.PRIMARY) if on else None
            tile.selected = on
        if self.preview is not None:
            self.preview.css = css
            if css:
                self.preview.show(css)
            elif self.preview.renderer != "":
                self.preview.show("")
        if push:
            self.ctx.push(self.selected_text, self.classes_text, *self.tiles.values())

    def pick(self, name: str) -> Any:
        result = self.on_choose(name)
        self.select(_presets().style_choice(self.config()))
        return result

    def new(self) -> Any:
        self.host.close()
        result = self.on_new()
        return self.ctx.spawn(result) if hasattr(result, "__await__") else result

    # ---- presentation ----------------------------------------------------------------------------------

    def preview_height(self) -> float:
        """The short sheet's height (dp): title, the selected style, its preview (or class line) and a hint of the
        rows under it."""
        return 40.0 + 36.0 + (self.PREVIEW_HEIGHT if self.preview is not None else 40.0) + 30.0

    def _use_preview(self, page: Any) -> bool:
        from glossarion_mobile.ui.components.drag_sheet import preview_sheet

        header = ft.Container(content=self.header_box, padding=ft.Padding.only(left=16, right=16, bottom=4),
                              key="ps-preview-header")
        rows = ft.Container(
            content=ft.Column([*self.rows, ft.Row([self.done_button], alignment=ft.MainAxisAlignment.END)],
                              spacing=0, tight=True),
            padding=ft.Padding.only(left=16, right=16), key="ps-preview-rows")
        body = preview_sheet(page, header=header, controls=[rows], header_height=self.preview_height(),
                             key="ps-preview")
        if body is None:
            return False
        self.dialog.content = body
        return True

    def show(self, page: Any = None, *, preview: bool = True) -> "StyleSheet":
        page = page if page is not None else getattr(self.ctx, "page", None)
        self.native = bool(preview) and self._use_preview(page)
        self.header_title.visible = self.native
        if self.preview is not None:
            self.preview.activate()
        self.host.open(self.dialog)
        return self
