"""Gallery › picture viewer › **🛠 Fix this image…** (desktop ``interactive_images_gui.FixImageDialog``).

A sheet over the viewer: the picture's thumbnail and name, a preset dropdown (the built-in fixes, then your own),
💾 Save · 💾 Save as preset… · Reset to default · 🗑, the editable text the preset fills in, and 🛠 Fix / Cancel.
The text in the box is the whole request; the picture goes with it (``interactive_images_runner.fix_image``, run
as the Interactive Images job by the gallery). Every preset is editable in place: 💾 Save (and Fix) keep the text
as the preset's text, a built-in one as your edit (config ``interactive_images_fix_builtin_overrides``) until
Reset to default puts its own text back. The presets are the shared ``interactive_images_core`` store.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.dialogs import close_dialog

__all__ = ["FIX_KEEP_TOOLTIP", "FIX_LABEL", "FIX_SAVE_TOOLTIP", "FIX_TOOLTIP", "FixImageSheet", "config_snapshot",
           "set_config"]

log = logging.getLogger("glossarion.library.ui")

# the desktop viewer's / dialog's texts (interactive_images_gui FIX_MENU_ACTION, FIX_TOOLTIP, FIX_SAVE_TOOLTIP,
# FIX_KEEP_TOOLTIP)
FIX_LABEL = "Fix this image…"
FIX_TOOLTIP = ("Send this picture back to the image model with a fix text (hands, faces, anatomy…) and replace it "
               "with the result")
FIX_SAVE_TOOLTIP = "Save the text below as one of your presets"
FIX_KEEP_TOOLTIP = "Keep the text below as this preset's text (a built-in one keeps your text until Reset to default)"
FIX_GIF_TOOLTIP = "A GIF is made by the video model and cannot be fixed with the image model; rebuild its chapter"
FIX_INFO = ("The text below is the whole request; the picture is sent with it and replaced by the result. "
            "{reference_list} also sends the character references the picture was drawn with.")
THUMB = 132


def _core() -> Any:
    import interactive_images_core

    return interactive_images_core


def config_snapshot(ctx: Any) -> dict:
    """The app config (a copy): the Tools context's, else the Library service's (the Book page's context)."""
    for source in (ctx, getattr(ctx, "service", None)):
        snap = getattr(source, "config_snapshot", None) if source is not None else None
        if callable(snap):
            try:
                return dict(snap() or {})
            except Exception:
                log.debug("config snapshot failed", exc_info=True)
    return {}


def set_config(ctx: Any, key: str, value: Any) -> None:
    for source in (ctx, getattr(ctx, "service", None)):
        setter = getattr(source, "set_cfg", None) if source is not None else None
        if callable(setter):
            setter(key, value)
            return


class FixImageSheet:
    """The Fix this image sheet of one chapter picture. ``start(image, prompt)`` (async) starts the fix job and
    answers its id (None: it did not start); the sheet closes when it started. ``count``: the text is for that many
    pictures (Fix selected; ``image`` is the first, for the thumbnail)."""

    def __init__(self, ctx: Any, image: Any, *, start: Callable[[Any, str], Any], key: str = "ix-fix",
                 count: int = 1) -> None:
        core = _core()
        self.ctx = ctx
        self.image = image
        self.key = key
        self._start = start
        self._page: Any = None
        self.file = os.path.basename(str(getattr(image, "file", image) or ""))
        caption = str(getattr(image, "caption", "") or "")
        muted = ft.Colors.ON_SURFACE_VARIANT
        name = self.file + (f"  ·  {caption}" if caption else "")
        self.title = ft.Text(f"{count} pictures" if count > 1 else name, weight=ft.FontWeight.W_600,
                             max_lines=2, overflow=ft.TextOverflow.ELLIPSIS, key=f"{key}-title")
        self.thumb = ft.Container(content=ft.ProgressRing(width=20, height=20, stroke_width=2), width=THUMB, height=THUMB, alignment=ft.Alignment.CENTER,
                                  border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
                                  clip_behavior=ft.ClipBehavior.HARD_EDGE, key=f"{key}-thumb")
        self.preset_dd = ft.Dropdown(label="Preset", dense=True, expand=True, key=f"{key}-preset",
                                     on_select=lambda e: self.select(e.control.value))
        self.keep_button = ft.TextButton(content="💾 Save", tooltip=FIX_KEEP_TOOLTIP, key=f"{key}-keep",
                                         on_click=lambda e: self.keep_text())
        self.save_button = ft.TextButton(content="💾 Save as preset…", tooltip=FIX_SAVE_TOOLTIP, key=f"{key}-save",
                                         on_click=lambda e: ctx.spawn(self.save_preset()))
        self.reset_button = ft.TextButton(content=core.FIX_RESET_LABEL, tooltip=core.FIX_RESET_TOOLTIP,
                                          key=f"{key}-reset", on_click=lambda e: self.reset_preset())
        self.delete_button = ft.TextButton(content="🗑", tooltip="Delete this preset of yours", key=f"{key}-delete",
                                           style=ft.ButtonStyle(color=ft.Colors.ERROR),
                                           on_click=lambda e: ctx.spawn(self.delete_preset()))
        self.info = ft.Text(FIX_INFO, theme_style=ft.TextThemeStyle.BODY_SMALL, color=muted, key=f"{key}-info")
        self.editor = ft.TextField(multiline=True, min_lines=6, max_lines=14, dense=True, text_size=13,
                                   on_change=lambda e: self._update_reset(push=True), key=f"{key}-text")
        self.note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.TERTIARY, visible=False,
                            key=f"{key}-note")
        self.fix_button = ft.FilledButton(content=f"🛠 Fix {count} pictures" if count > 1 else "🛠 Fix",
                                          key=f"{key}-fix",
                                          tooltip=("Send each picture with this text and replace it with the result"
                                                   if count > 1 else
                                                   "Send the picture with this text and replace it with the result"),
                                          on_click=lambda e: ctx.spawn(self.fix()))
        self.cancel_button = ft.TextButton(content="Cancel", key=f"{key}-cancel", on_click=lambda e: self.close())
        self.column = ft.Column([
            ft.Row([
                self.thumb,
                ft.Column([
                    self.title,
                    ft.Row([self.preset_dd], spacing=4),
                    ft.Row([self.keep_button, self.save_button, self.reset_button, self.delete_button],
                           wrap=True, spacing=0, run_spacing=0),
                    self.info,
                ], spacing=6, expand=True, tight=True),
            ], spacing=12, vertical_alignment=ft.CrossAxisAlignment.START),
            self.editor, self.note,
            ft.Row([self.fix_button, self.cancel_button], alignment=ft.MainAxisAlignment.END, spacing=6),
        ], tight=True, scroll=ft.ScrollMode.AUTO, spacing=8,
            horizontal_alignment=ft.CrossAxisAlignment.STRETCH)   # the text box takes the sheet's width
        self.sheet = ft.BottomSheet(content=ft.Container(content=self.column, padding=16), show_drag_handle=True,
                                    scrollable=True, bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
                                    on_dismiss=lambda e: setattr(self, "_page", None), key=f"{key}-sheet")
        self.fill(core.last_fix_preset(config_snapshot(ctx)))

    async def load_thumb(self) -> None:
        from glossarion_mobile.ui.library import thumbs

        data = await self.ctx.io(thumbs.read, str(getattr(self.image, "path", "") or ""), 256)
        self.thumb.content = (ft.Image(src=data, fit=ft.BoxFit.COVER, width=THUMB, height=THUMB) if data
                              else ft.Icon(ft.Icons.BROKEN_IMAGE))
        self._push(self.thumb)

    # ---- presets ------------------------------------------------------------------------------------

    def preset_name(self) -> str:
        return str(self.preset_dd.value or "")

    def text(self) -> str:
        return str(self.editor.value or "")

    def fill(self, selected: str) -> None:
        names = _core().fix_preset_names(config_snapshot(self.ctx))
        self.preset_dd.options = [ft.DropdownOption(key=name, text=name) for name in names]
        self.preset_dd.value = selected if selected in names else (names[0] if names else None)
        self.select(self.preset_dd.value)

    def select(self, name: Any) -> None:
        """A preset picked: its text in the box (🗑 for your own ones only)."""
        core = _core()
        name = str(name or "")
        self.preset_dd.value = name
        self.editor.value = core.fix_preset_text(config_snapshot(self.ctx), name) or ""
        self.delete_button.disabled = not name or core.is_builtin_fix_preset(name)
        self._update_reset()
        self._show_note("")
        self._push()

    def _update_reset(self, push: bool = False) -> None:
        """Reset to default: a built-in preset whose text (stored or in the box) is not its own."""
        core = _core()
        name = self.preset_name()
        default = core.fix_preset_default(name)
        self.reset_button.visible = default is not None
        self.reset_button.disabled = not (default is not None and (
            self.text() != default or core.is_fix_preset_edited(config_snapshot(self.ctx), name)))
        if push:
            self._push(self.reset_button)

    def _store(self, config: dict) -> None:
        """Write the fix preset keys ``config`` changed (a key the core dropped is written empty)."""
        core = _core()
        before = config_snapshot(self.ctx)
        for key, empty in ((core.FIX_USER_PRESETS_KEY, {}), (core.FIX_BUILTIN_OVERRIDES_KEY, {}),
                           (core.FIX_LAST_PRESET_KEY, "")):
            value = config.get(key, empty)
            if before.get(key, empty) != value:
                set_config(self.ctx, key, value)

    def keep_text(self) -> bool:
        """**💾 Save**: the text in the box becomes the preset's text (a built-in keeps it as your edit)."""
        config = config_snapshot(self.ctx)
        try:
            changed = _core().set_fix_preset_text(config, self.preset_name(), self.text())
        except ValueError as exc:
            self._show_note(str(exc))
            return False
        if changed:
            self._store(config)
        self._update_reset()
        self._show_note("💾 Saved")
        self._push()
        return True

    def reset_preset(self) -> bool:
        """**Reset to default**: the built-in preset gets its own text back (stored and in the box)."""
        core = _core()
        config = config_snapshot(self.ctx)
        text = core.reset_fix_preset(config, self.preset_name())
        if text is None:
            return False
        self._store(config)
        self.editor.value = text
        self._update_reset()
        self._show_note("")
        self._push()
        return True

    async def save_preset(self, name: Optional[str] = None) -> Optional[str]:
        """Store the text as a preset of yours (asks for a name; a built-in name is refused). Returns the name."""
        from glossarion_mobile.ui.glossary.common import prompt_text

        core = _core()
        if name is None:
            current = self.preset_name()
            name = await prompt_text(self.ctx, title="Save Fix Preset", label="Preset name:",
                                     value="" if core.is_builtin_fix_preset(current) else current, ok="Save")
            if not name:
                return None
        config = config_snapshot(self.ctx)
        try:
            name = core.save_fix_preset(config, name, self.text())
        except ValueError as exc:
            self._show_note(str(exc))
            self._push()
            return None
        self._store(config)
        self.fill(name)
        self._show_note("💾 Saved")
        self._push()
        return name

    async def delete_preset(self) -> bool:
        from glossarion_mobile.ui.glossary.common import ask

        core = _core()
        name = self.preset_name()
        if not name or core.is_builtin_fix_preset(name):
            return False
        if not await ask(self.ctx, title="Delete Fix Preset", body=f"Delete the preset '{name}'?",
                         confirm="Delete", cancel="Cancel", destructive=True):
            return False
        config = config_snapshot(self.ctx)
        core.delete_fix_preset(config, name)
        self._store(config)
        self.fill(core.last_fix_preset(config_snapshot(self.ctx)))
        return True

    # ---- the fix ------------------------------------------------------------------------------------

    async def fix(self) -> Any:
        """Start the fix job with the text as it is now; the preset keeps that text and the sheet closes when the
        job started. Returns the job id (None: it did not start)."""
        core = _core()
        text = self.text()
        if not text.strip():
            self._show_note("Write what to fix first.")
            self._push()
            return None
        config = config_snapshot(self.ctx)
        config[core.FIX_LAST_PRESET_KEY] = self.preset_name()
        try:   # the preset keeps the text it was fixed with (a built-in as your edit)
            core.set_fix_preset_text(config, self.preset_name(), text)
        except ValueError:
            pass
        self._store(config)
        job = await self._start(self.image, text)
        if not job:
            self._show_note("Interactive Images could not start the fix (see the log).")
            self._push()
            return None
        self.close()
        return job

    # ---- sheet ----------------------------------------------------------------------------------------

    def _show_note(self, text: str) -> None:
        self.note.value = text
        self.note.visible = bool(text)

    def _push(self, *controls: Any) -> None:
        push = getattr(self.ctx, "push", None)
        if callable(push) and self._page is not None:
            try:
                push(*(controls or (self.column,)))
            except Exception:
                log.debug("the fix sheet could not be redrawn", exc_info=True)

    def show(self, page: Any) -> "FixImageSheet":
        self._page = page
        if page is not None:
            page.show_dialog(self.sheet)
            self.ctx.spawn(self.load_thumb())
        return self

    def close(self) -> None:
        page, self._page = self._page, None
        if page is not None:
            close_dialog(page, self.sheet)
