"""Full-screen editors opened by settings tiles (UI_SPEC §5.7).

``PromptEditor`` (mono multi-line text, char / approximate token count, Reset
to default), ``SecretEditor`` (masked field with reveal, Clear), ``PathEditor``
(path field, Import… into app data, Clear), ``ListEditor`` (rows with
add / remove / move up / move down) and ``JsonEditor`` (validated JSON).

Each is a ``BottomSheet(fullscreen=True)`` opened with ``page.show_dialog``.
``on_save(value)`` (sync or async) returns ``None`` on success or an error string,
which is shown under the field while the editor stays open. While a save runs
Save and Close are disabled and further taps are ignored; on success the editor
closes itself (by identity, never the topmost dialog) and then calls
``on_saved(value)``, the place for a confirmation snackbar.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import shutil
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.dialogs import close_dialog
from glossarion_mobile.ui.components.loader import HalgakosLoader
from glossarion_mobile.ui.components.windowed_list import WindowedList
from glossarion_mobile.ui.theme import HIT_TARGET, mono_family, number_keyboard, semantic, toggle

log = logging.getLogger("glossarion.ui")

__all__ = ["ChecklistEditor", "EntryTypePickerEditor", "EntryTypesEditor", "FullScreenEditor", "JsonEditor", "ListEditor",
           "MultiplierEditor", "PathEditor", "PromptEditor", "PromptPairEditor", "SECRET_STORAGE_NOTE", "SecretEditor",
           "count_label"]

SaveHandler = Callable[[Any], Optional[str]]

#: Where a secret setting is kept (the SecretEditor and the settings SecretTile show it under the field).
SECRET_STORAGE_NOTE = "Stored encrypted in config.json with the key kept in the device's secure storage."


def count_label(text: str) -> str:
    """``"1,234 chars · ≈ 309 tokens"`` (chars / 4, the usual rough estimate; no tokenizer on the UI loop)."""
    chars = len(text or "")
    return f"{chars:,} chars · ≈ {max(0, (chars + 3) // 4):,} tokens"


class FullScreenEditor:
    def __init__(
        self,
        ctx: Any,
        *,
        title: str,
        subtitle: Optional[str] = None,
        on_save: Optional[SaveHandler] = None,
        save_label: str = "Save",
        on_saved: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.ctx = ctx
        self.title = title
        self.on_save = on_save
        self.on_saved = on_saved  # runs once the editor has closed (feedback)
        self.saved_value: Any = None
        self.closed = False
        self.saving = False
        self.error_text = ft.Text("", color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL, visible=False)
        self.save_button = ft.FilledButton(content=save_label, on_click=self._on_save)
        self.close_button = ft.IconButton(icon=ft.Icons.CLOSE, tooltip="Close", on_click=self.close, size_constraints=HIT_TARGET)
        heading: list[ft.Control] = [
            ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600, color=ft.Colors.ON_SURFACE,
                    max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)
        ]
        if subtitle:
            heading.append(
                ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                        max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)
            )
        self.header = ft.Row(
            [self.close_button, ft.Column(heading, spacing=0, tight=True, expand=True), self.save_button],
            spacing=8,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        self.body = self.build_body()
        self.footer = self.build_footer()
        column: list[ft.Control] = [self.header, self.body, self.error_text]
        if self.footer is not None:
            column.append(self.footer)
        self.sheet = ft.BottomSheet(
            content=ft.SafeArea(
                content=ft.Container(
                    padding=ft.Padding.only(left=8, right=12, top=8, bottom=12),
                    content=ft.Column(column, spacing=tokens.SPACING["sm"], expand=True),
                ),
                expand=True,
            ),
            fullscreen=True,
            scrollable=False,
            show_drag_handle=False,
            bgcolor=ft.Colors.SURFACE,
        )

    # ---- subclass hooks ------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        raise NotImplementedError

    def build_footer(self) -> Optional[ft.Control]:
        return None

    def collect(self) -> Any:
        raise NotImplementedError

    # ---- lifecycle -------------------------------------------------------------------------

    def show(self) -> "FullScreenEditor":
        if self.closed:  # shown again after a save / close
            self.closed = False
            self._set_busy(False)
        self.ctx.show_dialog(self.sheet)
        return self

    def close(self, e: Any = None) -> None:
        self.closed = True
        # This sheet itself: page.pop_dialog() would close a snackbar shown since it opened.
        close_dialog(getattr(self.ctx, "page", None), self.sheet)

    def set_error(self, message: Optional[str]) -> None:
        self.error_text.value = message or ""
        self.error_text.visible = bool(message)
        self.ctx.push(self.error_text)

    def _set_busy(self, busy: bool) -> None:
        self.saving = busy
        self.save_button.disabled = busy
        self.close_button.disabled = busy
        self.ctx.push(self.save_button, self.close_button)

    def save(self) -> Any:
        """Validate, store (``on_save``) and close; True when saved, False otherwise (an async
        ``on_save`` gives an awaitable of that). Ignored while a save runs and once closed, so a
        repeated tap never stores the value twice."""
        if self.closed or self.saving:
            return False
        try:
            value = self.collect()
        except ValueError as exc:
            self.set_error(str(exc))
            return False
        self._set_busy(True)
        try:
            result = self.on_save(value) if self.on_save is not None else None
        except Exception as exc:
            log.exception("saving %s failed", self.title)
            return self._finish(value, str(exc) or type(exc).__name__)
        if inspect.isawaitable(result):
            return asyncio.ensure_future(self._finish_async(value, result))
        return self._finish(value, result)

    async def _finish_async(self, value: Any, pending: Any) -> bool:
        try:
            error = await pending
        except Exception as exc:
            log.exception("saving %s failed", self.title)
            error = str(exc) or type(exc).__name__
        return self._finish(value, error)

    def _finish(self, value: Any, error: Any) -> bool:
        if error:
            self._set_busy(False)
            self.set_error(str(error))
            return False
        self.saved_value = value
        self.set_error(None)
        self.saving = False  # the buttons stay disabled while the sheet closes
        self.close()
        call_handler(self.on_saved, value)
        return True

    def _on_save(self, e: Any = None) -> None:
        self.save()


class PromptEditor(FullScreenEditor):
    """Mono prompt text, char / token count, Reset to default. With ``links`` (a
    ``services.prompt_placeholders.PlaceholderLinks``: the placeholders this prompt's request replaces) the
    header has the marked-view toggle (``ui.components.placeholder_links``): the prompt read-only with those
    placeholders blue and underlined, each opening what it says right now. Display only."""

    def __init__(self, ctx: Any, *, title: str, value: str, default: Optional[str] = None,
                 on_save: Optional[SaveHandler] = None, subtitle: Optional[str] = None, links: Any = None) -> None:
        self.initial = "" if value is None else str(value)
        self.default = default
        self.links = links
        self.linker: Any = None
        self.marked: Any = None
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)
        if self.marked is not None:  # in the header, before Save: the title gives way (the footer is full at 360 dp)
            self.header.controls.insert(len(self.header.controls) - 1, self.marked.toggle)

    def build_body(self) -> ft.Control:
        mono = mono_family(self.ctx.page)
        self.field = ft.TextField(
            color=ft.Colors.ON_SURFACE,
            value=self.initial,
            multiline=True,
            min_lines=12,
            expand=True,
            text_style=ft.TextStyle(font_family=mono, size=13),
            border_radius=tokens.RADII["field"],
            on_change=self._on_change,
        )
        self.counter = ft.Text(count_label(self.initial), theme_style=ft.TextThemeStyle.LABEL_SMALL,
                               color=ft.Colors.ON_SURFACE_VARIANT)
        holder = ft.Container(content=self.field, expand=True)
        if self.links is None:
            return holder
        from glossarion_mobile.ui.components.placeholder_links import PlaceholderLinker

        self.linker = PlaceholderLinker(
            self.links, text=lambda: self.field.value or "", page=lambda: getattr(self.ctx, "page", None),
            run_io=getattr(self.ctx, "run_io", None), copy=getattr(self.ctx, "copy_text", None), mono=mono,
            dark=getattr(self.ctx, "dark", None), key="prompt-ph")
        self.marked = self.linker.marked_view(self.field, holder, size=13, key="prompt-marked")
        return self.marked.body

    def build_footer(self) -> Optional[ft.Control]:
        self.reset_button = ft.TextButton(
            content="Reset to default", icon=ft.Icons.RESTART_ALT, on_click=self._on_reset,
            disabled=self.default is None,
        )
        return ft.Row([self.counter, ft.Container(expand=True), self.reset_button],
                      vertical_alignment=ft.CrossAxisAlignment.CENTER)

    @property
    def dirty(self) -> bool:
        return (self.field.value or "") != self.initial

    def _on_change(self, e: Any = None) -> None:
        self.counter.value = count_label(self.field.value or "")
        self.ctx.push(self.counter)

    def _on_reset(self, e: Any = None) -> None:
        if self.default is None:
            return
        self.field.value = str(self.default)
        self._on_change()
        self.ctx.push(self.field)
        if self.marked is not None and self.marked.marked:  # the marked view shows the reset text too
            self.marked.shown_text = self.field.value
            self.marked.render_spans()

    def collect(self) -> Any:
        return self.field.value or ""


class PromptPairEditor(PromptEditor):
    """A system prompt and its user prompt in one editor; ``on_save`` gets both. ``second``: ``(label, text, default)``
    of the user prompt."""

    def __init__(self, ctx: Any, *, label: str, second: tuple, about: str = "", **options: Any) -> None:
        self.label, self.about = label, about
        self.second_label, self.second_initial, self.second_default = second
        super().__init__(ctx, **options)

    def build_body(self) -> ft.Control:
        def heading(text: str) -> ft.Text:
            return ft.Text(text, theme_style=ft.TextThemeStyle.LABEL_LARGE)

        self.second = ft.TextField(
            color=ft.Colors.ON_SURFACE, value=self.second_initial, multiline=True, min_lines=4, max_lines=8,
            text_style=ft.TextStyle(font_family=mono_family(self.ctx.page), size=13),
            border_radius=tokens.RADII["field"], on_change=self._on_change)
        first = super().build_body()
        first.expand = self.field.expand = None
        self.field.max_lines = self.field.min_lines   # so the user prompt is on the screen too; a longer text scrolls
        body = ft.Column([heading(self.label), first, heading(self.second_label), self.second],
                         spacing=tokens.SPACING["sm"], scroll=ft.ScrollMode.AUTO, expand=True,
                         horizontal_alignment=ft.CrossAxisAlignment.STRETCH)
        if self.about:
            body.controls.insert(0, ft.Text(self.about, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                            color=ft.Colors.ON_SURFACE_VARIANT))
        self.counter.value = count_label(self.initial + self.second_initial)
        return body

    @property
    def dirty(self) -> bool:
        return self.collect() != (self.initial, self.second_initial)

    def _on_change(self, e: Any = None) -> None:
        self.counter.value = count_label("".join(self.collect()))
        self.ctx.push(self.counter)

    def _on_reset(self, e: Any = None) -> None:
        self.second.value = self.second_default
        self.ctx.push(self.second)
        super()._on_reset(e)

    def collect(self) -> tuple:
        return self.field.value or "", self.second.value or ""


class SecretEditor(FullScreenEditor):
    def __init__(self, ctx: Any, *, title: str, value: str, on_save: Optional[SaveHandler] = None,
                 subtitle: Optional[str] = None) -> None:
        self.initial = "" if value is None else str(value)
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)

    def build_body(self) -> ft.Control:
        self.field = ft.TextField(
            color=ft.Colors.ON_SURFACE,
            value=self.initial,
            password=True,
            can_reveal_password=True,
            autocorrect=False,
            enable_suggestions=False,
            label="Value",
            border_radius=tokens.RADII["field"],
        )
        self.clear_button = ft.TextButton(content="Clear", icon=ft.Icons.BACKSPACE_OUTLINED, on_click=self._on_clear)
        note = ft.Text(
            SECRET_STORAGE_NOTE,
            theme_style=ft.TextThemeStyle.BODY_SMALL,
            color=ft.Colors.ON_SURFACE_VARIANT,
        )
        return ft.Column([self.field, ft.Row([self.clear_button]), note], spacing=8, expand=True)

    def _on_clear(self, e: Any = None) -> None:
        self.field.value = ""
        self.ctx.push(self.field)

    def collect(self) -> Any:
        return (self.field.value or "").strip()


class PathEditor(FullScreenEditor):
    """Path field + Import… (copies the picked file into ``import_dir``) + Clear."""

    def __init__(self, ctx: Any, *, title: str, value: str, on_save: Optional[SaveHandler] = None,
                 import_dir: Optional[str] = None, allowed_extensions: Optional[Sequence[str]] = None,
                 subtitle: Optional[str] = None) -> None:
        self.initial = "" if value is None else str(value)
        self.import_dir = import_dir
        self.allowed_extensions = list(allowed_extensions) if allowed_extensions else None
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)

    def build_body(self) -> ft.Control:
        self.field = ft.TextField(color=ft.Colors.ON_SURFACE, value=self.initial, label="Path",
                                  border_radius=tokens.RADII["field"])
        can_import = self.import_dir is not None and self.ctx.file_picker_factory is not None
        self.import_button = ft.FilledTonalButton(
            content="Import…", icon=ft.Icons.FILE_OPEN_OUTLINED, on_click=self._on_import, disabled=not can_import,
            tooltip=None if can_import else "File import is not available here",
        )
        self.clear_button = ft.TextButton(content="Clear", icon=ft.Icons.BACKSPACE_OUTLINED, on_click=self._on_clear)
        note = ft.Text(
            "Imported files are copied into the app's data folder; arbitrary device folders cannot be referenced.",
            theme_style=ft.TextThemeStyle.BODY_SMALL,
            color=ft.Colors.ON_SURFACE_VARIANT,
        )
        return ft.Column([self.field, ft.Row([self.import_button, self.clear_button], spacing=8), note],
                         spacing=8, expand=True)

    def _on_clear(self, e: Any = None) -> None:
        self.field.value = ""
        self.ctx.push(self.field)

    async def _on_import(self, e: Any = None) -> Optional[str]:
        if self.import_dir is None or self.ctx.file_picker_factory is None:
            return None
        try:
            picker = self.ctx.file_picker_factory()
            files = await picker.pick_files(dialog_title=self.title, allowed_extensions=self.allowed_extensions)
        except Exception as exc:
            self.set_error(f"Import failed: {exc}")
            return None
        if not files:
            return None
        source = getattr(files[0], "path", None)
        if not source:
            self.set_error("The picked file has no local path on this platform.")
            return None
        try:
            target = await self.ctx.run_io(self._copy_into_app_data, source)
        except Exception as exc:
            self.set_error(f"Import failed: {exc}")
            return None
        self.field.value = target
        self.set_error(None)
        self.ctx.push(self.field)
        return target

    def _copy_into_app_data(self, source: str) -> str:
        os.makedirs(self.import_dir, exist_ok=True)
        target = os.path.join(self.import_dir, os.path.basename(source))
        if os.path.abspath(source) != os.path.abspath(target):
            shutil.copy2(source, target)
        return target

    def collect(self) -> Any:
        return (self.field.value or "").strip()


class ListEditor(FullScreenEditor):
    """Rows of strings with add / remove / reorder (up / down buttons).

    ``locked``: the name of one row that cannot be removed (the Relations Tracker's column in Custom
    Fields): it is tinted amber, has no Remove button, can still be renamed and moved, and a blank or
    duplicate (case ignored) name for it is refused on Save. ``locked_check(name, other_rows)`` may refuse
    more names: it returns the reason, or '' to accept. ``locked_value`` holds its name after
    :meth:`collect` (None when the list has no such row)."""

    def __init__(self, ctx: Any, *, title: str, value: Sequence[Any], on_save: Optional[SaveHandler] = None,
                 subtitle: Optional[str] = None, locked: Optional[str] = None,
                 locked_tooltip: Optional[str] = None,
                 locked_check: Optional[Callable[[str, list], str]] = None) -> None:
        self.items: list[str] = [str(v) for v in (value or [])]
        folded = str(locked or "").strip().casefold()
        self.locked_index: Optional[int] = next(
            (i for i, item in enumerate(self.items) if folded and item.strip().casefold() == folded), None)
        self.locked_tooltip = locked_tooltip
        self.locked_check = locked_check
        self.locked_value: Optional[str] = None
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)

    def build_body(self) -> ft.Control:
        self.rows = ft.ListView(expand=True, spacing=4)
        self.add_button = ft.FilledTonalButton(content="Add", icon=ft.Icons.ADD, on_click=self._on_add)
        self._render()
        return ft.Column([self.rows, ft.Row([self.add_button])], spacing=8, expand=True)

    def _sync_from_fields(self) -> None:
        fields = getattr(self, "_fields", [])
        if fields:
            self.items = [f.value or "" for f in fields]

    def _render(self) -> None:
        self._fields: list[ft.TextField] = []
        controls: list[ft.Control] = []
        for index, item in enumerate(self.items):
            locked = index == self.locked_index
            field = ft.TextField(color=ft.Colors.ON_SURFACE, value=item, dense=True, expand=True,
                                 border_radius=tokens.RADII["field"], tooltip=self.locked_tooltip if locked else None)
            self._fields.append(field)
            buttons: list[ft.Control] = [
                ft.IconButton(icon=ft.Icons.ARROW_UPWARD, tooltip="Move up", disabled=index == 0,
                              on_click=lambda e, i=index: self.move(i, -1), size_constraints=HIT_TARGET),
                ft.IconButton(icon=ft.Icons.ARROW_DOWNWARD, tooltip="Move down",
                              disabled=index == len(self.items) - 1,
                              on_click=lambda e, i=index: self.move(i, 1), size_constraints=HIT_TARGET),
            ]
            if locked:  # the Remove button's room, so the rows stay aligned
                buttons.append(ft.Container(width=tokens.SIZES["hit_target"], key="row-locked-spacer"))
            else:
                buttons.append(ft.IconButton(icon=ft.Icons.DELETE_OUTLINE, tooltip="Remove",
                                             on_click=lambda e, i=index: self.remove(i), size_constraints=HIT_TARGET))
            row: ft.Control = ft.Row([field, *buttons], spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER,
                                     key=f"row-{index}")
            if locked:
                amber = semantic("warning", bool(getattr(self.ctx, "dark", False)))
                row = ft.Container(content=row, bgcolor=ft.Colors.with_opacity(0.18, amber),
                                   border=ft.Border.all(1, amber), border_radius=tokens.RADII["field"],
                                   padding=ft.Padding.only(left=4), key="row-locked")
            controls.append(row)
        if not controls:
            controls.append(ft.Text("No items", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT))
        self.rows.controls = controls

    def _rerender(self) -> None:
        self._render()
        self.ctx.push(self.rows)

    def add(self, value: str = "") -> None:
        self._sync_from_fields()
        self.items.append(value)
        self._rerender()

    def remove(self, index: int) -> None:
        self._sync_from_fields()
        if index == self.locked_index:
            return
        if 0 <= index < len(self.items):
            del self.items[index]
            if self.locked_index is not None and index < self.locked_index:
                self.locked_index -= 1
            self._rerender()

    def move(self, index: int, delta: int) -> None:
        self._sync_from_fields()
        target = index + delta
        if 0 <= index < len(self.items) and 0 <= target < len(self.items):
            self.items[index], self.items[target] = self.items[target], self.items[index]
            if self.locked_index == index:
                self.locked_index = target
            elif self.locked_index == target:
                self.locked_index = index
            self._rerender()

    def _on_add(self, e: Any = None) -> None:
        self.add("")

    def collect(self) -> Any:
        self._sync_from_fields()
        self.locked_value = None
        if self.locked_index is not None and 0 <= self.locked_index < len(self.items):
            name = self.items[self.locked_index].strip()
            if not name:
                raise ValueError("The relations field needs a name.")
            others = [s.strip().casefold() for i, s in enumerate(self.items) if i != self.locked_index]
            if name.casefold() in others:
                raise ValueError(f"There is already a field named \"{name}\".")
            if self.locked_check is not None:
                problem = self.locked_check(name, [s for i, s in enumerate(self.items) if i != self.locked_index])
                if problem:
                    raise ValueError(problem)
            self.locked_value = name
        return [item for item in (s.strip() for s in self.items) if item]


class JsonEditor(FullScreenEditor):
    """JSON text with validation; ``expect`` is ``dict``, ``list`` or ``None`` (any)."""

    def __init__(self, ctx: Any, *, title: str, value: Any, on_save: Optional[SaveHandler] = None,
                 expect: Optional[type] = None, subtitle: Optional[str] = None) -> None:
        self.expect = expect
        try:
            self.initial = json.dumps(value, ensure_ascii=False, indent=2) if value is not None else ""
        except (TypeError, ValueError):
            self.initial = str(value)
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)

    def build_body(self) -> ft.Control:
        self.field = ft.TextField(
            color=ft.Colors.ON_SURFACE,
            value=self.initial,
            multiline=True,
            min_lines=12,
            expand=True,
            text_style=ft.TextStyle(font_family=mono_family(self.ctx.page), size=13),
            border_radius=tokens.RADII["field"],
        )
        return ft.Container(content=self.field, expand=True)

    def collect(self) -> Any:
        text = (self.field.value or "").strip()
        if not text:
            return {} if self.expect is dict else [] if self.expect is list else None
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        if self.expect is dict and not isinstance(value, dict):
            raise ValueError("Expected a JSON object ({…})")
        if self.expect is list and not isinstance(value, list):
            raise ValueError("Expected a JSON list ([…])")
        return value


class MultiplierEditor(FullScreenEditor):
    """QA Scanner › Word count: the per-language multiplier grid (desktop ``word_multiplier_sliders``).

    ``defaults`` are the shared factory multipliers (``qa_scan_runtime.CANONICAL_WORD_COUNT_MULTIPLIERS``,
    the desktop ``base_multiplier_defaults``); ``value`` (the stored dict) is merged over them for
    display, like the desktop dialog. Save returns every language's multiplier (the desktop saves
    the whole grid); "Reset to defaults" refills the factory values."""

    def __init__(self, ctx: Any, *, title: str, value: Any, defaults: dict, on_save: Optional[SaveHandler] = None,
                 subtitle: Optional[str] = None) -> None:
        self.defaults = {str(k): float(v) for k, v in dict(defaults or {}).items()}
        merged = dict(self.defaults)
        if isinstance(value, dict):
            for key, number in value.items():
                try:
                    merged[str(key)] = float(number)
                except (TypeError, ValueError):
                    continue
        self.values = merged
        self.fields: dict = {}
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)

    def build_body(self) -> ft.Control:
        rows: list = []
        for language, number in self.values.items():
            field = ft.TextField(value=f"{number:g}", dense=True, width=110, keyboard_type=number_keyboard(),
                                 border_radius=tokens.RADII["field"], color=ft.Colors.ON_SURFACE,
                                 key=f"multiplier-{language}")
            self.fields[language] = field
            rows.append(ft.Row([ft.Text(language.title(), expand=True, theme_style=ft.TextThemeStyle.BODY_MEDIUM),
                                field], vertical_alignment=ft.CrossAxisAlignment.CENTER))
        return ft.ListView(controls=rows, expand=True, spacing=4)

    def build_footer(self) -> Optional[ft.Control]:
        return ft.TextButton(content="Reset to defaults", icon=ft.Icons.RESTART_ALT, on_click=self._reset)

    def _reset(self, e: Any = None) -> None:
        for language, field in self.fields.items():
            field.value = f"{self.defaults.get(language, 1.0):g}"
        try:
            self.body.update()
        except Exception:
            pass

    def collect(self) -> Any:
        out: dict = {}
        for language, field in self.fields.items():
            text = str(field.value or "").strip().replace(",", ".")
            try:
                number = float(text)
            except ValueError:
                raise ValueError(f"{language.title()}: enter a number") from None
            if not 0.05 <= number <= 10.0:
                raise ValueError(f"{language.title()}: use a multiplier between 0.05 and 10")
            out[language] = round(number, 4)
        return out


def _glossary_document() -> Any:
    try:
        import glossary_document  # shared, GUI-free (U6)

        return glossary_document
    except Exception:
        log.debug("glossary_document unavailable", exc_info=True)
        return None


class EntryTypesEditor(FullScreenEditor):
    """Glossary › Balanced/Full › Entry Type Configuration (desktop "Active Entry Types" + "Add Custom
    Type"): a switch per type (built-in first), "(has gender field)", × for custom types (with the
    desktop confirmation), and Add type with "Include gender field". The rules are the shared
    ``glossary_document`` ones the desktop dialog calls (``add_entry_type`` /
    ``entry_type_remove_warning`` / ``sorted_entry_types`` / ``normalize_legacy_entry_types``)."""

    def __init__(self, ctx: Any, *, title: str, value: Any, on_save: Optional[SaveHandler] = None,
                 subtitle: Optional[str] = None) -> None:
        self.gd = _glossary_document()
        types = {str(k): dict(v) if isinstance(v, dict) else {"enabled": bool(v), "has_gender": False}
                 for k, v in (value or {}).items()} if isinstance(value, dict) else {}
        if self.gd is not None:
            self.gd.normalize_legacy_entry_types(types)
        self.types: dict = types
        self.switches: dict = {}
        self.pending_remove: Optional[str] = None
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save)

    def _ordered(self) -> list:
        if self.gd is not None:
            return self.gd.sorted_entry_types(self.types)
        return sorted(self.types.items(), key=lambda x: (x[0] not in ["character", "terms"], x[0]))

    def build_body(self) -> ft.Control:
        self.rows = ft.ListView(expand=True, spacing=2, key="entry-types-rows")
        self.new_name = ft.TextField(label="Type field", dense=True, expand=True, border_radius=tokens.RADII["field"],
                                     color=ft.Colors.ON_SURFACE, key="entry-types-new", on_submit=lambda e: self.add())
        self.new_gender = toggle(label="Include gender field", value=False, key="entry-types-gender")
        self._render()
        return ft.Column([
            ft.Text("Active Entry Types", theme_style=ft.TextThemeStyle.TITLE_SMALL),
            self.rows,
            ft.Text("Add Custom Type", theme_style=ft.TextThemeStyle.TITLE_SMALL),
            ft.Row([self.new_name, ft.FilledTonalButton(content="Add type", icon=ft.Icons.ADD,
                                                        on_click=lambda e: self.add(), key="entry-types-add")],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.new_gender,
        ], spacing=8, expand=True)

    def _sync(self) -> None:
        for name, switch in self.switches.items():
            if name in self.types:
                self.types[name]["enabled"] = bool(switch.value)

    def _render(self) -> None:
        self.switches = {}
        controls: list = []
        builtin = getattr(self.gd, "BUILTIN_ENTRY_TYPES", ("character", "terms"))
        for name, config in self._ordered():
            switch = toggle(value=bool(config.get("enabled", True)), key=f"entry-type-{name}")
            self.switches[name] = switch
            row: list = [switch, ft.Text(name, expand=True, theme_style=ft.TextThemeStyle.BODY_MEDIUM)]
            if config.get("has_gender", False):
                row.insert(2, ft.Text("(has gender field)", theme_style=ft.TextThemeStyle.LABEL_SMALL,
                                      color=ft.Colors.ON_SURFACE_VARIANT))
            if name not in builtin:
                row.append(ft.IconButton(icon=ft.Icons.CLOSE, tooltip=f"Remove {name}", icon_color=ft.Colors.ERROR,
                                         on_click=lambda e, n=name: self.ask_remove(n), size_constraints=HIT_TARGET,
                                         key=f"entry-type-remove-{name}"))
            controls.append(ft.Row(row, vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=6))
        self.rows.controls = controls

    def _rerender(self) -> None:
        self._render()
        self.ctx.push(self.rows)

    def add(self, name: Optional[str] = None, has_gender: Optional[bool] = None) -> Optional[str]:
        """Add Type: the shared rule (lower-cased; blank and duplicate names refused)."""
        self._sync()
        text = self.new_name.value if name is None else name
        gender = bool(self.new_gender.value) if has_gender is None else bool(has_gender)
        if self.gd is not None:
            type_name, warning = self.gd.add_entry_type(self.types, str(text or ""), gender)
        else:
            type_name = str(text or "").strip().lower()
            warning = None if type_name and type_name not in self.types else ("Invalid Input", "Please enter a type name")
            if warning is None:
                self.types[type_name] = {"enabled": True, "has_gender": gender}
        if warning:
            self.set_error(f"{warning[0]}: {warning[1]}")
            return None
        self.set_error(None)
        self.new_name.value = ""
        self.new_gender.value = False
        self._rerender()
        self.ctx.push(self.new_name, self.new_gender)
        return type_name

    def ask_remove(self, name: str) -> Any:
        warning = self.gd.entry_type_remove_warning(name) if self.gd is not None else None
        if warning:
            self.set_error(f"{warning[0]}: {warning[1]}")
            return None
        from glossarion_mobile.ui.components.dialogs import ConfirmDialog

        self.pending_remove = name
        dialog = ConfirmDialog(title="Confirm Removal", body=f"Remove type '{name}'?", confirm_label="Remove",
                               destructive=True, on_confirm=lambda: self.remove(name))
        if getattr(self.ctx, "page", None) is not None:
            dialog.show(self.ctx.page)
        return dialog

    def remove(self, name: str) -> bool:
        self._sync()
        warning = self.gd.entry_type_remove_warning(name) if self.gd is not None else None
        if warning or name not in self.types:
            return False
        del self.types[name]
        self._rerender()
        return True

    def collect(self) -> Any:
        self._sync()
        return {name: dict(config) for name, config in self.types.items()}


#: the checklist's filter dropdowns: "All genders (1100)" fits
FILTER_PADDING = ft.Padding.only(left=7)


#: the names of options ticked together (Pick characters: the names of one character; desktop CHECKLIST_LINKED_COLOR)
LINKED_COLOR = "#5AA9FF"


class CheckRow:
    """One option of a ``ChecklistEditor``: its tick and whether the filters show it. The row outlives its checkbox
    (``box``), which exists only while the row is mounted in the list."""

    __slots__ = ("name", "key", "tooltip", "visible", "box", "main", "linked", "_text", "_value")

    def __init__(self, name: str, value: bool, key: str, text: Callable[[str], str]) -> None:
        self.name, self.key, self.visible = name, key, True
        self.tooltip: Any = None
        self.box: Optional[ft.Checkbox] = None
        self.main: Optional[str] = None   # the option it stands under (another name of it)
        self.linked: tuple = ()           # every row ticked with it, itself included (blue)
        self._text, self._value = text, bool(value)

    @property
    def label(self) -> str:
        text = self._text(self.name)
        return f"↳ {text}" if self.main is not None else text

    @property
    def value(self) -> bool:
        return self._value

    @value.setter
    def value(self, value: Any) -> None:
        for row in self.linked or (self,):
            row._value = bool(value)
            if row.box is not None:
                row.box.value = row._value

    def build(self) -> ft.Checkbox:
        self.box = ft.Checkbox(label=self.label, value=self._value, tooltip=self.tooltip, key=self.key,
                               label_style=ft.TextStyle(color=LINKED_COLOR) if self.linked else None,
                               margin=ft.Margin.only(left=24) if self.main is not None else None,
                               on_change=self._ticked)
        return self.box

    def _ticked(self, e: Any) -> None:
        self._value = bool(e.control.value)
        if self.linked:
            self.value = self._value
            for row in self.linked:
                if row is not self and row.box is not None:
                    try:
                        row.box.update()
                    except Exception:   # not on the page (any more): it is built with its tick
                        pass
        try:
            ft.context.mark_update_called()   # the box shows its own tick: nothing to send
        except Exception:
            pass


class ChecklistEditor(FullScreenEditor):
    """A checkbox per option, saved as the list of ticked options (in ``options`` order): the entry-type picker
    below and Interactive Images' Pick characters. ``label(option)`` is a box's text; ``select_buttons`` adds
    Select all / Select none under the prompt; ``empty_text`` is shown when there is nothing to tick; ``note`` is a
    hint under the list. Each box's key is ``f"{key_prefix}-{option}"``. ``search``: a search box with that hint
    (it matches a box's text); ``kinds``: ``{option: kind}``, adds a type dropdown ("All types", then each kind with
    its count). Both stay above the list (desktop ``build_checklist_dialog``); only the matching boxes are shown, and
    Select all / Select none change only those. ``groups``: ``{option: group}`` ('' = none), each box's text gets
    " (group)" and one more dropdown follows the type one: ``group_texts[0]``, each group with its count (the most
    used first), then ``group_texts[1]`` for the options without one (Pick characters: genders). The search still
    matches the box's own text alone. ``sorts``: the names of the list's orders, a last dropdown (Pick characters:
    Most frequent / Glossary order) with a grey note after it (``sort_note``, hidden until given a text);
    :meth:`set_order` gives the order of a sort (until then ``options`` order) and :meth:`set_badges` puts " · text"
    after a box's label (desktop ``build_checklist_dialog``). A new order moves the boxes and keeps their ticks.

    The options are data (``boxes``: one :class:`CheckRow` each); only the rows near the screen have a checkbox (the
    shared ``WindowedList``), so a list of a thousand names opens at once. ``loading``: the sheet opens with the
    turning Halgakos and that text, and Save stays off until :meth:`set_options` gives the options."""

    #: checkboxes made per step (the next ones when the scroll nears the end)
    ROWS = 60

    #: the group dropdown's keys for "every option" and "the options without a group"
    GROUP_ALL = ""
    GROUP_NONE = "::none"

    def __init__(self, ctx: Any, *, title: str, options: Sequence[str], checked: Sequence[str] = (),
                 on_save: Optional[SaveHandler] = None, subtitle: Optional[str] = None, prompt: str = "",
                 label: Optional[Callable[[str], str]] = None, empty_text: str = "", note: str = "",
                 select_buttons: bool = False, key_prefix: str = "check",
                 on_saved: Optional[Callable[[Any], Any]] = None, search: str = "",
                 kinds: Optional[dict] = None, groups: Optional[dict] = None,
                 group_texts: Sequence[str] = ("All", "None"), sorts: Sequence[str] = (),
                 sort_tooltip: str = "", loading: str = "") -> None:
        self.loading = loading
        self._set_options(options, checked, kinds, groups)
        self.prompt = prompt
        self.label = label or (lambda option: option)
        self.empty_text = empty_text
        self.note = note
        self.select_buttons = select_buttons
        self.key_prefix = key_prefix
        self.search_hint = search
        self.group_texts = tuple(group_texts)
        self.sorts = tuple(str(s) for s in sorts or ())
        self.sort_tooltip = sort_tooltip
        self.search_field: Optional[ft.TextField] = None
        self.kind_dropdown: Optional[ft.Dropdown] = None
        self.group_dropdown: Optional[ft.Dropdown] = None
        self.sort_dropdown: Optional[ft.Dropdown] = None
        self.sort_note: Optional[ft.Text] = None
        self.no_match: Optional[ft.Text] = None
        self.sort_busy: Any = None
        self.rows: Any = None   # the WindowedList
        self.list_view: Optional[ft.ListView] = None
        self.orders: dict = {}
        self.badges: dict = {}
        self.boxes: dict = {}
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save, on_saved=on_saved)
        self.save_button.disabled = bool(loading)

    def _set_options(self, options: Sequence[str], checked: Sequence[str], kinds: Optional[dict],
                     groups: Optional[dict], links: Optional[dict] = None,
                     link_tooltip: Optional[Callable[[str], str]] = None) -> None:
        self.options = [str(o) for o in options]
        known = set(self.options)
        self.links = {name: main for name, main in (links or {}).items()
                      if name in known and main in known and name != main}
        self.link_tooltip = link_tooltip
        ticked = set(checked or ())
        self.checked = {name: name in ticked for name in self.options}
        self.kinds = {str(k): str(v) for k, v in (kinds or {}).items()}
        self.groups = {str(k): str(v or "") for k, v in (groups or {}).items()}

    def set_options(self, options: Sequence[str], checked: Sequence[str] = (), *, kinds: Optional[dict] = None,
                    groups: Optional[dict] = None, prompt: Optional[str] = None, links: Optional[dict] = None,
                    link_tooltip: Optional[Callable[[str], str]] = None) -> None:
        """What a sheet opened with ``loading`` was waiting for: the list takes the loader's place and Save is on.
        ``links``: ``{option: main option}``, more names of one option: listed right after the main one in any order,
        all of them blue, shown, ticked and unticked together, and not in the saved list (desktop
        ``build_checklist_dialog``); ``link_tooltip(main)``: their tooltip."""
        self._set_options(options, checked, kinds, groups, links, link_tooltip)
        if prompt is not None:
            self.prompt = prompt
        self.loading = ""
        self.host.content = self._build_list()
        self.save_button.disabled = False
        self.ctx.push(self.host, self.save_button)

    def set_failed(self, message: str) -> None:
        """What the sheet was waiting for could not be read: ``message`` instead of the loader, Save stays off."""
        self.host.content = None
        self.ctx.push(self.host)
        self.set_error(message)

    def save(self) -> Any:
        return False if self.loading else super().save()   # half-loaded options are no answer

    def show(self) -> "FullScreenEditor":
        super().show()
        self.save_button.disabled = bool(self.loading)
        return self

    def build_body(self) -> ft.Control:
        self.host = ft.Container(expand=True, content=(
            ft.Container(content=HalgakosLoader(text=self.loading, column=True, size=56), alignment=ft.Alignment.CENTER,
                         key=f"{self.key_prefix}-loading") if self.loading else self._build_list()))
        return self.host

    def _build_list(self) -> ft.Control:
        header: list = []
        if self.prompt:
            header.append(ft.Text(self.prompt, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                  color=ft.Colors.ON_SURFACE_VARIANT))
        filters: list = []
        if self.search_hint and self.options:
            self.search_field = ft.TextField(hint_text=self.search_hint, prefix_icon=ft.Icons.SEARCH, dense=True,
                                             expand=True, on_change=lambda e: self.apply_filter(),
                                             key=f"{self.key_prefix}-search")
            filters.append(self.search_field)
        if self.kinds and self.options:
            counts: dict = {}
            for kind in self.kinds.values():
                counts[kind] = counts.get(kind, 0) + 1
            self.kind_dropdown = ft.Dropdown(
                value="", dense=True, width=173, text_size=12, content_padding=FILTER_PADDING, key=f"{self.key_prefix}-kind",
                options=[ft.DropdownOption(key="", text=f"All types ({len(self.kinds)})")]
                + [ft.DropdownOption(key=kind, text=f"{kind.capitalize()} ({count})") for kind, count in counts.items()],
                on_select=lambda e: self.apply_filter())
            filters.append(self.kind_dropdown)
        if self.groups and self.options:
            counts, missing = {}, 0
            for name in self.options:
                group = self.groups.get(name, "")
                if group:
                    counts[group] = counts.get(group, 0) + 1
                else:
                    missing += 1
            self.group_dropdown = ft.Dropdown(
                value=self.GROUP_ALL, dense=True, width=173, text_size=12, content_padding=FILTER_PADDING, key=f"{self.key_prefix}-group",
                options=[ft.DropdownOption(key=self.GROUP_ALL, text=f"{self.group_texts[0]} ({len(self.options)})")]
                + [ft.DropdownOption(key=group, text=f"{group} ({count})")
                   for group, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0].casefold()))]
                + ([ft.DropdownOption(key=self.GROUP_NONE, text=f"{self.group_texts[1]} ({missing})")]
                   if missing else []),
                on_select=lambda e: self.apply_filter())
        sort_controls: list = []
        if self.sorts and self.options:
            self.sort_dropdown = ft.Dropdown(
                value="0", dense=True, width=173, text_size=12, content_padding=FILTER_PADDING, key=f"{self.key_prefix}-sort",
                tooltip=self.sort_tooltip or None,
                options=[ft.DropdownOption(key=str(i), text=text) for i, text in enumerate(self.sorts)],
                on_select=lambda e: self.apply_order())
            self.sort_note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                     visible=False, key=f"{self.key_prefix}-sort-note")
            self.sort_busy = ft.Container(visible=False, key=f"{self.key_prefix}-sort-busy")
            sort_controls = [self.sort_dropdown, self.sort_busy, self.sort_note]
        if self.group_dropdown is not None and self.search_field is not None:
            # the search on its own line, the dropdowns under it (a phone has no room for all of them); in a row of its
            # own, where expand fills the width (straight in the column it took half the sheet's height as empty
            # space above the dropdowns)
            header.append(ft.Row([self.search_field]))
            filters = [self.kind_dropdown, self.group_dropdown] if self.kind_dropdown is not None \
                else [self.group_dropdown]
            header.append(ft.Row(filters + sort_controls, spacing=8, wrap=True,
                                 vertical_alignment=ft.CrossAxisAlignment.CENTER))
        else:
            if self.group_dropdown is not None:
                filters.append(self.group_dropdown)
            filters += sort_controls
            if filters:
                header.append(ft.Row(filters, spacing=8, wrap=bool(sort_controls),
                                     vertical_alignment=ft.CrossAxisAlignment.CENTER))
        if self.select_buttons and self.options:
            header.append(ft.Row([
                ft.TextButton(content="Select all", on_click=lambda e: self.set_all(True),
                              key=f"{self.key_prefix}-all"),
                ft.TextButton(content="Select none", on_click=lambda e: self.set_all(False),
                              key=f"{self.key_prefix}-none"),
            ], spacing=4, wrap=True))
        if filters:
            self.no_match = ft.Text("No matches", theme_style=ft.TextThemeStyle.BODY_SMALL,
                                    color=ft.Colors.ON_SURFACE_VARIANT, visible=False, key=f"{self.key_prefix}-none-found")
            header.append(self.no_match)
        self.boxes = {name: CheckRow(name, self.checked.get(name, False), f"{self.key_prefix}-{name}", self.box_text)
                      for name in self.options}
        together: dict = {}
        for name, main in self.links.items():
            row = self.boxes[name]
            row.main = main
            row.tooltip = self.link_tooltip(main) if self.link_tooltip is not None else None
            together.setdefault(main, [self.boxes[main]]).append(row)
        for main, linked in together.items():
            for row in linked:
                row.linked = tuple(linked)
            self.boxes[main].value = self.checked.get(main, False)
        self.rows = WindowedList(
            build_row=lambda name, _index: self.boxes[name].build(), key_of=lambda name: self.boxes[name].key,
            window_rows=max(1, len(self.options)), step=self.ROWS, scroll_keys=False, show_more=True, quiet_scroll=True,
            list_view=ft.ListView(expand=True, spacing=2, scroll_interval=80), key=f"{self.key_prefix}-rows")
        self.list_view = self.rows.list_view
        self.rows.set_items(self.current_order())
        below: list = []
        if not self.options and self.empty_text:
            header.append(ft.Text(self.empty_text, theme_style=ft.TextThemeStyle.BODY_SMALL))
        if self.note:
            below.append(ft.Text(self.note, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT))
        # the search and type dropdown stay put while the list scrolls
        return ft.Column([*header, self.rows.control, *below], expand=True, spacing=4)

    def box_text(self, name: str) -> str:
        """A box's text: its label, " (group)" when it has one, " · badge" when it has one."""
        text = self.label(name)
        group = self.groups.get(name, "")
        text = f"{text} ({group})" if group else text
        badge = self.badges.get(name)
        return f"{text} · {badge}" if badge not in (None, "") else text

    def current_order(self) -> list:
        """The options in the order the sort dropdown chooses (one it has no order for: ``options`` order)."""
        index = int(self.sort_dropdown.value or 0) if self.sort_dropdown is not None else 0
        order = [name for name in self.orders.get(index) or () if name in self.boxes]
        listed = set(order)
        order += [name for name in self.options if name not in listed]
        if not self.links:
            return order
        return [row.name for name in order if self.boxes[name].main is None
                for row in self.boxes[name].linked or (self.boxes[name],)]

    def shown_options(self) -> list:
        """The options the filters show, in the list's order."""
        return [name for name in self.current_order() if self.boxes[name].visible]

    def apply_order(self) -> None:
        """List the shown options in the chosen sort's order from its top (the ticks are the options' own: kept)."""
        if self.rows is None:
            return
        shown = self.shown_options()
        if shown == self.rows.items:
            return
        for name in self.rows.items:
            self.boxes[name].box = None
        self.rows.set_items(shown)
        self.ctx.push(self.rows.control)

    def set_order(self, index: int, names: Sequence[str]) -> None:
        """The order of sort ``index``; the list moves at once when that sort is chosen."""
        self.orders[int(index)] = list(names or ())
        if self.sort_dropdown is not None and int(self.sort_dropdown.value or 0) == int(index):
            self.apply_order()

    def set_badges(self, badges: dict) -> None:
        """" · text" after each box's label (``{option: text}``; an option without one shows none)."""
        self.badges = dict(badges or {})
        for row in self.boxes.values():
            if row.box is not None:
                row.box.label = row.label
        if self.rows is not None:
            self.ctx.push(self.rows.control)

    def set_sort_note(self, text: str) -> None:
        """The grey note after the sort dropdown ('' hides it)."""
        if self.sort_note is None:
            return
        self.sort_note.value = text or ""
        self.sort_note.visible = bool(text)
        # the mascot turns beside the note while something is still being worked out
        self.sort_busy.content = HalgakosLoader(text="", size=20) if text else None
        self.sort_busy.visible = bool(text)
        self.ctx.push(self.sort_busy, self.sort_note)

    def apply_filter(self) -> None:
        """Show only the boxes that match the search text (a box's own text or tooltip, not its group), the chosen
        type and the chosen group."""
        query = (self.search_field.value or "").strip().casefold() if self.search_field is not None else ""
        kind = (self.kind_dropdown.value or "") if self.kind_dropdown is not None else ""
        group = (self.group_dropdown.value or self.GROUP_ALL) if self.group_dropdown is not None else self.GROUP_ALL
        if group == self.GROUP_NONE:
            group = None   # the options without a group
        shown = 0

        def matches(box: CheckRow) -> bool:
            return ((not kind or self.kinds.get(box.name) == kind)
                    and (group == self.GROUP_ALL or (self.groups.get(box.name) or None) == group)
                    and (not query or query in self.label(box.name).casefold()
                         or query in str(box.tooltip or "").casefold()))
        for box in self.boxes.values():
            box.visible = any(matches(each) for each in box.linked or (box,))
            shown += bool(box.visible)
        if self.no_match is not None:
            self.no_match.visible = bool(self.boxes) and not shown
            self.ctx.push(self.no_match)
        self.apply_order()

    def set_all(self, value: bool) -> None:
        """Select all / Select none (with a search or type chosen, only the boxes shown)."""
        for row in self.boxes.values():
            if row.visible:
                row.value = value
        if self.rows is not None:
            self.ctx.push(self.rows.control)

    def collect(self) -> Any:
        return [name for name in self.options if self.boxes[name].value and self.boxes[name].main is None]


class EntryTypePickerEditor(ChecklistEditor):
    """A checkbox per entry type (desktop "Configure…" / Refinement "Selected Entry Types"): the
    configured ``custom_entry_types``; a saved value outside them stays listed (ticked) so it can be
    cleared. A saved "terms" also ticks "term" and the other way round (desktop picker rule)."""

    def __init__(self, ctx: Any, *, title: str, value: Sequence[Any], options: Sequence[str],
                 on_save: Optional[SaveHandler] = None, subtitle: Optional[str] = None, prompt: str = "") -> None:
        saved = [str(v).strip() for v in (value or []) if str(v).strip()]
        lowered = set()
        for item in saved:
            low = item.lower()
            lowered.update((low, low[:-1] if low.endswith("s") else low + "s"))
        names = [str(o) for o in options]
        for item in saved:
            if item.lower() not in {n.lower() for n in names} and not any(
                    item.lower() in (n.lower(), n.lower() + "s", n.lower()[:-1]) for n in names):
                names.append(item)
        super().__init__(ctx, title=title, subtitle=subtitle, on_save=on_save, prompt=prompt, options=names,
                         checked=[name for name in names if name.lower() in lowered],
                         label=lambda name: name.capitalize(), key_prefix="entry-pick",
                         empty_text="No entry types configured (Glossary › Balanced/Full › Entry Type Configuration).")
