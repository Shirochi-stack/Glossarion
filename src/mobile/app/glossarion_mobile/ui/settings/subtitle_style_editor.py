"""The subtitle style editor and the output language list of videos: opened from Settings › Subtitles and shown by the
"Video translation" question of a run (``services/video_questions``). What a style is: the shared ``subtitle_style``."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.color_picker import ColorPickerDialog
from glossarion_mobile.ui.components.dialogs import close_dialog, dialog_body, dialog_column
from glossarion_mobile.ui.responsive import current_density
from glossarion_mobile.ui.settings.editors import FullScreenEditor, SaveHandler
from glossarion_mobile.ui.theme import HIT_TARGET, number_keyboard

__all__ = ["LanguageList", "StyleRow", "SubtitleStyleEditor", "VideoLanguagesEditor"]

FONT_EXTENSIONS = ("ttf", "otf", "ttc")
STYLE_EXTENSIONS = ("ass", "ssa")
PREVIEW_HEIGHT = 150
PREVIEW_SCALE = 0.4   # the preview shows a part of the 1920x1080 screen a style is made for


class LanguageList:
    """The output languages to tick and drag into order. ``control`` goes on the page."""

    def __init__(self, languages: Sequence[tuple], height: Optional[int] = None) -> None:
        self.boxes = [ft.Checkbox(label=name, value=ticked, key=f"video-language-{name}") for name, ticked in languages]
        # the list says which control is where: a drag moves both
        self.control = ft.ReorderableListView(
            controls=[ft.Row([ft.Container(box, expand=True),
                              ft.ReorderableDragHandle(content=ft.Icon(ft.Icons.DRAG_HANDLE),
                                                       mouse_cursor=ft.MouseCursor.GRAB),
                              ft.Container(width=16)], spacing=0,   # the scroll bar's place
                             key=f"row-{box.key}") for box in self.boxes],
            show_default_drag_handles=False, height=height, expand=height is None, key="video-languages",
            on_reorder=self._moved)

    def _moved(self, e: Any) -> None:
        old, new = int(e.old_index), int(e.new_index)
        for items in (self.boxes, self.control.controls):
            items.insert(max(0, min(new, len(items) - 1)), items.pop(old))

    def ticked(self) -> list:
        return [box.label for box in self.boxes if box.value]


class VideoLanguagesEditor(FullScreenEditor):
    def __init__(self, ctx: Any, *, title: str, languages: Sequence[tuple], on_save: Optional[SaveHandler] = None) -> None:
        import subtitle_settings as ss

        self.languages = LanguageList(languages)
        super().__init__(ctx, title=title, subtitle=ss.LANGUAGES_TIP, on_save=on_save)

    def build_body(self) -> ft.Control:
        return ft.Container(self.languages.control, expand=True)

    def collect(self) -> Any:
        import subtitle_settings as ss

        ticked = self.languages.ticked()
        if not ticked:
            raise ValueError(ss.NO_LANGUAGE)
        return ticked


class StyleRow:
    """``Style: <summary> [Change…]`` of the question. ``values``: the config keys of the style editor."""

    def __init__(self, ctx: Any, values: dict, output_format: str) -> None:
        import subtitle_style as st

        self.ctx, self.values, self.output_format = ctx, dict(values), output_format
        self.text = ft.Text("", color=ft.Colors.ON_SURFACE_VARIANT)
        self.button = ft.TextButton(content=st.CHANGE_BUTTON, key="video-style", visible=ctx is not None,
                                    on_click=lambda e=None: self.change())
        self.control = ft.Row([ft.Text(st.STYLE_LABEL, weight=ft.FontWeight.W_600), self.text, self.button], wrap=True,
                              spacing=8, run_spacing=0, vertical_alignment=ft.CrossAxisAlignment.CENTER)
        self._show()

    def _show(self) -> None:
        import subtitle_settings as ss

        self.text.value = ss.style_summary(self.values)

    def change(self) -> "SubtitleStyleEditor":
        self.editor = SubtitleStyleEditor(self.ctx, values=self.values, output_format=self.output_format,
                                          on_save=self._changed)
        return self.editor.show()

    def _changed(self, values: dict) -> None:
        self.values = dict(values)
        self._show()
        self.ctx.push(self.text)


class SubtitleStyleEditor(FullScreenEditor):
    """``values``: the four config keys of ``subtitle_settings.style_values``; saves them the same way."""

    def __init__(self, ctx: Any, *, values: dict, output_format: str = "same",
                 on_save: Optional[SaveHandler] = None) -> None:
        import subtitle_style as st

        self.values, self.output_format = dict(values), output_format
        self.line = str(values.get(st.STYLE_KEY) or "")
        self.font_file = str(values.get(st.FONT_FILE_KEY) or "")
        self.fields: dict[str, Any] = {}
        self.colors: dict[str, str] = {}
        super().__init__(ctx, title=st.EDITOR_TITLE, on_save=on_save)
        self.show_line(self.line)
        self._mode_changed()

    def show(self) -> "SubtitleStyleEditor":
        super().show()
        if self.font_file:
            self.ctx.spawn(self._load_saved_font(self.font_file))
        return self

    # ---- the fields ----------------------------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        import subtitle_style as st

        names = {key: label for key, label, _kind in st.EDITOR_FIELDS}
        self.mode = ft.Dropdown(
            value=self.values.get(st.MODE_KEY) or "keep", dense=True, width=260, key="style-mode",
            options=[ft.DropdownOption(key=value, text=text) for value, text in st.STYLE_MODES],
            on_select=lambda e: self._mode_changed())
        picking = getattr(self.ctx, "file_picker_factory", None) is not None
        self.load = ft.TextButton(content=st.LOAD_BUTTON, key="style-load", visible=picking, on_click=self._on_load)
        self.reset = ft.TextButton(content=st.RESET_BUTTON, key="style-reset", on_click=lambda e: self.show_line(""))

        def text_field(key: str, width: Optional[int] = None, **extra: Any) -> ft.TextField:
            field = ft.TextField(label=names[key], dense=True, width=width, border_radius=tokens.RADII["field"],
                                 color=ft.Colors.ON_SURFACE, on_change=lambda e: self._edited(), key=f"style-{key}", **extra)
            self.fields[key] = field
            return field

        def number(key: str) -> ft.TextField:
            return text_field(key, 170 if key == "margin_vertical" else 140, keyboard_type=number_keyboard())

        def box(key: str, width: int) -> ft.Checkbox:
            # a width: a labelled checkbox in a wrapping row takes the whole row without one
            self.fields[key] = check = ft.Checkbox(label=names[key], key=f"style-{key}", width=width,
                                                   label_style=ft.TextStyle(size=14),
                                                   on_change=lambda e: self._edited())
            return check

        def color(key: str) -> ft.Control:
            swatch = ft.Container(width=40, height=40, border_radius=8, border=ft.Border.all(1, ft.Colors.OUTLINE),
                                  tooltip=names[key], on_click=lambda e, k=key: self.pick_color(k), key=f"style-{key}")
            self.fields[key] = swatch
            return line([swatch, ft.Text(names[key], width=140), number(key.replace("_color", "") + "_opacity")])

        def line(controls: Sequence[ft.Control]) -> ft.Row:
            return ft.Row(list(controls), wrap=True, spacing=12, run_spacing=8,
                          vertical_alignment=ft.CrossAxisAlignment.CENTER)

        self.pick_font = ft.TextButton(content=st.FONT_FILE_BUTTON, tooltip=st.FONT_FILE_TIP, key="style-font-file",
                                       visible=picking, on_click=self._on_font)
        self.font_name = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL)
        self.drop_font = ft.IconButton(icon=ft.Icons.CLOSE, tooltip="Remove", icon_size=16, key="style-font-drop",
                                       size_constraints=HIT_TARGET, on_click=lambda e: self._set_font_file(""))
        self.fields["alignment"] = position = ft.Dropdown(
            label=names["alignment"], dense=True, width=180, key="style-alignment",
            options=[ft.DropdownOption(key=str(value), text=text) for value, text in st.ALIGNMENTS],
            on_select=lambda e: self._edited())
        self.form = ft.Column([
            line([text_field("font", 220), self.pick_font, self.font_name, self.drop_font]),
            line([number("size"), box("bold", 90), box("italic", 90), box("underline", 130)]),
            color("color"), color("outline_color"), color("shadow_color"),
            line([number("outline"), number("shadow"), box("box", 210)]),
            line([position, number("margin_vertical"), number("margin_left"), number("margin_right")]),
        ], spacing=current_density().card_gap, tight=True)
        self.override = ft.Checkbox(label=st.OVERRIDE_LABEL, tooltip=st.OVERRIDE_TIP, key="style-override",
                                    value=bool(self.values.get(st.OVERRIDE_KEY)))
        self.preview = ft.Container(
            height=PREVIEW_HEIGHT, border_radius=tokens.RADII["card"], clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            gradient=ft.LinearGradient(begin=ft.Alignment.TOP_LEFT, end=ft.Alignment.BOTTOM_RIGHT,
                                       colors=["#3B5D7D", "#8AA6B8", "#D8CDB4"]))
        self.note = ft.Text(st.NOTES.get(self.output_format, ""), theme_style=ft.TextThemeStyle.BODY_SMALL,
                            color=ft.Colors.ON_SURFACE_VARIANT)
        # the preview stays in sight while the fields scroll
        return ft.Column([
            line([self.mode, self.load, self.reset]), self.preview,
            ft.Column([ft.Container(height=2), self.form, self.override, self.note], spacing=8, expand=True,
                      scroll=ft.ScrollMode.AUTO),
        ], spacing=8, expand=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    def _shown(self) -> dict:
        import subtitle_style as st

        values = {}
        for key, _label, kind in st.EDITOR_FIELDS:
            field = self.fields[key]
            values[key] = (self.colors[key] if kind == "color" else bool(field.value) if kind == "bool"
                           else field.value or "")
        return values

    def show_line(self, line: str) -> None:
        """Fill the fields from a style line."""
        import subtitle_style as st

        self.line = line
        kinds = {key: kind for key, _label, kind in st.EDITOR_FIELDS}
        for key, value in st.editor_values(line).items():
            if kinds[key] == "color":
                self.colors[key] = self.fields[key].bgcolor = value
            else:
                self.fields[key].value = value if isinstance(value, (bool, str)) else f"{value:g}"
        self._edited()

    def _edited(self) -> None:
        import subtitle_style as st

        self.line = st.with_values(self.line, self._shown())
        self._draw(st.editor_values(self.line if self.mode.value == "custom" else ""))
        self.ctx.push(self.body)

    def _mode_changed(self) -> None:
        import subtitle_style as st

        custom, ass = self.mode.value == "custom", self.output_format in ("same", "ass")
        for key, field in self.fields.items():   # what the output format drops is grey
            field.disabled = not (custom and st.applies(key, self.output_format))
            if key in self.colors:
                field.opacity = 0.35 if field.disabled else 1
        self.pick_font.disabled = self.override.disabled = not (custom and ass)
        self.reset.disabled = not custom
        self._set_font_file(self.font_file)
        self._edited()

    # ---- the preview ---------------------------------------------------------------------------------------------

    def _draw(self, values: dict) -> None:
        import subtitle_style as st

        def color(name: str) -> str:
            return ft.Colors.with_opacity(values[name.replace("_color", "") + "_opacity"] / 100, values[name])

        def layer(**style: Any) -> ft.Text:
            return ft.Text(st.PREVIEW_TEXT, no_wrap=True, style=ft.TextStyle(
                font_family=values["font"], size=max(1, values["size"] * PREVIEW_SCALE * 0.8), height=1.2,
                weight=ft.FontWeight.BOLD if values["bold"] else ft.FontWeight.NORMAL, italic=values["italic"],
                decoration=ft.TextDecoration.UNDERLINE if values["underline"] else None, **style))

        outline, shadow = values["outline"] * PREVIEW_SCALE, values["shadow"] * PREVIEW_SCALE
        shadows = [ft.BoxShadow(color=color("shadow_color"), offset=ft.Offset(shadow, shadow))] if shadow else None
        if values["box"]:
            text: ft.Control = ft.Container(layer(color=color("color")), bgcolor=color("outline_color"), shadow=shadows,
                                            padding=outline)
        else:
            layers = [layer(color=color("color"), shadow=None if outline else shadows)]
            if outline:
                layers.insert(0, layer(shadow=shadows, foreground=ft.Paint(
                    color=color("outline_color"), stroke_width=outline * 2, style=ft.PaintingStyle.STROKE,
                    stroke_join=ft.StrokeJoin.ROUND)))
            text = ft.Stack(layers)
        column, row = (values["alignment"] - 1) % 3, (values["alignment"] - 1) // 3
        self.preview.content = text
        self.preview.alignment = ft.Alignment(column - 1, 1 - row)
        left, right, edge = (values[name] * PREVIEW_SCALE for name in ("margin_left", "margin_right", "margin_vertical"))
        self.preview.padding = ft.Padding(left=left, right=right, top=edge if row == 2 else 0,
                                          bottom=edge if row == 0 else 0)

    # ---- colours, fonts and files --------------------------------------------------------------------------------

    def pick_color(self, key: str) -> ColorPickerDialog:
        import subtitle_style as st

        def picked(value: str) -> None:
            self.colors[key] = self.fields[key].bgcolor = value.upper()
            self._edited()

        title = next(label for field, label, _kind in st.EDITOR_FIELDS if field == key)
        dialog = ColorPickerDialog(title=title, value=self.colors[key], on_pick=picked)
        dialog.show(self.ctx.page)
        return dialog

    def _set_font_file(self, path: str) -> None:
        self.font_file = path
        self.font_name.value = os.path.basename(path)
        self.drop_font.visible = bool(path)
        self.ctx.push(self.body)

    async def _pick(self, title: str, extensions: Sequence[str]) -> Any:
        """The picked file: ``(path, name)``, None when none was picked."""
        try:
            files = await self.ctx.file_picker_factory().pick_files(
                dialog_title=title, file_type=ft.FilePickerFileType.ANY)   # phones have no type for .ass
        except Exception as exc:
            self.set_error(str(exc))
            return None
        picked = files[0] if files else None
        if picked is None or not picked.path:
            return None
        if not picked.name.lower().endswith(tuple("." + extension for extension in extensions)):
            self.set_error(f"{picked.name}: " + " / ".join("." + extension for extension in extensions))
            return None
        self.set_error(None)
        return picked.path, picked.name

    async def _on_font(self, e: Any = None) -> None:
        import subtitle_style as st

        picked = await self._pick(st.FONT_FILE_BUTTON, FONT_EXTENSIONS)
        if picked is not None:
            await self.use_font_file(*picked)

    async def use_font_file(self, path: str, name: str) -> None:
        import subtitle_style as st

        try:
            family = await self.ctx.run_io(st.font_family, path, name)
            path = await self.ctx.run_io(self._kept, path, name)
        except (OSError, ValueError) as exc:
            self.set_error(str(exc))
            return
        self._load_font(family, path)
        self._set_font_file(path)
        self.fields["font"].value = family
        self._edited()

    def _kept(self, path: str, name: str) -> str:
        """A phone hands out a copy that goes away: the font is kept with the app's other imported files."""
        from glossarion_mobile.runtime_bootstrap import detect_platform

        folder = (getattr(self.ctx, "extras", None) or {}).get("import_dir")
        if detect_platform() not in ("android", "ios") or not folder:
            return os.path.abspath(path)
        import shutil

        os.makedirs(folder, exist_ok=True)
        return shutil.copy2(path, os.path.join(folder, name))

    async def _load_saved_font(self, path: str) -> None:
        import subtitle_style as st

        try:
            family = await self.ctx.run_io(st.font_family, path)
        except ValueError:   # not there any more: the run's log says so
            return
        self._load_font(family, path)

    def _load_font(self, family: str, path: str) -> None:
        """The preview can draw a font that is not installed."""
        page = self.ctx.page
        try:
            page.fonts = {**(page.fonts or {}), family: path}
            page.update()
        except Exception:   # a page without fonts (tests)
            pass

    async def _on_load(self, e: Any = None) -> None:
        import subtitle_style as st

        picked = await self._pick(st.LOAD_BUTTON.split(" ", 1)[1], STYLE_EXTENSIONS)
        if picked is not None:
            await self.use_style_file(*picked)

    async def use_style_file(self, path: str, name: str) -> None:
        import subtitle_style as st

        try:
            styles = await self.ctx.run_io(st.load_styles, path, name)
        except (OSError, ValueError) as exc:
            self.set_error(str(exc))
            return
        if len(styles) == 1:
            self.use_style(styles[0][1])
        else:
            self._choose_style(name, styles)

    def use_style(self, line: str) -> None:
        self.mode.value = "custom"
        self.show_line(line)
        self._mode_changed()

    def _choose_style(self, name: str, styles: Sequence[tuple]) -> None:
        import subtitle_settings as ss
        import subtitle_style as st

        def use(line: str) -> None:
            close_dialog(self.ctx.page, self.chooser)
            self.use_style(line)

        rows = [ft.ListTile(title=ft.Text(style), subtitle=ft.Text(ss.style_summary(
            {st.MODE_KEY: "custom", st.STYLE_KEY: line})), on_click=lambda e, line=line: use(line)) for style, line in styles]
        self.chooser = ft.AlertDialog(
            scrollable=True, key="style-chooser", title=ft.Text(st.LOAD_TITLE),
            content=dialog_body(dialog_column([ft.Text(st.LOAD_TEXT.format(name=name, count=len(styles))), *rows], spacing=2)),
            actions=[ft.TextButton(content="Cancel", on_click=lambda e: close_dialog(self.ctx.page, self.chooser))])
        self.ctx.page.show_dialog(self.chooser)

    # ---- the answer ----------------------------------------------------------------------------------------------

    def collect(self) -> Any:
        import subtitle_style as st

        return {st.MODE_KEY: self.mode.value, st.STYLE_KEY: "" if st.is_plain(self.line) else self.line,
                st.OVERRIDE_KEY: bool(self.override.value), st.FONT_FILE_KEY: self.font_file}