"""ThemesPage: the Reader's full-screen Themes page (the card's Theme row ⋯, Settings › Themes).

Laid out like the Lithium reader's Themes page, in the page's colours: ✕ / "Themes" / a reset icon on top, then two
tabs:

* Colours: on the left every colour theme as a large circle with its name (the built-in ``READER_THEMES``, then the
  reader's own) and "+ New" at the bottom; on the right the theme picked there: its name with ✎ rename and ⋮
  (Duplicate; Delete for the reader's own), "ACTIVE" with a check when it is the one in use (else a tap uses it),
  a Preview (a paragraph and a link in the theme), Colors (Background / Text / Links: a tap on the circle opens a
  colour picker) and Settings ("Use dark interface": dark bars and status bar, like the built-in dark themes).
  Built-in themes keep their colours (Duplicate makes an editable copy).
* Interactive style: Default (the book's own style) and every interactive style preset with a live preview; a tap
  forces that style, exactly like a theme circle on the card.

How they combine (the Reader's ``_page_colours`` / ``override_css``): an interactive style replaces the page
styling, colours included; the book's own interactive style does the same while the style is Default; a colour
theme paints the page when neither is in force (Default on a book without a style of its own).

The page never stores anything itself: ``on_change({name: value})`` goes through the Reader's ``_apply_settings``
(like the card), ``on_custom(themes)`` stores the reader's own themes (config.json ``epub_reader_custom_themes``)
and ``on_reset()`` puts the defaults back.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import flet as ft

from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.dialogs import ConfirmDialog, close_dialog
from glossarion_mobile.ui.reader import model as rm
from glossarion_mobile.ui.reader.aa_sheet import DEFAULT_STYLE_LABEL, preset_label
from glossarion_mobile.ui.reader.pages import ReaderPage, section_header
from glossarion_mobile.ui.reader.sheets import paint_page_colours
from glossarion_mobile.ui.theme import HIT_TARGET

__all__ = ["BUILTIN_COLOURS_REASON", "COLOUR_SWATCHES", "ColourPickerSheet", "STYLE_NOTE", "THEMES_TITLE",
           "ThemesPage"]

THEMES_TITLE = "Themes"
TAB_COLOURS = "Colours"
TAB_STYLES = "Interactive style"
BIG_CIRCLE = 56
LEFT_WIDTH = 96
BUILTIN_COLOURS_REASON = "A built-in theme keeps its colours: Duplicate it to make your own"
STYLE_NOTE = ("An interactive style replaces the page styling, colours included. Colour themes paint the page "
              "while the style is Default and the book has no style of its own.")
PREVIEW_TEXT = ("The rain had stopped by the time she reached the old bookshop. Inside, the lamps were already lit, "
                "and the shelves smelled of paper and dust. ")
PREVIEW_LINK = "Read the next chapter"
#: The colour picker's swatches (a hex field takes any other colour).
COLOUR_SWATCHES = (
    "#000000", "#121212", "#1e1e1e", "#2b2b2b", "#424242", "#616161", "#9e9e9e", "#d4d4d4", "#eeeeee", "#ffffff",
    "#faf9f6", "#f4ecd8", "#e8dcc0", "#5b4636", "#3e2c1c", "#0d1117", "#1a2e1a", "#2e1a2e", "#1a237e", "#0d47a1",
    "#1a73e8", "#58a6ff", "#00838f", "#2e7d32", "#7ec87e", "#f9a825", "#ef6c00", "#c62828", "#ad1457", "#f8bbd0",
)


class ColourPickerSheet:
    """A compact colour picker: a grid of swatches and a hex field; ``on_pick("#rrggbb")`` on a swatch or Use."""

    def __init__(self, title: str, colour: str, *, on_pick: Callable[[str], Any], bg: Optional[str] = None,
                 theme: Optional[ft.Theme] = None, dark: bool = False) -> None:
        self.on_pick = on_pick
        self._page: Any = None
        self.field = ft.TextField(label="Hex colour", value=colour, dense=True, expand=True, max_length=7,
                                  on_submit=lambda e: self.use(e.control.value), key="colour-hex")
        self.error = ft.Text("", color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL, visible=False)
        swatches = [ft.Container(width=36, height=36, border_radius=18, bgcolor=c, ink=True, tooltip=c,
                                 border=ft.Border.all(3 if c == colour else 1,
                                                      ft.Colors.PRIMARY if c == colour else ft.Colors.OUTLINE),
                                 on_click=lambda e, c=c: self.use(c), key=f"colour-{c}")
                    for c in COLOUR_SWATCHES]
        body = ft.Column([
            ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_MEDIUM),
            ft.Row(swatches, wrap=True, spacing=8, run_spacing=8),
            ft.Row([self.field, ft.FilledButton(content="Use", on_click=lambda e: self.use(self.field.value),
                                                key="colour-use")],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            self.error,
        ], spacing=12, tight=True)
        self.frame = ft.Container(content=body, padding=ft.Padding.only(left=16, right=16, bottom=16))
        self.sheet = ft.BottomSheet(content=self.frame, show_drag_handle=True, scrollable=True)
        if bg:
            paint_page_colours(self.frame, bg, theme, dark=dark)
            self.sheet.bgcolor = bg

    def use(self, value: Any) -> Optional[str]:
        colour = rm._hex_colour(str(value or "").strip())
        if not colour:
            self.error.value = "Use a colour like #1e1e1e"
            self.error.visible = True
            ReaderPage.push(self.error)
            return None
        colour = colour[:7].lower()
        self.close()
        call_handler(self.on_pick, colour)
        return colour

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.sheet)

    def close(self) -> None:
        close_dialog(self._page, self.sheet)


class ThemesPage(ReaderPage):
    def __init__(
        self,
        settings: rm.ReaderSettings,
        themes: Sequence[Mapping[str, Any]],
        *,
        builtin_count: int,
        presets: Sequence[Mapping[str, Any]] = (),
        book_colours: Optional[tuple] = None,
        on_change: Optional[Callable[[dict], Any]] = None,
        on_custom: Optional[Callable[[list], Any]] = None,
        on_remove: Optional[Callable[[int], Any]] = None,
        on_reset: Optional[Callable[[], Any]] = None,
        on_close: Optional[Callable[[Any], Any]] = None,
        page: Any = None,
        tab: str = TAB_COLOURS,
    ) -> None:
        self.settings = settings
        self.themes = [dict(t) for t in themes]
        self.builtin_count = max(0, int(builtin_count))
        self.presets = [dict(p) for p in presets or ()]
        self.book_colours = book_colours
        self.on_change = on_change
        self.on_custom = on_custom
        self.on_remove = on_remove  # a theme of one's own is deleted: the Reader moves every stored choice with it
        self.on_reset = on_reset
        self.page = page
        self.tab = tab if tab in (TAB_COLOURS, TAB_STYLES) else TAB_COLOURS
        self.selected = settings.theme if 0 <= settings.theme < len(self.themes) else 0
        self.sheet_colours: dict = {}  # bg / theme / dark for the picker and dialogs (the Reader sets it)
        self.last_dialog: Any = None
        self.picker: Optional[ColourPickerSheet] = None

        self.reset_button = ft.IconButton(icon=ft.Icons.RESTORE, tooltip="Reset themes to defaults",
                                          size_constraints=HIT_TARGET, on_click=lambda e: self.ask_reset(),
                                          key="themes-reset")
        self.tab_bar = ft.TabBar(tabs=[ft.Tab(label=TAB_COLOURS), ft.Tab(label=TAB_STYLES)], on_click=self._on_tab,
                                 key="themes-tab-bar")
        self.tabs = ft.Tabs(length=2, selected_index=0 if self.tab == TAB_COLOURS else 1,
                            content=self.tab_bar, key="themes-tabs")
        self.theme_list = ft.ListView(controls=[], spacing=8, padding=ft.Padding.symmetric(vertical=8),
                                      key="themes-list")
        self.detail = ft.ListView(controls=[], spacing=4, expand=True, padding=ft.Padding.only(right=8, bottom=24),
                                  key="themes-detail")
        self.colours_body = ft.Row([ft.Container(content=self.theme_list, width=LEFT_WIDTH), ft.VerticalDivider(width=1),
                                    self.detail], spacing=0, expand=True, vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                                   key="themes-colours")
        self.styles_list = ft.ListView(controls=[], spacing=0, expand=True, padding=ft.Padding.only(bottom=24),
                                       key="themes-styles")
        self.content_slot = ft.Container(expand=True, key="themes-content")
        body = ft.Column([self.tabs, self.content_slot], spacing=0, expand=True)
        super().__init__(THEMES_TITLE, body=body, on_close=on_close, close_icon=ft.Icons.CLOSE, close_tooltip="Close",
                         actions=[self.reset_button], key="reader-themes-page")
        self.render()

    # ---- state ------------------------------------------------------------------------------------------

    def is_custom(self, index: int) -> bool:
        return index >= self.builtin_count and bool(self.themes[index].get("custom")) if 0 <= index < len(
            self.themes) else False

    def active_index(self) -> Optional[int]:
        """The colour theme in use (None while follow app theme picks it)."""
        if self.settings.follow_app_theme:
            return None
        return self.settings.theme if 0 <= self.settings.theme < len(self.themes) else 0

    def custom(self) -> list:
        return [t for i, t in enumerate(self.themes) if self.is_custom(i)]

    # ---- rendering ------------------------------------------------------------------------------------------

    def render(self) -> None:
        if self.tab == TAB_COLOURS:
            self.selected = max(0, min(self.selected, len(self.themes) - 1))
            self.theme_list.controls = self._theme_circles()
            self.detail.controls = self._detail()
            self.content_slot.content = self.colours_body
        else:
            self.styles_list.controls = self._style_rows()
            self.content_slot.content = self.styles_list
        self.push(self.content_slot)

    def _circle_item(self, *, bg: str, fg: str, label: str, selected: bool, active: bool, on_click: Callable,
                     key: str, icon: Any = None) -> ft.Control:
        circle = ft.Container(
            width=BIG_CIRCLE,
            height=BIG_CIRCLE,
            border_radius=BIG_CIRCLE / 2,
            bgcolor=bg,
            border=ft.Border.all(3 if selected else 1, ft.Colors.PRIMARY if selected else ft.Colors.OUTLINE),
            alignment=ft.Alignment.CENTER,
            content=ft.Icon(ft.Icons.CHECK if active else icon, color=fg, size=22) if (active or icon) else
            ft.Text("Aa", color=fg, weight=ft.FontWeight.W_600),
        )
        return ft.Container(
            content=ft.Column([circle, ft.Text(label, theme_style=ft.TextThemeStyle.LABEL_MEDIUM, max_lines=1,
                                               overflow=ft.TextOverflow.ELLIPSIS, text_align=ft.TextAlign.CENTER)],
                              spacing=4, horizontal_alignment=ft.CrossAxisAlignment.CENTER, tight=True),
            ink=True,
            border_radius=12,
            padding=ft.Padding.symmetric(vertical=4, horizontal=2),
            on_click=on_click,
            key=key,
        )

    def _theme_circles(self) -> list:
        active = self.active_index()
        out = []
        for index, theme in enumerate(self.themes):
            out.append(self._circle_item(bg=str(theme.get("bg") or "#1e1e1e"), fg=str(theme.get("fg") or "#ffffff"),
                                         label=str(theme.get("name") or f"Theme {index + 1}"),
                                         selected=index == self.selected, active=index == active,
                                         on_click=lambda e, i=index: self.select(i), key=f"themes-theme-{index}"))
        out.append(self._circle_item(bg=ft.Colors.SURFACE_CONTAINER_HIGHEST, fg=ft.Colors.ON_SURFACE, label="New",
                                     selected=False, active=False, on_click=lambda e: self.new_theme(),
                                     key="themes-new", icon=ft.Icons.ADD))
        return out

    def _colour_row(self, label: str, field: str, theme: Mapping[str, Any], editable: bool) -> ft.Control:
        colour = str(theme.get(field) or theme.get("fg") or "#808080")
        dot = ft.Container(width=32, height=32, border_radius=16, bgcolor=colour,
                           border=ft.Border.all(1, ft.Colors.OUTLINE))
        return ft.ListTile(
            title=ft.Text(label),
            subtitle=ft.Text(colour if editable else f"{colour} · built-in", theme_style=ft.TextThemeStyle.BODY_SMALL,
                             color=ft.Colors.ON_SURFACE_VARIANT),
            trailing=dot,
            on_click=lambda e: self.pick_colour(field) if editable else self._explain_builtin(),
            min_height=HIT_TARGET.min_height,
            key=f"themes-colour-{field}",
        )

    def _detail(self) -> list:
        if not self.themes:
            return []
        index = self.selected
        theme = self.themes[index]
        custom = self.is_custom(index)
        name = str(theme.get("name") or f"Theme {index + 1}")
        menu_items = [ft.PopupMenuItem(content="Duplicate", icon=ft.Icons.CONTENT_COPY, height=40,
                                       on_click=lambda e: self.duplicate(), key="themes-duplicate")]
        if custom:
            menu_items.append(ft.PopupMenuItem(content="Delete", icon=ft.Icons.DELETE_OUTLINE, height=40,
                                               on_click=lambda e: self.ask_delete(), key="themes-delete"))
        head = ft.Row([
            ft.Text(name, theme_style=ft.TextThemeStyle.HEADLINE_SMALL, expand=True, max_lines=2,
                    key="themes-name"),
            ft.IconButton(icon=ft.Icons.EDIT_OUTLINED, tooltip="Rename", size_constraints=HIT_TARGET,
                          disabled=not custom, on_click=lambda e: self.ask_rename(), key="themes-rename"),
            ft.PopupMenuButton(icon=ft.Icons.MORE_VERT, tooltip="More", items=menu_items, key="themes-more"),
        ], vertical_alignment=ft.CrossAxisAlignment.CENTER, spacing=0)
        active = index == self.active_index()
        if active:
            status = ft.Row([ft.Icon(ft.Icons.CHECK_CIRCLE, color=ft.Colors.PRIMARY, size=20),
                             ft.Text("ACTIVE", weight=ft.FontWeight.W_600, color=ft.Colors.PRIMARY)],
                            spacing=6, key="themes-active")
        else:
            status = ft.OutlinedButton(content="Use this theme", icon=ft.Icons.CHECK, on_click=lambda e: self.activate(),
                                       key="themes-activate")
        bg = str(theme.get("bg") or "#1e1e1e")
        fg = str(theme.get("fg") or "#ffffff")
        link = str(theme.get("link") or fg)
        preview = ft.Container(
            content=ft.Text(spans=[ft.TextSpan(PREVIEW_TEXT, style=ft.TextStyle(color=fg)),
                                   ft.TextSpan(PREVIEW_LINK, style=ft.TextStyle(color=link,
                                                                                decoration=ft.TextDecoration.UNDERLINE))],
                            size=15),
            bgcolor=bg,
            border_radius=12,
            padding=16,
            border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
            key="themes-preview",
        )
        # a Checkbox label takes the app's DefaultTextStyle (dark red on a dark page): colour it from the palette
        dark_box = ft.Checkbox(label="Use dark interface (dark toolbar, etc)", value=rm.theme_dark(theme),
                               label_style=ft.TextStyle(color=ft.Colors.ON_SURFACE),
                               disabled=not custom, on_change=lambda e: self.set_dark(bool(e.control.value)),
                               key="themes-dark")
        return [
            ft.Container(content=head, padding=ft.Padding.only(left=16)),  # clear of the list's divider
            ft.Container(content=status, padding=ft.Padding.only(left=16, bottom=8)),
            section_header("Preview"),
            ft.Container(content=preview, padding=ft.Padding.only(left=8)),
            section_header("Colors"),
            self._colour_row("Background", "bg", theme, custom),
            self._colour_row("Text", "fg", theme, custom),
            self._colour_row("Links", "link", theme, custom),
            section_header("Settings"),
            ft.Container(content=dark_box, padding=ft.Padding.only(left=8)),
        ]

    def _style_rows(self) -> list:
        active = self.settings.style_preset if any(p["name"] == self.settings.style_preset for p in self.presets) else ""
        page_bg, page_fg = self.book_colours or self._plain_colours()
        rows: list = [ft.Container(content=ft.Text(STYLE_NOTE, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                                   color=ft.Colors.ON_SURFACE_VARIANT),
                                   padding=ft.Padding.only(left=16, right=16, top=12, bottom=8), key="themes-style-note")]
        rows.append(self._style_row(DEFAULT_STYLE_LABEL, "The book's own style", page_bg, page_fg, not active, "",
                                    "themes-style-default"))
        for index, preset in enumerate(self.presets):
            rows.append(self._style_row(preset_label(preset["name"]), "", str(preset.get("bg") or "#808080"),
                                        str(preset.get("fg") or "#ffffff"), preset["name"] == active, preset["name"],
                                        f"themes-style-{index}"))
        return rows

    def _style_row(self, title: str, subtitle: str, bg: str, fg: str, selected: bool, name: str, key: str) -> ft.Control:
        preview = ft.Container(width=64, height=44, border_radius=8, bgcolor=bg, alignment=ft.Alignment.CENTER,
                               border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
                               content=ft.Text("Aa", color=fg, weight=ft.FontWeight.W_600, size=16))
        return ft.ListTile(
            leading=preview,
            title=ft.Text(title),
            subtitle=ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL,
                             color=ft.Colors.ON_SURFACE_VARIANT) if subtitle else None,
            trailing=ft.Icon(ft.Icons.CHECK, color=ft.Colors.PRIMARY) if selected else None,
            on_click=lambda e, n=name: self.pick_style(n),
            min_height=56,
            key=key,
        )

    def _plain_colours(self) -> tuple:
        theme = self.themes[self.settings.theme] if 0 <= self.settings.theme < len(self.themes) else (
            self.themes[0] if self.themes else {})
        return str(theme.get("bg") or "#1e1e1e"), str(theme.get("fg") or "#ffffff")

    # ---- events -------------------------------------------------------------------------------------------

    def _on_tab(self, e: Any) -> None:
        index = e.data if isinstance(getattr(e, "data", None), int) else None
        if index is None:
            return
        self.select_tab(TAB_COLOURS if index == 0 else TAB_STYLES)

    def select_tab(self, tab: str) -> None:
        if tab == self.tab:
            return
        self.tab = tab
        self.tabs.selected_index = 0 if tab == TAB_COLOURS else 1
        self.push(self.tabs)
        self.render()

    def select(self, index: int) -> None:
        self.selected = max(0, min(int(index), len(self.themes) - 1))
        self.render()

    def activate(self, index: Optional[int] = None) -> None:
        """Use the colour theme (the card's colour circle: no forced style, no follow app theme)."""
        index = self.selected if index is None else int(index)
        call_handler(self.on_change, rm.theme_change(index))

    def pick_style(self, name: str) -> None:
        """An interactive style row: the card circle's own change (``model.style_change``)."""
        call_handler(self.on_change, rm.style_change(name))

    def _store(self, themes: list, select: Optional[int] = None) -> None:
        """Save the reader's own themes; ``select`` is picked first, so the redraw the Reader triggers (and the one
        here, without a Reader) shows it, editable."""
        self.themes = [dict(t) for t in themes]
        if select is not None:
            self.selected = select
        call_handler(self.on_custom, rm.stored_custom_themes(themes))
        self.render()

    def new_theme(self, base: Optional[Mapping[str, Any]] = None) -> Optional[int]:
        """+ New (or Duplicate): a custom theme with the picked theme's colours, selected for editing."""
        if len(self.custom()) >= rm.MAX_CUSTOM_THEMES:
            self._say(f"At most {rm.MAX_CUSTOM_THEMES} themes of your own")
            return None
        source = dict(base or (self.themes[self.selected] if self.themes else {"bg": "#1e1e1e", "fg": "#d4d4d4"}))
        names = [str(t.get("name") or "") for t in self.themes]
        name = rm.unique_theme_name(names, f"{source.get('name')} copy" if base is not None else "Custom")
        fresh = {"name": name, "bg": source.get("bg"), "fg": source.get("fg"),
                 "link": source.get("link") or source.get("fg"), "dark": rm.theme_dark(source), "custom": True}
        themes = self.themes + [fresh]
        self._store(themes, select=len(themes) - 1)
        return len(themes) - 1

    def duplicate(self) -> Optional[int]:
        return self.new_theme(self.themes[self.selected] if self.themes else None)

    def _edit(self, **fields: Any) -> None:
        index = self.selected
        if not self.is_custom(index):
            self._explain_builtin()
            return
        themes = [dict(t) for t in self.themes]
        themes[index].update(fields)
        self._store(themes, select=index)

    def rename(self, name: str) -> bool:
        text = " ".join(str(name or "").split())
        if not text or not self.is_custom(self.selected):
            return False
        others = [str(t.get("name") or "") for i, t in enumerate(self.themes) if i != self.selected]
        self._edit(name=rm.unique_theme_name(others, text))
        return True

    def set_colour(self, field: str, colour: str) -> None:
        if field in ("bg", "fg", "link"):
            self._edit(**{field: colour})

    def set_dark(self, dark: bool) -> None:
        self._edit(dark=bool(dark))

    def delete(self, index: Optional[int] = None) -> bool:
        index = self.selected if index is None else int(index)
        if not self.is_custom(index):
            return False
        themes = [t for i, t in enumerate(self.themes) if i != index]
        if self.on_remove is not None:
            call_handler(self.on_remove, index)  # every stored choice (All books, each book) moves with the list
        elif self.settings.theme >= index:
            # the theme in use moves down one place (or back to the first theme when it was the one deleted)
            call_handler(self.on_change, {"theme": rm.shift_theme_index(self.settings.theme, index)})
        self._store(themes, select=max(0, index - 1))
        return True

    def pick_colour(self, field: str) -> ColourPickerSheet:
        labels = {"bg": "Background", "fg": "Text", "link": "Links"}
        theme = self.themes[self.selected]
        picker = ColourPickerSheet(labels.get(field, field), str(theme.get(field) or "#808080"),
                                   on_pick=lambda c: self.set_colour(field, c), **self.sheet_colours)
        self.picker = picker
        if self.page is not None:
            picker.show(self.page)
        return picker

    def ask_rename(self) -> Optional[ConfirmDialog]:
        if not self.is_custom(self.selected):
            return None
        field = ft.TextField(label="Name", value=str(self.themes[self.selected].get("name") or ""), autofocus=True,
                             key="themes-rename-field")
        dialog = ConfirmDialog(title="Rename theme", confirm_label="Rename", extras=[field],
                               on_confirm=lambda: self.rename(field.value))
        dialog.field = field  # type: ignore[attr-defined]
        return self._show(dialog)

    def ask_delete(self) -> Optional[ConfirmDialog]:
        if not self.is_custom(self.selected):
            return None
        name = str(self.themes[self.selected].get("name") or "")
        dialog = ConfirmDialog(title=f"Delete “{name}”?", body="This theme of yours is removed.", confirm_label="Delete",
                               destructive=True, on_confirm=lambda: self.delete())
        return self._show(dialog)

    def ask_reset(self) -> ConfirmDialog:
        dialog = ConfirmDialog(
            title="Reset themes?",
            body="The first built-in theme and the Default style are used again, Follow app theme is turned off and "
                 "the themes you made are removed.",
            confirm_label="Reset", destructive=True, on_confirm=lambda: call_handler(self.on_reset))
        return self._show(dialog)

    def _show(self, dialog: ConfirmDialog) -> ConfirmDialog:
        self.last_dialog = dialog
        if self.page is not None:
            dialog.show(self.page)
        return dialog

    def _explain_builtin(self) -> None:
        self._say(BUILTIN_COLOURS_REASON)

    def _say(self, text: str) -> None:
        from glossarion_mobile.ui.components.info_sheet import InfoSheet

        self.last_dialog = InfoSheet(title=THEMES_TITLE, body=text)
        if self.page is not None:
            self.last_dialog.show(self.page)

    # ---- external updates -------------------------------------------------------------------------------------

    def apply(self, settings: rm.ReaderSettings, themes: Optional[Sequence[Mapping[str, Any]]] = None,
              *, book_colours: Optional[tuple] = None) -> None:
        """The Reader applied a change (or stored the themes): show the new state."""
        self.settings = settings
        if themes is not None:
            self.themes = [dict(t) for t in themes]
        if book_colours is not None:
            self.book_colours = book_colours
        self.render()
