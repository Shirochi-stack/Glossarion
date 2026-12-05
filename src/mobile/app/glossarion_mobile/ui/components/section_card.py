"""SectionCard (UI_SPEC §5.7 / mobile-app design §8.4) and the shared section headings.

The compact look (owner, 2026-12-04, from a reference screenshot of a more compact Glossarion), softened on
2026-12-05 (owner: the hard outlines looked ugly): a rounded tonal card with a faint hairline edge; a header
strip (optional icon, a small bold primary title, subtitle, trailing control, "modified" dot) with no line
under it; then the card's controls. ``divided=True`` (Settings groups: rows of tiles) puts a faint, inset
separator between the rows and no padding around them; otherwise the controls sit in the card's padding.
``collapsible`` turns the card into an ``ExpansionTile`` (same border). Spacing comes from the live size
class's density (``responsive.current_density``), so phones, foldables and desktop windows share one card.

Every screen builds its section headings and simple titled cards here instead of its own copy:

* :func:`section_title`: the primary-coloured titleSmall heading text (Library, Tools, Jobs, the plus sheet,
  Settings sub-headings, ...);
* :func:`section_heading`: that text in a padded container (a list's group heading);
* :func:`card_section`: a titled card on a Material ``Card`` (pages whose children paint ink: ExpansionTile
  headers, About > Open-source licences);
* :func:`divided`: rows with thin dividers between them.
"""

from __future__ import annotations

from dataclasses import field
from typing import Any, Optional, Sequence

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.responsive import current_density
from glossarion_mobile.ui.theme import icon_data

__all__ = ["SectionCard", "card_border", "card_section", "divided", "section_heading", "section_title"]


#: the card's hairline edge and the row separators: the outline colour, faded, so cards read as soft tonal panels
_EDGE = ft.Colors.with_opacity(0.45, ft.Colors.OUTLINE_VARIANT)
_SEPARATOR = ft.Colors.with_opacity(0.35, ft.Colors.OUTLINE_VARIANT)


def card_border() -> ft.Border:
    return ft.Border.all(1, _EDGE)


def section_title(text: str, *, key: Optional[str] = None, weight: Any = ft.FontWeight.W_600,
                  color: Any = ft.Colors.PRIMARY) -> ft.Text:
    """The shared section heading text (titleSmall, primary, semibold)."""
    return ft.Text(text, theme_style=ft.TextThemeStyle.TITLE_SMALL, color=color, weight=weight, key=key)


def section_heading(text: str, *, padding: Any = None, key: Optional[str] = None, **kwargs: Any) -> ft.Container:
    """:func:`section_title` in a padded container (default: a list group's heading, 4 dp in, 12 dp above)."""
    return ft.Container(content=section_title(text, **kwargs),
                        padding=padding if padding is not None else ft.Padding.only(left=4, top=12, bottom=2),
                        key=key)


def divided(rows: Sequence[ft.Control]) -> list[ft.Control]:
    """``rows`` with a thin divider between each two (visible rows only decide nothing: Flet keeps a hidden
    row's divider, so callers pass the rows they show)."""
    out: list[ft.Control] = []
    for index, row in enumerate(rows):
        if index:
            out.append(ft.Divider(height=1, thickness=1, color=_SEPARATOR, leading_indent=16, trailing_indent=16))
        out.append(row)
    return out


def card_section(title: str, controls: list, *, key: Optional[str] = None, subtitle: Optional[str] = None) -> ft.Control:
    """A titled card (the SectionCard look) on a Material ``Card``.

    ExpansionTile headers paint ink on their nearest Material. A coloured Container between them and that
    Material hides it and triggers Flutter's ListTile assertion (notably About > Open-source licences), so
    pages with such children use this instead of :class:`SectionCard`."""
    dens = current_density()
    head: list[ft.Control] = [section_title(title)]
    if subtitle:
        head.append(ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT))
    return ft.Card(
        content=ft.Container(
            content=ft.Column(head + list(controls), spacing=tokens.SPACING["sm"], tight=True),
            padding=dens.card_padding,
        ),
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        elevation=0,
        margin=ft.Margin.all(0),
        shape=ft.RoundedRectangleBorder(radius=tokens.RADII["card"], side=ft.BorderSide(1, _EDGE)),
        clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
        key=key,
    )


@ft.control
class SectionCard(ft.Container):
    title: str = field(default="", metadata={"skip": True})
    children: Sequence[ft.Control] = field(default=(), metadata={"skip": True})
    icon: Any = field(default=None, metadata={"skip": True})
    subtitle: Optional[str] = field(default=None, metadata={"skip": True})
    trailing: Optional[ft.Control] = field(default=None, metadata={"skip": True})
    collapsible: bool = field(default=False, metadata={"skip": True})
    expanded: bool = field(default=True, metadata={"skip": True})
    modified_count: int = field(default=0, metadata={"skip": True})
    #: a control in the title's row, after the title, taking the row's free width (a status beside the title)
    title_extra: Optional[ft.Control] = field(default=None, metadata={"skip": True})
    #: rows (tiles) with thin dividers between them and no padding around them (Settings groups)
    divided: bool = field(default=False, metadata={"skip": True})

    def init(self) -> None:
        super().init()
        dens = current_density()
        self.title_text = ft.Text(self.title, size=dens.title_size, color=ft.Colors.PRIMARY,
                                  weight=ft.FontWeight.W_600)
        self.modified_dot = ft.Container(
            width=8,
            height=8,
            border_radius=4,
            bgcolor=ft.Colors.PRIMARY,
            visible=self.modified_count > 0,
            tooltip=f"{self.modified_count} modified" if self.modified_count else None,
        )
        leading = (ft.Icon(icon_data(self.icon), color=ft.Colors.ON_SURFACE_VARIANT, size=18)
                   if self.icon is not None else None)
        subtitle = (
            ft.Text(self.subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
            if self.subtitle
            else None
        )
        self.bgcolor = ft.Colors.SURFACE_CONTAINER_LOW
        self.border_radius = tokens.RADII["card"]
        self.border = card_border()
        self.clip_behavior = ft.ClipBehavior.ANTI_ALIAS
        if self.collapsible:
            self.padding = ft.Padding.symmetric(vertical=2)
            self.content = ft.ExpansionTile(
                title=ft.Row([self.title_text, self.modified_dot], spacing=6, tight=True),
                subtitle=subtitle,
                leading=leading,
                trailing=self.trailing,
                expanded=self.expanded,
                controls=list(self.children),
                controls_padding=ft.Padding.only(left=dens.card_padding, right=dens.card_padding,
                                                 bottom=dens.card_padding),
                shape=ft.RoundedRectangleBorder(radius=tokens.RADII["card"]),
                collapsed_shape=ft.RoundedRectangleBorder(radius=tokens.RADII["card"]),
                dense=True,
            )
            return
        title_row = ft.Row([self.title_text, self.modified_dot], spacing=6, tight=True)
        if self.title_extra is not None:
            title_row = ft.Row([self.title_text, self.modified_dot, self.title_extra], spacing=6,
                               vertical_alignment=ft.CrossAxisAlignment.CENTER)
        header_text: list[ft.Control] = [title_row]
        if subtitle is not None:
            header_text.append(subtitle)
        header: list[ft.Control] = []
        if leading is not None:
            header.append(leading)
        header.append(ft.Column(header_text, spacing=2, tight=True, expand=True))
        if self.trailing is not None:
            header.append(self.trailing)
        has_header = bool(self.title or self.icon is not None or self.subtitle or self.trailing is not None
                          or self.title_extra is not None)
        self.header = ft.Container(
            content=ft.Row(header, spacing=8, vertical_alignment=ft.CrossAxisAlignment.CENTER),
            padding=ft.Padding.symmetric(horizontal=dens.row_h, vertical=dens.header_v),
            visible=has_header,
        )
        # kept as a control (set_flat and tests address it) but never drawn: the header sits on the card itself
        self.header_divider = ft.Divider(height=1, thickness=1, color=_SEPARATOR, visible=False)
        if self.divided:
            self.body = ft.Column(divided(list(self.children)), spacing=0, tight=True)
        else:
            self.body = ft.Container(
                content=ft.Column(list(self.children), spacing=tokens.SPACING["sm"], tight=True),
                padding=dens.card_padding,
                visible=bool(self.children),
            )
        self.padding = 0
        self.flat = False
        self.content = ft.Column([self.header, self.header_divider, self.body], spacing=0, tight=True)

    def set_flat(self, flat: bool) -> bool:
        """A navigation list instead of a card (the Settings categories sidebar on desktop windows): no
        border, no surface, no dividers and a small grey caption for the title. True when it changed."""
        flat = bool(flat)
        if flat == self.flat or self.collapsible:
            return False
        self.flat = flat
        self.border = None if flat else card_border()
        self.bgcolor = None if flat else ft.Colors.SURFACE_CONTAINER_LOW
        self.title_text.color = ft.Colors.ON_SURFACE_VARIANT if flat else ft.Colors.PRIMARY
        self.title_text.size = 12 if flat else current_density().title_size
        self.header.padding = (ft.Padding.only(left=12, right=12, top=10, bottom=2) if flat else
                               ft.Padding.symmetric(horizontal=current_density().row_h, vertical=current_density().header_v))
        self.header_divider.visible = False
        rows = self.body.controls if isinstance(self.body, ft.Column) else []
        for control in rows:
            if isinstance(control, ft.Divider):
                control.visible = not flat
        return True
