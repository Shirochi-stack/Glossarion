"""Settings > App updates > **Packages**: the optional parts of Glossarion (manga, GPU, PyTorch...).

The same list as the PySide6 Update Manager's Packages tab and the setup installer (``runtime_packages``): the
groups Mandatory / Recommended / Optional, each package with its "what it is for" line, its state (Built in /
Installed / Not installed / Not available here), its download size, and Install / Update / Remove. PyTorch (CPU)
and its GPU build are one "PyTorch" entry with the radio choice PyTorch (CPU) / PyTorch (GPU) (CPU unless the GPU
build is here; "NVIDIA GeForce RTX 4090 found" beside GPU), the chosen build's row below it. Installing
shows what will be downloaded first (and what is added or replaced with it), then a progress bar with Cancel; a
package that is in use finishes at the next start ("Restart Glossarion to finish.").

On a phone the list only shows what is built in: packages cannot be installed there.

:class:`PackagesSection` is a part of :class:`~glossarion_mobile.ui.screens.updates.UpdatesScreen`; the install
itself lives in ``services.packages.PackageService`` (it keeps going when the screen closes).
"""

from __future__ import annotations

import itertools
import logging
from typing import Any, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.section_card import card_section, section_title

__all__ = ["PackagesSection", "STATE_CHIP", "ask_install", "confirm_text"]

log = logging.getLogger("glossarion.packages")

_RENDERS = itertools.count(1)  # a new key per render (Flet freezes a subtree re-created under the same key)

#: package state -> the shared status chip's status (``tools.manga.common.CHIP_STATUS``)
STATE_CHIP = {"built_in": "ready", "installed": "ready", "missing": "missing", "unavailable": "unavailable"}

def _words() -> Any:
    """``runtime_packages``: the words shared with the PySide6 Packages tab (questions, notes, intro)."""
    import runtime_packages

    return runtime_packages


def confirm_text(plan: Any, title_of: Any) -> str:
    """The install question's text for an ``InstallPlan``: the download size, what comes with it, what goes."""
    return str(_words().install_question(plan, title_of)[1])


async def ask_install(host: Any, service: Any, ids: list) -> bool:
    """Work out the plan (io pool; it may fetch this release's package list) and ask before downloading.
    ``host``: anything with ``io``, ``say`` and ``ask(title, body, options, key)``."""
    try:
        plan = await host.io(service.plan, ids)
    except Exception as exc:
        host.say(str(exc) or type(exc).__name__)
        return False
    if not getattr(plan, "ids", None):
        return True  # already here (the caller refreshes)
    title, text = _words().install_question(plan, service.title)
    answer = await host.ask(title, text, (("cancel", "Cancel", "text"), ("install", "Install", "filled")),
                            "packages-confirm")
    return answer == "install"


class PackagesSection:
    """The Packages card (``control``). ``screen``: the PageScreen it sits in (``io``, ``spawn``, ``say``,
    ``push``, ``page``, ``ctx``)."""

    def __init__(self, screen: Any, service: Any = None) -> None:
        if service is None:
            from glossarion_mobile.services.packages import shared_service

            service = shared_service()
        self.screen = screen
        self.service = service
        self.statuses: Optional[list] = None
        self.gpu = ""  # the NVIDIA card's name, read with the statuses
        self.choices: dict = {}  # the None / CPU / GPU choice made here (base id -> chosen id)
        self.loading = False
        self.bar: Optional[ft.ProgressBar] = None
        self.line: Optional[ft.Text] = None
        self.control = ft.Container(key="packages")
        self._unsubscribe = service.subscribe(self._on_service)
        self.render()

    # ---- data ---------------------------------------------------------------------------------------

    def did_show(self) -> None:
        self.screen.spawn(self.refresh())

    async def refresh(self) -> Optional[list]:
        if self.loading:
            return self.statuses
        self.loading = True
        try:
            self.statuses = await self.screen.io(self.service.statuses)
            self.gpu = await self.screen.io(self.service.gpu_name)
            words = _words()
            for base, options in words.choice_entries(self.statuses or []):
                # a reload opens an entry on the build that is here (None stays None: its Remove is still on offer)
                if words.present_variant(options) and self.choices.get(base.id) != words.NONE_CHOICE:
                    self.choices.pop(base.id, None)
        except Exception as exc:
            log.exception("reading the package states failed")
            self.statuses = []
            self.service.error = str(exc)
        finally:
            self.loading = False
        self.render()
        self.screen.push(self.control)
        return self.statuses

    # ---- layout -------------------------------------------------------------------------------------

    def render(self) -> None:
        n = next(_RENDERS)
        service = self.service
        self.bar = self.line = None
        controls: list[ft.Control] = []
        module = service.module
        if module is None:
            controls.append(self._note("This build has no package support.", f"packages-none-{n}"))
            self.control.content = card_section("Packages", controls, key=f"packages-card-{n}")
            return
        phone = service.on_phone()
        if phone:
            controls.append(self._note(str(getattr(module, "ERR_PHONE", "")), f"packages-phone-{n}"))
        if self.statuses is None:
            controls.append(ft.Row([ft.ProgressRing(width=16, height=16, stroke_width=2),
                                    self._note("Checking packages…")], spacing=tokens.SPACING["sm"],
                                   key=f"packages-loading-{n}"))
        if service.state == "installing":
            controls.append(self._progress_box(n))
        elif service.state == "removing":
            controls.append(self._note("Removing…", f"packages-removing-{n}"))
        if service.error:
            controls.append(ft.Text(service.error, color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                    selectable=True, key=f"packages-error-{n}"))
        if service.restart_required:
            controls.append(ft.Text(service.restart_note, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                    weight=ft.FontWeight.W_600, key=f"packages-restart-{n}"))
        titles = dict(getattr(module, "GROUP_TITLES", {}) or {})
        entries = _words().choice_entries(self.statuses or [])
        for group in getattr(module, "GROUPS", ()) or ():
            members = [(base, options) for base, options in entries if base.group == group]
            if not members:
                continue
            controls.append(ft.Container(content=section_title(titles.get(group, group)),
                                         padding=ft.Padding.only(top=6), key=f"packages-group-{group}-{n}"))
            for base, options in members:
                controls.append(self._choice_row(base, options, n, phone) if len(options) > 1
                                else self._row(base, n, phone))
        self.control.content = card_section("Packages", controls, subtitle=None if phone else _words().PACKAGES_INTRO,
                                            key=f"packages-card-{n}")

    @staticmethod
    def _note(text: str, key: Optional[str] = None) -> ft.Text:
        return ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT, key=key)

    def _chosen(self, base: Any, options: list) -> str:
        """The choice an entry shows: the one made here (None included), else the build that is here, else the
        base (CPU)."""
        words = _words()
        picked = self.choices.get(base.id)
        return picked if picked in [words.NONE_CHOICE] + [o.id for o in options] else words.chosen_variant(options)

    def _pick(self, base_id: str, package_id: str) -> None:
        self.choices[base_id] = package_id
        self.render()
        self.screen.push(self.control)

    def _choice_row(self, base: Any, options: list, n: int, phone: bool) -> ft.Control:
        """PyTorch: the title, the radio choice None / its builds, "<card> found" on its own line, then the chosen
        build's own row. None shows the Remove of the build that is here (it asks first), or nothing."""
        words = _words()
        chosen = self._chosen(base, options)
        radios: list[ft.Control] = [
            ft.Radio(value=value, label=label, disabled=self.service.busy, key=f"packages-radio-{value}-{n}")
            for value, label in [(words.NONE_CHOICE, words.NONE_LABEL)] + [(o.id, o.title) for o in options]
        ]
        group = ft.RadioGroup(
            value=chosen,
            content=ft.Column(radios, spacing=0, tight=True),
            on_change=lambda e, b=base.id: self._pick(b, str(e.control.value or b)),
            key=f"packages-choice-{base.id}-{n}",
        )
        title = ft.Text(words.CHOICE_TITLES.get(base.id, base.title), theme_style=ft.TextThemeStyle.BODY_MEDIUM,
                        weight=ft.FontWeight.W_600, key=f"packages-choice-title-{base.id}-{n}")
        parts: list[ft.Control] = [title, group]
        if self.gpu:
            parts.append(self._note(words.GPU_FOUND_NOTE.format(gpu=self.gpu), f"packages-gpu-found-{n}"))
        if chosen == words.NONE_CHOICE:
            here = words.present_variant(options)
            if here:
                parts.append(self._row(next(o for o in options if o.id == here), n, phone, show_title=False,
                                       only_remove=True))
        else:
            parts.append(self._row(next(o for o in options if o.id == chosen), n, phone, show_title=False))
        return ft.Column(parts, spacing=2, tight=True, key=f"packages-entry-{base.id}-{n}")

    def _row(self, st: Any, n: int, phone: bool, show_title: bool = True, only_remove: bool = False) -> ft.Control:
        from glossarion_mobile.ui.tools.manga.common import option_chip

        busy = self.service.busy
        chip_row: list[ft.Control] = [option_chip(st.label, STATE_CHIP.get(st.state, "missing"),
                                                  key=f"packages-chip-{st.id}-{n}")]
        if st.size_text and st.state == "missing":
            chip_row.append(self._note(st.size_text, f"packages-size-{st.id}-{n}"))
        lines: list[ft.Control] = [
            *([ft.Text(st.title, theme_style=ft.TextThemeStyle.BODY_MEDIUM, weight=ft.FontWeight.W_600)]
              if show_title else []),
            self._note(st.purpose),
            ft.Row(chip_row, spacing=tokens.SPACING["sm"], wrap=True,
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
        ]
        if st.reason and not (phone and st.state == "unavailable"):
            lines.append(self._note(st.reason, f"packages-reason-{st.id}-{n}"))
        actions: list[ft.Control] = []
        if not phone and not st.locked:
            if st.state == "missing" and st.installable and not only_remove:
                actions.append(ft.FilledTonalButton(content="Install", icon=ft.Icons.DOWNLOAD, disabled=busy,
                                                    on_click=lambda e, i=st.id: self.screen.spawn(self.install(i)),
                                                    key=f"packages-install-{st.id}-{n}"))
            if st.state == "installed" and st.outdated and not only_remove:
                actions.append(ft.FilledTonalButton(content="Update", icon=ft.Icons.SYSTEM_UPDATE, disabled=busy,
                                                    on_click=lambda e, i=st.id: self.screen.spawn(self.install(i)),
                                                    key=f"packages-update-{st.id}-{n}"))
            if st.state == "installed" and st.removable and not st.included_in:
                actions.append(ft.TextButton(content="Remove", icon=ft.Icons.DELETE_OUTLINE, disabled=busy,
                                             on_click=lambda e, i=st.id: self.screen.spawn(self.remove(i)),
                                             key=f"packages-remove-{st.id}-{n}"))
        return ft.Container(
            content=ft.Row([ft.Column(lines, spacing=2, tight=True, expand=True),
                            ft.Column(actions, spacing=4, tight=True,
                                      horizontal_alignment=ft.CrossAxisAlignment.END)],
                           vertical_alignment=ft.CrossAxisAlignment.START, spacing=tokens.SPACING["sm"]),
            padding=ft.Padding.symmetric(vertical=4),
            key=f"packages-row-{st.id}-{n}",
        )

    def _progress_box(self, n: int) -> ft.Control:
        progress = self.service.progress
        self.bar = ft.ProgressBar(value=progress.fraction if progress is not None and progress.total_bytes else None,
                                  key=f"packages-bar-{n}")
        self.line = ft.Text(self._progress_text(), theme_style=ft.TextThemeStyle.BODY_SMALL,
                            key=f"packages-line-{n}")
        return ft.Column([self.bar, self.line,
                          ft.TextButton(content="Cancel", icon=ft.Icons.CLOSE, on_click=lambda e: self.service.cancel(),
                                        key=f"packages-cancel-{n}")],
                         spacing=4, tight=True, key=f"packages-progress-{n}")

    def _progress_text(self) -> str:
        progress = self.service.progress
        if progress is None:
            names = ", ".join(self.service.title(i) for i in self.service.ids)
            return f"{names}: starting" if names else "Starting"
        return str(progress.text)

    # ---- service changes ------------------------------------------------------------------------------

    def _on_service(self, progress_only: bool) -> None:
        if progress_only and self.bar is not None and self.line is not None:
            progress = self.service.progress
            self.bar.value = progress.fraction if progress is not None and progress.total_bytes else None
            self.line.value = self._progress_text()
            self.screen.push(self.bar, self.line)
            return
        self.render()
        self.screen.push(self.control)
        if not self.service.busy:
            self.screen.spawn(self.refresh())

    # ---- actions --------------------------------------------------------------------------------------

    async def ask(self, title: str, body: str, options: tuple, key: str) -> Optional[str]:
        ctx = getattr(self.screen, "ctx", None)
        extras = getattr(ctx, "extras", None)
        if isinstance(extras, dict) and isinstance(extras.get("answers"), list):
            from glossarion_mobile.ui.tools.common import ask

            return await ask(ctx, title, body, options, key=key)
        page = getattr(self.screen, "page", None)
        if page is None:
            return None
        from glossarion_mobile.ui.tools.common import ChoiceDialog

        dialog = ChoiceDialog(title, body, list(options), key=key)
        dialog.show(page)
        return await dialog.wait()

    def io(self, fn: Any, *args: Any) -> Any:
        return self.screen.io(fn, *args)

    def say(self, message: str) -> None:
        self.screen.say(message)

    async def install(self, package_id: str) -> Any:
        service = self.service
        if service.busy:
            return None
        if not await ask_install(self, service, [package_id]):
            return None
        result = await service.install([package_id], run_io=self.screen.io)
        if result is not None:
            names = ", ".join(service.title(i) for i in result.installed) or service.title(package_id)
            self.say(service.restart_note if result.restart_required
                     else _words().INSTALLED_NOTE.format(names=names))
        return result

    async def remove(self, package_id: str) -> Any:
        service = self.service
        if service.busy:
            return None
        words = _words()
        title, text = words.remove_question(package_id, service.title)
        answer = await self.ask(title, text, (("cancel", "Cancel", "text"), ("remove", "Remove", "destructive")),
                                "packages-remove-confirm")
        if answer != "remove":
            return None
        result = await service.remove([package_id], run_io=self.screen.io)
        if result is not None:
            self.say(service.restart_note if result.restart_required
                     else words.REMOVED_NOTE.format(title=service.title(package_id)))
        return result

    def dispose(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
