"""The manga translator's download screen (the Rust app's ``MangaDepsGate``, same words).

When the current manga settings need something that is not here yet (on a computer the ``manga`` runtime
package: onnxruntime, OpenCV, RapidOCR; everywhere the local models ``manga_models.required_models`` lists), the
whole manga screen shows this instead of its tabs: an itemised list with sizes, **Download dependencies**,
one progress bar with Cancel, and the error or "cancelled" note (finished files are kept; the download resumes).
Nothing downloads before the button. **Manga Options** (the Settings tab) stays reachable, so a user can pick a
cloud OCR or image-edit cleaning first; when the chosen settings need nothing more, the tabs open.

Packages install through ``services.packages.PackageService`` (``runtime_packages``), models through the manga
model manager (``services.manga.ModelManager``: resume + checksum) the Files tab uses.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components.section_card import card_section

__all__ = ["MangaDepsGate", "format_mb", "intro_text"]

log = logging.getLogger("glossarion.tools.manga")
_RENDERS = itertools.count(1)


def _words() -> Any:
    """``runtime_packages``: the screen's words (``MANGA_GATE_*``), shared with the PySide6 download screen."""
    from glossarion_mobile.services.packages import core

    return core()


def format_mb(num_bytes: int) -> str:
    """The shared size text ("95 MB")."""
    try:
        from glossarion_mobile.services.packages import core

        module = core()
        if module is not None:
            return str(module.format_size(int(num_bytes or 0)))
    except Exception:
        pass
    return f"{(num_bytes or 0) / (1024 * 1024):.0f} MB"


def intro_text(total: int, phone: bool) -> str:
    return str(_words().manga_gate_intro(total, phone))


class MangaDepsGate:
    """The download screen (``control``). ``on_ready()``: everything is here now (the screen opens its tabs);
    ``on_options()``: Manga Options was pressed."""

    def __init__(self, ctx: Any, session: Any, *, on_ready: Callable[[], Any], on_options: Callable[[], Any],
                 service: Any = None, phone: Optional[bool] = None) -> None:
        if service is None:
            from glossarion_mobile.services.packages import shared_service

            service = shared_service()
        self.ctx = ctx
        self.session = session
        self.service = service
        self.on_ready = on_ready
        self.on_options = on_options
        self.phone = service.on_phone() if phone is None else bool(phone)
        self.needs: Any = None
        self.running = False
        self.item = ""          # the item downloading now
        self.phase = "download"
        self.done = 0           # bytes of the whole download
        self.total = 0
        self.error = ""
        self.stopped = False
        self._finished = 0      # bytes of the items already finished
        self._model: Optional[str] = None  # the model downloading now (Cancel)
        self._cancel_requested = False
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self.bar: Optional[ft.ProgressBar] = None
        self.line: Optional[ft.Text] = None
        self.amount: Optional[ft.Text] = None
        self.control = ft.Container(expand=True, key="manga-deps")
        self._unsubscribe = service.subscribe(self._on_package)
        self.render()

    # ---- checking ---------------------------------------------------------------------------------------

    def _models_module(self) -> Any:
        manager = getattr(self.session, "models", None)
        module = getattr(manager, "module", None) if manager is not None else None
        return module if module is not None else False

    def _check(self, config: dict) -> Any:
        from glossarion_mobile.services.packages import manga_needs

        return manga_needs(config, models_module=self._models_module(), service=self.service,
                           packages=not self.phone)

    async def check(self) -> Any:
        """io pool: what the settings need now (``needs.ready``: nothing to download)."""
        config = self.ctx.config_snapshot() if hasattr(self.ctx, "config_snapshot") else {}
        self.needs = await self.ctx.io(self._check, dict(config or {}))
        self.render()
        return self.needs

    # ---- layout -------------------------------------------------------------------------------------------

    def render(self) -> None:
        n = next(_RENDERS)
        self.bar = self.line = self.amount = None
        needs = self.needs
        words = _words()
        body: list[ft.Control] = []
        if needs is None:
            body.append(self._small(words.MANGA_GATE_CHECKING))
        else:
            body.append(self._small(intro_text(needs.download_bytes, self.phone), key=f"manga-deps-intro-{n}"))
            for item in needs.items:
                body.append(self._item_row(item, n))
            body.append(self._small(words.MANGA_GATE_HINT, key=f"manga-deps-hint-{n}"))
            folders = " · ".join(p for p in (f"Packages: {needs.packages_dir}" if needs.packages_dir else "",
                                              f"Models: {needs.models_dir}" if needs.models_dir else "") if p)
            if folders:
                body.append(ft.Text(folders, theme_style=ft.TextThemeStyle.LABEL_SMALL,
                                    color=ft.Colors.ON_SURFACE_VARIANT, selectable=True, key=f"manga-deps-dirs-{n}"))
            if self.running:
                body.append(self._progress(n))
            else:
                if needs.restart:
                    body.append(ft.Text(self.service.restart_note, weight=ft.FontWeight.W_600,
                                        theme_style=ft.TextThemeStyle.BODY_SMALL, key=f"manga-deps-restart-{n}"))
                if self.error:
                    body.append(ft.Text(f"{self.error} {words.MANGA_GATE_KEPT}", color=ft.Colors.ERROR,
                                        selectable=True, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                        key=f"manga-deps-error-{n}"))
                elif self.stopped:
                    body.append(self._small(words.MANGA_GATE_STOPPED, key=f"manga-deps-stopped-{n}"))
                if needs.missing:
                    retry = bool(self.error or self.stopped)
                    body.append(ft.FilledButton(content=words.MANGA_GATE_BUTTON,
                                                icon=ft.Icons.REFRESH if retry else ft.Icons.DOWNLOAD,
                                                on_click=lambda e: self.ctx.spawn(self.download()),
                                                disabled=self.service.busy, key=f"manga-deps-download-{n}"))
        # Manga Options above the card, on the right (the Rust screen's header button); hidden while downloading
        header = ft.Row([ft.OutlinedButton(content="Manga Options", icon=ft.Icons.TUNE,
                                           on_click=lambda e: self.on_options(), key=f"manga-deps-options-{n}")],
                        alignment=ft.MainAxisAlignment.END, visible=not self.running, key=f"manga-deps-header-{n}")
        card = card_section(words.MANGA_GATE_TITLE, body, key=f"manga-deps-card-{n}")
        self.control.content = ft.ListView(
            controls=[header, card], padding=tokens.SPACING["md"], spacing=tokens.SPACING["sm"], expand=True,
            key=f"manga-deps-list-{n}")

    @staticmethod
    def _small(text: str, *, key: Optional[str] = None) -> ft.Text:
        return ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT, key=key)

    def _item_row(self, item: Any, n: int) -> ft.Control:
        lines: list[ft.Control] = [ft.Text(item.name, theme_style=ft.TextThemeStyle.BODY_MEDIUM,
                                           weight=ft.FontWeight.W_600)]
        if item.description:
            lines.append(self._small(item.description))
        size = "Installed" if item.installed else f"~{format_mb(item.size)}"
        return ft.Row([ft.Column(lines, spacing=1, tight=True, expand=True),
                       ft.Text(size, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)],
                      vertical_alignment=ft.CrossAxisAlignment.START, key=f"manga-deps-item-{item.id}-{n}")

    def _progress(self, n: int) -> ft.Control:
        self.line = ft.Text(self._line_text(), theme_style=ft.TextThemeStyle.BODY_SMALL, expand=True,
                            max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, key=f"manga-deps-line-{n}")
        self.amount = ft.Text(self._amount_text(), theme_style=ft.TextThemeStyle.BODY_SMALL,
                              color=ft.Colors.ON_SURFACE_VARIANT, key=f"manga-deps-amount-{n}")
        self.bar = ft.ProgressBar(value=self._fraction(), key=f"manga-deps-bar-{n}")
        return ft.Column([ft.Row([self.line, self.amount]), self.bar,
                          ft.OutlinedButton(content="Cancel", icon=ft.Icons.CLOSE, on_click=lambda e: self.cancel(),
                                            key=f"manga-deps-cancel-{n}")], spacing=6, tight=True)

    def _fraction(self) -> float:
        return min(1.0, self.done / self.total) if self.total > 0 else 0.0

    def _line_text(self) -> str:
        return f"{'Unpacking' if self.phase == 'unpack' else 'Downloading'} {self.item}"

    def _amount_text(self) -> str:
        return f"{format_mb(self.done)} / {format_mb(self.total)} ({int(self._fraction() * 100)}%)"

    def _tick(self) -> None:
        """Move the bar (event loop)."""
        if self.bar is None or self.line is None or self.amount is None:
            return
        self.bar.value = self._fraction()
        self.line.value = self._line_text()
        self.amount.value = self._amount_text()
        for control in (self.bar, self.line, self.amount):
            try:
                control.update()
            except Exception:
                pass

    def _post(self) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._tick)
                return
            except RuntimeError:
                pass
        self._tick()

    def _push(self) -> None:
        try:
            self.control.update()
        except Exception:
            pass

    # ---- downloading ----------------------------------------------------------------------------------------

    def _on_package(self, progress_only: bool) -> None:
        """PackageService listener (event loop): the package part of a running download."""
        if not self.running or self._model is not None:
            return
        progress = self.service.progress
        if progress is None:
            return
        self.item = self.service.title(progress.package_id)
        self.phase = progress.phase
        self.done = self._finished + int(progress.done_bytes or 0)
        self._tick()

    def _on_model(self, entry: Any) -> None:
        """Model download progress (io thread)."""
        size = int(getattr(entry, "size", 0) or 0)
        fraction = float(getattr(entry, "progress", 0.0) or 0.0)
        self.done = self._finished + int(size * fraction)
        self._post()

    async def download(self) -> bool:
        """Install the missing packages, then download the missing models, one bar for all. True: all here."""
        needs = self.needs
        if self.running or needs is None or not needs.missing:
            return bool(needs is not None and needs.ready)
        self._loop = asyncio.get_running_loop()
        self.running, self.error, self.stopped, self._cancel_requested = True, "", False, False
        self.total, self.done, self._finished, self._model = needs.download_bytes, 0, 0, None
        packages = [i for i in needs.missing if i.kind == "package"]
        models = [i for i in needs.missing if i.kind == "model"]
        self.item = packages[0].name if packages else (models[0].name if models else "")
        self.render()
        self._push()
        ok = True
        try:
            if packages:
                result = await self.service.install([i.id for i in packages], run_io=self.ctx.io)
                if result is None:
                    ok = False
                    if self.service.cancelled:
                        self.stopped = True
                    else:
                        self.error = self.service.error
                else:
                    self._finished += sum(int(i.size or 0) for i in packages)
            manager = getattr(self.session, "models", None)
            for item in models if ok else []:
                if self._cancel_requested:
                    ok, self.stopped = False, True
                    break
                self.item, self.phase, self._model = item.name, "download", item.id
                entry = await self.ctx.io(manager.download, item.id, self._on_model)
                self._model = None
                status = getattr(entry, "status", "")
                if status not in ("ready", "loaded"):
                    ok = False
                    error = str(getattr(entry, "error", "") or "")
                    if error.startswith("Cancelled"):
                        self.stopped = True
                    else:
                        self.error = error or f"{item.name} did not download."
                    break
                self._finished += int(item.size or 0)
                self.done = self._finished
                self._tick()
        finally:
            self.running, self._model = False, None
        await self.check()
        self._push()
        if self.needs is not None and self.needs.ready:
            self.on_ready()
            return True
        return False

    def cancel(self) -> bool:
        if not self.running:
            return False
        self._cancel_requested = True
        if self._model is not None:
            manager = getattr(self.session, "models", None)
            return bool(manager.cancel(self._model)) if manager is not None else False
        return self.service.cancel()

    def dispose(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
