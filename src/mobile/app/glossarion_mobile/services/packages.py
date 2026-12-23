"""Runtime packages for the Flet app (Settings > App updates > Packages, and the manga download screen).

A thin, UI-loop friendly layer over the shared ``runtime_packages`` core (the same catalog, groups, words and
install code as the PySide6 Update Manager and the setup installer):

* :class:`PackageService` (one per process, :func:`shared_service`): the statuses, the install plan, a running
  install with its progress, Cancel and the error text, and Remove. Blocking calls run on the caller's io pool;
  progress arrives on the install thread and listeners are called on the event loop.
* :func:`manga_needs`: what the current manga settings need that is not here yet (the ``manga`` package on a
  computer, the local models ``manga_models.required_models`` lists everywhere), for the download screen; the list
  itself is ``runtime_packages.manga_needs``, shared with the PySide6 download screen.

Flet Mini (Windows / macOS / Linux, CPython 3.13: target ``cp313-*``) installs packages into
``<data>/packages/<target>``; ``runtime_bootstrap.activate_packages`` puts them on the import path at start.
Phones cannot install wheels at runtime: there every package is built in or "Not available here".

Importing this module imports no backend module.
"""

from __future__ import annotations

import asyncio
import importlib
import logging
import threading
import time
from typing import Any, Callable, List, Optional, Sequence

__all__ = ["PackageService", "core", "manga_needs", "shared_service"]

log = logging.getLogger("glossarion.packages")

#: progress listeners are called at most this often (seconds) while bytes move
PROGRESS_INTERVAL = 0.15


def core() -> Any:
    """The shared ``runtime_packages`` module, or None when this build does not have it."""
    try:
        return importlib.import_module("runtime_packages")
    except Exception as exc:
        log.info("runtime_packages unavailable: %s", exc)
        return None


class PackageService:
    """Package state shared by the screens (it outlives them: a download keeps going when the screen closes).

    ``state``: ``idle`` | ``installing`` | ``removing``. ``progress``: the last ``InstallProgress``. ``error``: the
    text of the last failure (``PackageError`` texts are shown as they are). ``restart_required``: an install or a
    removal of this run finishes at the next start."""

    def __init__(self, module: Any = None) -> None:
        self._module = module
        self.state = "idle"
        self.ids: List[str] = []
        self.progress: Any = None
        self.error = ""
        self.cancelled = False
        self.result: Any = None
        self.restart_required = False
        self._cancel = threading.Event()
        self._listeners: list = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._last_tick = 0.0

    # ---- the core ----------------------------------------------------------------------------------------

    @property
    def module(self) -> Any:
        if self._module is None:
            self._module = core()
        return self._module

    @property
    def available(self) -> bool:
        return self.module is not None

    def on_phone(self) -> bool:
        module = self.module
        try:
            return bool(module.on_phone()) if module is not None else True
        except Exception:
            return True

    def can_install(self) -> bool:
        return self.available and not self.on_phone()

    def statuses(self) -> list:
        """Blocking (io pool): every catalog package's ``PackageStatus`` (no network)."""
        module = self.module
        if module is None:
            return []
        return list(module.statuses())

    def gpu_name(self) -> str:
        """Blocking (asks the driver once per run): the NVIDIA card's name for "... found" beside the GPU choice,
        '' without one (and on a phone)."""
        module = self.module
        if module is None or self.on_phone():
            return ""
        try:
            return str(module.nvidia_gpu() or "")
        except Exception:
            return ""

    def missing(self, ids: Sequence[str]) -> list:
        """Blocking: the packages among ``ids`` that are not here yet (``runtime_packages.missing_for``)."""
        module = self.module
        if module is None:
            return []
        return list(module.missing_for(list(ids)))

    def plan(self, ids: Sequence[str]) -> Any:
        """Blocking (may fetch this release's package list): ``InstallPlan`` for ``ids``. Raises ``PackageError``."""
        return self.module.plan_install(list(ids))

    def title(self, package_id: str) -> str:
        try:
            return str(self.module.get_package(package_id).title)
        except Exception:
            return package_id

    # ---- listeners ---------------------------------------------------------------------------------------

    def subscribe(self, listener: Callable[[bool], Any]) -> Callable[[], None]:
        """``listener(progress_only)`` on the event loop: True for a progress tick, False for a state change."""
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def _notify(self, progress_only: bool = False) -> None:
        for listener in list(self._listeners):
            try:
                listener(progress_only)
            except Exception:
                log.debug("package listener failed", exc_info=True)

    def _on_progress(self, report: Any) -> None:
        """Install thread: keep the report, post a tick to the loop (throttled; phase changes always go)."""
        previous = self.progress
        self.progress = report
        now = time.monotonic()
        changed = previous is None or getattr(previous, "phase", "") != getattr(report, "phase", "") \
            or getattr(previous, "package_id", "") != getattr(report, "package_id", "")
        if not changed and now - self._last_tick < PROGRESS_INTERVAL:
            return
        self._last_tick = now
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._notify, True)
                return
            except RuntimeError:
                pass
        self._notify(True)

    # ---- install / cancel / remove -----------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        return self.state in ("installing", "removing")

    async def install(self, ids: Sequence[str], run_io: Optional[Callable[..., Any]] = None) -> Any:
        """Install ``ids`` (and what they need) on a worker thread. Returns the ``InstallResult``, or None when it
        failed or was cancelled (``error`` / ``cancelled`` say which)."""
        module = self.module
        if module is None or self.busy:
            return None
        self._loop = asyncio.get_running_loop()
        self.state, self.ids, self.progress, self.error, self.cancelled = "installing", list(ids), None, "", False
        self._cancel = threading.Event()
        self._notify(False)
        result = None
        try:
            call = lambda: module.install(list(ids), progress=self._on_progress, cancel=self._cancel)  # noqa: E731
            result = await (run_io(call) if run_io is not None else asyncio.to_thread(call))
            self.result = result
            self.restart_required |= bool(getattr(result, "restart_required", False))
            if getattr(result, "live", None):
                importlib.invalidate_caches()
        except Exception as exc:
            self.cancelled = type(exc).__name__ == "PackageCancelled"
            self.error = str(exc) or type(exc).__name__
            if not isinstance(exc, getattr(module, "PackageError", ())):
                log.exception("installing packages %s failed", ids)
        finally:
            self.state = "idle"
            self._notify(False)
        return result

    def cancel(self) -> bool:
        if self.state != "installing":
            return False
        self._cancel.set()
        return True

    async def remove(self, ids: Sequence[str], run_io: Optional[Callable[..., Any]] = None) -> Any:
        module = self.module
        if module is None or self.busy:
            return None
        self.state, self.ids, self.error, self.cancelled = "removing", list(ids), "", False
        self._notify(False)
        result = None
        try:
            call = lambda: module.remove(list(ids))  # noqa: E731
            result = await (run_io(call) if run_io is not None else asyncio.to_thread(call))
            self.restart_required |= bool(getattr(result, "restart_required", False))
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            if not isinstance(exc, getattr(module, "PackageError", ())):
                log.exception("removing packages %s failed", ids)
        finally:
            self.state = "idle"
            self._notify(False)
        return result

    @property
    def restart_note(self) -> str:
        module = self.module
        return str(getattr(module, "RESTART_NOTE", "") or "") if module is not None else ""


_SHARED: Optional[PackageService] = None
_SHARED_LOCK = threading.Lock()


def shared_service() -> PackageService:
    """The process's :class:`PackageService` (the Updates screen and the manga screen show the same install)."""
    global _SHARED
    with _SHARED_LOCK:
        if _SHARED is None:
            _SHARED = PackageService()
        return _SHARED


# ---- what the manga settings need -----------------------------------------------------------------------------

def manga_needs(config: dict, *, models_module: Any = None, service: Optional[PackageService] = None,
                packages: bool = True) -> Any:
    """Blocking (io pool): ``runtime_packages.manga_needs`` (shared with the PySide6 download screen) for this app:
    the ``manga`` package when packages install here (``packages`` and a computer) and the local models a manga run
    with ``config`` needs, each marked installed or not. ``models_module``: the ``manga_models`` registry (None:
    import it; False: no models)."""
    service = service or shared_service()
    statuses, folder = None, ""
    if packages and service.can_install():
        try:
            statuses = service.statuses()
            folder = str(service.module.packages_dir())
        except Exception:
            log.exception("checking the manga packages failed")
            statuses = None
    module = core()
    if module is None:
        raise RuntimeError("This build has no package support.")
    return module.manga_needs(config, package_statuses=statuses, packages_folder=folder, models_module=models_module)
