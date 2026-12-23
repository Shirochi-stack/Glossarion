"""Runtime capability gates shared by the desktop app and Glossarion Mobile.

The desktop never sets any of the environment variables read here, so every
function returns the desktop behaviour by default (process pools allowed,
paths unchanged). The mobile app (src/mobile) sets GLOSSARION_MOBILE=1 and
GLOSSARION_NO_PROCESSES=1 before importing any backend module, because
Android has no sem_open for multiprocessing and iOS forbids spawning
processes.

Backend call sites gate on these helpers instead of on their own env
defaults, since the GUI-built run environment overwrites env defaults
(e.g. USE_ASYNC_CHAPTER_EXTRACTION='1').

Stdlib only; must stay importable on Python 3.10.
"""

import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

_MOBILE_PLATFORMS = ("android", "ios")
_NO_PROCESS_PLATFORMS = ("android", "ios", "emscripten", "wasi")


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def is_mobile():
    """True when running inside Glossarion Mobile (or a host simulation of it)."""
    if _env_flag("GLOSSARION_MOBILE"):
        return True
    if os.environ.get("FLET_PLATFORM", "").strip().lower() in _MOBILE_PLATFORMS:
        return True
    return sys.platform in _MOBILE_PLATFORMS


def processes_available():
    """True when the backend may create process pools / multiprocessing workers."""
    if _env_flag("GLOSSARION_NO_PROCESSES"):
        return False
    if is_mobile():
        return False
    return sys.platform not in _NO_PROCESS_PLATFORMS


def subprocesses_available():
    """True when the backend may launch helper subprocesses (sys.executable, CLIs)."""
    return processes_available()


def data_dir(default):
    """Writable app-data directory for files desktop keeps next to the code.

    Desktop never sets GLOSSARION_DATA_DIR, so ``default`` (the existing
    exe/script-relative expression at each call site) is returned unchanged.
    """
    override = os.environ.get("GLOSSARION_DATA_DIR", "").strip()
    return override if override else default


def config_file(default_dir):
    """Path of config.json: CONFIG_FILE env wins, else <data_dir(default_dir)>/config.json."""
    explicit = os.environ.get("CONFIG_FILE", "").strip()
    if explicit:
        return explicit
    return os.path.join(data_dir(default_dir), "config.json")


def make_pool_executor(max_workers, initializer=None, initargs=(),
                       thread_name_prefix="glossarion-pool"):
    """ProcessPoolExecutor on desktop, ThreadPoolExecutor when processes are unavailable.

    In thread mode a process-only ``initializer`` (nice/affinity/per-process
    globals) is deliberately NOT run, because it would affect the whole app.
    """
    workers = max(1, int(max_workers or 1))
    if processes_available():
        if initializer is not None:
            return ProcessPoolExecutor(max_workers=workers, initializer=initializer,
                                       initargs=tuple(initargs or ()))
        return ProcessPoolExecutor(max_workers=workers)
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix=thread_name_prefix)


class StopRequested(Exception):
    """``call_unless_stopped`` gave up waiting because ``should_stop()`` turned true."""


def stop_requested(should_stop):
    """``should_stop()`` as a bool; a check that raises counts as not stopped."""
    try:
        return bool(should_stop())
    except Exception:
        return False


def remember_stop(should_stop):
    """``should_stop`` that stays true once it was: work a stopped request left on its own thread must not
    go on (download, launch, open a browser) when the next run clears the Stop flags."""
    stopped = threading.Event()

    def check():
        if not stopped.is_set() and stop_requested(should_stop):
            stopped.set()
        return stopped.is_set()

    return check


def call_unless_stopped(fn, should_stop, poll_interval=0.1, name="glossarion-stoppable"):
    """Return ``fn()``, or raise ``StopRequested`` as soon as ``should_stop()`` is true.

    Without ``should_stop`` this is a plain call. Otherwise ``fn`` runs on a daemon
    thread and the caller polls ``should_stop`` while it waits, so a Stop is not held
    up by a lock, a network timeout or a sleep inside ``fn``. A stopped ``fn`` is not
    killed: it finishes on its own thread and its result is dropped.
    """
    if should_stop is None:
        return fn()
    if stop_requested(should_stop):
        raise StopRequested()
    done = threading.Event()
    outcome = {}

    def run():
        try:
            outcome["value"] = fn()
        except BaseException as exc:  # handed back to the caller below
            outcome["error"] = exc
        finally:
            done.set()

    threading.Thread(target=run, name=name, daemon=True).start()
    while not done.wait(poll_interval):
        if stop_requested(should_stop):
            raise StopRequested()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]
