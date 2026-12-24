"""Shared Chrome/Edge DevTools plumbing for the browser-backed web-chat routes.

``authds/`` (DeepSeek) and ``authchatgpt/`` (ChatGPT) each drive a dedicated, persistent
Chrome/Edge profile over the DevTools protocol: one browser process per route, one tab per
completion, so batch requests stream in parallel while only profile start-up and control
commands are serialized. Each route keeps its own error class, messages and site logic and
passes them in here; this module never imports a route.

Desktop only: :func:`launch` refuses to start a process where ``mobile_runtime`` says none can run;
routes check it first to give their own message.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.request
from contextlib import contextmanager

import mobile_runtime


#: Chromium-based browsers that speak the DevTools protocol, most common first (Windows: under Program Files,
#: Program Files (x86) and the user's AppData\Local; macOS: /Applications and ~/Applications; Linux: on PATH)
WINDOWS_BROWSERS = (
    "Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe",
    "BraveSoftware/Brave-Browser/Application/brave.exe", "Vivaldi/Application/vivaldi.exe",
    "Chromium/Application/chrome.exe", "Google/Chrome Beta/Application/chrome.exe",
    "Microsoft/Edge Beta/Application/msedge.exe", "Microsoft/Edge Dev/Application/msedge.exe",
)
MAC_BROWSERS = (
    "Google Chrome.app/Contents/MacOS/Google Chrome", "Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "Brave Browser.app/Contents/MacOS/Brave Browser", "Vivaldi.app/Contents/MacOS/Vivaldi",
    "Chromium.app/Contents/MacOS/Chromium", "Google Chrome Beta.app/Contents/MacOS/Google Chrome Beta",
)
LINUX_BROWSERS = (
    "google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge",
    "microsoft-edge-stable", "brave-browser", "brave", "vivaldi", "vivaldi-stable", "google-chrome-beta",
)
BROWSER_NAMES = "Chrome, Edge, Brave, Vivaldi or Chromium"


#: the executables Windows registers under "App Paths" (where an installer says the program is)
WINDOWS_APP_PATHS = ("chrome.exe", "msedge.exe", "brave.exe", "vivaldi.exe")


def _windows_roots():
    """Program Files, Program Files (x86) and AppData\\Local: from the environment, and the standard places when
    a process was started without those variables (Flet Mini's embedded Python on Windows 11 found no Edge)."""
    if os.name != "nt":
        return []
    drive = os.environ.get("SystemDrive") or "C:"
    roots = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), os.environ.get("ProgramW6432"),
             os.environ.get("LOCALAPPDATA"), f"{drive}\\Program Files", f"{drive}\\Program Files (x86)",
             str(Path.home() / "AppData" / "Local")]
    seen, out = set(), []
    for root in roots:
        key = os.path.normcase(root or "")
        if root and key not in seen:
            seen.add(key)
            out.append(root)
    return out


def _registry_browsers():
    """The browsers Windows knows of (``App Paths`` in HKCU / HKLM, both registry views)."""
    if os.name != "nt":
        return []
    try:
        import winreg
    except ImportError:
        return []
    found = []
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (0, winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            for exe in WINDOWS_APP_PATHS:
                try:
                    with winreg.OpenKey(hive, rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}", 0,
                                        winreg.KEY_READ | view) as key:
                        value = str(winreg.QueryValueEx(key, "")[0] or "").strip().strip('"')
                except OSError:
                    continue
                if value and value not in found:
                    found.append(value)
    return found


def installed_browser_binary():
    """A Chromium-based browser installed on this computer (not Glossarion's own download), or None."""
    candidates = []
    for root in _windows_roots():
        candidates += [str(Path(root) / p) for p in WINDOWS_BROWSERS]
    candidates += _registry_browsers()
    for apps in ("/Applications", str(Path.home() / "Applications")):
        candidates += [f"{apps}/{p}" for p in MAC_BROWSERS]
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    for name in LINUX_BROWSERS + (("msedge", "chrome", "brave") if os.name == "nt" else ()):
        found = shutil.which(name)
        if found:
            return found
    return None


def find_browser_binary(env_var, error):
    """Path of a Chromium-based browser (:func:`installed_browser_binary`, else the Chrome for Testing that
    Glossarion already downloaded); ``env_var`` overrides. ``error(message)`` builds the route's error.
    Never downloads anything: :func:`ensure_browser_binary` does, after asking."""
    configured = os.environ.get(env_var)
    if configured:
        if Path(configured).is_file():
            return configured
        raise error(f"{env_var} does not point to a browser executable.")
    found = installed_browser_binary()
    if found:
        return found
    try:
        import chrome_for_testing
        downloaded = chrome_for_testing.installed_binary()
    except Exception:
        downloaded = None
    return str(downloaded) if downloaded else None


def browser_obtainable(env_var=None):
    """True when a route can get a browser here: one is found, or Chrome for Testing can be downloaded (asked
    first) on this computer."""
    try:
        if find_browser_binary(env_var or "GLOSSARION_BROWSER_BINARY", lambda message: RuntimeError(message)):
            return True
    except RuntimeError:
        return False
    try:
        import chrome_for_testing
        return chrome_for_testing.supported()
    except Exception:
        return False


def ensure_browser_binary(env_var, error, what="This route", progress=None, should_stop=None):
    """:func:`find_browser_binary`, else Glossarion's own Chrome for Testing: asked first with its size
    (``chrome_for_testing.set_confirm``), then downloaded. None where no download exists for this computer;
    a declined or failed download raises ``error(message)``."""
    found = find_browser_binary(env_var, error)
    if found:
        return found
    try:
        import chrome_for_testing
    except Exception:
        return None
    if not chrome_for_testing.supported():
        return None
    try:
        return str(chrome_for_testing.install(what, progress=progress, should_stop=should_stop))
    except chrome_for_testing.BrowserDownloadError as exc:
        raise error(str(exc)) from exc


class CdpPage:
    """One DevTools target connection. ``check(cancel_check)`` raises the route's cancel error;
    ``error(message, error_type)`` builds its other errors."""

    command_failed = "browser command failed."
    command_timed_out = "browser command timed out."
    script_failed = "browser script failed."

    def __init__(self, url, cancel_check=None):
        import websocket
        self.ws = websocket.create_connection(url, timeout=1, suppress_origin=True,
                                              http_no_proxy=["127.0.0.1", "localhost"])
        self.sequence = 0
        self.cancel_check = cancel_check
        self.debugger_url = url

    def check(self, cancel_check):
        raise NotImplementedError

    def error(self, message, error_type):
        raise NotImplementedError

    def call(self, method, params=None, timeout=20):
        import websocket
        self.sequence += 1
        request_id = self.sequence
        self.ws.send(json.dumps({"id": request_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.check(self.cancel_check)
            try:
                message = json.loads(self.ws.recv())
            except websocket.WebSocketTimeoutException:
                continue
            if message.get("id") != request_id:
                continue
            if "error" in message:
                raise self.error(self.command_failed, "browser_error")
            return message.get("result", {})
        raise self.error(self.command_timed_out, "timeout")

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", {"expression": expression, "returnByValue": True})
        if result.get("exceptionDetails"):
            raise self.error(self.script_failed, "browser_error")
        return result.get("result", {}).get("value")


def profile_in_use(profile):
    """Whether a running browser holds ``profile`` (Chrome's own lock: a ``lockfile`` that Windows deletes with its
    browser, a ``SingletonLock`` link naming the process elsewhere)."""
    if os.name == "nt":
        return (Path(profile) / "lockfile").exists()
    try:
        os.kill(int(os.readlink(Path(profile) / "SingletonLock").rsplit("-", 1)[1]), 0)
        return True
    except PermissionError:
        return True
    except (OSError, ValueError, IndexError):
        return False


def profile_user(profile):
    """The program whose browser holds ``profile``, as ``python.exe (draw.py)``; "" when it can't be told."""
    try:
        import psutil
        wanted = os.path.normcase(str(profile))
        for process in psutil.process_iter(["cmdline"]):
            args = process.info["cmdline"] or []
            if any(a.startswith("--type=") for a in args) or not any(
                    a.startswith("--user-data-dir=") and os.path.normcase(a.split("=", 1)[1]) == wanted for a in args):
                continue
            owner = process.parent()
            if owner is None:
                return ""
            script = next((os.path.basename(a) for a in owner.cmdline()[1:] if a.endswith(".py")), "")
            return owner.name() + (f" ({script})" if script else "")
    except Exception:
        pass
    return ""


@contextmanager
def serialized(gate, check, cancel_check=None):
    """Hold ``gate`` while staying cancellable; ``check(cancel_check)`` raises on cancel."""
    while not gate.acquire(timeout=.2):
        check(cancel_check)
    try:
        check(cancel_check)
        yield
    finally:
        gate.release()


@contextmanager
def launch(*, binary, profile, start_url, ready, page_factory, check, error, closed_message,
           connect_message, visible=False, extra_args=(), cancel_check=None, spare_profiles=(),
           handoff_wait=0, on_wait=None):
    """Start ``binary`` on ``profile`` and yield its first tab once ``ready(page)`` is true.

    ``start_url`` is the address the first tab opens; the tab whose URL starts with it is used.
    Chrome hands a second launch on a profile to the browser already running on it and exits
    (another Glossarion window or process): ``spare_profiles`` are tried in turn then, for routes
    whose profile holds no login. A route whose profile holds its login waits up to ``handoff_wait``
    seconds instead, starting again until the other browser has closed (it closes when its own
    requests end); ``on_wait()`` is called once when that wait starts. When the profile stays held, the error
    carries ``profile_in_use = True``.
    """
    # The mobile backend collector needs the process-spawn gate in this function.
    if not mobile_runtime.subprocesses_available():
        raise error(closed_message, "config_error")
    profiles = [profile, *spare_profiles]
    proc = None
    page = None
    try:
        deadline = time.monotonic() + 40
        handoff_until = time.monotonic() + max(0, handoff_wait)
        while time.monotonic() < deadline:
            check(cancel_check)
            if proc is None or proc.poll() is not None:
                if not profiles and proc is not None and time.monotonic() < handoff_until:
                    # the profile's browser belongs to another process: try again once it has closed
                    if on_wait is not None:
                        on_wait()
                        on_wait = None
                    wait_end = time.monotonic() + 2
                    while time.monotonic() < wait_end or (time.monotonic() < handoff_until
                                                          and profile_in_use(profile)):
                        check(cancel_check)
                        time.sleep(.2)
                    profiles = [profile, *spare_profiles]
                    deadline = max(deadline, time.monotonic() + 40)
                if not profiles:
                    exc = error(closed_message, "browser_error")
                    exc.profile_in_use = True
                    raise exc
                directory = Path(profiles.pop(0))
                directory.mkdir(parents=True, exist_ok=True, mode=0o700)
                port_file = directory / "DevToolsActivePort"
                port_file.unlink(missing_ok=True)
                args = [binary, "--remote-debugging-port=0", "--remote-debugging-address=127.0.0.1",
                        f"--user-data-dir={directory}", "--no-first-run", "--no-default-browser-check",
                        *extra_args, start_url]
                if not visible:
                    args.insert(1, "--headless=new")
                proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                port = int(port_file.read_text().splitlines()[0])
                # Bypass global HTTP proxy settings for the local debugging connection.
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=1) as response:
                    tabs = json.load(response)
                target = next(t for t in tabs if t.get("type") == "page" and
                              t.get("url", "").startswith(start_url))
                page = page_factory(target["webSocketDebuggerUrl"], cancel_check)
                ready(page, cancel_check)
                break
            except (OSError, ValueError, StopIteration, KeyError):
                time.sleep(.2)
        if page is None:
            raise error(connect_message, "browser_error")
        yield page
    finally:
        if page:
            try:
                page.ws.send(json.dumps({"id": 999999, "method": "Browser.close"}))
            except Exception:
                pass
            try:
                page.ws.close()
            except Exception:
                pass
        if proc:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


class BrowserLeases:
    """One shared browser per route; each lease is an independent tab of it.

    ``launch(visible=, cancel_check=)`` is the route's launch context manager and
    ``page_factory(url, cancel_check)`` connects to a tab. ``prepare(page)`` runs on a new
    blank tab before it navigates (cookies, init scripts); without it the tab opens
    ``url`` directly. ``ready(page, cancel_check)`` waits until the tab is usable.
    """

    def __init__(self, *, launch, page_factory, check, url, ready, prepare=None):
        self.launch = launch
        self.page_factory = page_factory
        self.check = check
        self.url = url
        self.ready = ready
        self.prepare = prepare
        self.gate = threading.Lock()
        self.session = None

    def serialized(self, cancel_check=None, gate=None):
        return serialized(self.gate if gate is None else gate, self.check, cancel_check)

    @contextmanager
    def open_interactive(self, cancel_check=None):
        """Use the visible browser's first tab and release its profile on exit."""
        while True:
            with self.serialized(cancel_check):
                if self.session is None:
                    with self.launch(visible=True, cancel_check=cancel_check) as page:
                        yield page
                    return
            time.sleep(.2)

    @contextmanager
    def open(self, *, visible=False, cancel_check=None, prepare=None, url=None):
        """A tab of the shared browser on ``url`` (default: the route's ``url``)."""
        prepare = prepare or self.prepare
        url = url or self.url
        # A visible login needs the profile released by an existing headless browser.
        # Background requests may also share an already visible browser after login.
        while True:
            with self.serialized(cancel_check):
                if self.session is None:
                    manager = self.launch(visible=visible, cancel_check=cancel_check)
                    control = manager.__enter__()
                    control.cancel_check = None  # this connection belongs to all leases
                    self.session = {"manager": manager, "control": control,
                                    "visible": visible, "users": 0}
                session = self.session
                if not visible or session["visible"]:
                    session["users"] += 1
                    break
            self.check(cancel_check)
            time.sleep(.2)

        page = None
        target_id = None
        try:
            with self.serialized(cancel_check):
                control = session["control"]
                target_id = control.call("Target.createTarget",
                                         {"url": "about:blank" if prepare else url})["targetId"]
                page = self.page_factory(control.debugger_url.rsplit("/", 1)[0] + "/" + target_id,
                                         cancel_check)
            if prepare:
                prepare(page)
                page.call("Page.navigate", {"url": url})
            self.ready(page, cancel_check)
            yield page
        finally:
            # Cleanup must run even after cancellation; closing one tab must never
            # terminate the browser used by another active completion.
            if page:
                try:
                    page.ws.close()
                except Exception:
                    pass
            with self.gate:
                try:
                    if target_id:
                        session["control"].call("Target.closeTarget", {"targetId": target_id})
                except Exception:
                    pass
                finally:
                    session["users"] -= 1
                    if session["users"] == 0:
                        self.session = None
                        session["manager"].__exit__(None, None, None)


def wait_until(page, predicate, *, timeout, check, error, message, cancel_check=None,
               tolerate=("browser_error",), interval=.2):
    """Poll ``predicate`` (a JS expression) until true. Errors of a ``tolerate``d type are
    retried: navigation destroys the old JS context."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        check(cancel_check)
        try:
            if page.evaluate(predicate):
                return
        except Exception as exc:
            if getattr(exc, "error_type", None) not in tolerate:
                raise
        time.sleep(interval)
    raise error(message, "browser_error")
