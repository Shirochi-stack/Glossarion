"""Accounts (``/settings/accounts``, UI_SPEC §4.13) and the LoginSheet (§4.13, §2.4).

Provider cards in spec order: **ChatGPT · Grok · Claude · Gemini**. Each card lists
its account slots ("#N · email · ✓ status · token refreshes in 2 h") with ⋯ Re-login /
Log out (/ 📊 Status for Gemini), a "＋ Add account" row that takes the next free slot,
and the rotation note (``authgpt0/`` / ``authgrok0/`` / ``authgem-vertex0/`` use every
slot). Gemini also has the GCP project picker for ``authgem-vertex/`` (config
``authgem_project``, desktop ``authgem_project_combo``). The Experimental browser-backed
routes (AuthND, Gemini Free; no sign-in, run in hidden in-app browser pages by
``services.webview_bridge``) are listed with an "Experimental" chip and open a sheet with
how they work and their limitations; where flet-webview does not run (Windows/Linux dev)
they are disabled with a ReasonChip. The "Unavailable on mobile" routes are always listed,
disabled, with a ReasonChip.

``LoginPanel`` is the LoginSheet body shared by this screen, the Welcome flow and the
blocked Send button's "Sign in with ChatGPT" fix action: steps Opening browser ->
Waiting for sign-in -> Exchanging token -> Done, with **Reopen browser**, **Paste
redirect URL / code** and **Cancel** (loopback providers) or the device code with
**Copy code** / **Open verification page** (Grok) - all through
``services.oauth.OAuthBridge``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.services import platform_caps, webview_bridge
from glossarion_mobile.state import remote_routes
from glossarion_mobile.services.oauth import PROVIDER_INFO, PROVIDERS, OAuthBridge, SignInState, provider_for_model
from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.components._handlers import call_handler
from glossarion_mobile.ui.components.action_sheet import ActionItem, ActionSheet
from glossarion_mobile.ui.components.dialogs import ConfirmDialog, close_dialog
from glossarion_mobile.ui.components.field_commit import commit_on_blur
from glossarion_mobile.ui.components.info_sheet import InfoSheet
from glossarion_mobile.ui.components.reason_chip import NOT_ON_MOBILE, ReasonChip, reason_subtitle, unavailable_tile
from glossarion_mobile.ui.screens.base import Screen
from glossarion_mobile.ui.theme import HIT_TARGET, icon_data

__all__ = [
    "AccountsScreen",
    "EXPERIMENTAL_ACCOUNTS",
    "GcpProjectPicker",
    "LoginPanel",
    "LoginSheet",
    "UNAVAILABLE_ACCOUNTS",
    "expiry_label",
    "slot_status_line",
]

log = logging.getLogger("glossarion.accounts")

#: UI_SPEC §4.13 "Unavailable on mobile" (label, reason).
UNAVAILABLE_ACCOUNTS = (
    ("Antigravity", "Needs the desktop npm/bun proxy"),
    ("OCAGY", "Needs the desktop npm/bun proxy"),
    ("OpenCode Zen (ocz/)", "Needs the desktop npm/bun proxy"),
    ("Z.AI login", "Desktop-only access modes"),
    ("Arena", "Needs a desktop browser session"),
    ("Opera Aria", "Needs the desktop route"),
    ("Tor", "No bundled Tor client on mobile"),
    ("Managed Ollama (ollamapull/)", "Needs a desktop Ollama binary"),
    ("Claude Code CLI import", "Reads the desktop CLI credential store"),
    ("Grok CLI import", "Reads the desktop CLI credential store"),
)

ANTIGRAVITY_ABOUT = ("Antigravity models (antigravity/…) run through the Antigravity proxy, which a phone cannot "
                     "install or start. Glossarion on your PC runs it and keeps its accounts; the phone sends its "
                     "requests to that proxy over your Wi-Fi.")
ANTIGRAVITY_DESKTOP_ABOUT = ("Antigravity models (antigravity/…) run through the Antigravity proxy, which the main "
                             "Glossarion app starts and keeps its accounts in. Point this app at that proxy.")
ANTIGRAVITY_DESKTOP_STEPS = ("1. In the main Glossarion app, pick an antigravity/ model once so it starts its proxy "
                             "(port 3000).  2. Enter http://127.0.0.1:3000 here, or the address of the PC that runs it.  "
                             "Keep that app running while translating.")
ANTIGRAVITY_STEPS = ("1. On the PC, pick an antigravity/ model once so Glossarion starts its proxy (port 3000).  "
                     "2. Allow it through the PC's firewall on your private network.  "
                     "3. Enter http://<PC address>:3000 here (ipconfig shows the address). Keep the PC on while translating.")


ZAI_ABOUT = ("Z.AI models (authza/…) run through the GLM proxy, which signs in to Z.AI and, with \"Use "
             "auto-provisioned API key with Z.AI General API\" on, provisions the General API key. A phone cannot run it: "
             "Glossarion on your PC does, and the phone sends its requests there. With no address set, the phone never "
             "tries to sign in or provision a key.")
ZAI_DESKTOP_ABOUT = ("Z.AI models (authza/…) run through the GLM proxy, which the main Glossarion app starts: it signs "
                     "in to Z.AI and, with \"Use auto-provisioned API key with Z.AI General API\" on, provisions the "
                     "General API key. Point this app at that proxy.")
ZAI_DESKTOP_STEPS = ("1. In the main Glossarion app, sign in to Z.AI and use an authza/ model once so the proxy starts.  "
                     "2. Enter http://127.0.0.1:18870 (the default port), or the address of the PC that runs it, and the "
                     "proxy_api_key from its GLM proxy secrets file.")
ZAI_STEPS = ("1. On the PC, set GLM_PROXY_LISTEN_HOST=0.0.0.0 before starting Glossarion, sign in to Z.AI (and set the "
             "General API toggle there if you use it), and use an authza/ model once so the proxy starts.  "
             "2. Allow its port through the PC's firewall on your private network.  "
             "3. Enter http://<PC address>:18870 (the default port) and the proxy_api_key from the PC's GLM proxy secrets file.")

DEEPSEEK_URL = "https://chat.deepseek.com"
DEEPSEEK_ABOUT = ("DeepSeek's web chat with your own DeepSeek account (authds/flash, authds/pro and their -thinking "
                  "variants), no API key. You sign in on DeepSeek's site in an in-app browser; translations then run "
                  "in hidden in-app browser pages that share that session. Each chunk is a new chat in your DeepSeek "
                  "history; the website controls temperature and output limits.")

#: UI_SPEC §4.13 Experimental (best effort): the browser-backed routes, run in hidden in-app
#: browser pages by services.webview_bridge. (label, route, how it works).
EXPERIMENTAL_ACCOUNTS = (
    ("AuthND (NVIDIA Build)", "authnd/",
     "No sign-in. For each request a hidden in-app browser opens the model's NVIDIA Build page to "
     "get its hCaptcha token; the app then sends the request itself. Pick an "
     "authnd/<publisher>/<model> model (Models › Poll providers lists NVIDIA Build's free models)."),
    ("Gemini Free (search/gemini)", "search/gemini",
     "No sign-in. A hidden in-app browser opens google.com in AI Mode with the prompt and reads "
     "its answer. One request is one AI Mode question, so keep chunks short (AI Mode answers "
     "prompts up to about 8,000 characters). Pick the search/gemini model."),
    ("AuthChatGPT (ChatGPT web chat)", "authchatgpt/",
     "No sign-in needed. A hidden in-app browser opens chatgpt.com and sends each request through ChatGPT's own "
     "web chat; logged out it offers authchatgpt/auto and gpt-6-instant with guest limits. Models are named like "
     "ChatGPT's picker (authchatgpt/gpt-6-medium, -high, -extra-high, -pro); Models › Poll providers lists yours. "
     "Signing in with ChatGPT is optional and the run log says whether it is used."),
)
EXPERIMENTAL_CHIP = "Experimental"
#: seconds between DeepSeek session checks while its sign-in sheet is open
DEEPSEEK_POLL_SECONDS = 3.0
#: ReasonChip of the Experimental rows where the hidden in-app browser cannot run.
NEEDS_WEBVIEW_CHIP = "Needs the in-app browser"

PASTE_HINT = PROVIDER_INFO["authgpt"].paste_hint  # U3 name

#: LoginPanel when a sign-in of its slot was started earlier and its state is still saved.
PENDING_TEXT = ("A sign-in started earlier can still be finished: paste the redirect URL or code the browser "
                "showed. “Start over” begins a new sign-in instead.")


def expiry_label(expires_at: Any, now: Optional[float] = None) -> str:
    """``"token refreshes in 45 min"`` / ``"token expired · refreshes on next use"`` / ``""``."""
    try:
        when = float(expires_at)
    except (TypeError, ValueError):
        return ""
    if when > 10_000_000_000:  # milliseconds
        when /= 1000.0
    left = when - (time.time() if now is None else now)
    if left <= 0:
        return "token expired · refreshes on next use"
    if left < 3600:
        return f"token refreshes in {max(1, int(left // 60))} min"
    if left < 86400 * 2:
        return f"token refreshes in {int(left // 3600)} h"
    return f"token refreshes in {int(left // 86400)} d"


def slot_status_line(status: dict, now: Optional[float] = None) -> str:
    """One slot row's subtitle: ``"✓ Signed in · reader@example.com · plan plus · token refreshes in 2 h"``."""
    if status.get("error"):
        return f"⚠ {status['error']}"
    if not status.get("signed_in"):
        return "Not signed in"
    parts = ["✓ Signed in"]
    who = status.get("email") or status.get("name")
    if who:
        parts.append(str(who))
    if status.get("plan"):
        parts.append(f"plan {status['plan']}")
    if status.get("source") and status.get("source") not in ("glossarion", "glossarion_oauth"):
        parts.append(f"from {status['source']}")
    expiry = expiry_label(status.get("expires_at"), now)
    if expiry:
        parts.append(expiry)
    return " · ".join(parts)


def _slot_title(provider: str, account_id: int) -> str:
    label = PROVIDER_INFO[provider].label
    return f"{label} #{account_id}" if account_id else f"{label} #0 (default)"


def _sign_in_title(state: SignInState) -> str:
    """``"ChatGPT"`` / ``"Gemini #3"`` for a sign-in state."""
    info = PROVIDER_INFO.get(state.provider)
    label = info.label if info is not None else str(state.provider)
    return f"{label} #{state.account_id}" if state.account_id else label


class LoginPanel(ft.Column):
    """Sign-in progress + paste fallback (loopback) or device code (Grok) for one provider slot.

    ``account_id`` None means slot #0. ``autostart`` opens the browser when the panel mounts,
    except when a loopback sign-in of this slot is still saved (the app or its loopback
    listener was killed after the browser opened): starting again would replace the saved
    PKCE verifier and state, so the panel offers the paste first and "Start over".

    While waiting, a ``SignInState.notice`` (the sign-in service is gone, the user came back
    with no callback yet, the listener is gone) is shown and opens the paste field at once.
    """

    def __init__(
        self,
        oauth: OAuthBridge,
        *,
        provider: str = "authgpt",
        account_id: Optional[int] = None,
        on_done: Optional[Callable[[dict], Any]] = None,
        on_cancel: Optional[Callable[[], Any]] = None,
        autostart: bool = False,
        copy_text: Optional[Callable[[str], Any]] = None,
    ) -> None:
        super().__init__(spacing=10, tight=True)
        self.oauth = oauth
        self.provider = provider
        self.account_id = account_id
        self.info = PROVIDER_INFO[provider]
        self.on_done = on_done
        self.on_cancel = on_cancel
        self.copy_text = copy_text
        self.result: Optional[dict] = None
        self.error: Optional[str] = None
        self.pending = False  # a saved sign-in of this slot waits for its pasted redirect
        self._task: Any = None
        self.step_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_MEDIUM)
        self.ring = ft.ProgressRing(width=18, height=18, stroke_width=2, visible=False)
        self.error_text = ft.Text("", color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL, visible=False,
                                  selectable=True)
        # SignInState.notice: still waiting and maybe stuck (sign-in service gone, back in the app with no
        # callback, listener gone); the paste field opens with it.
        self.notice_text = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                                   visible=False, key="sign-in-notice")
        self.start_button = ft.FilledButton(content=self.sign_in_label, on_click=self._start)
        self.reopen_button = ft.TextButton(content="Reopen browser", on_click=lambda e: self.oauth.reopen_browser())
        loopback = self.info.flow == "loopback"
        self.paste_field = ft.TextField(hint_text=self.info.paste_hint or PASTE_HINT, dense=True, visible=False,
                                        multiline=False, on_submit=self._finish_paste)
        self.paste_button = ft.TextButton(content="Paste redirect URL / code", on_click=self._toggle_paste,
                                          visible=loopback)
        # Claude: Anthropic's code page shows code#state to paste when the return to the app fails.
        self.manual_button = ft.TextButton(content="Get a code to paste instead", icon=ft.Icons.PIN_OUTLINED,
                                           on_click=self._open_manual, visible=False)
        self.finish_button = ft.FilledTonalButton(content="Finish sign-in", visible=False, on_click=self._finish_paste)
        self.cancel_button = ft.TextButton(content="Cancel", on_click=self._cancel)
        # Device code (Grok): show the code, copy it, open the verification page.
        self.code_text = ft.Text("", selectable=True, size=24, weight=ft.FontWeight.W_700,
                                 font_family="monospace", key="device-code")
        self.copy_button = ft.TextButton(content="Copy code", icon=ft.Icons.CONTENT_COPY, on_click=self._copy_code)
        self.verify_button = ft.TextButton(content="Open verification page", icon=ft.Icons.OPEN_IN_NEW,
                                           on_click=lambda e: self.oauth.reopen_browser())
        self.device_box = ft.Container(
            visible=False,
            padding=12,
            border_radius=tokens.RADII["card"],
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
            content=ft.Column(
                [ft.Text("Approve this sign-in on the xAI page. If it asks for a code, enter:",
                         theme_style=ft.TextThemeStyle.BODY_SMALL),
                 self.code_text,
                 ft.Row([self.copy_button, self.verify_button], wrap=True, spacing=4),
                 ft.Text("Signed in on xAI but no Approve button? Tap Open verification page.",
                         theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                         key="device-approve-hint")],
                spacing=6, tight=True,
            ),
        )
        self.controls = [
            ft.Row([self.ring, self.step_text], spacing=8),
            self.error_text,
            self.notice_text,
            self.device_box,
            ft.Row([self.start_button, self.reopen_button], wrap=True, spacing=8),
            self.manual_button,
            self.paste_button,
            self.paste_field,
            ft.Row([self.finish_button, self.cancel_button], wrap=True, spacing=8),
        ]
        self._unsub = oauth.subscribe(self._on_state)
        self.apply(oauth.state)
        self._autostart = autostart

    @property
    def sign_in_label(self) -> str:
        return f"Sign in with {self.info.label}"

    def _target_account(self) -> int:
        """The slot this panel signs in: the one given, else slot #0 (never the bridge's last slot)."""
        return int(self.account_id or 0)

    def _mine(self, state: SignInState) -> bool:
        return state.provider == self.provider and int(state.account_id or 0) == self._target_account()

    def did_mount(self) -> None:
        super().did_mount()
        if self._autostart and not self.oauth.state.busy:
            self._autostart = False
            self._task = asyncio.ensure_future(self.auto_start())

    async def auto_start(self) -> Optional[dict]:
        """``autostart``: open the browser, unless a sign-in of this slot is still saved (then the
        paste comes first; "Start over" runs ``run``)."""
        if self.info.flow == "loopback" and await self._saved_sign_in():
            self.show_pending()
            return None
        return await self.run()

    async def _saved_sign_in(self) -> bool:
        checker = getattr(self.oauth, "pending_sign_in", None)
        if checker is None:
            return False
        try:
            return bool(await checker(self._target_account(), self.provider))
        except Exception:
            log.debug("checking for a saved %s sign-in failed", self.info.label, exc_info=True)
            return False

    def show_pending(self) -> None:
        self.pending = True
        self.apply(self.oauth.state)
        self._push()

    def _push(self) -> None:
        try:
            self.update()
        except Exception:
            pass

    def will_unmount(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        super().will_unmount()

    # ---- state ----------------------------------------------------------------------------

    def apply(self, state: SignInState) -> None:
        # Another provider's / slot's sign-in in progress: the bridge runs one at a time.
        other = state if state.busy and not self._mine(state) else None
        if not self._mine(state):
            state = SignInState(provider=self.provider, account_id=self._target_account())
        busy = state.busy
        if busy or state.step == "done":
            self.pending = False
        idle = not busy and state.step in ("idle", "cancelled", "error")
        self.ring.visible = busy
        if state.step == "done":
            who = f" as {state.email}" if state.email else ""
            self.step_text.value = f"Done · signed in{who}"
        elif other is not None:
            self.step_text.value = f"Finish or cancel the {_sign_in_title(other)} sign-in first."
        elif self.pending and state.step == "idle":
            self.step_text.value = PENDING_TEXT
        else:
            self.step_text.value = state.label
        self.error_text.visible = state.step == "error"
        self.error_text.value = state.message if state.step == "error" else ""
        self.start_button.visible = not busy and state.step != "done"
        self.start_button.disabled = other is not None
        if self.pending and idle and state.step == "idle":
            self.start_button.content = "Start over"
        else:
            self.start_button.content = "Try again" if state.step in ("error", "cancelled") else self.sign_in_label
        device = bool(state.user_code) and state.step == "waiting"
        self.device_box.visible = device
        self.code_text.value = state.user_code if device else ""
        self.reopen_button.visible = state.step == "waiting" and not device
        self.manual_button.visible = state.step == "waiting" and bool(state.manual_url)
        self.cancel_button.visible = busy
        stalled = state.step == "waiting" and bool(state.notice) and not device
        self.notice_text.visible = stalled
        self.notice_text.value = state.notice if stalled else ""
        if self.info.flow != "loopback":
            self.paste_field.visible = False
            self.finish_button.visible = False
        elif (self.pending and idle) or stalled:
            self.paste_field.visible = True
            self.finish_button.visible = True
        elif state.step == "done":
            self.paste_field.visible = False
            self.finish_button.visible = False

    def _on_state(self, state: SignInState) -> None:
        self.apply(state)
        self._push()

    def _show_error(self, message: str) -> None:
        """An error the bridge raised without a state change (e.g. another sign-in is running)."""
        self.error = message
        self.error_text.value = message
        self.error_text.visible = bool(message)
        self._push()

    # ---- actions ----------------------------------------------------------------------------

    async def run(self) -> Optional[dict]:
        self.pending = False
        try:
            status = await self.oauth.sign_in(self.provider, self._target_account())
        except Exception as exc:
            log.info("%s sign-in failed: %s", self.info.label, exc)
            self._show_error(str(exc))
            return None
        if status:
            self.result = status
            if self.on_done is not None:
                self.on_done(status)
        return status or None

    def _start(self, e: Any = None) -> None:
        self._task = asyncio.ensure_future(self.run())

    def _open_manual(self, e: Any = None) -> None:
        if self.oauth.open_manual_page():
            self.paste_field.visible = True
            self.finish_button.visible = True
            try:
                self.update()
            except Exception:
                pass

    def _toggle_paste(self, e: Any = None) -> None:
        self.paste_field.visible = not self.paste_field.visible
        self.finish_button.visible = self.paste_field.visible
        try:
            self.update()
        except Exception:
            pass

    async def finish_paste(self, text: str) -> Optional[dict]:
        try:
            status = await self.oauth.complete_with_paste(text, self._target_account(), self.provider)
        except Exception as exc:
            self._show_error(str(exc))
            return None
        self.result = status
        if self.on_done is not None:
            self.on_done(status)
        return status

    async def _finish_paste(self, e: Any = None) -> None:
        await self.finish_paste(self.paste_field.value or "")

    async def _copy_code(self, e: Any = None) -> None:
        code = self.code_text.value or self.oauth.state.user_code
        if not code or self.copy_text is None:
            return
        result = self.copy_text(code)
        if asyncio.iscoroutine(result):
            await result

    def _cancel(self, e: Any = None) -> None:
        self.oauth.cancel()
        if self.on_cancel is not None:
            self.on_cancel()


class LoginSheet:
    """LoginPanel in a bottom sheet (Accounts slot rows, Send blocked fix action, ModelSheet "Sign in")."""

    def __init__(
        self,
        oauth: OAuthBridge,
        *,
        on_done: Optional[Callable[[dict], Any]] = None,
        autostart: bool = True,
        provider: str = "authgpt",
        account_id: Optional[int] = None,
        copy_text: Optional[Callable[[str], Any]] = None,
        on_closed: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._page: Any = None
        self._on_done = on_done
        self._on_closed = on_closed  # once, when the sheet goes away without a sign-in (Welcome's busy button)
        self._ended = False
        info = PROVIDER_INFO[provider]
        self.panel = LoginPanel(oauth, provider=provider, account_id=account_id, on_done=self._done,
                                on_cancel=self.close, autostart=autostart, copy_text=copy_text)
        title = f"Sign in with {info.label}"
        if account_id:
            title += f" · account #{account_id}"
        self.dialog = ft.BottomSheet(
            content=ft.Container(
                padding=ft.Padding.only(left=16, right=16, bottom=24),
                content=ft.Column(
                    [ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_LARGE),
                     ft.Text(info.blurb, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
                     self.panel],
                    tight=True,
                    spacing=10,
                ),
            ),
            show_drag_handle=True,
            scrollable=True,
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGH,
        )
        previous = getattr(self.dialog, "on_dismiss", None)

        def dismissed(e: Any = None) -> None:
            if callable(previous):
                previous(e)
            self._end()
        self.dialog.on_dismiss = dismissed

    def _end(self) -> None:
        if self._ended:
            return
        self._ended = True
        if self._on_closed is not None:
            call_handler(self._on_closed)

    def _done(self, status: dict) -> None:
        self._ended = True  # a sign-in, not a close
        self.close()
        if self._on_done is not None:
            self._on_done(status)

    def show(self, page: Any) -> None:
        self._page = page
        page.show_dialog(self.dialog)

    def close(self) -> None:
        # By identity: pop_dialog() would close a newer SnackBar (e.g. "Copied") instead of the sheet.
        if self._page is not None:
            close_dialog(self._page, self.dialog)
        self._end()


class GcpProjectPicker:
    """The Gemini GCP project picker (desktop ``authgem_project_combo``, config ``authgem_project``).

    Accounts › Gemini and the ModelSheet route row of ``authgem-vertex/`` models (UI_SPEC §2.2) use this one
    control: the project list of the signed-in slot (``OAuthBridge.gemini_projects``) with the desktop
    ✅ / ❔ / ⚠️ billing marks (``gemini_project_items``) and selection rule (``gemini_project_choice``), a typed
    project id, and the choice saved and pushed into authgem_auth's project cache (``set_gemini_project``).
    ``slot()`` is the Gemini account slot the list and the cache belong to."""

    def __init__(self, oauth: Any, *, config_get: Callable[..., Any], config_set: Optional[Callable[[dict], Any]],
                 io: Callable[..., Any], slot: Callable[[], int], push: Optional[Callable[..., Any]] = None,
                 key: str = "authgem-project") -> None:
        self.oauth = oauth
        self.config_get = config_get
        self.config_set = config_set
        self.io = io
        self.slot = slot
        self._push_fn = push
        self.key = key
        self.dropdown: Optional[ft.Dropdown] = None
        self.field: Optional[ft.TextField] = None
        self.note = ft.Text("", theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
        self.projects: list = []
        self.control: Optional[ft.Control] = None

    def _cfg(self, key: str, default: Any = None) -> Any:
        try:
            return self.config_get(key, default)
        except Exception:
            return default

    def _push(self, *controls: Any) -> None:
        if self._push_fn is not None:
            self._push_fn(*controls)
            return
        for control in controls:
            try:
                control.update()
            except Exception:
                pass

    def build(self) -> ft.Control:
        current = str(self._cfg("authgem_project", "") or "")
        self.dropdown = ft.Dropdown(
            label="GCP project (authgem-vertex/)",
            value=current or None,
            options=[ft.DropdownOption(key=current, text=current)] if current else [],
            on_select=lambda e: self.select_project(e.control.value or ""),
            dense=True,
            expand=True,
            key=self.key,
        )
        # A value: tapping away sets the typed project like Done does (a blank field sets nothing).
        self.field = commit_on_blur(ft.TextField(hint_text="Or type a project id", dense=True, expand=True),
                                    self.select_project, current=lambda: self._cfg("authgem_project", "") or "")
        self.note.value = "Vertex AI needs a Google Cloud project with billing. authgem/ (AI Studio) does not."
        self.control = ft.Column(
            [
                ft.Row([self.dropdown,
                        ft.IconButton(icon=ft.Icons.REFRESH, tooltip="Load projects", size_constraints=HIT_TARGET,
                                      on_click=self._on_load_projects, key=f"{self.key}-load")],
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                self.field,
                self.note,
            ],
            spacing=4,
            tight=True,
            key=f"{self.key}-picker",
        )
        return self.control

    async def load_projects(self) -> list:
        account_id = self.slot()
        try:
            projects = await self.io(self.oauth.gemini_projects, account_id)
        except Exception as exc:
            self.note.value = f"Could not list projects: {exc}"
            self._push(self.note)
            return []
        self.projects = list(projects)
        # The desktop dropdown items and selection rule (authgem_auth.authgem_project_items /
        # choose_authgem_project_index); the local labels only for a build without them.
        items = self.oauth.gemini_project_items(self.projects) if hasattr(self.oauth, "gemini_project_items") else None
        if items is None:
            marks = {"billed": "✅", "unknown": "❔", "unbilled": "⚠️"}
            items = [(f"{marks.get(status, '❔')} {pid}{' (no billing)' if status == 'unbilled' else ''}", pid)
                     for pid, status in self.projects]
        options = [ft.DropdownOption(key=pid, text=label) for label, pid in items]
        if self.dropdown is not None:
            self.dropdown.options = options
        chosen = None
        if self.projects and hasattr(self.oauth, "gemini_project_choice"):
            try:
                chosen = self.oauth.gemini_project_choice(self.projects, str(self._cfg("authgem_project", "") or ""))
            except Exception:
                log.debug("choosing the GCP project failed", exc_info=True)
        if chosen:
            self.apply_project(chosen)  # desktop: the picker applies its selection at once
        billed = [pid for pid, status in self.projects if status == "billed"]
        self.note.value = (f"Found {len(billed)} GCP project(s) with billing enabled" if billed
                           else "⚠️ No GCP projects with billing found — Vertex AI won't work"
                           if self.projects else "No projects found; type a project id.")
        self._push(self.dropdown, self.note)
        return self.projects

    async def _on_load_projects(self, e: Any = None) -> None:
        await self.load_projects()

    def apply_project(self, project_id: str) -> Optional[str]:
        """Save and push ``project_id`` (desktop ``_authgem_project_changed``) and select it in the picker."""
        project_id = str(project_id or "").strip()
        if not project_id:
            return None
        if self.config_set is not None:
            self.config_set({"authgem_project": project_id})
        try:
            self.oauth.set_gemini_project(project_id, self.slot())
        except Exception:
            log.debug("set_gemini_project failed", exc_info=True)
        if self.dropdown is not None:
            if all(getattr(o, "key", None) != project_id for o in self.dropdown.options or []):
                self.dropdown.options = list(self.dropdown.options or []) + [
                    ft.DropdownOption(key=project_id, text=project_id)]
            self.dropdown.value = project_id
        return project_id

    def select_project(self, project_id: str) -> Optional[str]:
        project_id = self.apply_project(project_id)
        if not project_id:
            return None
        self.note.value = f"📁 AuthGem project set: {project_id}"
        self._push(self.dropdown, self.note)
        return project_id


async def deepseek_session_present(run_io: Optional[Callable[..., Any]] = None) -> bool:
    """Whether the in-app browser holds a DeepSeek session (``authds_auth.driver_session_present``); on a desktop
    the PySide app's DeepSeek Login marker (``authds_auth.has_session``) where DeepSeek signs in in a browser
    profile (``platform_caps.deepseek_signin_route``)."""
    if platform_caps.deepseek_signin_route() == "desktop":
        from glossarion_mobile.services import desktop_login

        return desktop_login.deepseek_signed_in()
    try:
        import authds_auth

        return bool(await run_io(authds_auth.driver_session_present) if run_io is not None
                    else await asyncio.to_thread(authds_auth.driver_session_present))
    except Exception as exc:
        log.info("DeepSeek sign-in check failed: %s", exc)
        return False


def deepseek_session_marked() -> bool:
    """The instant DeepSeek hint (``authds_auth.has_session``: the ``.signed_in`` marker every check that saw a
    session writes). Without it there is nothing to check before the sign-in sheet: the full check
    (``deepseek_session_present``) loads DeepSeek in a hidden page and waits up to 10 s for a session (v9.15.7
    hotfix 4, owner: the Welcome's DeepSeek tap took 5 s to respond). The sheet's own check still closes it at
    once when a session exists without the marker."""
    try:
        import authds_auth

        return bool(authds_auth.has_session())
    except Exception:
        return False


#: the DeepSeek sign-in sheet's key (one open at a time: ``show_deepseek_sign_in``)
DEEPSEEK_SHEET_KEY = "authds-signin-sheet"


def show_deepseek_sign_in(page: Any, *, run_io: Optional[Callable[..., Any]] = None,
                          on_signed_in: Optional[Callable[[], Any]] = None,
                          on_closed: Optional[Callable[[], Any]] = None) -> Any:
    """chat.deepseek.com in a visible in-app browser (Accounts and the Welcome). The session is checked every
    few seconds while it is open and the sheet closes by itself once DeepSeek is signed in, then calls
    ``on_signed_in`` (no "I'm signed in" button to mis-tap). ``on_closed`` runs once when it ended without a
    sign-in (after the closing check)."""
    # one at a time (v9.15.7 hotfix 3, owner: sign-in "crashes the mobile app"): a second tap before the first
    # sheet was drawn opened a second sheet with the same key; Flet diffs a keyed pair as frozen, and the
    # frozen sheet's dismiss raised "Frozen controls cannot be updated", leaving both sheets stuck
    if platform_caps.deepseek_signin_route() == "desktop":
        return _show_desktop_deepseek_sign_in(page, run_io, on_signed_in, on_closed)
    dialogs = getattr(page, "_dialogs", None)
    for dialog in list(getattr(dialogs, "controls", None) or []):
        if getattr(dialog, "key", None) == DEEPSEEK_SHEET_KEY and getattr(dialog, "open", False):
            return dialog

    import flet_webview as fwv

    from glossarion_mobile.ui.components.sheet import bottom_sheet

    height = max(360.0, float(getattr(page, "height", 0) or 720) * 0.85)
    sheet_ref: dict = {}

    async def signed_in() -> None:
        if sheet_ref.get("reported") or on_signed_in is None:
            return
        sheet_ref["reported"] = True  # once, however the sheet ended
        result = on_signed_in()
        if asyncio.iscoroutine(result):
            await result

    async def watch() -> None:
        await asyncio.sleep(DEEPSEEK_POLL_SECONDS)
        while sheet_ref.get("open"):
            if await deepseek_session_present(run_io):
                sheet_ref["open"] = False
                close_dialog(page, sheet_ref.get("sheet"))
                await signed_in()
                return
            await asyncio.sleep(DEEPSEEK_POLL_SECONDS)

    async def check_after_close() -> None:
        # closed with ✕ or swiped away right after signing in (before the next check): still a sign-in
        if await deepseek_session_present(run_io):
            await signed_in()
        elif on_closed is not None and not sheet_ref.get("ended"):
            sheet_ref["ended"] = True
            result = on_closed()
            if asyncio.iscoroutine(result):
                await result

    def close(e: Any = None) -> None:
        was_open = sheet_ref.get("open")
        sheet_ref["open"] = False
        close_dialog(page, sheet_ref.get("sheet"))
        if was_open:
            call_handler(check_after_close)

    content = ft.Container(height=height, content=ft.Column([
        # Owner (U14): an ✕ in the top-left corner instead of a Close button by the page (mis-tapped)
        ft.Row([ft.IconButton(icon=ft.Icons.CLOSE, tooltip="Close", on_click=close, size_constraints=HIT_TARGET,
                              key="authds-signin-close"),
                ft.Text("Sign in on DeepSeek (email or phone; Google sign-in does not work inside apps). "
                        "Closes by itself once you are signed in.",
                        theme_style=ft.TextThemeStyle.BODY_SMALL, expand=True)],
               spacing=4, vertical_alignment=ft.CrossAxisAlignment.CENTER),
        ft.Container(content=fwv.WebView(url=DEEPSEEK_URL, expand=True), expand=True),
    ], spacing=6), padding=ft.Padding.only(left=8, right=8, bottom=8))
    sheet = bottom_sheet(content, key=DEEPSEEK_SHEET_KEY)
    sheet_ref["sheet"] = sheet
    sheet_ref["open"] = True
    previous = getattr(sheet, "on_dismiss", None)

    def dismissed(e: Any = None) -> None:
        was_open = sheet_ref.get("open")
        sheet_ref["open"] = False
        if callable(previous):
            previous(e)
        if was_open:
            call_handler(check_after_close)
    sheet.on_dismiss = dismissed
    page.show_dialog(sheet)
    call_handler(watch)
    return sheet


#: desktop: the DeepSeek Login windows under way (one at a time)
_desktop_deepseek_running: set = set()


def _show_desktop_deepseek_sign_in(page: Any, run_io: Optional[Callable[..., Any]],
                                   on_signed_in: Optional[Callable[[], Any]],
                                   on_closed: Optional[Callable[[], Any]]) -> Any:
    """The desktop's DeepSeek sign-in: ``authds_auth.login`` opens DeepSeek in a Chrome / Edge window and returns once
    the user signed in (the same login as the PySide app's "DeepSeek Login"). ``on_signed_in`` follows a sign-in,
    ``on_closed`` a window closed or timed out without one. Returns the running task (None when one is open)."""
    from glossarion_mobile.services import desktop_login

    if "authds" in _desktop_deepseek_running:
        return None
    _desktop_deepseek_running.add("authds")

    async def run() -> None:
        try:
            signed = await desktop_login.deepseek_sign_in(run_io)
        finally:
            _desktop_deepseek_running.discard("authds")
        callback = on_signed_in if signed else on_closed
        if callback is not None:
            result = callback()
            if asyncio.iscoroutine(result):
                await result

    return call_handler(run)


class AccountsScreen(Screen):
    title = "Accounts"

    def __init__(
        self,
        match: Any,
        *,
        oauth: OAuthBridge,
        notify: Optional[Callable[..., Any]] = None,
        on_signed_in_changed: Optional[Callable[[bool], Any]] = None,
        page: Any = None,
        config_get: Optional[Callable[[str, Any], Any]] = None,
        config_set: Optional[Callable[[dict], Any]] = None,
        copy_text: Optional[Callable[[str], Any]] = None,
        run_io: Optional[Callable[..., Any]] = None,
        tablet: bool = False,
        on_refreshed: Optional[Callable[[], Any]] = None,
        prefs: Any = None,
    ) -> None:
        super().__init__(match)
        self.prefs = prefs  # U13: the Antigravity PC proxy address (mobile_state.json)
        self.oauth = oauth
        self.on_refreshed = on_refreshed  # the app mirrors oauth.signed_in into AppState.signed_in
        self.notify = notify
        self.on_signed_in_changed = on_signed_in_changed
        self.page = page
        self.config_get = config_get
        self.config_set = config_set
        self.copy_text = copy_text
        self.run_io = run_io
        self.tablet = tablet
        self.providers = [p for p, _label, _reason in PROVIDERS]
        self.slots: dict[str, list] = {p: [0] for p in self.providers}
        self.statuses: dict[str, dict] = {p: {} for p in self.providers}  # provider -> {slot: status}
        self.status: dict = {}  # ChatGPT #0 (U3 API)
        self.cards: dict[str, ft.Control] = {}
        self.slot_columns: dict[str, ft.Column] = {}
        self.slot_rows: dict[tuple, ft.ListTile] = {}
        self.project_picker = GcpProjectPicker(oauth, config_get=self._cfg, config_set=config_set, io=self._io,
                                               slot=self._gemini_slot, push=self._push)
        self.sheet: Any = None
        self._refresh_task: Any = None
        self._unsub: Optional[Callable[[], None]] = None

    # ---- threading ------------------------------------------------------------------------

    async def _io(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self.run_io is not None:
            return await self.run_io(fn, *args)
        return await asyncio.to_thread(fn, *args)

    def _say(self, message: str) -> None:
        if self.notify is not None:
            try:
                self.notify(message)
            except Exception:
                log.info("accounts: %s", message)

    def _cfg(self, key: str, default: Any = None) -> Any:
        if self.config_get is None:
            return default
        try:
            return self.config_get(key, default)
        except Exception:
            return default

    @staticmethod
    def _push(*controls: Any) -> None:
        for control in controls:
            try:
                control.update()
            except Exception:
                pass

    def _page(self) -> Any:
        """The page to open sheets on: the one given, else the mounted body's (U3 construction)."""
        if self.page is not None:
            return self.page
        if self.body is None:
            return None
        try:
            return self.body.page  # raises while the body is not on a page
        except Exception:
            return None

    # ---- body ------------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        controls: list[ft.Control] = [self._provider_card(provider) for provider in self.providers]
        controls.append(self._deepseek_card())
        controls.append(self._google_card())
        controls.append(self._antigravity_card())
        controls.append(self._zai_card())
        controls.append(self._experimental_tile())
        # U12 item 1: routes that cannot work on mobile (Tor, desktop helpers) are not listed at all
        return ft.ListView(controls=controls, expand=True, padding=12, spacing=8)

    # ---- Antigravity through the proxy on the user's PC (antigravity/, U13) --------------------------

    def _antigravity_card(self) -> ft.Control:
        current = remote_routes.saved_url(self.prefs, "antigravity")
        desktop = platform_caps.is_desktop()
        self.antigravity_field = ft.TextField(label="Proxy address" if desktop else "Proxy address on your PC",
                                              value=current, dense=True,
                                              hint_text="http://127.0.0.1:3000" if desktop else "http://192.168.1.10:3000",
                                              expand=True,
                                              keyboard_type=ft.KeyboardType.URL, key="account-antigravity-url")
        self.antigravity_status = ft.Text("Not tested" if current else "Not set up",
                                          theme_style=ft.TextThemeStyle.BODY_SMALL,
                                          color=ft.Colors.ON_SURFACE_VARIANT, key="account-antigravity-status")
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Icon(ft.Icons.COMPUTER),
                        ft.Text("Antigravity (antigravity/)" if desktop else "Antigravity (antigravity/) via your PC",
                                theme_style=ft.TextThemeStyle.TITLE_SMALL, expand=True),
                        ReasonChip(reason=EXPERIMENTAL_CHIP,
                                   detail=ANTIGRAVITY_DESKTOP_ABOUT if desktop else ANTIGRAVITY_ABOUT)], spacing=8),
                ft.Text(ANTIGRAVITY_DESKTOP_STEPS if desktop else ANTIGRAVITY_STEPS,
                        theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
                ft.Row([self.antigravity_field,
                        ft.FilledTonalButton(content="Save & test", key="account-antigravity-test",
                                             on_click=lambda e: call_handler(self.test_antigravity))], spacing=8),
                self.antigravity_status,
            ], spacing=6, tight=True),
            padding=12, border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            key="account-antigravity")

    async def test_antigravity(self) -> bool:
        url = remote_routes.apply_url(self.prefs, "antigravity", self.antigravity_field.value, save=True)
        ok, text = False, "Not set up"
        if url:
            try:
                import antigravity_proxy

                run = self.run_io
                health = await run(antigravity_proxy.check_proxy_health) if run is not None else \
                    await asyncio.to_thread(antigravity_proxy.check_proxy_health)
                ok = bool(health.get("healthy"))
                text = "✓ Connected to the proxy" if ok else f"No answer: {health.get('error') or 'unreachable'}"
            except Exception as exc:
                text = f"No answer: {exc}"
        self.antigravity_status.value = text
        self.antigravity_status.color = ft.Colors.PRIMARY if ok else ft.Colors.ERROR
        try:
            self.antigravity_status.update()
        except Exception:
            pass
        return ok

    # ---- Z.AI (authza/) through the GLM proxy on the user's PC (U13) ----------------------------------

    def _zai_card(self) -> ft.Control:
        current = remote_routes.saved_url(self.prefs, "authza")
        has_key = remote_routes.has_secret(self.prefs, "authza")
        desktop = platform_caps.is_desktop()
        self.zai_url = ft.TextField(label="GLM proxy address" if desktop else "GLM proxy address on your PC",
                                    value=current, dense=True,
                                    hint_text="http://127.0.0.1:18870" if desktop else "http://192.168.1.10:18870",
                                    keyboard_type=ft.KeyboardType.URL,
                                    key="account-zai-url")
        self.zai_key = ft.TextField(label="Proxy API key", password=True, can_reveal_password=True, dense=True,
                                    hint_text="A key is saved" if has_key else
                                    ("proxy_api_key of the proxy" if desktop else "proxy_api_key from the PC"),
                                    key="account-zai-key")
        self.zai_status = ft.Text("Not tested" if current else "Not set up", key="account-zai-status",
                                  theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT)
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Icon(ft.Icons.COMPUTER),
                        ft.Text("Z.AI (authza/)" if desktop else "Z.AI (authza/) via your PC",
                                theme_style=ft.TextThemeStyle.TITLE_SMALL, expand=True),
                        ReasonChip(reason=EXPERIMENTAL_CHIP, detail=ZAI_DESKTOP_ABOUT if desktop else ZAI_ABOUT)],
                       spacing=8),
                ft.Text(ZAI_DESKTOP_STEPS if desktop else ZAI_STEPS, theme_style=ft.TextThemeStyle.BODY_SMALL,
                        color=ft.Colors.ON_SURFACE_VARIANT),
                self.zai_url,
                self.zai_key,
                ft.Row([ft.FilledTonalButton(content="Save & test", key="account-zai-test",
                                             on_click=lambda e: call_handler(self.test_zai))]),
                self.zai_status,
            ], spacing=6, tight=True),
            padding=12, border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            key="account-zai")

    async def test_zai(self) -> bool:
        url = remote_routes.apply_url(self.prefs, "authza", self.zai_url.value, save=True)
        typed = str(self.zai_key.value or "").strip()
        keyed = (remote_routes.apply_secret(self.prefs, "authza", typed, save=True) if typed
                 else remote_routes.apply_secret(self.prefs, "authza"))
        self.zai_key.value = ""
        ok, text = False, "Not set up"
        if url:
            try:
                import glm_proxy

                run = self.run_io
                models = await run(glm_proxy.fetch_available_models) if run is not None else \
                    await asyncio.to_thread(glm_proxy.fetch_available_models)
                ok, text = True, f"✓ Connected · {len(models)} models"
            except Exception as exc:
                text = f"No answer: {exc}" + ("" if keyed else " (no proxy API key saved)")
        self.zai_status.value = text
        self.zai_status.color = ft.Colors.PRIMARY if ok else ft.Colors.ERROR
        for control in (self.zai_status, self.zai_key):
            try:
                control.update()
            except Exception:
                pass
        return ok

    # ---- Google (authgem/: the Gemini app; search/gemini shares it) ------------------------------------

    def _google_card(self) -> ft.Control:
        """Google sign-in for authgem/: Google's own sign-in page in a full-screen in-app page; the Gemini
        app's requests then run on that session (``services.google_signin``)."""
        from glossarion_mobile.services import google_signin

        service = google_signin.current()
        if service is None:
            return unavailable_tile("Gemini subscription (authgem/)", reason="Needs the in-app sign-in",
                                    detail=google_signin.UNAVAILABLE, subtitle="authgem/gemini-4-neon · authgem/auto",
                                    dense=False, key="account-google")
        signed = service.has_session()
        self.google_status = ft.Text("✓ Signed in" if signed else "Not signed in",
                                     theme_style=ft.TextThemeStyle.BODY_SMALL,
                                     color=ft.Colors.PRIMARY if signed else ft.Colors.ON_SURFACE_VARIANT,
                                     key="account-google-status")
        self.google_button = ft.FilledTonalButton(
            content="Cancel sign-in" if getattr(service, "signing_in", False) else "Sign in again" if signed else "Sign in",
            icon=ft.Icons.LOGIN, on_click=lambda e: self._spawn(self.google_sign_in()), key="account-google-signin")
        buttons = [self.google_button]
        if signed:
            buttons.append(ft.TextButton(content="Sign out", on_click=lambda e: self._spawn(self.google_sign_out()),
                                         key="account-google-signout"))
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Icon(ft.Icons.ACCOUNT_CIRCLE_OUTLINED),
                        ft.Text("Gemini subscription (authgem/)", theme_style=ft.TextThemeStyle.TITLE_SMALL,
                                expand=True)],
                       spacing=8),
                ft.Text("Your Google account's Gemini app and its subscription limits, no API key (Vertex below "
                        "is pay as you go). Each request's chat is deleted from your Gemini history afterwards.",
                        theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
                self.google_status,
                ft.Row(buttons, wrap=True, spacing=8),
            ], spacing=6, tight=True),
            padding=12, border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            key="account-google")

    def _set_google_status(self, signed: bool) -> None:
        status = getattr(self, "google_status", None)
        if status is None:
            return
        status.value = "✓ Signed in" if signed else "Not signed in"
        status.color = ft.Colors.PRIMARY if signed else ft.Colors.ON_SURFACE_VARIANT
        try:
            status.update()
        except Exception:
            pass

    def _set_google_button(self, text: str) -> None:
        button = getattr(self, "google_button", None)
        if button is None:
            return
        button.content = text
        try:
            button.update()
        except Exception:
            pass

    async def google_sign_in(self) -> bool:
        from glossarion_mobile.services import google_signin

        service = google_signin.current()
        if service is None:
            return False
        if getattr(service, "signing_in", False):   # chosen again while the sign-in is open: cancel it
            service.cancel()
            return False
        if getattr(service, "desktop", False):
            service.notify = self._say
            self._set_google_button("Cancel sign-in")
        try:
            signed = await service.sign_in()
        except Exception as exc:
            self._say(f"Gemini sign-in: {exc}")
            return False
        finally:
            self._set_google_button("Sign in again" if service.has_session() else "Sign in")
        self._set_google_status(service.has_session())
        if not signed:
            self._say("Gemini sign-in cancelled")
        return signed

    async def google_sign_out(self) -> None:
        from glossarion_mobile.services import google_signin

        service = google_signin.current()
        if service is None:
            return
        try:
            if getattr(service, "desktop", False) and not await service.confirm_sign_out(self._page()):
                return
            await service.sign_out()
        except Exception as exc:
            self._say(f"Gemini sign-out: {exc}")
            return
        self._set_google_status(False)

    # ---- DeepSeek web (authds/, U13 item 4) ----------------------------------------------------------

    def _deepseek_signed(self) -> bool:
        try:
            import authds_auth

            return bool(authds_auth.has_session())
        except Exception:
            return False

    def _deepseek_card(self) -> ft.Control:
        """DeepSeek web sign-in (``authds/``): DeepSeek's own site in a visible in-app browser; the hidden
        pages that translate share its storage (the in-app browser of ``services.webview_bridge``). On a desktop a
        Chrome / Edge window of the PySide app's DeepSeek Login."""
        available, reason = webview_bridge.deepseek_availability()
        signed = self._deepseek_signed()
        self.deepseek_status = ft.Text("✓ Signed in" if signed else "Not signed in",
                                       theme_style=ft.TextThemeStyle.BODY_SMALL,
                                       color=ft.Colors.PRIMARY if signed else ft.Colors.ON_SURFACE_VARIANT,
                                       key="account-authds-status")
        if not available:
            return unavailable_tile("DeepSeek (authds/)", reason=webview_bridge.needs_chip(), detail=reason,
                                    subtitle="authds/flash · authds/pro", dense=False, key="account-authds")
        return ft.Container(
            content=ft.Column([
                ft.Row([ft.Icon(ft.Icons.ACCOUNT_CIRCLE_OUTLINED),
                        ft.Text("DeepSeek (authds/)", theme_style=ft.TextThemeStyle.TITLE_SMALL, expand=True)],
                       spacing=8),  # no longer Experimental (owner-tested)
                self.deepseek_status,
                ft.Row([ft.FilledTonalButton(content="Sign in again" if signed else "Sign in", icon=ft.Icons.LOGIN,
                                             on_click=lambda e: self.open_deepseek_sign_in(), key="account-authds-signin"),
                        ft.TextButton(content="Check sign-in", on_click=lambda e: call_handler(self.check_deepseek),
                                      key="account-authds-check")], wrap=True, spacing=8),
            ], spacing=6, tight=True),
            padding=12, border_radius=tokens.RADII["card"], bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            key="account-authds")

    def open_deepseek_sign_in(self) -> Any:
        """chat.deepseek.com in a visible in-app browser (``show_deepseek_sign_in``)."""
        page = self._page()
        if page is None:
            return None
        return show_deepseek_sign_in(page, run_io=self.run_io, on_signed_in=self.check_deepseek)

    async def _deepseek_session_present(self) -> bool:
        return await deepseek_session_present(self.run_io)

    async def check_deepseek(self) -> bool:
        """Whether the in-app browser holds a DeepSeek session (``authds_auth.driver_session_present``)."""
        present = await self._deepseek_session_present()
        status = getattr(self, "deepseek_status", None)
        if status is not None:
            status.value = "✓ Signed in" if present else "Not signed in"
            status.color = ft.Colors.PRIMARY if present else ft.Colors.ON_SURFACE_VARIANT
            try:
                status.update()
            except Exception:
                pass
        if self.notify is not None and not present:  # signed in shows on the status line (no pop-up)
            self.notify("DeepSeek: no session found. Sign in on the page, then check again")
        return present

    def _experimental_tile(self) -> ft.Control:
        """UI_SPEC §4.13 Experimental: AuthND / Gemini Free. Tappable rows (how it works +
        limitations) while the WebViewBridge is registered; disabled rows with a ReasonChip
        where flet-webview does not run."""
        available, reason = webview_bridge.availability()
        rows: list[ft.Control] = []
        for label, route, about in EXPERIMENTAL_ACCOUNTS:
            if available:
                rows.append(ft.ListTile(
                    key=f"experimental-{route}",
                    title=ft.Text(label),
                    subtitle=reason_subtitle(ReasonChip(reason=EXPERIMENTAL_CHIP, detail=webview_bridge.limitations()),
                                             ft.Text(platform_caps.desktop_words(
                                                         f"{route} · no sign-in · hidden in-app browser"),
                                                     theme_style=ft.TextThemeStyle.BODY_SMALL)),
                    on_click=lambda e, title=label, text=about: self.show_experimental(title, text),
                ))
            else:
                rows.append(unavailable_tile(label, reason=webview_bridge.needs_chip(), detail=reason, subtitle=route,
                                             dense=False, key=f"experimental-{route}"))
        return ft.ExpansionTile(
            title=f"Experimental ({len(EXPERIMENTAL_ACCOUNTS)})",
            expanded=False,
            key="accounts-experimental",
            controls=rows,
        )

    def show_experimental(self, title: str, about: str) -> InfoSheet:
        """How an Experimental route works and its limitations (InfoSheet)."""
        sheet = InfoSheet(title=title, body=platform_caps.desktop_words(f"{about}\n\n{webview_bridge.limitations()}"))
        page = self._page()
        if page is not None:
            sheet.show(page)
        return sheet

    def _provider_card(self, provider: str) -> ft.Control:
        info = PROVIDER_INFO[provider]
        column = ft.Column(spacing=0, tight=True)
        self.slot_columns[provider] = column
        self._render_slots(provider, push=False)
        rows: list[ft.Control] = [
            ft.Row([ft.Icon(icon_data(info.icon), color=ft.Colors.PRIMARY),
                    ft.Text(info.label, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600,
                            expand=True)],
                   vertical_alignment=ft.CrossAxisAlignment.CENTER),
            ft.Text(info.blurb, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
            column,
            ft.TextButton(content="＋ Add account", icon=ft.Icons.PERSON_ADD_ALT, key=f"add-{provider}",
                          on_click=lambda e, p=provider: call_handler(self.add_account, p)),
            ft.Text(info.rotation_note, theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT),
        ]
        if provider == "authcd":
            rows.append(ft.Text("If the browser shows a code instead of returning to the app, use "
                                "“Paste redirect URL / code”.", theme_style=ft.TextThemeStyle.BODY_SMALL,
                                color=ft.Colors.ON_SURFACE_VARIANT))
        if provider == "authgem":
            rows.append(self._project_row())
        card = ft.Container(
            content=ft.Column(rows, spacing=6, tight=True),
            padding=tokens.SPACING["card_padding"],
            border_radius=tokens.RADII["card"],
            bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
            key=f"account-{provider}",
        )
        self.cards[provider] = card
        return card

    def _slot_row(self, provider: str, account_id: int) -> ft.ListTile:
        status = self.statuses.get(provider, {}).get(account_id, {})
        state = self.oauth.state
        busy_here = state.busy and state.provider == provider and int(state.account_id or 0) == account_id
        subtitle = state.label if busy_here else (slot_status_line(status) if status else "Checking…")
        signed = bool(status.get("signed_in"))
        if signed:
            trailing: ft.Control = ft.IconButton(
                icon=ft.Icons.MORE_VERT, tooltip="Account actions", size_constraints=HIT_TARGET,
                on_click=lambda e, p=provider, a=account_id: self.slot_actions(p, a),
            )
        else:
            trailing = ft.FilledTonalButton(content="Sign in", disabled=busy_here,
                                            on_click=lambda e, p=provider, a=account_id: self.open_login(p, a))
        row = ft.ListTile(
            leading=ft.CircleAvatar(content=ft.Text(f"#{account_id}", size=12), radius=16,
                                    bgcolor=ft.Colors.PRIMARY_CONTAINER if signed else ft.Colors.SURFACE_CONTAINER_HIGHEST),
            title=ft.Text(_slot_title(provider, account_id), theme_style=ft.TextThemeStyle.BODY_MEDIUM),
            subtitle=ft.Text(subtitle, theme_style=ft.TextThemeStyle.BODY_SMALL,
                             color=ft.Colors.ON_SURFACE_VARIANT if not status.get("error") else ft.Colors.ERROR),
            trailing=trailing,
            min_height=tokens.SIZES["hit_target"],
            dense=True,
            key=f"slot-{provider}-{account_id}",
        )
        self.slot_rows[(provider, account_id)] = row
        return row

    def _render_slots(self, provider: str, push: bool = True) -> None:
        column = self.slot_columns.get(provider)
        if column is None:
            return
        column.controls = [self._slot_row(provider, account_id) for account_id in self.slots.get(provider, [0])]
        if push:
            self._push(column)

    # ---- Gemini GCP project picker (U9: GcpProjectPicker, shared with the ModelSheet route row) -----------

    @property
    def project_dropdown(self) -> Optional[ft.Dropdown]:
        return self.project_picker.dropdown

    @property
    def project_field(self) -> Optional[ft.TextField]:
        return self.project_picker.field

    @property
    def project_note(self) -> ft.Text:
        return self.project_picker.note

    @property
    def projects(self) -> list:
        return self.project_picker.projects

    def _project_row(self) -> ft.Control:
        return self.project_picker.build()

    def _gemini_slot(self) -> int:
        """Slot the project picker uses: the model's Gemini slot when signed in, else the first signed-in slot."""
        statuses = self.statuses.get("authgem", {})
        route = provider_for_model(str(self._cfg("model", "") or ""))
        if route is not None and route[0] == "authgem" and statuses.get(route[1], {}).get("signed_in"):
            return route[1]
        for account_id in sorted(statuses):
            if statuses[account_id].get("signed_in"):
                return account_id
        return 0

    async def load_projects(self) -> list:
        return await self.project_picker.load_projects()

    async def _on_load_projects(self, e: Any = None) -> None:
        await self.load_projects()

    def apply_project(self, project_id: str) -> Optional[str]:
        return self.project_picker.apply_project(project_id)

    def select_project(self, project_id: str) -> Optional[str]:
        return self.project_picker.select_project(project_id)

    # ---- lifecycle -------------------------------------------------------------------------

    def did_show(self) -> None:
        if self._unsub is None:
            self._unsub = self.oauth.subscribe(self._on_sign_in_state)
        try:
            self._refresh_task = asyncio.ensure_future(self.refresh())
        except RuntimeError:  # no running loop (tests)
            pass

    def dispose(self) -> None:
        if self._unsub is not None:
            self._unsub()
            self._unsub = None

    def _on_sign_in_state(self, state: SignInState) -> None:
        if state.provider in self.slot_columns:
            self._render_slots(state.provider)

    async def refresh(self, provider: Optional[str] = None) -> dict:
        """Re-read the slots and their status (worker thread). Returns ``{provider: [status, ...]}``."""
        out: dict = {}
        for name in ([provider] if provider else self.providers):
            try:
                slots = await self._io(self.oauth.account_slots, name, self.config_get)
                statuses = await self._io(self.oauth.statuses, name, slots)
            except Exception as exc:
                log.warning("reading %s accounts failed: %s", name, exc)
                slots, statuses = [0], [{"signed_in": False, "error": str(exc)}]
            self.slots[name] = list(slots)
            self.statuses[name] = {int(s.get("account_id", slot) or 0): s for slot, s in zip(slots, statuses)}
            out[name] = list(statuses)
            self._render_slots(name)
        chatgpt = self.statuses.get("authgpt", {}).get(0)
        if chatgpt is not None:
            self.status = chatgpt
        if self.on_refreshed is not None:
            try:
                self.on_refreshed()
            except Exception:
                log.debug("on_refreshed failed", exc_info=True)
        return out

    # ---- actions ----------------------------------------------------------------------------

    def open_login(self, provider: str, account_id: int) -> Optional[LoginSheet]:
        current = self.sheet
        if isinstance(current, LoginSheet) and getattr(current.dialog, "open", False):
            return current  # a second tap before the first sheet was drawn (v9.15.7 hotfix 3)
        sheet = LoginSheet(self.oauth, provider=provider, account_id=account_id, copy_text=self.copy_text,
                           on_done=lambda status, p=provider: self._signed_in(p, status))
        self.sheet = sheet
        page = self._page()
        if page is not None:
            sheet.show(page)
        return sheet

    async def add_account(self, provider: str) -> Optional[int]:
        """"＋ Add account": the next free slot (Grok asks its token stores, off the loop), then its LoginSheet."""
        try:
            account_id = await self._io(self.oauth.next_slot, provider, list(self.slots.get(provider) or [0]))
        except Exception as exc:
            self._say(f"Could not allocate another {PROVIDER_INFO[provider].label} account slot: {exc}")
            return None
        self.oauth.add_slot(provider, account_id)
        if account_id not in self.slots.setdefault(provider, [0]):
            self.slots[provider] = sorted(self.slots[provider] + [account_id])
        self._render_slots(provider)
        self.open_login(provider, account_id)
        return account_id

    def slot_actions(self, provider: str, account_id: int) -> ActionSheet:
        label = _slot_title(provider, account_id)
        items = [
            ActionItem("Re-login", lambda: self.open_login(provider, account_id), icon="LOGIN"),
            ActionItem("Log out", lambda: self.confirm_sign_out(provider, account_id), icon="LOGOUT", destructive=True),
        ]
        sheet = ActionSheet(items, title=label, subtitle=slot_status_line(self.statuses.get(provider, {}).get(account_id, {})),
                            tablet=self.tablet)
        self.sheet = sheet
        page = self._page()
        if page is not None:
            sheet.show(page)
        return sheet

    def confirm_sign_out(self, provider: str, account_id: int) -> ConfirmDialog:
        status = self.statuses.get(provider, {}).get(account_id, {})
        who = status.get("email") or status.get("name") or "unknown"
        suffix = f" #{account_id}" if account_id else ""
        dialog = ConfirmDialog(
            title=f"{PROVIDER_INFO[provider].label} Account{suffix}",
            body=f"Currently logged in as: {who}{suffix}\n\nDo you want to log out?",  # desktop question
            confirm_label="Log out",
            cancel_label="No",
            destructive=True,
            on_confirm=lambda: self.sign_out(provider, account_id),
        )
        page = self._page()
        if page is not None:
            dialog.show(page)
        return dialog

    async def sign_out(self, provider: str, account_id: int) -> bool:
        try:
            await self.oauth.sign_out(account_id, provider)
        except Exception as exc:
            self._say(str(exc))
            return False
        self.statuses.setdefault(provider, {})[account_id] = {"provider": provider, "account_id": account_id,
                                                              "signed_in": False}
        if provider == "authgpt" and account_id == 0:
            self.status = self.statuses[provider][account_id]
        self._render_slots(provider)
        if self.on_signed_in_changed is not None:
            self.on_signed_in_changed(False)
        return True

    def _signed_in(self, provider: str, status: dict) -> None:
        account_id = int(status.get("account_id", 0) or 0)
        self.statuses.setdefault(provider, {})[account_id] = status
        if account_id not in self.slots.setdefault(provider, [0]):
            self.slots[provider] = sorted(self.slots[provider] + [account_id])
        if provider == "authgpt" and account_id == 0:
            self.status = status
        self._render_slots(provider)
        if self.on_signed_in_changed is not None:
            self.on_signed_in_changed(True)
        if provider == "authgem" and self.project_dropdown is not None and not self.projects:
            self._spawn(self.load_projects())

    def _spawn(self, coro: Any) -> Any:
        try:
            return asyncio.ensure_future(coro)
        except RuntimeError:
            coro.close()
            return None
