"""About › Updates (``/settings/updates``; UI_SPEC §4.16 "Updates", FEATURE_MAP "Update checker").

**Check now** · **Check on startup** (the shared ``auto_update_check``) · **Skip this version** ·
release notes · Android: **Download and install** (the APK for this device's ABI, the newest
``_hotfixN`` of the release when there is one: downloaded in the app with progress, size and
SHA-256 verified, then handed to Android's installer by ``services.updates.ApkInstaller``; the
first time one tap opens "Install unknown apps" for Glossarion, and coming back installs) with
the browser link kept as a fallback · iOS: download and verify the IPA, then share or save it ·
Flet Mini (Windows / macOS / Linux builds of this app): **Download** the file for this platform (verified),
then **Install and restart** (asks first while a job runs): the app saves its settings and logs, stages the
new version, closes and restarts on it (``services.updates.DesktopInstaller``).
The checks are the desktop's (``services.updates.UpdateService`` over ``update_core``).
Below them, **Packages** (``ui.screens.packages.PackagesSection``): the optional parts of Glossarion to install or
remove (Flet Mini), or the list of what is built in (phones).

``await UpdatesFeature.install(app)`` wires the route into the shell's screen factory, marks
the page implemented on the Settings home and runs the quiet startup check: once per session,
after the backend is warm, only in the app on a phone or tablet or in a built Flet Mini app (never in a
``flet run`` window, under ``flet test`` or a host test, or with ``GLOSSARION_UPDATE_CHECK=0``), never while a
self-test runs, and it only speaks up (a snackbar with "Update" / "View" and the notification "Glossarion update
available" with **Update** / **View**) when a newer release has a file for this device. With "Check on startup"
on, a session that stays open checks again every :data:`RECHECK_INTERVAL` (a computer that runs for days); each
release is announced once per session.

The download (from the snackbar, the notification or the screen) goes on in the background with its progress in
the app and in one quiet notification ("Downloading …"), which then says "Update downloaded" (Flet Mini: with
**Install and restart**; a job that runs opens the screen, which asks first) or "Update failed" with **Retry**.
The notifications are the job notifications' (``services.notifications.JobNotifications``), so the phone app and
the built Flet Mini desktop app (real Windows / macOS / Linux notifications) show the same ones.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import logging
import os
import time
from typing import Any, Callable, Optional

import flet as ft

from glossarion_mobile.ui.theme import toggle

from glossarion_mobile.ui import tokens
from glossarion_mobile.ui.router import RouteMatch
from glossarion_mobile.ui.screens.page_base import PageScreen, section

__all__ = ["RECHECK_INTERVAL", "ROUTE", "STARTUP_DELAY", "UpdatesFeature", "UpdatesScreen", "describe_checked"]

log = logging.getLogger("glossarion.updates")

ROUTE = "settings.updates"
STARTUP_DELAY = 20.0  # seconds after the backend is warm
#: seconds between the checks of a session that stays open (with "Check on startup" on)
RECHECK_INTERVAL = 12 * 3600.0
#: the download notification moves at most this often (seconds), and at every 5 %
PROGRESS_NOTIFY_INTERVAL = 2.0
#: ``GLOSSARION_UPDATE_CHECK=0`` turns the startup check off for automation (CI, UI tests).
DISABLE_ENV = "GLOSSARION_UPDATE_CHECK"


def describe_checked(timestamp: float, now: Optional[float] = None) -> str:
    """"Last checked: …" text for a ``last_update_check_time`` value."""
    try:
        value = float(timestamp or 0)
    except (TypeError, ValueError):
        value = 0.0
    if value <= 0:
        return "Never checked"
    try:
        when = _dt.datetime.fromtimestamp(value)
    except (OverflowError, OSError, ValueError):
        return "Never checked"
    return "Last checked " + when.strftime("%Y-%m-%d %H:%M")


class UpdatesScreen(PageScreen):
    title = "App updates"

    def __init__(self, match: Any, ctx: Any, *, service: Any, open_url: Optional[Callable[[str], Any]] = None,
                 installer: Any = None, files: Any = None, packages: Any = None) -> None:
        super().__init__(match, ctx)
        self.service = service
        #: ``services.packages.PackageService`` behind the Packages card (None: the process's shared one)
        self.package_service = packages
        self.packages: Any = None  # PackagesSection, built with the body
        self.open_url = open_url
        #: ``services.updates.ApkInstaller`` (Android app); None: the APK opens in the browser.
        self.installer = installer
        self.files = files
        self.busy = False
        self._builds = 0
        self._install_builds = 0
        self.install_box: Optional[ft.Column] = None
        self.install_bar: Optional[ft.ProgressBar] = None
        self.install_line: Optional[ft.Text] = None
        self._unsubscribe: Optional[Callable[[], None]] = None
        if installer is not None:
            self._unsubscribe = installer.subscribe(self._on_installer)
        self.result: Any = getattr(service, "last", None)

    # ---- layout --------------------------------------------------------------------------

    def build_body(self) -> ft.Control:
        service = self.service
        self.status_text = ft.Text(self._status_line(), theme_style=ft.TextThemeStyle.BODY_MEDIUM,
                                   key="updates-status")
        self.checked_text = ft.Text(describe_checked(service.last_checked()), theme_style=ft.TextThemeStyle.BODY_SMALL,
                                    color=ft.Colors.ON_SURFACE_VARIANT, key="updates-checked")
        self.ring = ft.ProgressRing(width=20, height=20, stroke_width=2, visible=False, key="updates-ring")
        self.check_button = ft.FilledButton(content="Check for updates", icon=ft.Icons.REFRESH, on_click=self._on_check,
                                            key="updates-check", tooltip="Check GitHub for a newer release")
        self.startup_switch = toggle(label="Check on startup", value=service.startup_enabled(),
                                        on_change=self._on_startup, key="updates-startup")
        self.release_holder = ft.Container(key="updates-release")
        self._render(self.result)
        from glossarion_mobile.ui.screens.packages import PackagesSection

        if self.packages is not None:
            self.packages.dispose()
        self.packages = PackagesSection(self, self.package_service)
        return self.scaffold([
            section("Glossarion " + str(service.current_version or "?"), [
                self.status_text,
                self.checked_text,
                ft.Row([self.check_button, self.ring], spacing=tokens.SPACING["md"],
                       vertical_alignment=ft.CrossAxisAlignment.CENTER),
                self.startup_switch,
            ], key="updates-version"),
            self.release_holder,
            ft.Text(self._note(), theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT,
                    key="updates-note"),
            self.packages.control,
        ])

    def did_show(self) -> None:
        super().did_show()
        if self.packages is not None and self.packages.statuses is None:
            self.packages.did_show()

    def _note(self) -> str:
        platform = str(getattr(self.service, "platform", "") or "")
        if platform == "ios":
            return "Download the verified IPA here, then share it to your sideloading app or save it to Files."
        if platform in ("windows", "macos", "linux"):
            if self.installer is not None:
                return ("Glossarion downloads the update for this computer, checks its size and SHA-256, then "
                        "closes, replaces the app and starts the new version. A running translation stops and "
                        "can be resumed.")
            return "Flet Mini builds are attached to the GitHub releases; the release page has every file."
        if platform == "android":
            return ("Glossarion downloads the update and opens Android's installer. Android always asks you to "
                    "confirm an app update (only the Play Store or a managed phone can update silently), and the "
                    "first time it asks you to allow installs from Glossarion. Installing restarts the app: "
                    "a running translation stops and can be resumed.")
        return "Mobile builds are attached to some GitHub releases only; the release page has every file."

    def _status_line(self) -> str:
        result = self.result
        if self.busy:
            return "Checking GitHub releases…"
        if result is None:
            return "Check GitHub for a newer Glossarion release."
        return result.message or "Checked."

    def _render(self, result: Any) -> None:
        """Replace the release card (a new subtree per render: Flet freezes re-keyed controls)."""
        self._builds += 1
        n = self._builds
        self.install_box = None
        if result is None or not getattr(result, "has_release", False):
            self.release_holder.content = None
            return
        downloads = result.downloads
        rows: list[ft.Control] = []
        subtitle = f"Released {result.published}" if result.published else None
        if downloads is not None and downloads.platform == "android":
            rows += self._android_rows(downloads)
        elif downloads is not None and downloads.platform == "ios":
            rows += self._ios_rows(downloads)
        elif downloads is not None and downloads.platform in ("windows", "macos", "linux"):
            rows += self._desktop_rows(downloads)
        if downloads is None or not downloads.available:
            rows.append(ft.Text("This release has no file for this device.", theme_style=ft.TextThemeStyle.BODY_SMALL,
                                color=ft.Colors.ON_SURFACE_VARIANT))
        rows.append(self._link_tile("Release page", result.html_url, ft.Icons.OPEN_IN_NEW, f"updates-page-{n}"))
        if result.status == "update":
            rows.append(ft.TextButton(content="Skip this version", icon=ft.Icons.SKIP_NEXT, on_click=self._on_skip,
                                      key=f"updates-skip-{n}"))
        if result.notes:
            rows.append(ft.ExpansionTile(
                title="Release notes", expanded=True, key=f"updates-notes-{n}",
                controls=[ft.Markdown(result.notes[:60000], selectable=True,
                                      extension_set=ft.MarkdownExtensionSet.GITHUB_WEB,
                                      on_tap_link=lambda e: self._open_web(getattr(e, "data", "") or ""))],
            ))
        self.release_holder.content = section(f"Glossarion {result.tag}", rows, subtitle=subtitle,
                                              key=f"updates-card-{n}")

    def _android_rows(self, downloads: Any) -> list:
        rows: list[ft.Control] = []
        apk = downloads.apk
        offer = self._download_offer()
        installed = getattr(self.result, "installed", "") if self.result is not None else ""
        if installed:
            rows.append(ft.Text(f"Installed: {installed}", theme_style=ft.TextThemeStyle.BODY_SMALL,
                                color=ft.Colors.ON_SURFACE_VARIANT, key=f"updates-installed-{self._builds}"))
        if apk is not None:
            if offer is not None and self.installer is not None:
                self.install_box = ft.Column(spacing=tokens.SPACING["sm"], key=f"updates-install-{self._builds}")
                self._fill_install_box(offer)
                rows.append(self.install_box)
            else:
                self.install_box = None
            if self.installer is None:
                label = f"Download APK ({apk.abi}, {apk.size_mb:.0f} MB)"
                rows.append(ft.FilledButton(content=label, icon=ft.Icons.DOWNLOAD,
                                            on_click=lambda e, url=apk.url: self._open(url),
                                            key=f"updates-apk-{self._builds}"))
            if apk.debug_signed:
                rows.append(ft.Text("Debug-signed build: it updates only a debug-signed install.",
                                    theme_style=ft.TextThemeStyle.BODY_SMALL, color=ft.Colors.ON_SURFACE_VARIANT))
        if self.installer is None:
            for index, other in enumerate(downloads.other_apks):
                rows.append(self._link_tile(f"{other.name} ({other.size_mb:.0f} MB)", other.url, ft.Icons.ANDROID,
                                            f"updates-apk-other-{self._builds}-{index}"))
        if apk is not None or downloads.other_apks:
            rows.append(ft.Text("Android installs an update only when it is signed with the same key as the "
                                "installed app.", theme_style=ft.TextThemeStyle.BODY_SMALL,
                                color=ft.Colors.ON_SURFACE_VARIANT))
        return rows

    def _ios_rows(self, downloads: Any) -> list:
        rows: list[ft.Control] = []
        offer = self._download_offer()
        if offer is not None and self.installer is not None:
            self.install_box = ft.Column(spacing=tokens.SPACING["sm"], key=f"updates-install-{self._builds}")
            self._fill_install_box(offer)
            rows.append(self.install_box)
        if self.installer is None and downloads.ipa is not None:
            rows.append(self._link_tile(f"Unsigned IPA ({downloads.ipa.size_mb:.0f} MB)", downloads.ipa.url,
                                        ft.Icons.DOWNLOAD, f"updates-ipa-{self._builds}"))
        if self.installer is None and downloads.ipa_signed is not None:
            rows.append(self._link_tile(f"Signed IPA ({downloads.ipa_signed.size_mb:.0f} MB)", downloads.ipa_signed.url,
                                        ft.Icons.DOWNLOAD, f"updates-ipa-signed-{self._builds}"))
        return rows

    def _desktop_rows(self, downloads: Any) -> list:
        """Flet Mini: the in-app install when this is the built app, else the file's browser link."""
        rows: list[ft.Control] = []
        offer = self._download_offer()
        if offer is not None and self.installer is not None:
            self.install_box = ft.Column(spacing=tokens.SPACING["sm"], key=f"updates-install-{self._builds}")
            self._fill_install_box(offer)
            rows.append(self.install_box)
        elif downloads.desktop is not None:
            rows.append(self._link_tile(f"{downloads.desktop.name} ({downloads.desktop.size_mb:.0f} MB)",
                                        downloads.desktop.url, ft.Icons.DOWNLOAD, f"updates-desktop-{self._builds}"))
        return rows

    # ---- Android in-app install (services.updates.ApkInstaller) ------------------------------------

    def _download_offer(self) -> Any:
        return getattr(self.result, "download_asset", getattr(self.result, "install_asset", None))

    def _is_ios(self) -> bool:
        return getattr(self.service, "platform", None) == "ios"

    def _is_desktop(self) -> bool:
        return getattr(self.service, "platform", None) in ("windows", "macos", "linux")

    def _fill_install_box(self, asset: Any) -> None:
        """The install step for ``asset`` from the installer's state (new keys per fill)."""
        box, installer = self.install_box, self.installer
        if box is None or installer is None:
            return
        self._install_builds += 1
        n = f"{self._builds}-{self._install_builds}"
        mine = installer.asset is not None and installer.asset.name == asset.name
        state = installer.state if mine else "idle"
        what = f"hotfix {asset.hotfix}" if asset.hotfix else "update"
        controls: list[ft.Control] = []
        self.install_bar = self.install_line = None
        if state == "downloading":
            pct = installer.percent
            self.install_bar = ft.ProgressBar(value=pct / 100.0 if pct else None, key=f"updates-install-bar-{n}")
            self.install_line = ft.Text(self._progress_text(), theme_style=ft.TextThemeStyle.BODY_SMALL,
                                        key=f"updates-install-line-{n}")
            controls += [self.install_bar, self.install_line,
                         ft.TextButton(content="Cancel download", icon=ft.Icons.CLOSE,
                                       on_click=self._on_cancel_download, key=f"updates-install-cancel-{n}")]
        elif state == "permission":
            controls += [
                ft.Text("Downloaded and verified. Android needs your OK once: turn on \"Allow from this source\" "
                        "for Glossarion, then come back and the installer opens.",
                        theme_style=ft.TextThemeStyle.BODY_SMALL, key=f"updates-install-perm-text-{n}"),
                ft.FilledButton(content="Allow installs from Glossarion", icon=ft.Icons.SECURITY,
                                on_click=self._on_allow, key=f"updates-install-allow-{n}"),
                ft.TextButton(content="Install", icon=ft.Icons.INSTALL_MOBILE, on_click=self._on_install,
                              key=f"updates-install-retry-{n}"),
            ]
        elif state == "ready" and self._is_ios():
            controls += [
                ft.Text("Downloaded and verified", key=f"updates-install-ready-text-{n}"),
                ft.FilledButton(content="Share IPA", icon=ft.Icons.IOS_SHARE, disabled=self.files is None,
                                on_click=lambda e: self.spawn(self._export_ipa(share=True)), key=f"updates-ipa-share-{n}"),
                ft.TextButton(content="Save to Files", icon=ft.Icons.FOLDER_OPEN,
                              on_click=lambda e: self.spawn(self._export_ipa(share=False)), key=f"updates-ipa-save-{n}"),
            ]
        elif state in ("ready", "installing") and self._is_desktop():
            text = ("Glossarion closes now and starts the new version in a moment."
                    if state == "installing" else "Downloaded and verified.")
            controls += [
                ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL, key=f"updates-install-ready-text-{n}"),
                ft.FilledButton(content="Install and restart", icon=ft.Icons.RESTART_ALT, on_click=self._on_install,
                                disabled=state == "installing", key=f"updates-install-go-{n}"),
            ]
        elif state in ("ready", "installing"):
            text = ("Android's installer is open: tap Update there. Glossarion restarts when it is done."
                    if state == "installing" else "Downloaded and verified.")
            controls += [
                ft.Text(text, theme_style=ft.TextThemeStyle.BODY_SMALL, key=f"updates-install-ready-text-{n}"),
                ft.FilledButton(content="Install again" if state == "installing" else f"Install {what}",
                                icon=ft.Icons.INSTALL_MOBILE, on_click=self._on_install,
                                key=f"updates-install-go-{n}"),
            ]
        else:
            if state == "error" and installer.error:
                controls.append(ft.Text(installer.error, color=ft.Colors.ERROR, theme_style=ft.TextThemeStyle.BODY_SMALL,
                                        key=f"updates-install-error-{n}"))
            action = "Download update" if self._is_ios() else f"Download and install {what}"
            controls.append(ft.FilledButton(
                content=f"{action} ({asset.size_mb:.0f} MB)", icon=ft.Icons.SYSTEM_UPDATE,
                on_click=lambda e, a=asset: self._on_download(a), key=f"updates-install-start-{n}"))
        box.controls = controls

    async def _export_ipa(self, *, share: bool) -> None:
        path = self.installer.path
        if not path or not os.path.isfile(path):
            self.say("The downloaded IPA is gone. Download it again.")
            self.installer.path = None
            self.installer._set("idle")
            return
        if share:
            if self.files is not None and not await self.files.share([path], title="Glossarion update"):
                self.say("Could not share the IPA")
            return
        from glossarion_mobile.services.cloud_sync import NativeDocs

        result = await NativeDocs(self.installer.native, platform="ios").pick_save_location(
            os.path.basename(path), "application/octet-stream", path)
        if result is not None and not result.get("ok"):  # the Files picker itself shows a save (no pop-up)
            self.say(result.get("message") or "Could not save the IPA")

    def _progress_text(self) -> str:
        installer = self.installer
        if installer is None:
            return ""
        return f"Downloading… {installer.done_mb:.0f} of {installer.total_mb:.0f} MB ({installer.percent}%)"

    def _on_installer(self, progress_only: bool) -> None:
        """Installer listener (event loop): progress ticks move the bar, state changes refill the step."""
        offer = self._download_offer()
        if self.install_box is None or offer is None:
            return
        if progress_only and self.install_bar is not None and self.install_line is not None:
            pct = self.installer.percent
            self.install_bar.value = pct / 100.0 if pct else None
            self.install_line.value = self._progress_text()
            self.push(self.install_bar, self.install_line)
            return
        self._fill_install_box(offer)
        self.push(self.install_box)

    def _on_download(self, asset: Any) -> Any:
        return self.spawn(self.download_and_install(asset))

    async def download_and_install(self, asset: Any) -> Optional[str]:
        if self.installer is None:
            return None
        outcome = await self.installer.download(asset)
        if outcome == "error" and self.installer.error:
            self.say(self.installer.error)
        return outcome

    def _on_cancel_download(self, e: Any = None) -> None:
        if self.installer is not None:
            self.installer.cancel()

    def _on_install(self, e: Any = None) -> Any:
        return self.spawn(self.install()) if self.installer is not None else None

    async def install(self) -> Optional[str]:
        if self._is_desktop() and not await self.confirm_desktop_install():
            return "cancelled"
        outcome = await self.installer.install()
        if outcome == "permission":
            await self.installer.allow_installs()  # one tap: straight to the switch
        elif outcome in ("error", "missing") and self.installer.error:
            self.say(self.installer.error)
        return outcome

    async def confirm_desktop_install(self) -> bool:
        """Flet Mini: installing closes the app, so ask first while a job runs (True: go ahead)."""
        needs = getattr(self.installer, "needs_confirmation", None)
        if not callable(needs) or not needs():
            return True
        if self.page is None:
            return False
        from glossarion_mobile.ui.tools.common import ChoiceDialog

        dialog = ChoiceDialog("Install the update now?",
                              "A job is running. Glossarion closes to install the update, which stops the job; "
                              "you can resume it after the restart.",
                              [("cancel", "Cancel", "text"), ("install", "Install and restart", "filled")],
                              key="updates-install-confirm")
        dialog.show(self.page)
        return await dialog.wait() == "install"

    def _on_allow(self, e: Any = None) -> Any:
        return self.spawn(self.installer.allow_installs()) if self.installer is not None else None

    def app_resumed(self) -> None:
        """Back from Android's "Install unknown apps" page: install when it is allowed now."""
        if self.installer is not None and self.installer.state == "permission":
            self.spawn(self.installer.resumed())

    def dispose(self) -> None:
        if self._unsubscribe is not None:
            self._unsubscribe()
            self._unsubscribe = None
        if self.packages is not None:
            self.packages.dispose()

    def _link_tile(self, title: str, url: str, icon: Any, key: str) -> ft.Control:
        return ft.ListTile(leading=ft.Icon(icon), title=ft.Text(title), dense=True,
                           on_click=lambda e, u=url: self._open(u), key=key)

    # ---- actions ---------------------------------------------------------------------------

    def _open(self, url: str) -> None:
        if not url:
            return
        if self.open_url is not None:
            try:
                result = self.open_url(url)
                if asyncio.iscoroutine(result):
                    self.spawn(result)
            except Exception as exc:
                log.warning("opening %s failed: %s", url, exc)
                self.say(f"Could not open the link: {exc}")

    def _open_web(self, url: str) -> None:
        """A link in the release notes: web pages only (no intent:, file: or app schemes)."""
        if str(url).lower().startswith("https://"):
            self._open(url)

    def _on_check(self, e: Any = None) -> Any:
        return self.spawn(self.check_now())

    async def check_now(self) -> Any:
        if self.busy:
            return self.result
        self.busy = True
        self._set_busy(True)
        try:
            result = await self.io(lambda: self.service.check(manual=True))
        except Exception as exc:  # pragma: no cover - service.check catches its own errors
            log.exception("update check failed")
            result = None
            self.say(f"Update check failed: {exc}")
        finally:
            self.busy = False
        if result is not None:
            self.result = result
        self._set_busy(False)
        self._render(self.result)
        self.checked_text.value = describe_checked(self.service.last_checked())
        self.push(self.release_holder, self.checked_text)
        if self.installer is not None and result is not None and result.status != "error":
            # a verified APK from a visit before is offered as "Install"; any other download is removed
            self.spawn(self.installer.adopt(self._download_offer()))
        return self.result

    def _set_busy(self, busy: bool) -> None:
        self.ring.visible = busy
        self.check_button.disabled = busy
        self.status_text.value = self._status_line()
        self.push(self.ring, self.check_button, self.status_text)

    def _on_startup(self, e: Any = None) -> None:
        value = bool(getattr(getattr(e, "control", None), "value", self.startup_switch.value))
        self.service.set_startup(value)

    def _on_skip(self, e: Any = None) -> Any:
        return self.spawn(self.skip())

    async def skip(self) -> Optional[str]:
        tag = await self.io(self.service.skip)
        if tag:
            if self.result is not None:
                self.result.status = "skipped"
                self.result.message = f"{tag} is skipped. Check now to see it anyway."
            self.status_text.value = self._status_line()
            self._render(self.result)
            self.push(self.status_text, self.release_holder)
        return tag


class UpdatesFeature:
    """Installs About › Updates into the app (see the module docstring)."""

    def __init__(self, app: Any, *, service: Any = None, startup_delay: float = STARTUP_DELAY,
                 installer: Any = None, recheck_interval: float = RECHECK_INTERVAL,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.app = app
        self._service = service
        self._installer = installer
        self.startup_delay = startup_delay
        self.recheck_interval = recheck_interval
        self.clock = clock
        self._fallback_factory: Optional[Callable[[RouteMatch], Any]] = None
        self._unsubs: list = []
        self.startup_task: Any = None
        self.recheck_task: Any = None
        self.startup_result: Any = None
        self.screens_built: list = []
        #: releases announced in this session (snackbar + notification once per tag)
        self.announced: set = set()
        self._watched: Any = None  # the installer whose changes post the download notification
        self._notified_state = ""
        self._notified_percent = -1
        self._notified_at = -1e9

    @classmethod
    async def install(cls, app: Any, **kwargs: Any) -> "UpdatesFeature":
        feature = cls(app, **kwargs)
        feature.attach()
        return feature

    def attach(self) -> None:
        app = self.app
        app.updates_feature = self
        shell = getattr(app, "shell", None)
        if shell is not None and self._fallback_factory is None:
            self._fallback_factory = shell.screen_factory
            shell.screen_factory = self.screen_factory
        backend = getattr(getattr(app, "state", None), "backend", None)
        if backend is not None and not self._unsubs and hasattr(backend, "subscribe"):
            self._unsubs.append(backend.subscribe(self._on_backend))
            self._on_backend(getattr(backend, "value", None))

    # ---- service ----------------------------------------------------------------------------

    @property
    def service(self) -> Any:
        if self._service is None:
            from glossarion_mobile.services.updates import UpdateService

            data = getattr(getattr(self.app, "paths", None), "data", None)
            record_dir = str(data) if data is not None and self._desktop_build() else None
            self._service = UpdateService(getattr(self.app, "config_store", None), self._current_version(),
                                          platform=self._platform(), installed_record_dir=record_dir)
        return self._service

    @property
    def installer(self) -> Any:
        """The in-app APK install (Android app only: the extension opens the system installer); None
        elsewhere, where the screen keeps the browser link."""
        platform = self._platform()
        if self._installer is None and platform in ("windows", "macos", "linux") and self._desktop_build():
            from glossarion_mobile.services.updates import DesktopInstaller, desktop_app_root

            root = desktop_app_root(platform)
            paths = getattr(self.app, "paths", None)
            cache = getattr(paths, "cache", None)
            if root is not None and cache is not None:
                data = getattr(paths, "data", None)
                self._installer = DesktopInstaller(self.service, platform, folder=os.path.join(str(cache), "updates"),
                                                   app_root=root, run_io=self._run_io, jobs_busy=self._jobs_busy,
                                                   before_exit=self._save_before_exit,
                                                   record_dir=str(data) if data is not None else None)
        if self._installer is None and platform in ("android", "ios"):
            native = getattr(self.app, "native", None)
            if native is not None and not getattr(native, "is_stub", True):
                from glossarion_mobile.services.updates import ApkInstaller, IpaDownloader

                downloader = IpaDownloader if platform == "ios" else ApkInstaller
                self._installer = downloader(self.service, native, run_io=self._run_io)
        self._watch(self._installer)
        return self._installer

    async def _run_io(self, fn: Callable[..., Any], *args: Any) -> Any:
        dispatcher = getattr(self.app, "dispatcher", None)
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            return await dispatcher.run_in_thread(lambda: fn(*args), name="gl-updates")
        return await asyncio.to_thread(fn, *args)

    def _current_version(self) -> str:
        app = self.app
        version = getattr(getattr(app, "boot", None), "version", None) or {}
        if not version.get("version"):
            try:
                from glossarion_mobile import runtime_bootstrap as rb

                version = rb.app_version(getattr(getattr(app, "paths", None), "backend_dir", None))
            except Exception:
                version = {}
        return str(version.get("version") or "0.0.0")

    def _platform(self) -> str:
        page = getattr(self.app, "page", None)
        platform = getattr(getattr(page, "platform", None), "value", None)
        return str(platform or "desktop")

    def _jobs_busy(self) -> bool:
        """A job of any instance runs (Flet Mini asks before an update restart stops it)."""
        jobs = getattr(self.app, "job_service", None) or getattr(self.app, "jobs", None)
        return bool(jobs is not None and getattr(jobs, "any_busy", False))

    def _save_before_exit(self) -> None:
        """Flet Mini, right before the update restart ends the process (``os._exit`` skips the debounced
        saves): write the settings, preferences, window size and logs now."""
        app = self.app
        for name in ("config_store", "prefs"):
            store = getattr(app, name, None)
            flush = getattr(store, "flush", None)
            if callable(flush):
                try:
                    flush()
                except Exception:
                    log.exception("saving %s before the update restart failed", name)
        remember = getattr(app, "_remember_window", None)
        if callable(remember):
            try:
                remember(True)
            except Exception:
                log.debug("window size not saved", exc_info=True)
        from glossarion_mobile import runtime_bootstrap as rb

        rb.flush_logs()

    def _desktop_build(self) -> bool:
        """A built Flet Mini app (``flet build windows|macos|linux``: its client sets ``FLET_PLATFORM``), not a
        ``flet run`` window or a host test."""
        from glossarion_mobile.desktop_window import is_desktop_build

        page = getattr(self.app, "page", None)
        return page is not None and not getattr(page, "test", False) and is_desktop_build(page)

    def _ctx(self) -> Any:
        app = self.app
        pages = getattr(app, "pages_feature", None)
        ctx = getattr(pages, "ctx", None) if pages is not None else None
        if ctx is None:
            env = getattr(getattr(app, "chat_feature", None), "env", None)
            ctx = env if env is not None else getattr(getattr(app, "settings", None), "ctx", None)
        return ctx

    def open_url(self, url: str) -> Any:
        """External application: the browser downloads an APK or IPA, or shows the release page."""
        launcher = getattr(self.app, "url_launcher", None)
        if launcher is None:
            return None
        mode = ft.LaunchMode.EXTERNAL_APPLICATION if getattr(self.app, "is_mobile", False) else ft.LaunchMode.PLATFORM_DEFAULT
        return launcher.launch_url(url, mode=mode)

    # ---- routing ---------------------------------------------------------------------------

    def screen_factory(self, match: RouteMatch) -> Any:
        if match.name == ROUTE or (match.name == "settings.section" and match.params.get("section") == "other.context"):
            screen = UpdatesScreen(match, self._ctx(), service=self.service, open_url=self.open_url,
                                   installer=self.installer, files=getattr(self.app, "files", None))
            self.screens_built.append(match.name)
            return screen
        if self._fallback_factory is None:
            raise LookupError(f"no screen for {match.name}")
        screen = self._fallback_factory(match)
        implemented = getattr(screen, "implemented", None)
        if match.name == "settings" and isinstance(implemented, frozenset):
            screen.implemented = implemented | {ROUTE}
        return screen

    # ---- startup check ----------------------------------------------------------------------

    def _on_backend(self, result: Any) -> None:
        if not result or not result.get("ok") or self.startup_task is not None:
            return
        selftest = self._update_selftest() if self._desktop_build() else None
        if selftest is not None:
            self.startup_task = self._spawn(selftest)
            return
        if not self._startup_allowed():
            self.startup_task = False
            return
        self.startup_task = self._spawn(self.startup_check())

    def _startup_allowed(self) -> bool:
        app = self.app
        if os.environ.get(DISABLE_ENV, "").strip() == "0":
            return False
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return False  # host tests never reach GitHub
        if getattr(getattr(app, "page", None), "test", False):
            return False  # `flet test`
        if self._desktop_build():
            return True  # Flet Mini: the built desktop app offers its own release file
        if not getattr(app, "is_mobile", False):
            return False  # desktop dev window: no mobile files to offer
        if str(getattr(getattr(app, "paths", None), "platform", "") or "") not in ("android", "ios"):
            return False  # a phone-sized session on a desktop Python (host tests, `flet run`)
        if getattr(getattr(app, "page", None), "test", False):
            return False  # `flet test`
        return True

    # ---- CI update end-to-end test (built Flet Mini app only) ---------------------------------------

    def _update_selftest(self) -> Any:
        """The CI update test (``update_core`` SELFTEST_ENV with its loopback / local feed; driven by
        src/mobile/ci/updater_e2e.py) in a built Flet Mini app, once the backend is warm: the coroutine of the
        restarted app (the relaunch record the installing app left in the data folder: write the marker, exit) or
        of the installing app (:meth:`update_selftest`); None normally."""
        from glossarion_mobile.services.updates import _core

        core = _core()
        data = getattr(getattr(self.app, "paths", None), "data", None)
        record = core.take_relaunch_record(str(data)) if data is not None else None
        if record is not None:
            return self._selftest_relaunched(str(record["marker"]), record)
        marker = core.selftest_marker_path()
        if marker is None or not core.selftest_requested():
            return None
        if os.environ.get(core.SELFTEST_PHASE_ENV) == "relaunched":
            return self._selftest_relaunched(marker, None)  # restarted without the record: the marker says so
        return self.update_selftest(marker)

    async def _selftest_relaunched(self, marker: str, record: Optional[dict]) -> None:
        from glossarion_mobile.services.updates import _core, running_executable

        _core().write_selftest_marker(marker, record, self._current_version(), executable=running_executable(),
                                      platform=self._platform())
        self._selftest_exit(0)

    async def update_selftest(self, marker: str) -> None:
        """The installing app: check (``manual``), the Flet Mini file for this platform, the verified download,
        then the real "Install and restart" (:class:`DesktopInstaller`), without a prompt. Each step goes to
        ``<marker>.first.json``; a failed step ends the app with exit code 1."""
        from glossarion_mobile.services.updates import _core, running_executable

        core = _core()
        record_path = None
        try:
            service = self.service
            core.selftest_progress(marker, "start", version=service.current_version,
                                   real_version=self._current_version(), platform=self._platform(),
                                   executable=running_executable())
            result = await self._run_io(lambda: service.check(manual=True))
            asset = getattr(result, "install_asset", None)
            if asset is None:
                raise RuntimeError(f"no Flet Mini file to install ({result.status}: {result.message})")
            installer = self.installer
            if installer is None or not hasattr(installer, "app_root"):
                raise RuntimeError("this is not an installed Flet Mini app (no app folder found)")
            core.selftest_progress(marker, "picked", asset=asset.name, tag=result.tag, app_root=installer.app_root)
            state = await installer.download(asset)
            if state != "ready":
                raise RuntimeError(f"download ended {state}: {installer.error}")
            core.selftest_progress(marker, "downloaded", path=installer.path)
            os.environ[core.SELFTEST_PHASE_ENV] = "relaunched"  # an app restarted with this environment never installs
            data = getattr(getattr(self.app, "paths", None), "data", None)
            record_path = core.write_relaunch_record(str(data), marker, service.current_version, asset.name, result.tag)
            installer.handoff_log = marker + ".handoff.log"  # the driver prints it when no restart follows
            core.selftest_progress(marker, "install", handoff_log=installer.handoff_log)
            state = await installer.install()  # stages, starts the hand-off and exits the app shortly after
            if state != "installer":
                raise RuntimeError(f"install ended {state}: {installer.error}")
        except Exception as exc:
            if record_path:
                try:
                    os.remove(record_path)
                except OSError:
                    pass
            core.selftest_progress(marker, "failed", error=f"{type(exc).__name__}: {exc}")
            log.error("update self-test failed: %s", exc)
            self._selftest_exit(1)

    def _selftest_exit(self, code: int) -> None:
        try:
            self._save_before_exit()
        except Exception:
            log.debug("flush before the self-test exit failed", exc_info=True)
        os._exit(code)

    def _spawn(self, coro: Any) -> Any:
        dispatcher = getattr(self.app, "dispatcher", None)
        if dispatcher is not None and getattr(dispatcher, "bound", False):
            return dispatcher.spawn(coro)
        try:
            return asyncio.ensure_future(coro)
        except RuntimeError:
            coro.close()
            return None

    async def startup_check(self) -> Any:
        await asyncio.sleep(self.startup_delay)
        result = await self._quiet_check()
        if self.recheck_task is None and self.recheck_interval and self.recheck_interval > 0:
            self.recheck_task = self._spawn(self._recheck_loop())
        return result

    async def _recheck_loop(self) -> None:
        """A session that stays open checks again every ``recheck_interval`` (the same "Check on startup"
        setting; a newer release is announced once)."""
        try:
            while True:
                await asyncio.sleep(self.recheck_interval)
                await self._quiet_check()
        except asyncio.CancelledError:
            pass

    async def _quiet_check(self) -> Any:
        """One automatic check (``manual=False``: the 30-minute cache and the skipped versions count): adopt a
        verified download from before, announce a newer release. None when it did not run."""
        state = getattr(self.app, "state", None)
        running = getattr(getattr(state, "selftest_running", None), "value", False)
        try:
            enabled = self.service.startup_enabled()
        except Exception:
            enabled = False
        if running or not enabled:
            return None
        dispatcher = getattr(self.app, "dispatcher", None)
        try:
            if dispatcher is not None and getattr(dispatcher, "bound", False):
                result = await dispatcher.run_in_thread(lambda: self.service.check(manual=False), name="gl-updates")
            else:
                result = await asyncio.to_thread(self.service.check, manual=False)
        except Exception as exc:
            log.info("startup update check failed: %s", exc)
            return None
        self.startup_result = result
        installer = self.installer
        asset = getattr(result, "download_asset", getattr(result, "install_asset", None))
        if installer is not None and getattr(result, "status", "") in ("update", "hotfix", "current", "skipped"):
            try:
                await installer.adopt(asset)
            except Exception:
                log.exception("checking downloaded updates failed")
        downloads = getattr(result, "downloads", None)
        if getattr(result, "status", "") in ("update", "hotfix") and downloads is not None and downloads.available:
            await self._announce(result, installer, asset)
        return result

    async def _announce(self, result: Any, installer: Any, asset: Any) -> None:
        """A newer release for this device: the snackbar and the notification, once per release and session."""
        key = str(getattr(result, "tag", "") or "") + "|" + str(getattr(asset, "name", "") or "")
        if key in self.announced:
            return
        self.announced.add(key)
        can_download = installer is not None and asset is not None
        notify = getattr(self.app, "notify", None)
        if callable(notify):
            if can_download:
                notify(result.message, "Update", lambda e=None: self._start_update(installer, asset))
            else:
                notify(result.message, "View", lambda e=None: self._view())
        if getattr(installer, "state", "idle") in ("ready", "permission", "installing"):
            return  # the download notification already says it is downloaded
        notifications = self._notifications()
        if notifications is not None:
            try:
                await notifications.update_available(str(getattr(result, "message", "") or ""),
                                                     can_download=can_download)
            except Exception:
                log.debug("the update notification failed", exc_info=True)

    def _start_update(self, installer: Any, asset: Any) -> Any:
        self._view()
        return self._spawn(installer.download(asset))

    # ---- notifications ---------------------------------------------------------------------

    def _notifications(self) -> Any:
        """The app's ``JobNotifications`` (the jobs feature owns it), None before it is installed."""
        return getattr(getattr(self.app, "jobs", None), "notifications", None)

    def on_notification_action(self, action: str) -> Any:
        """**Update** / **Retry** (download) and **Install and restart** from the update notifications
        (``JobsFeature._on_notification``): the Updates screen opens either way."""
        from glossarion_mobile.services.notifications import ACTION_INSTALL

        installer = self.installer
        self._view()
        if installer is None:
            return None
        if action == ACTION_INSTALL:
            confirm = getattr(installer, "needs_confirmation", None)
            if getattr(installer, "state", "") != "ready" or (callable(confirm) and confirm()):
                return None  # a job runs: the screen's Install and restart asks first
            return self._spawn(installer.install())
        result = getattr(self.service, "last", None) or self.startup_result
        asset = getattr(result, "download_asset", getattr(result, "install_asset", None))
        if asset is None or getattr(installer, "state", "") in ("downloading", "installing"):
            return None
        return self._spawn(installer.download(asset))

    def _watch(self, installer: Any) -> None:
        """Follow ``installer``'s download in the notifications (once per installer)."""
        if installer is None or installer is self._watched or not hasattr(installer, "subscribe"):
            return
        self._watched = installer
        installer.subscribe(self._on_installer)

    def _on_installer(self, progress_only: bool = False) -> None:
        installer = self._watched
        if installer is None:
            return
        state = str(getattr(installer, "state", "") or "")
        now = self.clock()
        if state == "downloading":
            percent = int(getattr(installer, "percent", 0) or 0)
            moved = percent - self._notified_percent
            if (self._notified_state == "downloading" and moved < 5 and percent < 100
                    and now - self._notified_at < PROGRESS_NOTIFY_INTERVAL):
                return
            if self._notified_state == "downloading" and percent == self._notified_percent:
                return
            self._notified_percent, self._notified_at = percent, now
        elif state == self._notified_state:
            return
        self._notified_state = state
        if state != "downloading":
            self._notified_percent = -1
        asset = getattr(installer, "asset", None)
        # the values of this change (the post runs later, when the download has moved on)
        snapshot = {"name": str(getattr(asset, "name", "") or "the update"),
                    "percent": int(getattr(installer, "percent", 0) or 0),
                    "done_mb": float(getattr(installer, "done_mb", 0) or 0),
                    "total_mb": float(getattr(installer, "total_mb", 0) or 0),
                    "error": str(getattr(installer, "error", "") or ""),
                    "install_action": hasattr(installer, "needs_confirmation")}
        self._spawn(self._post_installer(state, snapshot))

    async def _post_installer(self, state: str, snapshot: dict) -> None:
        notifications = self._notifications()
        if notifications is None:
            return
        name = snapshot["name"]
        try:
            if state == "downloading":
                if snapshot["percent"] == 0 or self._notified_at < 0:
                    await notifications.cancel_update_available()
                await notifications.update_progress(name, snapshot["percent"], snapshot["done_mb"],
                                                    snapshot["total_mb"])
            elif state in ("ready", "permission"):
                await notifications.update_downloaded(name, install_action=snapshot["install_action"])
            elif state == "error":
                await notifications.update_failed(snapshot["error"])
            else:  # idle (cancelled), installing (the installer / the restart takes over)
                await notifications.cancel_update_download()
        except Exception:
            log.debug("the update download notification failed", exc_info=True)

    def _view(self) -> None:
        navigate = getattr(self.app, "navigate_to", None)
        if callable(navigate):
            navigate(ROUTE)
