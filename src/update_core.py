# GUI-free release checks and SHA-256 downloads shared by desktop and mobile.
"""GitHub-primary release discovery with a stable-tag GitLab fallback.

The desktop consumes normalized GitHub-shaped releases and verified downloads.
Mobile reuses discovery, cache and skipped-version config, and opens download
links in the system browser. SHA-256 verifies integrity against HTTPS metadata;
it does not authenticate a publisher or replace code signing.
"""
import os
import sys
import time
import re
import hashlib
import json
import shlex
import shutil
import stat
import tempfile
import zipfile
from urllib.parse import quote, urlparse, urljoin
from datetime import datetime, timezone
from typing import Any, Optional, Dict, Tuple, List

import requests
from packaging import version

__all__ = ["UpdateCoreMixin", "HeadlessUpdateChecker", "UpdateVerificationError", "UpdateCancelled",
           "safe_extract_zip", "handoff_script", "write_handoff_script", "handoff_command", "frozen_child_env",
           "update_test_feed", "under_test_feed", "pretend_current_version", "selftest_requested",
           "selftest_marker_path", "selftest_progress", "write_relaunch_record", "take_relaunch_record",
           "write_selftest_marker"]


class UpdateVerificationError(ValueError):
    """Untrusted/missing checksum metadata or downloaded bytes; never retry another provider."""


class UpdateCancelled(Exception):
    """Cancellation must never start a mirror download or installation."""


class UpdateCoreMixin:
    """Release checks without a GUI (see the module docstring for the host contract)."""

    # No minimum size: an update is any listed installer of this app (``_installable_asset_name``: never a json
    # manifest or a .sha256.json sidecar) with a published SHA-256 and its exact published size. On GitHub that is
    # the asset's own ``digest`` (GitHub releases carry no sidecars since v9.15.35); the GitLab mirror publishes a
    # ``.sha256.json`` sidecar per file (.gitlab/*.py). Either one is enough (``_prepare_update_asset``).

    @classmethod
    def _eligible_update_asset(cls, asset):
        try:
            name = asset.get("name", "")
            return bool(cls._safe_asset_name(name)
                        and "glossarion" in name.casefold()
                        and cls._installable_asset_name(name)
                        and int(asset.get("size", 0)) > 0)
        except (TypeError, ValueError):
            return False

    @classmethod
    def _validate_update_file(cls, file_path):
        if "glossarion" not in os.path.basename(file_path).casefold():
            raise ValueError("Update filename must contain Glossarion.")
        if not os.path.isfile(file_path):
            raise ValueError("Update file was not saved.")
        size = os.path.getsize(file_path)
        if size <= 0:
            raise ValueError("Update file is empty.")
        return size

    GITHUB_API_URL = "https://api.github.com/repos/Shirochi-stack/Glossarion/releases"
    GITHUB_LATEST_URL = "https://api.github.com/repos/Shirochi-stack/Glossarion/releases/latest"

    def _detect_build_variant(self) -> str:
        """Detect which build variant is currently running from the exe filename.
        
        Returns one of: 'OmegaLite', 'SuperLite', 'TurboLite', 'Lite', 'NoCuda', 'Heavy', 'Base', 'Standard'.
        'Base' is the Windows folder build (translatoronefileoff.spec, released as Glossarion_v<ver>.zip, the setup
        installer's PySide6 app): its exe has the one-file Standard name, so it is told apart by its folder.
        """
        try:
            if getattr(sys, 'frozen', False):
                exe_name = os.path.basename(sys.executable).lower()
                if self._is_folder_build(sys.executable):
                    return 'Base'
            else:
                # Dev mode: check APP_NAME from the running spec if available
                exe_name = ''

            if 'heavy' in exe_name or exe_name.startswith('h_'):
                return 'Heavy'
            elif 'omegalite' in exe_name:
                return 'OmegaLite'
            elif 'superlite' in exe_name:
                return 'SuperLite'
            elif 'turbolite' in exe_name:
                return 'TurboLite'
            elif 'nocuda' in exe_name or 'no_cuda' in exe_name or exe_name.startswith('n_'):
                return 'NoCuda'
            elif 'lite' in exe_name:
                return 'Lite'
            else:
                return 'Standard'
        except Exception:
            return 'Standard'  # Safe default

    @staticmethod
    def _is_folder_build(executable) -> bool:
        """A frozen Windows folder (onedir) build: the exe sits beside its ``_internal`` folder and PyInstaller unpacked
        nothing (``sys._MEIPASS`` is that folder; a one-file exe's is a temporary ``_MEI...`` folder)."""
        try:
            exe = os.path.abspath(str(executable))
            if not exe.lower().endswith('.exe'):
                return False
            internal = os.path.join(os.path.dirname(exe), '_internal')
            meipass = getattr(sys, '_MEIPASS', None)
            return (os.path.isdir(internal) and bool(meipass)
                    and os.path.normcase(os.path.abspath(meipass)) == os.path.normcase(internal))
        except Exception:
            return False

    @staticmethod
    def _detect_arch() -> str:
        """Detect current CPU architecture for choosing native macOS assets."""
        try:
            import platform
            machine = (platform.machine() or '').lower()
            if machine in ('arm64', 'aarch64'):
                return 'arm64'
            if machine in ('x86_64', 'amd64', 'i386', 'i686'):
                return 'x64'
        except Exception:
            pass
        return 'unknown'

    @staticmethod
    def _detect_platform() -> str:
        """Detect the current operating system.
        
        Returns one of: 'windows', 'macos', 'linux'
        """
        if sys.platform == 'win32':
            return 'windows'
        elif sys.platform == 'darwin':
            return 'macos'
        else:
            return 'linux'

    @staticmethod
    def _asset_platform(asset_name: str) -> str:
        """Determine which platform a release asset targets from its filename.
        
        Returns one of: 'windows', 'macos', 'linux', 'unknown'
        """
        name_lower = asset_name.lower()
        if name_lower.endswith('.exe'):
            return 'windows'
        if UpdateCoreMixin._is_base_zip(asset_name):
            return 'windows'   # the Base folder build exists for Windows only
        elif name_lower.endswith('.dmg'):
            return 'macos'
        elif name_lower.endswith(('.appimage', '.deb', '.rpm', '.tar.gz')):
            return 'linux'
        # Check for platform keywords in filename
        if 'macos' in name_lower or 'darwin' in name_lower or 'osx' in name_lower:
            return 'macos'
        if 'linux' in name_lower:
            return 'linux'
        if 'windows' in name_lower or 'win' in name_lower:
            return 'windows'
        return 'unknown'

    @staticmethod
    def _asset_arch(asset_name: str) -> str:
        """Determine architecture targeted by a release asset filename."""
        name_lower = asset_name.lower()
        if any(token in name_lower for token in ('intel', 'x86_64', 'x64', 'amd64')):
            return 'x64'
        if any(token in name_lower for token in ('arm64', 'aarch64', 'apple_silicon', 'apple-silicon')):
            return 'arm64'
        if name_lower.endswith('.dmg') and 'mac' in name_lower:
            # Current mac naming uses *_MAC.dmg for Apple Silicon and *_MAC_Intel.dmg for Intel.
            return 'arm64'
        return 'unknown'

    GITLAB_API_URL = "https://gitlab.com/api/v4/projects/87623444"
    # .zip: the PyInstaller Linux builds (Z_Glossarion[_NoCuda|_TurboLite]_v<ver>_Linux.zip, one binary
    # inside, build-linux.yml "Create Linux ZIP"); a zip for any other platform is never installable here.
    INSTALLABLE_SUFFIXES = ('.exe', '.dmg', '.appimage', '.deb', '.tar.gz', '.zip')
    #: The Flet app's desktop builds (X_Glossarion_Flet_Mini_v<ver>_<platform>, build-flet-mini.yml) update
    #: through the Flet app's own updater (mobile services/updates.py), never through the PySide one.
    FLET_MINI_MARKER = 'flet_mini'
    #: Glossarion Rust (experimental, rust/ + build-rust.yml: R_Glossarion_Rust_v<ver>_<platform>) updates
    #: through its own in-app updater, never through the PySide one.
    RUST_MARKER = 'glossarion_rust'

    @classmethod
    def _is_flet_mini_asset(cls, asset_name: str) -> bool:
        normalised = re.sub(r'[\s.\-]+', '_', str(asset_name or '').lower())
        return cls.FLET_MINI_MARKER in normalised

    @classmethod
    def _is_rust_asset(cls, asset_name: str) -> bool:
        normalised = re.sub(r'[\s.\-]+', '_', os.path.basename(str(asset_name or '')).lower())
        return cls.RUST_MARKER in normalised or normalised.startswith('r_glossarion')

    @classmethod
    def _installable_asset_name(cls, asset_name: str) -> bool:
        """A PySide desktop installer or package: an installable suffix, never a Flet Mini or Glossarion Rust
        file or the setup installer, and a .zip only for Linux or the Windows folder build (Glossarion_v<ver>.zip,
        offered to a running folder app only)."""
        name_lower = str(asset_name or '').lower()
        if not name_lower.endswith(cls.INSTALLABLE_SUFFIXES) or cls._is_flet_mini_asset(asset_name):
            return False
        if cls._is_rust_asset(asset_name):
            return False
        if cls._is_setup_installer(asset_name):
            return False
        if cls._is_base_zip(asset_name):
            return True   # the Base folder build's own update (offered to a running Base app only: _offered_asset_name)
        if name_lower.endswith('.zip') and cls._asset_platform(asset_name) != 'linux':
            return False
        return True

    @staticmethod
    def _is_setup_installer(asset_name: str) -> bool:
        """The setup installer (``B_Glossarion_Setup_v<ver>[_hotfixN].exe``, before v9.15.35 ``S_Glossarion_Setup_``,
        docs/SETUP_INSTALLER_PLAN.md) installs an app; it is never an update for a running one."""
        name = re.sub(r'[\s.\-]+', '_', os.path.basename(str(asset_name or '')).lower())
        return name.startswith('s_glossarion') or 'glossarion_setup' in name

    #: The PySide6 base: the standard Windows folder build (translatoronefileoff.spec, build-windows-base.yml),
    #: ``Glossarion_v<ver>[_hotfixN].zip``. Never a Linux zip (``Z_Glossarion_v<ver>_Linux.zip``), Flet Mini
    #: (``X_...``), Rust (``R_...``) or any other suffixed zip.
    _BASE_ZIP = re.compile(r'glossarion_v\d+(?:\.\d+)*(?:_hotfix\d+)?\.zip', re.I)

    @classmethod
    def _is_base_zip(cls, asset_name: str) -> bool:
        """``Glossarion_v<ver>[_hotfixN].zip``: the Windows folder build (``_BASE_ZIP``)."""
        return bool(cls._BASE_ZIP.fullmatch(os.path.basename(str(asset_name or ''))))

    def _running_variant(self) -> str:
        return str(getattr(self, '_build_variant', '') or '') or self._detect_build_variant()

    def _offered_asset_name(self, asset_name: str) -> bool:
        """An installable file this running build can take as its update: a folder (Base) app takes only the folder
        zip (an exe would leave its folder half replaced); every one-file build never sees that zip."""
        if not self._installable_asset_name(asset_name):
            return False
        return self._is_base_zip(asset_name) == (self._running_variant() == 'Base')

    @staticmethod
    def _asset_variant(asset_name: str) -> str:
        """The build variant a PySide release file carries (the Update dialog's label): OmegaLite,
        SuperLite, TurboLite, NoCuda (Manga), Lite, Heavy (H_Glossarion Heavy), Base (Glossarion_v<ver>.zip,
        the folder build), Standard, else the file name."""
        fname_lower = str(asset_name or '').lower()
        if UpdateCoreMixin._is_base_zip(asset_name):
            return "Base"   # before the first-letter test: Glossarion_v<ver>.zip would read as Standard
        if 'heavy' in fname_lower or fname_lower.startswith('h_'):
            return "Heavy"
        if 'omegalite' in fname_lower:
            return "OmegaLite"
        if 'superlite' in fname_lower:
            return "SuperLite"
        if 'turbolite' in fname_lower:
            return "TurboLite"
        if 'nocuda' in fname_lower or fname_lower.startswith('n_'):
            return "NoCuda (Manga)"
        if 'lite' in fname_lower and (fname_lower.startswith('l_') or fname_lower.endswith('.dmg')):
            return "Lite"
        first_letter = asset_name[0].upper() if asset_name else ''
        if first_letter == 'G':
            return "Standard"
        # Linux zips carry a Z_ prefix: Z_Glossarion_v<ver>_Linux.zip is the Standard build
        if re.match(r'z_glossarion_v\d', fname_lower) and fname_lower.endswith('_linux.zip'):
            return "Standard"
        return asset_name

    @staticmethod
    def _release_version(tag):
        return version.Version(str(tag).removeprefix('v'))

    @staticmethod
    def _safe_asset_name(name):
        return (isinstance(name, str) and name not in ('', '.', '..')
                and not name.endswith((' ', '.'))
                and not re.search(r'[<>:"/\\|?*%!\x00-\x1f]', name))

    @staticmethod
    def _https_url(url):
        if under_test_feed(url):  # the CI update test's loopback / local feed (update_test_feed)
            return str(url)
        parts = urlparse(str(url))
        if parts.scheme != 'https' or not parts.hostname or parts.username or parts.password:
            raise UpdateVerificationError('Update URLs must use HTTPS without embedded credentials.')
        return str(url)

    @classmethod
    def _download_url_allowed(cls, url):
        """A release file URL the downloader may fetch: HTTPS, or under the active test feed."""
        try:
            cls._https_url(url)
            return True
        except UpdateVerificationError:
            return False

    @staticmethod
    def _latest_release_url():
        feed = update_test_feed()
        return feed + TEST_FEED_LATEST if feed else UpdateCoreMixin.GITHUB_LATEST_URL

    @staticmethod
    def _release_list_url(count):
        feed = update_test_feed()
        return feed + TEST_FEED_RELEASES if feed else UpdateCoreMixin.GITHUB_API_URL + '?per_page=' + str(count)

    @classmethod
    def _asset_url(cls, url, provider):
        if under_test_feed(url):
            return str(url)
        cls._https_url(url)
        parts = urlparse(url)
        hosts = ('github.com', 'api.github.com') if provider == 'github' else ('gitlab.com',)
        if parts.hostname not in hosts or parts.port not in (None, 443):
            raise UpdateVerificationError('Update asset is outside the configured release provider.')
        return url

    def _check_abort(self):
        if getattr(self, '_cancel_update_check', lambda: False)():
            raise UpdateCancelled()
        deadline = getattr(self, '_update_check_deadline', None)
        if deadline is not None and time.monotonic() >= deadline:
            raise requests.Timeout('Update check exceeded its time budget. Please try again later.')

    def _get(self, url, accept='application/octet-stream', **kwargs):
        """No credentials; TLS verification stays enabled, including frozen builds."""
        for _ in range(6):
            self._check_abort()
            deadline = getattr(self, '_update_check_deadline', None)
            remaining = max(0.1, deadline - time.monotonic()) if deadline is not None else None
            timeout = (min(3, remaining), min(5, remaining)) if remaining is not None else (10, 30)
            if update_test_feed():
                # The update test reaches its own feed only: no GitHub, no GitLab, no redirect elsewhere.
                if not under_test_feed(url):
                    raise UpdateVerificationError('The update test feed allows only its own loopback/local URLs.')
                if urlparse(str(url)).scheme == 'file':
                    return _LocalFileResponse(url)
            self._https_url(url)
            response = requests.get(url, headers={'User-Agent': 'Glossarion-Updater',
                                                 'Accept': accept},
                                    timeout=timeout, verify=True, allow_redirects=False, **kwargs)
            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get('Location')
                response.close()
                if not location:
                    raise ValueError('Update redirect has no destination.')
                url = self._https_url(urljoin(url, location))
                continue
            try:
                response.raise_for_status()
            except Exception:
                response.close()
                raise
            return response
        raise requests.TooManyRedirects('Too many update download redirects.')

    def _json(self, url, limit=2_000_000):
        # Bound decoded metadata before parsing, including chunked responses.
        with self._get(url, accept='application/json', stream=True) as response:
            chunks, length = [], 0
            for chunk in response.iter_content(65536):
                self._check_abort()
                length += len(chunk)
                if length > limit:
                    raise UpdateVerificationError('Update metadata exceeds the allowed size.')
                chunks.append(chunk)
        try:
            return json.loads(b''.join(chunks))
        except (ValueError, UnicodeError) as exc:
            raise ValueError('Invalid update metadata JSON.') from exc

    @staticmethod
    def _can_fallback(exc):
        # A certificate failure or bad checksum is a hard stop, never an outage workaround.
        # The update test feed never falls back to the GitLab mirror (no network beyond the feed).
        if update_test_feed() or isinstance(exc, (UpdateVerificationError, requests.exceptions.SSLError)):
            return False
        if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
            return True
        if isinstance(exc, requests.HTTPError):
            status = getattr(exc.response, 'status_code', 0) or 0
            return status in (403, 404, 429) or 500 <= status < 600
        return isinstance(exc, (ValueError, KeyError, TypeError))

    def _normalise_release(self, raw, provider, hydrate=True):
        if not isinstance(raw, dict):
            raise ValueError('Invalid release response.')
        tag = raw.get('tag_name')
        if not isinstance(tag, str) or not tag:
            raise ValueError('Release has no valid version tag.')
        parsed = self._release_version(tag)
        if parsed.is_prerelease or parsed.is_devrelease or raw.get('draft') or raw.get('prerelease'):
            raise ValueError('Release is not in the stable update channel.')
        if provider == 'gitlab' and raw.get('released_at'):
            if not isinstance(raw['released_at'], str):
                raise ValueError('Invalid release publication date.')
            published = datetime.fromisoformat(raw['released_at'].replace('Z', '+00:00'))
            if published.replace(tzinfo=published.tzinfo or timezone.utc).timestamp() > time.time():
                raise ValueError('Scheduled release is not published yet.')
        result = dict(raw)
        if provider == 'gitlab':
            if not isinstance(raw.get('assets', {}), dict) or not isinstance(raw.get('_links', {}), dict):
                raise ValueError('Invalid GitLab release structure.')
            result.update(body=raw.get('description', ''), published_at=raw.get('released_at', ''),
                          html_url=raw.get('_links', {}).get('self') or
                          'https://gitlab.com/shirochi-stack/Glossarion/-/releases/' + quote(tag, safe=''))
            raw_assets = raw.get('assets', {}).get('links', [])
        else:
            raw_assets = raw.get('assets', [])
        if not isinstance(raw_assets, list) or len(raw_assets) > 200:
            raise ValueError('Invalid release asset list.')
        assets = []
        for item in raw_assets:
            if not isinstance(item, dict) or not self._safe_asset_name(item.get('name')):
                continue
            asset = dict(item)
            asset['browser_download_url'] = item.get('browser_download_url') if provider == 'github' else item.get('direct_asset_url') or item.get('url')
            asset['_provider'] = provider
            asset['_release_tag'] = tag
            assets.append(asset)
        result.update(assets=assets, _provider=provider)
        if not isinstance(result.get('body') or '', str):
            raise ValueError('Invalid release notes.')
        result['body'] = re.sub(r'\n{3,}', '\n\n', result.get('body') or '')
        # GitLab links have no size. Read the matching per-file consumer metadata.
        if provider == 'gitlab' and hydrate:
            for asset in assets:
                if asset['name'].lower().endswith(self.INSTALLABLE_SUFFIXES):
                    try:
                        prepared = self._prepare_update_asset(asset, result)
                        asset.update(prepared)
                    except (requests.RequestException, ValueError) as exc:
                        asset['_verification_error'] = str(exc)
                        asset['size'] = 0
        return result

    def _gitlab_release_for_tag(self, tag, hydrate=True):
        raw = self._json(self.GITLAB_API_URL + '/releases/' + quote(tag, safe=''))
        if not isinstance(raw, dict) or raw.get('tag_name') != tag:
            raise UpdateVerificationError('GitLab returned a different release tag than requested.')
        return self._normalise_release(raw, 'gitlab', hydrate)

    def _gitlab_releases(self, count=10):
        releases, candidates = [], {}
        # Tag ordering is numeric, not lexical/date order. Follow pages; fail explicitly
        # if an unexpectedly large tag set exceeds the bounded discovery window.
        for page in range(1, 21):
            self._check_abort()
            tags = self._json(self.GITLAB_API_URL + '/repository/tags?order_by=version&sort=desc&search=%5Ev&per_page=100&page=' + str(page))
            if not isinstance(tags, list):
                raise ValueError('Invalid GitLab tag list.')
            for tag in tags:
                try:
                    parsed = self._release_version(tag['name'])
                except (ValueError, KeyError, TypeError):
                    continue
                if parsed.is_prerelease or parsed.is_devrelease or not tag.get('release'):
                    continue
                candidates[tag['name']] = parsed
            if len(tags) < 100:
                break
        else:
            raise ValueError('GitLab tag discovery exceeded 2000 tags; retry via the release page.')
        for tag in sorted(candidates, key=candidates.get, reverse=True):
            self._check_abort()
            try:
                releases.append(self._gitlab_release_for_tag(tag, hydrate=not releases))
            except requests.HTTPError as exc:
                if getattr(exc.response, 'status_code', 0) != 404:
                    raise
            except UpdateVerificationError:
                raise
            except ValueError:
                continue
            if len(releases) >= count:
                break
        return releases

    def fetch_multiple_releases(self, count=10):
        try:
            if getattr(self, '_release_provider', 'github') == 'gitlab':
                return self._gitlab_releases(count)
            raw = self._json(self._release_list_url(count))
            if not isinstance(raw, list):
                raise ValueError('Invalid GitHub release list.')
            releases = []
            for item in raw:
                try:
                    releases.append(self._normalise_release(item, 'github'))
                except ValueError:
                    continue
            return sorted(releases, key=lambda item: self._release_version(item['tag_name']), reverse=True)
        except (requests.RequestException, ValueError, TypeError):
            return []

    def _github_latest_with_retries(self):
        """Return (latest_json, gitlab_releases, last_github_error).

        After the first GitHub failure, check GitLab's version. A mirror newer than this
        build gets one more GitHub try before it is used; otherwise GitHub gets up to 3 retries."""
        mirror, retries, last_exc = None, 3, None
        for attempt in range(4):
            try:
                return self._json(self._latest_release_url()), None, None
            except (requests.RequestException, ValueError) as exc:
                if not self._can_fallback(exc):
                    raise
                last_exc = exc
            if attempt == 0:
                try:
                    mirror = releases = self._gitlab_releases()
                except (requests.RequestException, ValueError) as exc:
                    if not self._can_fallback(exc):
                        raise
                    releases = []  # mirror stays None: the fallback path re-checks GitLab
                if releases and (self._release_version(releases[0]['tag_name'])
                                 > self._release_version(self.CURRENT_VERSION)):
                    retries = 1
            if attempt >= retries:
                break
            print(f"[DEBUG] GitHub update check failed ({last_exc}); retry {attempt + 1}/{retries}")
            self._check_abort()
            time.sleep(1)
        return None, mirror, last_exc

    def _check_for_updates_core(self, force_show=False):
        self._update_check_performed = False
        if not force_show and time.time() - self._last_check_time < self._check_cache_duration:
            return False, None
        self._update_check_performed = True
        self.update_available = False
        self._update_check_deadline = time.monotonic() + getattr(self, '_update_check_timeout', 30)
        history = mirror_releases = None
        try:
            try:
                latest, mirror_releases, github_exc = self._github_latest_with_retries()
                if latest is None:
                    raise github_exc
                release = self._normalise_release(latest, 'github')
                self._release_provider = 'github'
                if (getattr(self, '_build_variant', '') != 'Mobile' and not update_test_feed()
                        and self._release_version(release['tag_name']) > self._release_version(self.CURRENT_VERSION)
                        and (force_show or release['tag_name'] not in self.main_gui.config.get('skipped_versions', []))
                        and not any(self._compatible_update_asset(a) for a in release['assets'])):
                    # Missing binaries can use the same tag on GitLab; never substitute
                    # another version merely because GitHub has no build for this OS.
                    try:
                        mirror = self._gitlab_release_for_tag(release['tag_name'])
                        if any(self._eligible_update_asset(a) and self._compatible_update_asset(a)
                               for a in mirror['assets']):
                            release, self._release_provider = mirror, 'gitlab'
                            history = [mirror]
                    except (requests.RequestException, ValueError) as exc:
                        if not self._can_fallback(exc):
                            raise
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                if not self._can_fallback(exc):
                    raise
                # None means GitLab was not checked during the GitHub retries.
                releases = mirror_releases if mirror_releases is not None else self._gitlab_releases()
                if not releases:
                    raise ValueError('GitHub is unavailable and GitLab has no stable tagged releases.') from exc
                # Never fall back to a mirror that lags this build: report the GitHub failure instead.
                if self._release_version(releases[0]['tag_name']) <= self._release_version(self.CURRENT_VERSION):
                    print(f"[DEBUG] GitLab mirror {releases[0]['tag_name']} is not newer than "
                          f"{self.CURRENT_VERSION}; not falling back")
                    raise exc
                release = releases[0]
                self._release_provider = 'gitlab'
                history = releases
            self.latest_release = release
            history = history if history is not None else self.fetch_multiple_releases()
            # The downloader must use the release we checked, not history's first row.
            self.all_releases = [release] + [r for r in history if r['tag_name'] != release['tag_name']]
            if not force_show and release['tag_name'] in self.main_gui.config.get('skipped_versions', []):
                return False, None
            self.update_available = self._release_version(release['tag_name']) > self._release_version(self.CURRENT_VERSION)
            return self.update_available, release if self.update_available else None
        finally:
            self._save_last_check_time()
            self._update_check_deadline = None

    def _compatible_update_asset(self, asset):
        name = asset.get('name', '')
        arch = self._asset_arch(name)
        current_arch = self._detect_arch()
        return (self._safe_asset_name(name) and self._offered_asset_name(name)
                and self._asset_platform(name) == self._detect_platform()
                and (arch == 'unknown' or current_arch == 'unknown' or arch == current_arch))

    def _pick_update_asset(self, release):
        """The release file the Update dialog selects by default: of the installable files for
        this platform and CPU, the one of the running build variant, else the first. None when there is none."""
        platform, current_arch = self._detect_platform(), self._detect_arch()
        variant = str(getattr(self, '_build_variant', '') or '').replace(' ', '')
        first = None
        for asset in (release or {}).get('assets', []):
            name = asset.get('name', '')
            if not (self._offered_asset_name(name) and self._eligible_update_asset(asset)
                    and self._asset_platform(name) == platform):
                continue
            arch = self._asset_arch(name)
            if not (current_arch == 'unknown' or arch == 'unknown' or arch == current_arch):
                continue
            if self._asset_variant(name).replace(' (Manga)', '').replace(' ', '') == variant:
                return asset
            if first is None:
                first = asset
        return first

    def _prepare_update_asset(self, asset, release):
        """Resolve SHA-256 before downloading. Missing metadata is never size-only success."""
        prepared = dict(asset)
        name, tag = asset.get('name', ''), release.get('tag_name', '')
        if not self._safe_asset_name(name) or 'glossarion' not in name.casefold():
            raise UpdateVerificationError('Unsafe update filename.')
        provider = release.get('_provider', 'github')
        self._asset_url(asset.get('browser_download_url', ''), provider)
        native_digest = asset.get('digest')
        digest = None
        if native_digest is not None:
            if not isinstance(native_digest, str) or not re.fullmatch(r'sha256:[0-9a-fA-F]{64}', native_digest):
                raise UpdateVerificationError('Invalid release asset SHA-256 digest.')
            digest = native_digest.split(':', 1)[1].lower()
        metadata = [a for a in release.get('assets', []) if a.get('name') == name + '.sha256.json']
        if len(metadata) > 1:
            raise UpdateVerificationError('Duplicate update checksum metadata.')
        expected_size = asset.get('size', 0)
        if metadata:
            url = self._asset_url(metadata[0].get('browser_download_url', ''), provider)
            data = self._json(url, limit=65536)
            if (not isinstance(data, dict) or data.get('schema_version') != 1 or data.get('tag') != tag
                    or data.get('name') != name or not isinstance(data.get('size'), int)
                    or isinstance(data.get('size'), bool) or data['size'] <= 0
                    or not isinstance(data.get('sha256'), str)
                    or not re.fullmatch(r'[0-9a-fA-F]{64}', data['sha256'])):
                raise UpdateVerificationError('Checksum metadata does not match this release asset.')
            if expected_size and int(expected_size) != data['size']:
                raise UpdateVerificationError('Checksum metadata size conflicts with the release asset.')
            if digest and digest != data['sha256'].lower():
                raise UpdateVerificationError('Checksum metadata conflicts with the provider SHA-256 digest.')
            digest, expected_size = data['sha256'].lower(), data['size']
        if not digest:
            raise UpdateVerificationError('This release has no published SHA-256 for this file. Automatic download and installation are blocked; see the release page.')
        if not isinstance(expected_size, int) or isinstance(expected_size, bool) or expected_size <= 0:
            raise UpdateVerificationError('This release file has no exact published size.')
        prepared.update(size=expected_size, _sha256=digest, _release_tag=tag, _provider=provider)
        return prepared

    def _mirror_update_asset(self, prepared):
        release = self._gitlab_release_for_tag(prepared['_release_tag'])
        matches = [a for a in release['assets'] if a['name'] == prepared['name']]
        if len(matches) != 1:
            raise UpdateVerificationError('GitLab has no unambiguous mirror of this exact release file.')
        mirror = self._prepare_update_asset(matches[0], release)
        if mirror['_sha256'] != prepared['_sha256'] or mirror['size'] != prepared['size']:
            raise UpdateVerificationError('GitLab mirror differs from the selected GitHub release file.')
        return mirror

    @classmethod
    def _verify_downloaded_update(cls, file_path, asset):
        size = cls._validate_update_file(file_path)
        if not asset or not re.fullmatch(r'[0-9a-f]{64}', asset.get('_sha256', '')):
            raise UpdateVerificationError('No SHA-256 verification metadata for this download.')
        if size != asset['size']:
            raise UpdateVerificationError('Update size does not match the published size.')
        digest = hashlib.sha256()
        with open(file_path, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != asset['_sha256']:
            raise UpdateVerificationError('SHA-256 mismatch. Update rejected; installation is blocked.')
        return size

    def _download_verified_update(self, asset, release, destination, progress, cancelled):
        prepared = self._prepare_update_asset(asset, release)
        if not self._compatible_update_asset(prepared):
            raise UpdateVerificationError('Update does not match this platform/architecture.')
        part = destination + '.part'
        try:
            for attempt in range(2):
                digest, downloaded = hashlib.sha256(), 0
                try:
                    if cancelled():
                        raise UpdateCancelled()
                    with self._get(prepared['browser_download_url'], stream=True) as response:
                        with open(part, 'wb') as stream:
                            for chunk in response.iter_content(65536):
                                if cancelled():
                                    raise UpdateCancelled()
                                downloaded += len(chunk)
                                if downloaded > prepared['size']:
                                    raise UpdateVerificationError('Update exceeds the published size.')
                                stream.write(chunk)
                                digest.update(chunk)
                                progress(min(100, downloaded * 100 // prepared['size']), downloaded / 1048576, prepared['size'] / 1048576)
                    if cancelled():
                        raise UpdateCancelled()
                    if downloaded != prepared['size'] or digest.hexdigest() != prepared['_sha256']:
                        raise UpdateVerificationError('SHA-256 or exact size mismatch. Installation is blocked.')
                    os.replace(part, destination)
                    return prepared
                except requests.RequestException as exc:
                    if cancelled():
                        raise UpdateCancelled() from exc
                    if attempt or prepared['_provider'] != 'github' or not self._can_fallback(exc):
                        raise
                    prepared = self._mirror_update_asset(prepared)
        finally:
            if os.path.isfile(part):
                os.remove(part)


    def _save_last_check_time(self):
        """Save the last update check time to config"""
        try:
            current_time = time.time()
            self._last_check_time = current_time
            self.main_gui.config['last_update_check_time'] = current_time
            # Save config without showing message
            self.main_gui.save_config(show_message=False)
        except Exception as e:
            print(f"[DEBUG] Failed to save last check time: {e}")

    def _skip_latest_version(self):
        """Add the latest release's tag to ``skipped_versions`` and save (the config part of
        UpdateManager.skip_version). Returns the tag."""
        # Get current skipped versions list
        if 'skipped_versions' not in self.main_gui.config:
            self.main_gui.config['skipped_versions'] = []
        
        # Add this version to skipped list
        version_tag = self.latest_release['tag_name']
        if version_tag not in self.main_gui.config['skipped_versions']:
            self.main_gui.config['skipped_versions'].append(version_tag)
        
        # Save config
        self.main_gui.save_config(show_message=False)
        return version_tag

    @classmethod
    def _linux_update_plan(cls, update_zip, current_exe, pid):
        """Frozen PySide Linux builds (one PyInstaller onefile binary; build-linux.yml zips it alone as
        Z_Glossarion*_v<ver>_Linux.zip): unpack the verified zip next to the running binary as
        ``<new name>.new`` (executable) and write the hand-off script (``update_glossarion.sh`` beside it)
        that, once this process (``pid``) has exited, moves the new binary into place, removes the old
        binary when the new one has another name (each version carries its number) and the zip, and starts
        the new binary. Nothing is launched here. Returns ``script_path``, ``staged``, ``target``, ``launch``."""
        directory = os.path.dirname(os.path.abspath(current_exe))
        staging = tempfile.mkdtemp(prefix='.glossarion-update-', dir=directory)
        try:
            safe_extract_zip(update_zip, staging)
            files = [os.path.join(root, name) for root, _dirs, names in os.walk(staging) for name in names]
            if len(files) != 1 or 'glossarion' not in os.path.basename(files[0]).casefold():
                raise UpdateVerificationError('The Linux update zip must hold exactly one Glossarion binary.')
            name = os.path.basename(files[0])
            if not cls._safe_asset_name(name):
                raise UpdateVerificationError('Unsafe binary name in the Linux update zip.')
            target = os.path.join(directory, name)
            staged = target + '.new'
            os.replace(files[0], staged)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        os.chmod(staged, 0o755)
        remove = []
        if os.path.normcase(os.path.abspath(current_exe)) != os.path.normcase(os.path.abspath(target)):
            remove.append(os.path.abspath(current_exe))
        remove.append(os.path.abspath(update_zip))
        script_path = write_handoff_script('linux', directory, pid, [(staged, target)], [target], remove=remove)
        return {'script_path': script_path, 'staged': staged, 'target': target, 'launch': target}

    #: Top-level names of a Base app folder an update never replaces or removes: the packages folder
    #: (runtime_packages: ``<app folder>/packages``) and the user's own files beside the exe.
    BASE_KEEP = ('packages', 'config.json')

    @classmethod
    def _base_update_plan(cls, update_zip, current_exe, pid):
        """The Windows folder build (``Glossarion_v<ver>.zip``: one top folder ``Glossarion_v<ver>/`` holding the exe
        ``Glossarion v<ver>.exe`` and ``_internal``) updating itself in place. The verified zip is unpacked into a staging folder
        inside the app folder (same drive, so each swap is a rename) and the hand-off script
        (``update_glossarion.bat`` beside the exe) is written. Once this process (``pid``) has exited it moves each
        top-level entry of the new build over its old one (the old one is put back when a move fails) and starts
        the new exe. ``BASE_KEEP`` (packages, config.json) and every other file in the app folder are not touched,
        so installed packages and settings survive; the old exe (its name carries the version), the zip and the
        staging folder are removed. Nothing is launched here.
        Returns ``script_path``, ``swaps``, ``remove``, ``staging``, ``target`` (the new exe) and ``launch``."""
        directory = os.path.dirname(os.path.abspath(current_exe))
        staging = tempfile.mkdtemp(prefix='.glossarion-update-', dir=directory)
        try:
            tops = safe_extract_zip(update_zip, staging)
            folders = [top for top in tops if os.path.isdir(os.path.join(staging, top))]
            if len(tops) != 1 or len(folders) != 1:
                raise UpdateVerificationError('The Base update zip must hold exactly one folder.')
            root = os.path.join(staging, folders[0])
            exes = [name for name in os.listdir(root) if name.lower().endswith('.exe')
                    and 'glossarion' in name.lower() and os.path.isfile(os.path.join(root, name))]
            if len(exes) != 1 or not cls._safe_asset_name(exes[0]):
                raise UpdateVerificationError('The Base update zip must hold exactly one Glossarion exe.')
            if not os.path.isdir(os.path.join(root, '_internal')):
                raise UpdateVerificationError('The Base update zip has no _internal folder.')
            keep = {name.casefold() for name in cls.BASE_KEEP}
            # the exe goes last: the old exe stays beside the new program files until every other move worked
            names = sorted((n for n in os.listdir(root) if n.casefold() not in keep and n != exes[0]),
                           key=lambda n: (n != '_internal', n.casefold())) + [exes[0]]
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        swaps = [(os.path.join(root, name), os.path.join(directory, name)) for name in names]
        target = os.path.join(directory, exes[0])
        remove = [os.path.abspath(update_zip), staging]
        if os.path.normcase(os.path.abspath(current_exe)) != os.path.normcase(os.path.abspath(target)):
            remove.append(os.path.abspath(current_exe))
        script_path = write_handoff_script('windows', directory, pid, swaps, [target], remove=remove,
                                           log_path=os.path.join(directory, 'update_glossarion.log'))
        return {'script_path': script_path, 'swaps': swaps, 'remove': remove, 'staging': staging,
                'target': target, 'launch': target}

    @staticmethod
    def _repoint_setup_install(directory, new_exe_path, zip_name):
        """The folder build's exe name carries the version, so an in-place update changes it. When the setup installer made
        this folder (``glossarion_install.json``), point its record and its Desktop / Start menu shortcuts at the new
        exe, so they keep working. Best effort: never raises, never touches anything but that record and the
        ``.lnk`` files it lists. Returns the number of shortcuts changed."""
        changed = 0
        try:
            record_path = os.path.join(directory, 'glossarion_install.json')
            if not os.path.isfile(record_path):
                return 0
            with open(record_path, 'r', encoding='utf-8') as fh:
                record = json.load(fh)
            if not isinstance(record, dict) or record.get('schema_version') != 1:
                return 0
            shortcuts = [s for s in (record.get('shortcuts') or []) if isinstance(s, str)]
            zip_base = os.path.basename(str(zip_name or ''))
            match = re.search(r'_v(\d+(?:\.\d+)*)', zip_base)
            record['exe'] = os.path.basename(new_exe_path)
            record['asset'] = zip_base or record.get('asset', '')
            if match:
                record['version'] = match.group(1)
                record['tag'] = 'v' + match.group(1)
            tmp = record_path + '.tmp'
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(record, fh, indent=2)
            os.replace(tmp, record_path)
            if os.name != 'nt':
                return 0
            import subprocess

            def quote_ps(text):
                return "'" + str(text).replace("'", "''") + "'"

            for lnk in shortcuts:
                name = os.path.basename(lnk).lower()
                if not name.endswith('.lnk') or name.startswith('uninstall') or not os.path.isfile(lnk):
                    continue
                script = ('$s=(New-Object -ComObject WScript.Shell).CreateShortcut(%s); $s.TargetPath=%s; '
                          '$s.WorkingDirectory=%s; $s.IconLocation=%s; $s.Save()'
                          % (quote_ps(lnk), quote_ps(new_exe_path), quote_ps(directory), quote_ps(new_exe_path + ',0')))
                done = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                                       '-Command', script], capture_output=True, timeout=30, creationflags=0x08000000)
                if done.returncode == 0:
                    changed += 1
        except Exception as exc:   # the update itself must not fail over a shortcut
            print(f"[WARN] Could not repoint the setup install record or shortcuts: {exc}")
        return changed


# ---------------------------------------------------------------- install hand-off (frozen desktop builds)
#: The hand-off waits this long for the app to exit before it gives up (the update stays staged).
HANDOFF_WAIT_SECONDS = 90


def safe_extract_zip(zip_path, dest):
    """Extract a verified release zip into ``dest``: no absolute, drive or parent paths; Unix modes are kept
    (the executable bit of a Linux binary) and symlinks are restored when they point inside ``dest`` (a Linux
    bundle's libraries). Returns the top-level names in archive order."""
    dest = os.path.abspath(dest)
    os.makedirs(dest, exist_ok=True)
    tops = []
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename.replace('\\', '/')
            parts = [part for part in name.split('/') if part not in ('', '.')]
            if not parts or name.startswith('/') or re.match(r'^[A-Za-z]:', name) or '..' in parts:
                raise UpdateVerificationError(f'Unsafe path in the update archive: {info.filename!r}')
            target = os.path.join(dest, *parts)
            if parts[0] not in tops:
                tops.append(parts[0])
            if info.is_dir():
                os.makedirs(target, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            mode = (info.external_attr >> 16) & 0xFFFF
            if stat.S_ISLNK(mode):
                link = archive.read(info).decode('utf-8')
                resolved = os.path.normpath(os.path.join(os.path.dirname(target), link))
                if os.path.isabs(link) or not (resolved == dest or resolved.startswith(dest + os.sep)):
                    raise UpdateVerificationError(f'Unsafe link in the update archive: {info.filename!r}')
                if os.name == 'nt':
                    raise UpdateVerificationError('The update archive holds a symlink, which Windows builds never do.')
                os.symlink(link, target)
                continue
            with archive.open(info) as source, open(target, 'wb') as out:
                shutil.copyfileobj(source, out, 1024 * 1024)
            if os.name != 'nt' and mode & 0o777:
                os.chmod(target, mode & 0o777)
    return tops


def _batch_path(path):
    return str(path).replace('%', '%%')


def handoff_script(platform, pid, swaps, launch, remove=(), wait_seconds=HANDOFF_WAIT_SECONDS, log_path=None):
    """The script that finishes an update after the app (process ``pid``) has exited: a batch file for
    ``platform`` 'windows', else a POSIX sh script (Linux, macOS).

    ``swaps``: ``(staged, target)`` files or folders; the target moves aside to ``<target>.old``, the staged
    copy takes its place and the old copy is removed (put back when the move fails, and then nothing else
    changes). ``remove``: paths deleted after every swap worked. ``launch``: the argv started at the end
    (detached), also after a failed swap (the old app is back in place). The script deletes itself.
    ``log_path``: a file the script writes what it does to (started afresh each run; it stays afterwards)."""
    swaps = [(str(staged), str(target)) for staged, target in swaps]
    pid = int(pid)
    if platform == 'windows':
        q = lambda path: '"' + _batch_path(path) + '"'
        clean_count = [0]
        # System tools by full path: a PATH with Git's or MSYS's usr/bin first finds their Unix `find`, which
        # takes " <pid> " for a folder, fails, and the script would think the app had exited at once.
        tasklist, find, ping = (rf'"%SystemRoot%\System32\{name}.exe"' for name in ('tasklist', 'find', 'ping'))
        # The moves' messages go to the log; the started app never inherits the log (no redirect on `start`).
        sink = f'>>{q(log_path)} 2>&1' if log_path else '>nul 2>&1'

        def note(text, first=False):
            return [f'{">" if first else ">>"}{q(log_path)} echo [%date% %time%] {text}'] if log_path else []

        def clean(path):
            # Retried: an antivirus scan or a closing process holds new / just-used files for a few seconds,
            # and a .old copy left behind would block the next update's swap.
            label = f'clean{clean_count[0]}'
            clean_count[0] += 1
            return ['set "tries=0"', f':{label}', f'rmdir /s /q {q(path)} >nul 2>&1', f'del /f /q {q(path)} >nul 2>&1',
                    f'if not exist {q(path)} goto {label}_done', 'set /a tries+=1',
                    f'if %tries% GEQ 15 goto {label}_done', f'{ping} -n 3 127.0.0.1 >nul', f'goto {label}',
                    f':{label}_done'] + ([f'if exist {q(path)} >>{q(log_path)} echo [%date% %time%] could not remove '
                                         f'{q(path)}'] if log_path else [])

        lines = ['@echo off', 'setlocal DisableDelayedExpansion'] + note(
            f'Glossarion update hand-off: waiting for process {pid} to exit', first=True) + [
                 'set "swapped=0"', 'set "waited=0"', ':wait_app',
                 f'{tasklist} /FI "PID eq {pid}" /NH 2>nul | {find} " {pid} " >nul', 'if errorlevel 1 goto app_closed',
                 'set /a waited+=1', f'if %waited% GEQ {int(wait_seconds)} goto app_running',
                 f'{ping} -n 2 127.0.0.1 >nul', 'goto wait_app', ':app_running'] + note(
            f'process {pid} is still running after {int(wait_seconds)} s') + [
                 'goto update_failed', ':app_closed'] + note(f'process {pid} has exited')
        for index, (staged, target) in enumerate(swaps):
            old = target + '.old'
            lines += [f'if not exist {q(target)} goto swap{index}_move'] + clean(old) + [
                'set "tries=0"', f':swap{index}_aside',
                f'move /y {q(target)} {q(old)} {sink}', f'if not errorlevel 1 goto swap{index}_move',
                'set /a tries+=1', 'if %tries% GEQ 15 goto update_failed', f'{ping} -n 3 127.0.0.1 >nul',
                f'goto swap{index}_aside', f':swap{index}_move'] + note(f'moving {q(staged)} to {q(target)}') + [
                f'move /y {q(staged)} {q(target)} {sink}',
                f'if errorlevel 1 goto swap{index}_restore', f'goto swap{index}_done', f':swap{index}_restore'] + note(
                f'could not move {q(staged)}; putting the old app back') + [
                f'if exist {q(old)} move /y {q(old)} {q(target)} {sink}', 'goto update_failed',
                f':swap{index}_done']
        lines += ['set "swapped=1"', 'goto launch_app', ':update_failed',
                  'echo The update could not be applied; the old version was kept.'] + note(
            'the update could not be applied; the old version was kept') + [':launch_app']
        if launch:
            command = ' '.join(q(arg) for arg in launch)
            lines += note(f'starting {command}') + ['start "" ' + command]
            if log_path:
                lines.append(f'if errorlevel 1 >>{q(log_path)} echo [%date% %time%] start failed (error %errorlevel%)')
        # The old copies and the staging files go after the new version has started, and only after a swap worked
        lines.append('if not "%swapped%"=="1" goto finish')
        for _staged, target in swaps:
            lines += clean(target + '.old')
        for path in remove:
            lines += clean(path)
        lines += [':finish'] + note('finished') + ['(goto) 2>nul & del "%~f0"', '']
        return '\r\n'.join(lines)
    q = shlex.quote
    lines = ['#!/bin/sh', '# Glossarion update hand-off: runs after the app exits, then deletes itself.']
    if log_path:
        # Everything below goes to the log (a log that cannot be written leaves the output where it was)
        lines += [f'if ( : > {q(log_path)} ) 2>/dev/null; then exec >> {q(log_path)} 2>&1; fi',
                  f'echo "$(date "+%F %T") Glossarion update hand-off: waiting for process {pid} to exit"']
    lines += [f'pid={pid}', 'waited=0', 'while kill -0 "$pid" 2>/dev/null; do', '  waited=$((waited + 1))',
              f'  if [ "$waited" -ge {int(wait_seconds) * 2} ]; then',
              '    echo "Glossarion did not exit; the update was not applied." >&2', '    rm -f "$0"', '    exit 1',
              '  fi', '  sleep 0.5', 'done', 'ok=1']
    if log_path:
        lines += ['echo "$(date "+%F %T") process $pid has exited"', 'set -x']
    for staged, target in swaps:
        old = target + '.old'
        lines += ['if [ "$ok" = 1 ]; then',
                  f'  if [ -e {q(target)} ] || [ -L {q(target)} ]; then',
                  f'    rm -rf {q(old)}', f'    mv -f {q(target)} {q(old)} || ok=0', '  fi', 'fi',
                  'if [ "$ok" = 1 ]; then',
                  f'  if mv -f {q(staged)} {q(target)}; then', f'    rm -rf {q(old)}',
                  f'    [ "$(uname -s)" = Darwin ] && xattr -dr com.apple.quarantine {q(target)} 2>/dev/null',
                  '  else', '    ok=0', f'    [ -e {q(old)} ] && mv -f {q(old)} {q(target)}', '  fi', 'fi']
    if remove:
        lines += ['if [ "$ok" = 1 ]; then'] + [f'  rm -rf {q(path)}' for path in remove] + ['fi']
    lines.append('[ "$ok" = 1 ] || echo "The update could not be applied; the old version was kept." >&2')
    if launch:
        lines.append('nohup ' + ' '.join(q(arg) for arg in launch) + ' >/dev/null 2>&1 &')
    if log_path:
        lines += ['set +x', 'echo "$(date "+%F %T") finished (started process $!)"']
    lines += ['rm -f "$0"', '']
    return '\n'.join(lines)


def write_handoff_script(platform, directory, pid, swaps, launch, remove=(), wait_seconds=HANDOFF_WAIT_SECONDS,
                         log_path=None):
    """Write :func:`handoff_script` to ``directory`` (``update_glossarion.bat`` / ``.sh``, owner-only
    executable on POSIX) and return its path. The caller starts it detached and exits."""
    script = handoff_script(platform, pid, swaps, launch, remove=remove, wait_seconds=wait_seconds, log_path=log_path)
    path = os.path.join(directory, 'update_glossarion.bat' if platform == 'windows' else 'update_glossarion.sh')
    with open(path, 'w', encoding='utf-8', newline='') as stream:
        stream.write(script)
    if platform != 'windows':
        os.chmod(path, 0o700)
    return path


def frozen_child_env(env=None):
    """The environment for a program a frozen (PyInstaller) build starts that must not use the bundle's
    libraries: the update hand-off and the relaunched app. PyInstaller points ``LD_LIBRARY_PATH`` (Linux) /
    ``DYLD_LIBRARY_PATH`` (macOS) at its ``_MEI`` folder, which the exiting app deletes; the user's own value is
    kept in ``<name>_ORIG`` (restored here) or there was none (removed). ``PYINSTALLER_RESET_ENVIRONMENT=1``
    makes the relaunched onefile build extract afresh instead of reusing the old folder."""
    env = dict(os.environ if env is None else env)
    for name in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH'):
        original = env.pop(name + '_ORIG', None)
        if original is not None:
            env[name] = original
        else:
            env.pop(name, None)
    env['PYINSTALLER_RESET_ENVIRONMENT'] = '1'
    return env


def handoff_command(platform, script_path):
    """The argv that runs a written hand-off script."""
    return ['cmd.exe', '/c', str(script_path)] if platform == 'windows' else ['/bin/sh', str(script_path)]


# ---------------------------------------------------------------- update end-to-end test (CI only)
# The CI update test (src/mobile/ci/updater_e2e.py) runs a built app's real update path against a feed it serves
# itself. Only the test sets these variables; the apps never set them, and without them nothing below changes
# what the updater does.
#: A loopback URL (http://127.0.0.1|localhost|[::1][:port]/...) or a local folder / file:// URL holding
#: latest.json (one release in GitHub's API shape) and releases.json (a list). Any other value is ignored.
TEST_FEED_ENV = 'GLOSSARION_UPDATE_TEST_FEED'
#: With an accepted feed: the version the app pretends to run (the update check compares against it).
TEST_VERSION_ENV = 'GLOSSARION_UPDATE_TEST_VERSION'
#: '1' (or the PySide app's --update-selftest switch): check, pick, download, verify, install and restart
#: without asking, then the restarted app writes the marker file and exits. Needs an accepted feed.
SELFTEST_ENV = 'GLOSSARION_UPDATE_SELFTEST'
SELFTEST_FLAG = '--update-selftest'
#: The absolute path of the marker file the restarted app writes (JSON, see write_selftest_marker).
SELFTEST_MARKER_ENV = 'GLOSSARION_UPDATE_SELFTEST_MARKER'
#: Set by the self-test before it starts the hand-off, so a restarted app that inherits the environment never
#: installs again (the macOS app restarted through `open` inherits nothing and reads the relaunch record).
SELFTEST_PHASE_ENV = 'GLOSSARION_UPDATE_SELFTEST_PHASE'
TEST_FEED_LATEST = 'latest.json'
TEST_FEED_RELEASES = 'releases.json'
#: The self-test's note for the restarted app, written beside it (PySide: next to the executable; Flet Mini:
#: its data folder) right before the hand-off starts.
RELAUNCH_RECORD = 'update_selftest_relaunch.json'
#: A relaunch record older than this is stale (an aborted run) and ignored.
RELAUNCH_RECORD_MAX_AGE = 900
_LOOPBACK_HOSTS = ('127.0.0.1', 'localhost', '::1')


def update_test_feed(environ=None):
    """The accepted test feed as a base URL ending in '/', else None. Accepted: http on a loopback host (no
    credentials), or an existing local folder (a path or a file:// URL without a host). Everything else, an
    https URL or another host included, is ignored, so the normal updater stays in force."""
    raw = str((os.environ if environ is None else environ).get(TEST_FEED_ENV) or '').strip()
    if not raw:
        return None
    if os.path.isabs(raw):
        path = raw
    else:
        try:
            parts = urlparse(raw)
            host, _port = parts.hostname, parts.port
        except ValueError:
            return None
        if parts.scheme == 'http':
            if host not in _LOOPBACK_HOSTS or parts.username or parts.password or parts.query or parts.fragment:
                return None
            return raw if raw.endswith('/') else raw + '/'
        if parts.scheme != 'file' or parts.netloc not in ('', 'localhost'):
            return None
        from urllib.request import url2pathname
        path = url2pathname(parts.path)
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return None
    import pathlib
    return pathlib.Path(path).as_uri().rstrip('/') + '/'


def under_test_feed(url, environ=None):
    """``url`` lies under the accepted test feed (same scheme, host and port; a path below the feed's, no ``..``)."""
    feed = update_test_feed(environ)
    if not feed or not isinstance(url, str):
        return False
    try:
        base, target = urlparse(feed), urlparse(url)
        same_origin = (base.scheme, base.hostname, base.port) == (target.scheme, target.hostname, target.port)
    except ValueError:
        return False
    segments = target.path.split('/')
    return (same_origin and not target.username and not target.password and '..' not in segments
            and '%2e' not in target.path.lower() and target.path.startswith(base.path))


def pretend_current_version(real_version, environ=None):
    """The version the update check compares against: GLOSSARION_UPDATE_TEST_VERSION while a test feed is
    accepted (and the value is a version), else ``real_version``."""
    environ = os.environ if environ is None else environ
    pretend = str(environ.get(TEST_VERSION_ENV) or '').strip()
    if pretend and update_test_feed(environ):
        try:
            version.Version(pretend.removeprefix('v'))
            return pretend.removeprefix('v')
        except version.InvalidVersion:
            pass
    return real_version


def selftest_requested(argv=None, environ=None):
    """The update self-test switch is on (--update-selftest or GLOSSARION_UPDATE_SELFTEST=1)."""
    environ = os.environ if environ is None else environ
    return SELFTEST_FLAG in (sys.argv if argv is None else argv) or str(environ.get(SELFTEST_ENV) or '') == '1'


def selftest_marker_path(environ=None):
    """The marker path of an update self-test: absolute, with an accepted feed; else None."""
    environ = os.environ if environ is None else environ
    marker = str(environ.get(SELFTEST_MARKER_ENV) or '').strip()
    return marker if marker and os.path.isabs(marker) and update_test_feed(environ) else None


def _write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp = path + '.tmp'
    with open(temp, 'w', encoding='utf-8') as stream:
        json.dump(data, stream, indent=1, sort_keys=True)
    os.replace(temp, path)


def selftest_progress(marker, step, **details):
    """Append a step of the installing (first) app to ``<marker>.first.json`` (what the CI log shows on a failure)."""
    path = marker + '.first.json'
    try:
        with open(path, encoding='utf-8') as stream:
            data = json.load(stream)
    except (OSError, ValueError):
        data = {'pid': os.getpid(), 'steps': []}
    data['steps'].append(dict(details, step=step, at=round(time.time(), 3)))
    _write_json(path, data)


def write_relaunch_record(directory, marker, updated_from, asset_name, tag):
    """The self-test's note for the restarted app (see :data:`RELAUNCH_RECORD`); returns its path."""
    path = os.path.join(directory, RELAUNCH_RECORD)
    _write_json(path, {'schema': 1, 'marker': marker, 'updated_from': str(updated_from), 'asset': str(asset_name),
                       'tag': str(tag), 'pid': os.getpid(), 'written_at': time.time()})
    return path


def take_relaunch_record(directory):
    """Read and delete the relaunch record in ``directory``: the record when it is fresh, written by another
    process and names an absolute marker; else None (a stale or foreign file is removed too)."""
    if not directory:
        return None
    path = os.path.join(directory, RELAUNCH_RECORD)
    try:
        with open(path, encoding='utf-8') as stream:
            record = json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        record = None
    try:
        os.remove(path)
    except OSError:
        pass
    try:
        fresh = 0 <= time.time() - float(record['written_at']) <= RELAUNCH_RECORD_MAX_AGE
        if fresh and int(record['pid']) != os.getpid() and os.path.isabs(str(record['marker'])):
            return record
    except (TypeError, KeyError, ValueError):
        pass
    return None


def write_selftest_marker(marker, record, version_text, executable=None, **details):
    """The restarted app's proof: its version, pid and executable, whether the update's relaunch record was
    there (``launched_by_updater``), and what the record says (the version it updated from, the release file
    and tag, the installing app's pid)."""
    record = record or {}
    data = dict(details, version=str(version_text), pid=os.getpid(),
                executable=os.path.abspath(executable or sys.executable or ''),
                launched_by_updater=bool(record), updated_from=record.get('updated_from'),
                asset=record.get('asset'), tag=record.get('tag'), installer_pid=record.get('pid'),
                written_at=time.time())
    _write_json(marker, data)
    return data


class _LocalFileResponse:
    """The part of ``requests.Response`` the downloader uses, for a file:// URL under a local test feed."""

    status_code = 200

    def __init__(self, url):
        from urllib.request import url2pathname
        self.path = url2pathname(urlparse(url).path)
        if not os.path.isfile(self.path):
            response = requests.Response()
            response.status_code, response.url = 404, url
            raise requests.HTTPError(f'404 test feed file not found: {url}', response=response)
        self.headers = {'Content-Length': str(os.path.getsize(self.path))}
        self._stream = open(self.path, 'rb')

    def iter_content(self, chunk_size=65536):
        return iter(lambda: self._stream.read(chunk_size), b'')

    def raise_for_status(self):
        return None

    def close(self):
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class HeadlessUpdateChecker(UpdateCoreMixin):
    """The ``UpdateCoreMixin`` host without a GUI (the mobile About > Updates screen, tests).

    ``config_host`` is the ``main_gui`` the moved methods use: a ``config`` dict and
    ``save_config(show_message=False)``. The attributes are the ones ``UpdateManager.__init__``
    sets for the moved methods (same defaults: a 30-minute check cache)."""

    def __init__(self, config_host: Any, current_version: str, *, build_variant: Optional[str] = None) -> None:
        self.main_gui = config_host
        self.update_available = False
        self.latest_release = None
        self.all_releases = []
        self._last_check_time = self.main_gui.config.get('last_update_check_time', 0)
        self._check_cache_duration = 1800  # Cache for 30 minutes
        self._build_variant = build_variant if build_variant is not None else self._detect_build_variant()
        self.CURRENT_VERSION = pretend_current_version(str(current_version or "0.0.0"))
