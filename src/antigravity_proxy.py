# antigravity_proxy.py - Antigravity Proxy integration
# Routes requests through Shirochi-stack/antigravity-proxy:
# https://github.com/Shirochi-stack/antigravity-proxy
#
# Glossarion keeps using model names prefixed with "antigravity/".
# This module translates them to the OpenAI-compatible model ids expected by
# Shirochi-stack/antigravity-proxy and exposes the same Python API as the previous
# Antigravity adapter.

"""Antigravity Proxy adapter for Glossarion.

The current upstream proxy is an OpenAI-compatible local server. By default it
listens on http://localhost:3000 and exposes:

  - GET  /api/status
  - GET  /v1/models
  - POST /v1/chat/completions
  - GET  /oauth/start

Glossarion auto-downloads the current upstream proxy archive into the user's
Antigravity proxy data directory and launches that local runtime. This avoids
requiring users of the compiled app to install Git or manually update a checkout.
"""

from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
import zipfile
from typing import Any, Callable, Dict, Iterable, List, Optional
from urllib.parse import quote, urlparse

try:
    import httpx
except ImportError:  # pragma: no cover - fallback path for stripped builds
    httpx = None

import requests

import mobile_runtime

try:  # not bundled on Glossarion Mobile, which never installs or launches the proxy (it uses one on a PC)
    from installer_utils import run_logged_subprocess
except ImportError:  # pragma: no cover - mobile bundle
    run_logged_subprocess = None

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_PROXY_URL = "http://localhost:3000"
#: Glossarion Mobile cannot install or launch the proxy: it uses one running on the user's PC.
MOBILE_PROXY_HINT = ("Antigravity on mobile uses the proxy running on your PC: start it from Glossarion on the PC "
                     "and set its address (e.g. http://192.168.1.10:3000) in Accounts › Antigravity")
PROXY_PACKAGE_NAME = "antigravity-proxy"
PROXY_REPO_URL = "https://github.com/Shirochi-stack/antigravity-proxy"
PROXY_GITHUB_API_MAIN = (
    "https://api.github.com/repos/Shirochi-stack/antigravity-proxy/commits/main"
)
PROXY_GITHUB_RAW_PACKAGE_URL = (
    "https://raw.githubusercontent.com/Shirochi-stack/antigravity-proxy/"
    "{revision}/package.json"
)
PROXY_CODELOAD_URL = "https://codeload.github.com/Shirochi-stack/antigravity-proxy"
PROXY_GITHUB_TAG_ARCHIVE_URL = f"{PROXY_CODELOAD_URL}/zip/refs/tags/{{tag}}"
PROXY_GITHUB_REVISION_ARCHIVE_URL = f"{PROXY_CODELOAD_URL}/zip/{{revision}}"
# Verified in antigravity-proxy-final-main-import.json (2026-10-14).
PROXY_FORK_REPO_URL = "https://gitlab.com/shirochi-stack/antigravity-proxy-fork67"
PROXY_FORK_API_URL = (
    "https://gitlab.com/api/v4/projects/"
    "shirochi-stack%2Fantigravity-proxy-fork67/repository"
)


def _fork_archive_url(ref: str) -> str:
    return f"{PROXY_FORK_API_URL}/archive.zip?sha={quote(ref, safe='')}"


def _fork_package_url(ref: str) -> str:
    return f"{PROXY_FORK_API_URL}/files/package.json/raw?ref={quote(ref, safe='')}"


def _proxy_archive_urls(url: str) -> List[str]:
    """Retry only an equivalent ref on the verified fork; never substitute main."""
    prefix = f"{PROXY_CODELOAD_URL}/zip/"
    if not url.startswith(prefix):
        return [url]
    ref = url[len(prefix):]
    if ref.startswith("refs/tags/"):
        ref = ref[len("refs/tags/"):]
    elif not re.fullmatch(r"[0-9a-fA-F]{40}", ref):
        return [url]
    return [url, _fork_archive_url(ref)]


PROXY_DEFAULT_REVISION = "abc82ce6b756ee1c4d794b9f1599eda9b55730d8"
PROXY_DEFAULT_VERSION = "0.7.7"
PROXY_UPDATE_CHECK_INTERVAL_SECONDS = 300
PROXY_ARCHIVE_DOWNLOAD_TIMEOUT_SECONDS = 90
BUN_NPM_PACKAGE = os.environ.get("ANTIGRAVITY_BUN_PACKAGE", "bun@latest")
BUN_INSTALL_TIMEOUT_SECONDS = 300
RUNTIME_PATCH_VERSION = "2026-12-13-login-expired-v1"

ANTIGRAVITY_SITE_URL = "https://antigravity.google/changelog"
# Oldest app version Google still lists Gemini 4 Argon for (2026-10-21). The proxy floors
# its own version at this too; the fallback only matters when nothing better is found.
ANTIGRAVITY_CLIENT_VERSION_FALLBACK = "2.23.1"

CHAT_COMPLETIONS_ENDPOINT = "/v1/chat/completions"
MODELS_ENDPOINT = "/v1/models"
STATUS_ENDPOINT = "/api/status"
OAUTH_START_ENDPOINT = "/oauth/start"
CLAUDE_MAX_OUTPUT_TOKENS = 64000
# Antigravity's Cloud Code route rejects 65,536 even when the public Gemini model
# advertises that limit. Keep Gemini on the same 64k ceiling to avoid 400s.
GEMINI_MAX_OUTPUT_TOKENS = 64000

# Module-level cancellation flag.
_cancel_event = threading.Event()
_cancel_state_lock = threading.Lock()
_cancel_generation = 0
_active_response_lock = threading.Lock()
_active_responses: Dict[int, Any] = {}

# Module-level proxy subprocess tracking.
_proxy_process: Optional[subprocess.Popen] = None
_proxy_launch_lock = threading.Lock()
_proxy_update_check_lock = threading.Lock()
_proxy_last_update_check_at = 0.0
_proxy_update_retry_blocked = False
# The release the last update check resolved (reported by an explicit refresh).
_proxy_last_release_check: Dict[str, Any] = {}
_proxy_started_callback: Optional[Callable[[], None]] = None
_proxy_started_callback_lock = threading.Lock()

# Auth browser tracking - only open the browser once per session.
_auth_browser_opened = False
_auth_browser_lock = threading.Lock()


def _log_noop(_: str) -> None:
    return None


def set_proxy_started_callback(callback: Optional[Callable[[], None]]) -> None:
    """Register the desktop notification invoked after an auto-launch is healthy."""
    global _proxy_started_callback
    with _proxy_started_callback_lock:
        _proxy_started_callback = callback


def _notify_proxy_started() -> None:
    """Notify the UI without coupling this transport module to Qt."""
    with _proxy_started_callback_lock:
        callback = _proxy_started_callback
    if callback is None:
        return
    try:
        callback()
    except Exception as exc:
        logger.debug("Antigravity proxy-start callback failed: %s", exc)


def _proxy_command_for_humans() -> str:
    return "Glossarion auto-updates Shirochi-stack/antigravity-proxy and launches it locally"


def _get_proxy_data_dir() -> str:
    """Return the stable data/config directory used for auto-launched proxy."""
    return os.environ.get(
        "ANTIGRAVITY_PROXY_DATA_DIR",
        os.path.join(os.path.expanduser("~"), ".config", "antigravity-proxy"),
    )


def _get_proxy_runtime_root(data_dir: str) -> str:
    return os.path.join(data_dir, "runtime")


def _safe_runtime_segment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "runtime"


def _parse_semver(value: str) -> tuple:
    match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", value or "")
    if not match:
        return (0, 0, 0)
    return tuple(int(part) for part in match.groups())


def _version_to_str(version: tuple) -> str:
    return ".".join(str(part) for part in version)


def _github_headers() -> Dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "User-Agent": "Glossarion Antigravity Proxy Updater",
    }


def _proxy_package_payload(revision: str) -> Dict[str, Any]:
    errors = []
    for url in (
        PROXY_GITHUB_RAW_PACKAGE_URL.format(revision=revision),
        _fork_package_url(revision),
    ):
        try:
            response = requests.get(url, headers=_github_headers(), timeout=15)
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("package metadata was not an object")
            return payload
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError("; ".join(errors))


def _raise_for_fork_status(response: Any, ref: str) -> None:
    status = getattr(response, "status_code", None)
    if status in (401, 403, 404):
        raise RuntimeError(
            f"GitLab fallback cannot access requested ref {ref!r} (HTTP {status}). "
            "The fork may be private/inaccessible or the ref may be missing. "
            "No account credentials are bundled and no different ref is substituted."
        )
    response.raise_for_status()


def _latest_fork_release() -> Dict[str, Any]:
    """Resolve the fork's own immutable revision only if GitHub discovery fails."""
    response = requests.get(
        f"{PROXY_FORK_API_URL}/commits/main", headers=_github_headers(), timeout=15
    )
    _raise_for_fork_status(response, "main")
    payload = response.json()
    revision = str(payload.get("id") or "").strip() if isinstance(payload, dict) else ""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("fork returned an invalid commit revision")
    # Never label an unknown fork package with the old GitHub default version.
    response = requests.get(
        _fork_package_url(revision), headers=_github_headers(), timeout=15
    )
    _raise_for_fork_status(response, revision)
    package = response.json()
    version = str(package.get("version") or "") if isinstance(package, dict) else ""
    parsed = _parse_semver(version)
    if parsed == (0, 0, 0):
        raise ValueError("fork returned an invalid package version")
    return {
        "tag": f"main-{revision[:12]}",
        "version": _version_to_str(parsed),
        "archive_url": _fork_archive_url(revision),
        "resolved": True,
    }


def _github_main_revision_from_api() -> str:
    resp = requests.get(PROXY_GITHUB_API_MAIN, headers=_github_headers(), timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    return str(payload.get("sha") or "").strip() if isinstance(payload, dict) else ""


def _github_main_revision_from_git() -> str:
    """Read main's commit from GitHub's git ref advertisement (what ``git ls-remote`` reads).

    The REST API can answer 429 ("temporarily being throttled"); without this the
    update check fell through to the GitLab fork, whose main is an older snapshot.
    """
    resp = requests.get(
        f"{PROXY_REPO_URL}.git/info/refs",
        params={"service": "git-upload-pack"},
        headers={"User-Agent": _github_headers()["User-Agent"]},
        timeout=15,
    )
    resp.raise_for_status()
    match = re.search(rb"([0-9a-f]{40}) refs/heads/main[\x00\n]", resp.content)
    if not match:
        raise ValueError("GitHub did not advertise refs/heads/main")
    return match.group(1).decode("ascii")


def _latest_proxy_release() -> Dict[str, Any]:
    """Return the current Shirochi-stack fork revision via GitHub HTTPS APIs."""
    override = os.environ.get("ANTIGRAVITY_PROXY_TAG", "").strip()
    if not override:
        version_override = os.environ.get("ANTIGRAVITY_PROXY_VERSION", "").strip()
        if version_override:
            override = version_override if version_override.startswith("v") else f"v{version_override}"

    if override:
        tag = override
        return {
            "tag": tag,
            "version": _version_to_str(_parse_semver(tag)),
            "archive_url": PROXY_GITHUB_TAG_ARCHIVE_URL.format(tag=tag),
            "resolved": True,
            # A user pin may deliberately go back to an older proxy.
            "pinned": True,
        }

    for resolve_revision in (_github_main_revision_from_api, _github_main_revision_from_git):
        try:
            revision = resolve_revision()
        except Exception as exc:
            logger.debug("Could not resolve the latest Antigravity proxy fork revision: %s", exc)
            continue
        if re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            version = PROXY_DEFAULT_VERSION
            try:
                package_payload = _proxy_package_payload(revision)
                package_version = str(
                    package_payload.get("version") or ""
                ).strip() if isinstance(package_payload, dict) else ""
                parsed_version = _parse_semver(package_version)
                if parsed_version != (0, 0, 0):
                    version = _version_to_str(parsed_version)
            except Exception as exc:
                logger.debug("Could not resolve Antigravity proxy package version: %s", exc)
            return {
                "tag": f"main-{revision[:12]}",
                "version": version,
                "archive_url": PROXY_GITHUB_REVISION_ARCHIVE_URL.format(revision=revision),
                "resolved": True,
            }

    try:
        return _latest_fork_release()
    except Exception as exc:
        logger.debug("Could not resolve the fallback Antigravity proxy revision: %s", exc)

    return {
        "tag": f"main-{PROXY_DEFAULT_REVISION[:12]}",
        "version": PROXY_DEFAULT_VERSION,
        "archive_url": PROXY_GITHUB_REVISION_ARCHIVE_URL.format(
            revision=PROXY_DEFAULT_REVISION
        ),
        "resolved": False,
    }


def _latest_proxy_version() -> str:
    return _latest_proxy_release()["version"]


def _absolute_url(base_url: str, value: str) -> str:
    if value.startswith("http://") or value.startswith("https://"):
        return value
    parsed = urlparse(base_url)
    return f"{parsed.scheme}://{parsed.netloc}/{value.lstrip('/')}"


def _script_urls_from_html(base_url: str, html: str) -> List[str]:
    urls: List[str] = []
    for match in re.finditer(r"""(?:src|href)=["']([^"']+\.js)["']""", html or "", re.IGNORECASE):
        url = _absolute_url(base_url, match.group(1))
        if url not in urls:
            urls.append(url)
    return urls


def _extract_antigravity_versions(text: str) -> List[str]:
    versions = []
    patterns = [
        r"antigravity-hub/(\d+\.\d+\.\d+)-",
        r"version:\s*[\"'](\d+\.\d+\.\d+)<br>",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text or "", re.IGNORECASE):
            versions.append(match.group(1))
    return versions


def _installed_antigravity_app_version() -> Optional[str]:
    """Return the file version of the locally installed Antigravity app, if any (Windows)."""
    if sys.platform != "win32":
        return None
    exe = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "antigravity", "Antigravity.exe")
    if not os.path.isfile(exe):
        return None
    try:
        import ctypes
        from ctypes import wintypes

        version_dll = ctypes.WinDLL("version")
        size = version_dll.GetFileVersionInfoSizeW(exe, None)
        if not size:
            return None
        data = ctypes.create_string_buffer(size)
        if not version_dll.GetFileVersionInfoW(exe, 0, size, data):
            return None
        info = ctypes.c_void_p()
        length = wintypes.UINT()
        if not version_dll.VerQueryValueW(data, "\\", ctypes.byref(info), ctypes.byref(length)):
            return None
        # VS_FIXEDFILEINFO: dwFileVersionMS / dwFileVersionLS follow two DWORD header fields.
        fixed = ctypes.cast(info, ctypes.POINTER(wintypes.DWORD * 4)).contents
        major, minor, patch = fixed[2] >> 16, fixed[2] & 0xFFFF, fixed[3] >> 16
        return f"{major}.{minor}.{patch}"
    except Exception as exc:
        logger.debug("Could not read installed Antigravity app version: %s", exc)
        return None


def _latest_antigravity_client_version() -> str:
    """Resolve the current official Antigravity app version for request headers."""
    override = os.environ.get("ANTIGRAVITY_CLIENT_VERSION", "").strip()
    if override:
        return override.lstrip("v")

    # The changelog page is now rendered by JavaScript, so scraping often finds nothing;
    # the installed app's version is what Google currently accepts from this machine.
    installed = _installed_antigravity_app_version()
    candidates_found = [installed] if installed else []
    try:
        resp = requests.get(ANTIGRAVITY_SITE_URL, timeout=15)
        resp.raise_for_status()
        html = resp.text or ""
        candidates = _extract_antigravity_versions(html)

        for url in _script_urls_from_html(ANTIGRAVITY_SITE_URL, html)[:8]:
            try:
                script_resp = requests.get(url, timeout=15)
                script_resp.raise_for_status()
                candidates.extend(_extract_antigravity_versions(script_resp.text or ""))
            except Exception:
                continue

        candidates_found.extend(candidates)
    except Exception as exc:
        logger.debug("Could not resolve official Antigravity client version: %s", exc)

    if candidates_found:
        return max(candidates_found, key=_parse_semver)
    return ANTIGRAVITY_CLIENT_VERSION_FALLBACK


def _write_proxy_runtime_package_json(data_dir: str, version: Optional[str] = None) -> None:
    package_json = os.path.join(data_dir, "package.json")
    version = version or _latest_proxy_version()
    try:
        existing: Dict[str, Any] = {}
        if os.path.exists(package_json):
            with open(package_json, "r", encoding="utf-8") as f:
                existing = json.load(f)

        desired = {
            **existing,
            "name": PROXY_PACKAGE_NAME,
            "private": True,
            "version": version,
        }

        if existing != desired:
            with open(package_json, "w", encoding="utf-8") as f:
                json.dump(desired, f, indent=2)
    except Exception as exc:
        logger.debug("Could not update Antigravity proxy package.json: %s", exc)


def _patch_runtime_package_json(runtime_dir: str, version: str) -> None:
    from proxy_token_storage import patch_antigravity
    patch_antigravity(runtime_dir)
    package_json = os.path.join(runtime_dir, "package.json")
    with open(package_json, "r", encoding="utf-8") as f:
        package_data = json.load(f)

    package_data["name"] = PROXY_PACKAGE_NAME
    package_data["version"] = version

    with open(package_json, "w", encoding="utf-8") as f:
        json.dump(package_data, f, indent=2)
        f.write("\n")


def _patch_runtime_antigravity_client_version(runtime_dir: str, version: str) -> bool:
    headers_path = os.path.join(runtime_dir, "src", "utils", "headers.ts")
    if not os.path.exists(headers_path):
        return False

    with open(headers_path, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = r'const\s+ANTIGRAVITY_VERSION\s*=\s*["\']([^"\']+)["\'];'
    match = re.search(pattern, content)
    if not match:
        return False
    # Never downgrade: the proxy repo ships the version Google currently accepts, and a
    # stale value here hides newer models (Gemini 4 Argon needs 2.23.1+).
    if _parse_semver(match.group(1)) >= _parse_semver(version):
        return True

    updated, count = re.subn(
        pattern,
        f'const ANTIGRAVITY_VERSION = "{version}";',
        content,
        count=1,
    )

    if count:
        with open(headers_path, "w", encoding="utf-8") as f:
            f.write(updated)

    return bool(count)


def _patch_runtime_finish_reason_mapping(runtime_dir: str) -> bool:
    """Keep Google finish reasons truthful when converting to OpenAI chunks."""
    transform_path = os.path.join(runtime_dir, "src", "utils", "transform.ts")
    if not os.path.exists(transform_path):
        return False

    with open(transform_path, "r", encoding="utf-8") as f:
        content = f.read()

    updated = content
    changed = False

    finish_reason_source = (
        "  const finishReason = candidate.finishReason ?? candidate.finish_reason ?? "
        "candidate.finishReasonEnum ?? candidate.finish_reason_enum;"
    )
    if finish_reason_source not in updated:
        updated, count = re.subn(
            r'  const finishReason = candidate\.finishReason;',
            finish_reason_source,
            updated,
            count=1,
        )
        changed = changed or count > 0

    marker = "const finishReasonCode = Number(finishReason);"
    replacement = '''  let openaiFinishReason: string | null = null;
  if (finishReason !== undefined && finishReason !== null) {
    const finishReasonText = String(finishReason);
    const finishReasonUpper = finishReasonText.toUpperCase();
    const finishReasonCode = Number(finishReason);
    if (toolCalls.length > 0 || hasPriorToolCalls) {
      openaiFinishReason = "tool_calls";
    } else if (finishReasonCode === 2 || (finishReasonUpper.includes("MAX") && finishReasonUpper.includes("TOKEN"))) {
      openaiFinishReason = "length";
    } else if (finishReasonCode === 1 || finishReasonUpper === "STOP" || finishReasonUpper.endsWith("_STOP")) {
      openaiFinishReason = "stop";
    } else if (
      finishReasonCode === 3 ||
      finishReasonCode === 4 ||
      finishReasonCode === 6 ||
      finishReasonCode === 7 ||
      finishReasonCode === 8 ||
      finishReasonUpper.includes("SAFETY") ||
      finishReasonUpper.includes("RECITATION") ||
      finishReasonUpper.includes("BLOCK") ||
      finishReasonUpper.includes("PROHIBITED") ||
      finishReasonUpper.includes("SPII")
    ) {
      openaiFinishReason = "content_filter";
    } else if (finishReasonCode === 9 || finishReasonUpper.includes("MALFORMED_FUNCTION_CALL")) {
      openaiFinishReason = "tool_calls";
    } else {
      openaiFinishReason = finishReasonText.toLowerCase();
    }
  }'''

    if marker not in updated:
        updated, count = re.subn(
            r'  let openaiFinishReason: string \| null = null;\n'
            r'  if \(finishReason\) \{\n'
            r'    if \(toolCalls\.length > 0 \|\| hasPriorToolCalls\) \{\n'
            r'      openaiFinishReason = "tool_calls";\n'
            r'    \} else if \(finishReason === "STOP"\) \{\n'
            r'      openaiFinishReason = "stop";\n'
            r'    \} else if \(finishReason === "MAX_TOKENS"\) \{\n'
            r'      openaiFinishReason = "length";\n'
            r'    \} else if \(finishReason === "SAFETY"\) \{\n'
            r'      openaiFinishReason = "content_filter";\n'
            r'    \} else if \(finishReason === "MALFORMED_FUNCTION_CALL"\) \{\n'
            r'      openaiFinishReason = "tool_calls";\n'
            r'    \} else \{\n'
            r'      openaiFinishReason = "stop";\n'
            r'    \}\n'
            r'  \}',
            replacement,
            updated,
            count=1,
        )
        changed = changed or count > 0

        if count == 0:
            # Newer fork revisions may already wrap the provider finish reason
            # with an explicit prompt-block branch. Patch the nested candidate
            # mapping without removing that concrete content-filter handling.
            nested_replacement = replacement.replace(
                "  let openaiFinishReason: string | null = null;\n  if",
                "  } else if",
                1,
            )
            updated, count = re.subn(
                r'  \} else if \(finishReason\) \{\n'
                r'    if \(toolCalls\.length > 0 \|\| hasPriorToolCalls\) \{\n'
                r'      openaiFinishReason = "tool_calls";\n'
                r'    \} else if \(finishReason === "STOP"\) \{\n'
                r'      openaiFinishReason = "stop";\n'
                r'    \} else if \(finishReason === "MAX_TOKENS"\) \{\n'
                r'      openaiFinishReason = "length";\n'
                r'    \} else if \(finishReason === "SAFETY"\) \{\n'
                r'      openaiFinishReason = "content_filter";\n'
                r'    \} else if \(finishReason === "MALFORMED_FUNCTION_CALL"\) \{\n'
                r'      openaiFinishReason = "tool_calls";\n'
                r'    \} else \{\n'
                r'      openaiFinishReason = "stop";\n'
                r'    \}\n'
                r'  \}',
                nested_replacement,
                updated,
                count=1,
            )
            changed = changed or count > 0

    if changed:
        with open(transform_path, "w", encoding="utf-8") as f:
            f.write(updated)

    return marker in updated and finish_reason_source in updated


def _patch_runtime_prompt_block_finish_reason(runtime_dir: str) -> bool:
    """Map Google's concrete prompt-block metadata to content_filter."""
    transform_path = os.path.join(runtime_dir, "src", "utils", "transform.ts")
    if not os.path.exists(transform_path):
        return False

    with open(transform_path, "r", encoding="utf-8") as f:
        updated = f.read()

    changed = False
    prompt_block_marker = "const hasPromptBlock = Boolean(promptBlockReasonText)"
    if prompt_block_marker not in updated:
        needle = (
            '  const requestIdActual = requestId || "chatcmpl-" + '
            'Math.random().toString(36).substring(7);\n'
        )
        insertion = needle + '''  const promptFeedback = data.promptFeedback || data.prompt_feedback ||
                         googleData.promptFeedback || googleData.prompt_feedback;
  const promptBlockReason = promptFeedback?.blockReason ?? promptFeedback?.block_reason;
  const promptBlockReasonText = promptBlockReason === undefined || promptBlockReason === null
    ? ""
    : String(promptBlockReason).trim();
  const promptBlockReasonUpper = promptBlockReasonText.toUpperCase();
  const promptBlockReasonCode = Number(promptBlockReason);
  const hasPromptBlock = Boolean(promptBlockReasonText) &&
                         promptBlockReasonCode !== 0 &&
                         !promptBlockReasonUpper.includes("UNSPECIFIED");
  const promptBlockMessage = promptFeedback?.blockReasonMessage ?? promptFeedback?.block_reason_message;
'''
        if needle in updated:
            updated = updated.replace(needle, insertion, 1)
            changed = True

    no_candidate_marker = 'provider_block_reason: promptBlockReasonText'
    if no_candidate_marker not in updated:
        needle = '  if (!data.candidates || data.candidates.length === 0) {\n'
        insertion = needle + '''    if (hasPromptBlock) {
      return {
        id: requestIdActual,
        object: "chat.completion.chunk",
        created: Math.floor(Date.now() / 1000),
        model: model,
        choices: [{
          index: 0,
          delta: {},
          finish_reason: "content_filter"
        }],
        usage: usage,
        provider_finish_reason: null,
        provider_block_reason: promptBlockReasonText,
        provider_block_message: promptBlockMessage
      };
    }
'''
        if needle in updated:
            updated = updated.replace(needle, insertion, 1)
            changed = True

    candidate_safety_marker = "const hasBlockedCandidateSafetyRating"
    if candidate_safety_marker not in updated:
        finish_reason_line = re.search(
            r'^(  const finishReason = candidate\.[^\n]+;\n)',
            updated,
            re.MULTILINE,
        )
        if finish_reason_line:
            insertion = finish_reason_line.group(1) + '''  const candidateSafetyRatings = candidate.safetyRatings || candidate.safety_ratings || [];
  const hasBlockedCandidateSafetyRating = Array.isArray(candidateSafetyRatings) &&
    candidateSafetyRatings.some((rating: any) =>
      rating?.blocked === true || String(rating?.blocked).toLowerCase() === "true"
    );
'''
            updated = (
                updated[:finish_reason_line.start()]
                + insertion
                + updated[finish_reason_line.end():]
            )
            changed = True

    old_empty_guard = "  if (parts.length === 0 && !finishReason && !usage) return null;"
    new_empty_guard = (
        "  if (parts.length === 0 && !finishReason && !usage && "
        "!hasPromptBlock && !hasBlockedCandidateSafetyRating) return null;"
    )
    if new_empty_guard not in updated and old_empty_guard in updated:
        updated = updated.replace(old_empty_guard, new_empty_guard, 1)
        changed = True

    mapping_markers = (
        'if (hasPromptBlock || hasBlockedCandidateSafetyRating) {',
        (
            'if (hasPromptBlock || hasBlockedCandidateSafetyRating || '
            'hasCanonicalGooglePolicyBlock) {'
        ),
    )
    if not any(marker in updated for marker in mapping_markers):
        mapping_patterns = (
            '  let openaiFinishReason: string | null = null;\n'
            '  if (finishReason !== undefined && finishReason !== null) {',
            '  let openaiFinishReason: string | null = null;\n'
            '  if (finishReason) {',
        )
        for needle in mapping_patterns:
            if needle in updated:
                replacement = (
                    '  let openaiFinishReason: string | null = null;\n'
                    '  if (hasPromptBlock || hasBlockedCandidateSafetyRating) {\n'
                    '    openaiFinishReason = "content_filter";\n'
                    '  } else if' + needle.split('\n  if', 1)[1]
                )
                updated = updated.replace(needle, replacement, 1)
                changed = True
                break

    provider_metadata_marker = "provider_block_reason: hasPromptBlock"
    if provider_metadata_marker not in updated:
        needle = "    usage: usage,\n    _signature: extractedSignature,"
        replacement = '''    usage: usage,
    provider_finish_reason: finishReason ?? null,
    provider_block_reason: hasPromptBlock
      ? promptBlockReasonText
      : (hasBlockedCandidateSafetyRating ? "SAFETY_RATING_BLOCKED" : null),
    provider_block_message: promptBlockMessage,
    _signature: extractedSignature,'''
        if needle in updated:
            updated = updated.replace(needle, replacement, 1)
            changed = True

    if changed:
        with open(transform_path, "w", encoding="utf-8") as f:
            f.write(updated)

    required_markers = (
        prompt_block_marker,
        no_candidate_marker,
        candidate_safety_marker,
        new_empty_guard,
        provider_metadata_marker,
    )
    return (
        all(marker in updated for marker in required_markers)
        and any(marker in updated for marker in mapping_markers)
    )


def _patch_runtime_account_reset_support(runtime_dir: str) -> bool:
    """Ensure proxy reset endpoints clear stale unsupported-model flags."""
    patches = [
        (
            os.path.join(runtime_dir, "src", "server.ts"),
            "acc.modelScores = {};\n            acc.history = [];",
            "acc.modelScores = {};\n            acc.capabilities = {};\n            acc.history = [];",
            "acc.capabilities = {};",
        ),
        (
            os.path.join(runtime_dir, "src", "auth", "manager.ts"),
            "account.modelScores = {};\n        account.history = [];",
            "account.modelScores = {};\n        account.capabilities = {};\n        account.history = [];",
            "account.capabilities = {};",
        ),
    ]

    ok = True
    for path, needle, replacement, marker in patches:
        if not os.path.exists(path):
            ok = False
            continue
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        updated = content
        if marker not in updated and needle in updated:
            updated = updated.replace(needle, replacement, 1)
            with open(path, "w", encoding="utf-8") as f:
                f.write(updated)
        ok = ok and marker in updated
    return ok


def _patch_runtime_forced_account_support(runtime_dir: str) -> bool:
    """Allow Glossarion to route antigravityN/ prefixes to proxy account slots."""
    server_path = os.path.join(runtime_dir, "src", "server.ts")
    manager_path = os.path.join(runtime_dir, "src", "auth", "manager.ts")
    if not os.path.exists(server_path) or not os.path.exists(manager_path):
        return False

    with open(manager_path, "r", encoding="utf-8") as f:
        manager = f.read()

    manager_marker = "export async function getAccountByEmail"
    if manager_marker not in manager:
        needle = "export function getAccounts() { return accounts; }\n"
        replacement = (
            needle
            + "\n"
            + "export async function getAccountByEmail(email: string): Promise<AntigravityAccount | null> {\n"
            + "  const normalized = (email || \"\").trim().toLowerCase();\n"
            + "  if (!normalized) return null;\n"
            + "  const account = accounts.find(a => a.email.toLowerCase() === normalized);\n"
            + "  if (!account || !account.refreshToken || account.challenge) return null;\n"
            + "  return await ensureAccountReady(account);\n"
            + "}\n"
        )
        if needle not in manager:
            return False
        manager = manager.replace(needle, replacement, 1)
        with open(manager_path, "w", encoding="utf-8") as f:
            f.write(manager)

    with open(server_path, "r", encoding="utf-8") as f:
        server = f.read()

    if "getAccountByEmail" not in server:
        server = server.replace(
            "getAccounts, removeAccount",
            "getAccounts, getAccountByEmail, removeAccount",
            1,
        )

    if "forcedAccountEmail" not in server:
        forced_declaration = (
            '      const forcedAccountEmail = (req.headers.get("x-antigravity-account") '
            '|| url.searchParams.get("antigravity_account") || "").trim().toLowerCase();'
        )
        rotation_needle = (
            '      const requestedRotation = req.headers.get("x-antigravity-rotation")'
            '?.trim().toLowerCase();'
        )
        legacy_client_needle = (
            '      const clientId = req.headers.get("x-client-id") || '
            'url.searchParams.get("client_id") || "unknown";'
        )
        if rotation_needle in server:
            server = server.replace(
                rotation_needle,
                forced_declaration + "\n" + rotation_needle,
                1,
            )
        elif legacy_client_needle in server:
            server = server.replace(
                legacy_client_needle,
                legacy_client_needle + "\n" + forced_declaration,
                1,
            )
        else:
            return False

    if "Forced account" not in server:
        account_select_variants = (
            (
                '            let account = await getBestAccount(useCliPool ? "cli" : "sandbox", openaiBody.model, clientId, triedEmails, true, forceRoundRobin);',
                '                : await getBestAccount(useCliPool ? "cli" : "sandbox", openaiBody.model, clientId, triedEmails, true, forceRoundRobin);',
            ),
            (
                '            let account = await getBestAccount(useCliPool ? "cli" : "sandbox", openaiBody.model, clientId, triedEmails, true);',
                '                : await getBestAccount(useCliPool ? "cli" : "sandbox", openaiBody.model, clientId, triedEmails, true);',
            ),
        )
        for old_select, fallback_select in account_select_variants:
            if old_select not in server:
                continue
            new_select = (
                '            let account = forcedAccountEmail\n'
                '                ? await getAccountByEmail(forcedAccountEmail)\n'
                f'{fallback_select}\n'
                '            if (forcedAccountEmail && account) {\n'
                '                console.log(`[Account] Forced account ${account.email} via X-Antigravity-Account`);\n'
                '            }'
            )
            server = server.replace(old_select, new_select, 1)
            break

    server = server.replace(
        "if (!account && !isSandboxOnlyModel && !isCliOnlyModel) {",
        "if (!account && !forcedAccountEmail && !isSandboxOnlyModel && !isCliOnlyModel) {",
        1,
    )
    for fallback_suffix in (", forceRoundRobin", ""):
        old_fallback = (
            "if (!account) {\n"
            "                account = await getBestAccount(useCliPool ? \"cli\" : \"sandbox\", "
            "openaiBody.model, clientId, triedEmails, false"
            f"{fallback_suffix});\n"
            "            }"
        )
        if old_fallback in server:
            server = server.replace(
                old_fallback,
                old_fallback.replace("if (!account)", "if (!account && !forcedAccountEmail)"),
                1,
            )
            break
    # A forced account cannot rotate to another account, so repeating the same
    # exhausted request only delays the caller and creates a second retry count.
    server = server.replace(
        "while (attempts < MAX_ATTEMPTS) {",
        "while (attempts < (forcedAccountEmail ? 1 : MAX_ATTEMPTS)) {",
        1,
    )

    with open(server_path, "w", encoding="utf-8") as f:
        f.write(server)

    return (
        manager_marker in manager
        and "getAccounts, getAccountByEmail, removeAccount" in server
        and "forcedAccountEmail" in server
        and "Forced account" in server
        and "!account && !forcedAccountEmail" in server
        and "forcedAccountEmail ? 1 : MAX_ATTEMPTS" in server
    )


def _patch_runtime_selected_account_header(runtime_dir: str) -> bool:
    """Expose the account selected by automatic rotation on proxy responses."""
    server_path = os.path.join(runtime_dir, "src", "server.ts")
    if not os.path.exists(server_path):
        return False

    with open(server_path, "r", encoding="utf-8") as f:
        server = f.read()

    marker = '"X-Antigravity-Account": account.email'
    streaming_needle = '                    "X-Antigravity-Attempts": attempts.toString()\n'
    streaming_replacement = (
        '                    "X-Antigravity-Attempts": attempts.toString(),\n'
        '                    "X-Antigravity-Account": account.email\n'
    )
    if marker not in server and streaming_needle in server:
        server = server.replace(streaming_needle, streaming_replacement, 1)

    non_streaming_needle = (
        '                       "X-Antigravity-Attempts": attempts.toString()\n'
    )
    non_streaming_replacement = (
        '                       "X-Antigravity-Attempts": attempts.toString(),\n'
        '                       "X-Antigravity-Account": account.email\n'
    )
    if server.count(marker) < 2 and non_streaming_needle in server:
        server = server.replace(non_streaming_needle, non_streaming_replacement, 1)

    with open(server_path, "w", encoding="utf-8") as f:
        f.write(server)

    return server.count(marker) >= 2


def _patch_runtime_auto_rotation_support(runtime_dir: str) -> bool:
    """Make antigravity0/ requests bypass sticky selection and round-robin."""
    server_path = os.path.join(runtime_dir, "src", "server.ts")
    manager_path = os.path.join(runtime_dir, "src", "auth", "manager.ts")
    if not os.path.exists(server_path) or not os.path.exists(manager_path):
        return False

    with open(server_path, "r", encoding="utf-8") as f:
        server = f.read()
    with open(manager_path, "r", encoding="utf-8") as f:
        manager = f.read()

    server_marker = 'const forceRoundRobin = requestedRotation === "round-robin";'
    if server_marker not in server:
        client_needle = (
            '      const clientId = req.headers.get("x-client-id") || '
            'url.searchParams.get("client_id") || "unknown";\n'
        )
        client_replacement = (
            '      const requestedRotation = req.headers.get("x-antigravity-rotation")'
            '?.trim().toLowerCase();\n'
            '      const forceRoundRobin = requestedRotation === "round-robin";\n'
            '      const clientId = forceRoundRobin\n'
            '        ? undefined\n'
            '        : req.headers.get("x-client-id") || '
            'url.searchParams.get("client_id") || "unknown";\n'
        )
        if client_needle in server:
            server = server.replace(client_needle, client_replacement, 1)

        server = server.replace(
            '      const userIdent = openaiBody.user || clientId;\n',
            '      const userIdent = openaiBody.user || clientId || "automatic-rotation";\n',
            1,
        )
        server = server.replace(
            'clientId, triedEmails, true)',
            'clientId, triedEmails, true, forceRoundRobin)',
        )
        server = server.replace(
            'clientId, triedEmails, false)',
            'clientId, triedEmails, false, forceRoundRobin)',
        )

    manager_marker = "export function selectRoundRobinCandidate"
    if manager_marker not in manager:
        sticky_map_needle = 'const clientStickyMap = new Map<string, string>();\n'
        if sticky_map_needle in manager:
            manager = manager.replace(
                sticky_map_needle,
                sticky_map_needle + 'const roundRobinLastEmail = new Map<string, string>();\n',
                1,
            )

        signature = (
            "export async function getBestAccount(pool?: 'cli' | 'sandbox', "
            "model?: string, clientId?: string, excludeEmails: string[] = [], "
            "skipRescue: boolean = false): Promise<AntigravityAccount | null> {"
        )
        replacement = '''export function selectRoundRobinCandidate<T extends { email: string }>(candidates: T[], rotationKey: string): T | null {
  if (candidates.length === 0) return null;

  const lastEmail = roundRobinLastEmail.get(rotationKey);
  const lastIndex = lastEmail ? candidates.findIndex(candidate => candidate.email === lastEmail) : -1;
  const selected = candidates[(lastIndex + 1) % candidates.length];
  roundRobinLastEmail.set(rotationKey, selected.email);
  return selected;
}

export async function getBestAccount(pool?: 'cli' | 'sandbox', model?: string, clientId?: string, excludeEmails: string[] = [], skipRescue: boolean = false, forceRoundRobin: boolean = false): Promise<AntigravityAccount | null> {'''
        if signature in manager:
            manager = manager.replace(signature, replacement, 1)

        selection_needle = (
            '    if (candidates.length === 0) return null;\n'
            '    \n'
            '    if (clientId && excludeEmails.length === 0) {'
        )
        selection_replacement = (
            '    if (candidates.length === 0) return null;\n\n'
            '    if (forceRoundRobin) {\n'
            '      const selected = selectRoundRobinCandidate(candidates, `${pool}|${family}`);\n'
            '      return selected ? await ensureAccountReady(selected) : null;\n'
            '    }\n'
            '    \n'
            '    if (clientId && excludeEmails.length === 0) {'
        )
        if selection_needle in manager:
            manager = manager.replace(selection_needle, selection_replacement, 1)

    with open(server_path, "w", encoding="utf-8") as f:
        f.write(server)
    with open(manager_path, "w", encoding="utf-8") as f:
        f.write(manager)

    return (
        server_marker in server
        and server.count("forceRoundRobin)") >= 3
        and manager_marker in manager
        and "if (forceRoundRobin)" in manager
    )


def _patch_runtime_verbose_access_denied(runtime_dir: str) -> bool:
    """Return the upstream Google error details instead of only unknown_error."""
    server_path = os.path.join(runtime_dir, "src", "server.ts")
    errors_path = os.path.join(runtime_dir, "src", "utils", "errors.ts")
    if not os.path.exists(server_path) or not os.path.exists(errors_path):
        return False

    with open(errors_path, "r", encoding="utf-8") as f:
        errors = f.read()

    quota_needle = (
        '      if (err.status === "RESOURCE_EXHAUSTED" || err.message?.includes("quota")) {\n'
        '        isQuotaExhausted = true;\n'
        '        reason = "quota_exhausted";\n'
        '        status = 429;\n'
        '      }\n'
    )
    quota_replacement = (
        '      const combinedErrorText = `${err.status || ""} ${err.message || ""} ${body || ""}`.toLowerCase();\n'
        '      if (\n'
        '        err.status === "RESOURCE_EXHAUSTED" ||\n'
        '        combinedErrorText.includes("quota") ||\n'
        '        combinedErrorText.includes("rate limit") ||\n'
        '        combinedErrorText.includes("rate_limit") ||\n'
        '        combinedErrorText.includes("resource exhausted") ||\n'
        '        combinedErrorText.includes("too many requests") ||\n'
        '        combinedErrorText.includes("retry after") ||\n'
        '        combinedErrorText.includes("reset after") ||\n'
        '        combinedErrorText.includes("cooldown")\n'
        '      ) {\n'
        '        isQuotaExhausted = true;\n'
        '        reason = "quota_exhausted";\n'
        '        status = 429;\n'
        '      }\n'
    )
    if "combinedErrorText" not in errors and quota_needle in errors:
        errors = errors.replace(quota_needle, quota_replacement, 1)

    detail_needle = (
        '          if (detail.reason === "RATE_LIMIT_EXCEEDED") {\n'
        '            isQuotaExhausted = true;\n'
        '            reason = "quota_exhausted";\n'
        '            status = 429;\n'
        '          }\n'
    )
    detail_replacement = (
        '          const detailText = `${detail.reason || ""} ${detail.errorInfo?.reason || ""} ${JSON.stringify(detail.metadata || {})}`.toLowerCase();\n'
        '          if (\n'
        '            detail.reason === "RATE_LIMIT_EXCEEDED" ||\n'
        '            detail.errorInfo?.reason === "RATE_LIMIT_EXCEEDED" ||\n'
        '            detailText.includes("rate_limit") ||\n'
        '            detailText.includes("quota") ||\n'
        '            detailText.includes("resource exhausted") ||\n'
        '            detailText.includes("retry after") ||\n'
        '            detailText.includes("reset after") ||\n'
        '            detailText.includes("cooldown")\n'
        '          ) {\n'
        '            isQuotaExhausted = true;\n'
        '            reason = "quota_exhausted";\n'
        '            status = 429;\n'
        '          }\n'
    )
    if "detailText" not in errors and detail_needle in errors:
        errors = errors.replace(detail_needle, detail_replacement, 1)

    errors = errors.replace(
        "  return { reason, validationUrl, isQuotaExhausted, isChallengeRequired, isModelUnsupported, status };",
        "  return { reason, validationUrl, isQuotaExhausted, isChallengeRequired, isModelUnsupported, status, message };",
        1,
    )

    with open(errors_path, "w", encoding="utf-8") as f:
        f.write(errors)

    with open(server_path, "r", encoding="utf-8") as f:
        server = f.read()

    server = server.replace(
        "const attemptLogs: Array<{ email: string, status: number, reason: string }> = [];",
        "const attemptLogs: Array<{ email: string, status: number, reason: string, message?: string, body?: string }> = [];",
        1,
    )
    server = server.replace(
        "attemptLogs.push({ email: account.email, status, reason: parsedError.reason });",
        "attemptLogs.push({ email: account.email, status, reason: parsedError.reason, message: parsedError.message, body: errText.slice(0, 2000) });",
        1,
    )

    response_needle = (
        '                   await updateAccountUsage(account.email, false, openaiBody.model, useCliPool ? "cli" : "sandbox", clientId, status);\n'
        '                   return new Response(JSON.stringify({ \n'
        '                       error: { message: "Access denied: " + parsedError.reason, type: "access_denied", code: status.toString() } \n'
        '                   }), { \n'
        '                       status, \n'
        '                       headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*", "X-Antigravity-Attempts": attempts.toString() } \n'
        '                   });\n'
    )
    response_replacement = (
        '                   const hasQuotaAttempt = parsedError.isQuotaExhausted || attemptLogs.some(attempt => attempt.status === 429 || attempt.reason === "quota_exhausted");\n'
        '                   const accessDeniedStatus = hasQuotaAttempt ? 429 : status;\n'
        '                   await updateAccountUsage(account.email, false, openaiBody.model, useCliPool ? "cli" : "sandbox", clientId, accessDeniedStatus);\n'
        '                   if (hasQuotaAttempt) {\n'
        '                       markCooldown(account.email, useCliPool ? "cli" : "sandbox", getFamilyName(openaiBody.model));\n'
        '                   }\n'
        '                   const quotaAttempt = attemptLogs.find(attempt => attempt.status === 429 || attempt.reason === "quota_exhausted");\n'
        '                   const quotaMessage = quotaAttempt?.message || quotaAttempt?.body?.slice(0, 1000) || "";\n'
        '                   const upstreamMessage = hasQuotaAttempt ? quotaMessage : (parsedError.message || errText.slice(0, 1000));\n'
        '                   const accessDeniedMessage = hasQuotaAttempt\n'
        '                       ? `Quota exhausted: ${upstreamMessage || "Upstream quota/rate limit reached."}`\n'
        '                       : `Access denied: ${parsedError.reason}${upstreamMessage ? ` - ${upstreamMessage}` : ""}`;\n'
        '                   const responseAttempts = hasQuotaAttempt ? attemptLogs.filter(attempt => attempt.status === 429 || attempt.reason === "quota_exhausted") : attemptLogs;\n'
        '                   return new Response(JSON.stringify({ \n'
        '                       error: {\n'
        '                           message: accessDeniedMessage,\n'
        '                           type: hasQuotaAttempt ? "rate_limit" : "access_denied",\n'
        '                           code: hasQuotaAttempt ? "insufficient_quota" : status.toString(),\n'
        '                           google_status: hasQuotaAttempt ? 429 : status,\n'
        '                           google_reason: hasQuotaAttempt ? "quota_exhausted" : parsedError.reason,\n'
        '                           google_message: upstreamMessage,\n'
        '                           attempts: responseAttempts,\n'
        '                           google_body: hasQuotaAttempt ? (quotaAttempt?.body || errText).slice(0, 4000) : errText.slice(0, 4000)\n'
        '                       } \n'
        '                   }), { \n'
        '                       status: accessDeniedStatus, \n'
        '                       headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*", "X-Antigravity-Attempts": attempts.toString() } \n'
        '                   });\n'
    )
    if "accessDeniedMessage" not in server and response_needle in server:
        server = server.replace(response_needle, response_replacement, 1)
    server = server.replace(
        "const accessDeniedStatus = parsedError.isQuotaExhausted ? 429 : status;",
        'const hasQuotaAttempt = parsedError.isQuotaExhausted || attemptLogs.some(attempt => attempt.status === 429 || attempt.reason === "quota_exhausted");\n'
        '                   const accessDeniedStatus = hasQuotaAttempt ? 429 : status;',
        1,
    )
    server = server.replace(
        "if (parsedError.isQuotaExhausted) {\n                       markCooldown",
        "if (hasQuotaAttempt) {\n                       markCooldown",
        1,
    )
    server = server.replace(
        'type: parsedError.isQuotaExhausted ? "rate_limit" : "access_denied"',
        'type: hasQuotaAttempt ? "rate_limit" : "access_denied"',
        1,
    )
    server = server.replace(
        'code: parsedError.isQuotaExhausted ? "insufficient_quota" : status.toString()',
        'code: hasQuotaAttempt ? "insufficient_quota" : status.toString()',
        1,
    )
    server = server.replace(
        '                   const upstreamMessage = parsedError.message || errText.slice(0, 1000);\n'
        '                   const accessDeniedMessage = `Access denied: ${parsedError.reason}${upstreamMessage ? ` - ${upstreamMessage}` : ""}`;',
        '                   const quotaAttempt = attemptLogs.find(attempt => attempt.status === 429 || attempt.reason === "quota_exhausted");\n'
        '                   const quotaMessage = quotaAttempt?.message || quotaAttempt?.body?.slice(0, 1000) || "";\n'
        '                   const upstreamMessage = hasQuotaAttempt ? quotaMessage : (parsedError.message || errText.slice(0, 1000));\n'
        '                   const accessDeniedMessage = hasQuotaAttempt\n'
        '                       ? `Quota exhausted: ${upstreamMessage || "Upstream quota/rate limit reached."}`\n'
        '                       : `Access denied: ${parsedError.reason}${upstreamMessage ? ` - ${upstreamMessage}` : ""}`;\n'
        '                   const responseAttempts = hasQuotaAttempt ? attemptLogs.filter(attempt => attempt.status === 429 || attempt.reason === "quota_exhausted") : attemptLogs;',
        1,
    )
    server = server.replace(
        "                           google_status: status,\n"
        "                           google_reason: parsedError.reason,\n"
        "                           google_message: parsedError.message,\n"
        "                           attempts: attemptLogs,\n"
        "                           google_body: errText.slice(0, 4000)",
        '                           google_status: hasQuotaAttempt ? 429 : status,\n'
        '                           google_reason: hasQuotaAttempt ? "quota_exhausted" : parsedError.reason,\n'
        '                           google_message: upstreamMessage,\n'
        '                           attempts: responseAttempts,\n'
        '                           google_body: hasQuotaAttempt ? (quotaAttempt?.body || errText).slice(0, 4000) : errText.slice(0, 4000)',
        1,
    )
    server = server.replace(
        "                   }), { \n"
        "                       status, \n"
        '                       headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*", "X-Antigravity-Attempts": attempts.toString() } \n'
        "                   });",
        "                   }), { \n"
        "                       status: accessDeniedStatus, \n"
        '                       headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*", "X-Antigravity-Attempts": attempts.toString() } \n'
        "                   });",
        1,
    )
    if "google_message: parsedError.message,\n                           attempts: attemptLogs," not in server:
        server = server.replace(
            "                           google_message: parsedError.message,\n"
            "                           google_body: errText.slice(0, 4000)",
            "                           google_message: parsedError.message,\n"
            "                           attempts: attemptLogs,\n"
            "                           google_body: errText.slice(0, 4000)",
            1,
        )

    with open(server_path, "w", encoding="utf-8") as f:
        f.write(server)

    return (
        "combinedErrorText" in errors
        and "detailText" in errors
        and "status, message" in errors
        and "message?: string, body?: string" in server
        and "body: errText.slice(0, 2000)" in server
        and "hasQuotaAttempt" in server
        and "Quota exhausted:" in server
        and "accessDeniedMessage" in server
        and "attempts: responseAttempts" in server
        and "status: accessDeniedStatus" in server
        and "google_body" in server
        and "insufficient_quota" in server
    )


_NO_PROXY_TIMEOUT_MARKER = "Glossarion: no proxy-side request timeout"
_PROXY_TIMEOUT_TIMER_RE = re.compile(
    r"(?P<indent>[ \t]*)const timeoutKey = Object\.keys\(config\.models\.timeouts[^\n]*\n"
    r"[ \t]*const timeoutMs = [^\n]*\n"
    r"[ \t]*const controller = new AbortController\(\);\n"
    r"[ \t]*const timeoutId = setTimeout\(\(\) => controller\.abort\(\), timeoutMs\);\n"
)
_PROXY_TIMEOUT_CATCH_RE = re.compile(
    r"(?P<indent>[ \t]*)if \(e\.name === 'AbortError'\) \{\n"
    r"[ \t]*console\.error\(`\[Timeout\] Request timed out for \$\{account\.email\} after \$\{timeoutMs\}ms`\);\n"
)


def _patch_runtime_no_request_timeout(runtime_dir: str) -> bool:
    """Remove the proxy's own upstream timer (config models.timeouts).

    Glossarion's timeout settings decide when a slow request ends: Glossarion
    closes its connection to the proxy, which now aborts the upstream request
    instead of the proxy cutting it off after models.timeouts (30 s default).
    """
    server_path = os.path.join(runtime_dir, "src", "server.ts")
    if not os.path.exists(server_path):
        return False

    with open(server_path, "r", encoding="utf-8") as f:
        server = f.read()

    def _timer_replacement(match: "re.Match[str]") -> str:
        indent = match.group("indent")
        return (
            f"{indent}// {_NO_PROXY_TIMEOUT_MARKER} (models.timeouts is ignored). Glossarion's\n"
            f"{indent}// own timeout settings end a slow request by closing the connection, which aborts it here.\n"
            f"{indent}const controller = new AbortController();\n"
            f"{indent}req.signal?.addEventListener(\"abort\", () => controller.abort(), {{ once: true }});\n"
            f"{indent}if (req.signal?.aborted) controller.abort();\n"
            f"{indent}const timeoutId: ReturnType<typeof setTimeout> | undefined = undefined;\n"
        )

    def _catch_replacement(match: "re.Match[str]") -> str:
        indent = match.group("indent")
        return (
            f"{indent}if (req.signal?.aborted) {{\n"
            f"{indent}    console.log(`[Cancel] Client closed the request for ${{account.email}}; not retrying.`);\n"
            f"{indent}    return new Response(null, {{ status: 499 }});\n"
            f"{indent}}}\n"
            f"{indent}if (e.name === 'AbortError') {{\n"
            f"{indent}    console.error(`[Abort] Upstream request aborted for ${{account.email}}`);\n"
        )

    if _NO_PROXY_TIMEOUT_MARKER not in server:
        server = _PROXY_TIMEOUT_TIMER_RE.sub(_timer_replacement, server, count=1)
    if "[Cancel] Client closed the request" not in server:
        server = _PROXY_TIMEOUT_CATCH_RE.sub(_catch_replacement, server, count=1)

    with open(server_path, "w", encoding="utf-8") as f:
        f.write(server)

    return (
        _NO_PROXY_TIMEOUT_MARKER in server
        and "[Cancel] Client closed the request" in server
        and "controller.abort(), timeoutMs" not in server
        and "config.models.timeouts" not in server
        and "${timeoutMs}" not in server
    )


_REFRESH_EXPIRED_MARKER = "Glossarion: Google refused the refresh token"
_LOGIN_EXPIRED_RESPONSE_MARKER = 'type: "auth_expired"'


def _replace_once(content: str, needle: str, replacement: str) -> str:
    return content.replace(needle, replacement, 1) if needle in content else content


def _patch_runtime_login_expired(runtime_dir: str) -> bool:
    """Make the proxy report a Google sign-in that expired or was revoked.

    The proxy refreshes each account's access token itself, but swallowed a
    failed refresh and then answered 429 "Quota Exhausted", which Glossarion
    retried as a rate limit. Patched, a refresh Google rejects (invalid_grant:
    the refresh token expired or was revoked) is kept on the account as
    ``authError`` (cleared by the next good refresh or a new sign-in), an access
    token Google rejects with 401 is refreshed once before giving up, and a
    request that no signed-in account can serve answers 401 ``auth_expired``.

    Best effort: Glossarion also reads these failures from the proxy's error
    text, so a runtime whose code moved on stays usable.
    """
    manager_path = os.path.join(runtime_dir, "src", "auth", "manager.ts")
    server_path = os.path.join(runtime_dir, "src", "server.ts")
    if not os.path.exists(manager_path) or not os.path.exists(server_path):
        return False

    with open(manager_path, "r", encoding="utf-8") as f:
        manager = f.read()
    original_manager = manager
    if _REFRESH_EXPIRED_MARKER not in manager:
        manager = _replace_once(
            manager,
            '      await saveAccounts(accounts);\n'
            '    } catch (e) {\n'
            '      account.healthScore = Math.max(0, account.healthScore - 20);\n',
            '      delete (account as any).authError;\n'
            '      await saveAccounts(accounts);\n'
            '    } catch (e) {\n'
            f'      // {_REFRESH_EXPIRED_MARKER} (expired or revoked), so only a new sign-in helps.\n'
            '      const authMessage = String((e as any)?.message || e || "");\n'
            '      if (/invalid_grant|expired or revoked/i.test(authMessage)) {\n'
            '        console.log(`[Auth] Google sign-in expired or was revoked for ${account.email}: sign in again.`);\n'
            '        (account as any).authError = { reason: "invalid_grant", message: authMessage.slice(0, 500), detectedAt: Date.now() };\n'
            '      }\n'
            '      account.healthScore = Math.max(0, account.healthScore - 20);\n',
        )
    if "delete (existing as any).authError" not in manager:
        manager = _replace_once(
            manager,
            "  if (existing) Object.assign(existing, account);\n",
            "  if (existing) { delete (existing as any).authError; Object.assign(existing, account); }\n",
        )
    if manager != original_manager:
        with open(manager_path, "w", encoding="utf-8") as f:
            f.write(manager)

    with open(server_path, "r", encoding="utf-8") as f:
        server = f.read()
    original_server = server
    if "const authRetriedEmails" not in server:
        server = _replace_once(
            server,
            "       const triedEmails: string[] = [];\n",
            "       const triedEmails: string[] = [];\n"
            "       const authRetriedEmails: string[] = [];\n",
        )
    if "authRetriedEmails.push" not in server:
        server = _replace_once(
            server,
            "               aggressive = false;\n",
            "               aggressive = false;\n"
            "\n"
            "               if (status === 401 && !authRetriedEmails.includes(account.email)) {\n"
            "                  // Glossarion: Google rejected the access token before its expiry; refresh it once.\n"
            "                  console.log(`[Auth] Google rejected the access token of ${account.email}, refreshing it...`);\n"
            "                  authRetriedEmails.push(account.email);\n"
            "                  account.accessToken = undefined;\n"
            "                  account.expiresAt = 0;\n"
            "                  attempts--;\n"
            "                  continue;\n"
            "               }\n",
        )
    if _LOGIN_EXPIRED_RESPONSE_MARKER not in server:
        server = _replace_once(
            server,
            '      const resetTime = getEarliestReset(useCliPool ? "cli" : "sandbox");\n',
            "      // Glossarion: no signed-in account could serve this request because Google ended its sign-in.\n"
            "      const routedAccounts = getAccounts().filter(a => !forcedAccountEmail || a.email.toLowerCase() === forcedAccountEmail);\n"
            "      const expiredAccounts = routedAccounts.filter(a => (a as any).authError);\n"
            "      if (expiredAccounts.length > 0 && expiredAccounts.length === routedAccounts.length) {\n"
            "          const expiredEmails = expiredAccounts.map(a => a.email);\n"
            "          return new Response(JSON.stringify({\n"
            "            error: {\n"
            "                message: `Google sign-in expired or was revoked for ${expiredEmails.join(\", \")}. Sign in again.`,\n"
            '                type: "auth_expired",\n'
            '                code: "auth_expired",\n'
            "                accounts: expiredEmails,\n"
            '                google_message: (expiredAccounts[0] as any).authError?.message || "",\n'
            "                attempts: attemptLogs\n"
            "            }\n"
            "          }), {\n"
            "            status: 401,\n"
            '            headers: { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*", "X-Antigravity-Attempts": attempts.toString() }\n'
            "          });\n"
            "      }\n"
            '      const resetTime = getEarliestReset(useCliPool ? "cli" : "sandbox");\n',
        )
    if server != original_server:
        with open(server_path, "w", encoding="utf-8") as f:
            f.write(server)

    return (
        _REFRESH_EXPIRED_MARKER in manager
        and "delete (existing as any).authError" in manager
        and "authRetriedEmails.push" in server
        and _LOGIN_EXPIRED_RESPONSE_MARKER in server
    )


def _runtime_has_entrypoint(runtime_dir: str) -> bool:
    return os.path.exists(os.path.join(runtime_dir, "src", "server.ts")) and os.path.exists(
        os.path.join(runtime_dir, "package.json")
    )


def _runtime_has_fork_features(runtime_dir: str) -> bool:
    """Return whether the runtime contains the fork's native model routing."""
    transform_path = os.path.join(runtime_dir, "src", "utils", "transform.ts")
    try:
        with open(transform_path, "r", encoding="utf-8") as f:
            content = f.read()
    except OSError:
        return False
    return (
        "GEMINI_37_FLASH_ALIASES" in content
        and "GEMINI_37_FLASH_WIRE_MODEL" in content
        and "gemini-3.7-flash-high" in content
        and "GEMINI_31_PRO_HIGH_WIRE_MODEL" in content
        and "GEMINI_35_FLASH_ALIASES" in content
        and "gemini35FlashWireModel" in content
    )


def _runtime_metadata_path(runtime_dir: str) -> str:
    return os.path.join(runtime_dir, ".glossarion-runtime.json")


def _read_runtime_metadata(runtime_dir: str) -> Dict[str, Any]:
    with open(_runtime_metadata_path(runtime_dir), "r", encoding="utf-8") as f:
        return json.load(f)


def _runtime_metadata_matches(runtime_dir: str, tag: str, client_version: str) -> bool:
    if not _runtime_has_entrypoint(runtime_dir) or not _runtime_has_fork_features(runtime_dir):
        return False

    try:
        metadata = _read_runtime_metadata(runtime_dir)
        return (
            metadata.get("tag") == tag
            and metadata.get("client_version") == client_version
            and metadata.get("patch_version") == RUNTIME_PATCH_VERSION
        )
    except Exception:
        return False


def _write_runtime_metadata(runtime_dir: str, release: Dict[str, str], client_version: str) -> None:
    metadata = {
        "tag": release["tag"],
        "version": release["version"],
        "client_version": client_version,
        "patch_version": RUNTIME_PATCH_VERSION,
        "source": release["archive_url"],
        "updated_at": int(time.time()),
    }
    with open(_runtime_metadata_path(runtime_dir), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")


def _find_archive_root(extract_dir: str) -> str:
    for root, dirs, files in os.walk(extract_dir):
        if "package.json" in files and os.path.exists(os.path.join(root, "src", "server.ts")):
            return root
        dirs[:] = dirs[:3]
    raise RuntimeError("Downloaded proxy archive did not contain src/server.ts")


def _copy_runtime_tree(source_dir: str, target_dir: str) -> None:
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    shutil.copytree(source_dir, target_dir)


def _download_proxy_archive_bytes(url: str) -> bytes:
    """Download a fork archive, preferring curl on systems where requests stalls."""
    if not mobile_runtime.subprocesses_available():
        raise RuntimeError(MOBILE_PROXY_HINT)
    errors: List[str] = []
    download_started = time.monotonic()
    curl = _candidate_executable("curl")
    if curl:
        command = [
            curl,
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--connect-timeout",
            "30",
            "--max-time",
            str(PROXY_ARCHIVE_DOWNLOAD_TIMEOUT_SECONDS),
            "--user-agent",
            "Glossarion Antigravity Proxy Updater",
            url,
        ]
        kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "timeout": PROXY_ARCHIVE_DOWNLOAD_TIMEOUT_SECONDS + 10,
        }
        if sys.platform == "win32":
            try:
                from shutdown_utils import subprocess_no_window_kwargs
                kwargs.update(subprocess_no_window_kwargs())
            except Exception:
                pass
        try:
            result = subprocess.run(command, **kwargs)
            archive_data = bytes(result.stdout or b"")
            if result.returncode == 0 and archive_data.startswith(b"PK"):
                return archive_data
            curl_error = bytes(result.stderr or b"").decode("utf-8", errors="replace").strip()
            errors.append(f"curl failed ({result.returncode}): {curl_error or 'invalid ZIP data'}")
        except Exception as exc:
            errors.append(f"curl failed: {exc}")

    remaining_timeout = max(
        0.0,
        PROXY_ARCHIVE_DOWNLOAD_TIMEOUT_SECONDS - (time.monotonic() - download_started),
    )
    if remaining_timeout <= 0:
        raise RuntimeError("; ".join(errors) or "proxy archive download timed out")

    try:
        resp = requests.get(
            url,
            headers=_github_headers(),
            timeout=remaining_timeout,
        )
        resp.raise_for_status()
        archive_data = bytes(resp.content or b"")
        if not archive_data.startswith(b"PK"):
            raise RuntimeError("response was not a ZIP archive")
        return archive_data
    except Exception as exc:
        errors.append(f"Python HTTPS failed: {exc}")

    raise RuntimeError("; ".join(errors) or "proxy archive download failed")


def _download_proxy_release_archive(release: Dict[str, str]) -> tuple:
    errors = []
    for url in _proxy_archive_urls(release["archive_url"]):
        try:
            data = _download_proxy_archive_bytes(url)
            # Keep runtime provenance accurate when a fallback actually succeeds.
            return data, {**release, "archive_url": url}
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        "Proxy archive sources failed. GitLab fallback needs public access and "
        "the exact requested revision/tag; private or missing refs are not "
        "substituted and no account credentials are bundled. " + "; ".join(errors)
    )


def _download_proxy_runtime(
    release: Dict[str, str],
    client_version: str,
    runtime_dir: str,
    log_fn=None,
) -> None:
    _log = log_fn or _log_noop
    _log(f"⬇️ Antigravity: downloading {PROXY_PACKAGE_NAME} {release['tag']}...")

    archive_data, release = _download_proxy_release_archive(release)

    parent = os.path.dirname(runtime_dir)
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="download-", dir=parent) as tmp_dir:
        extract_dir = os.path.join(tmp_dir, "extract")
        os.makedirs(extract_dir, exist_ok=True)

        with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
            archive.extractall(extract_dir)

        archive_root = _find_archive_root(extract_dir)
        _patch_runtime_package_json(archive_root, release["version"])
        if not _patch_runtime_antigravity_client_version(archive_root, client_version):
            raise RuntimeError("Downloaded proxy archive did not contain ANTIGRAVITY_VERSION")
        if not _runtime_has_fork_features(archive_root):
            raise RuntimeError("Downloaded proxy archive lacks the fork's native model routing")
        if not _patch_runtime_finish_reason_mapping(archive_root):
            raise RuntimeError("Downloaded proxy archive could not be patched for finish reason mapping")
        if not _patch_runtime_prompt_block_finish_reason(archive_root):
            raise RuntimeError("Downloaded proxy archive could not be patched for prompt block finish reasons")
        if not _patch_runtime_account_reset_support(archive_root):
            raise RuntimeError("Downloaded proxy archive could not be patched for account reset")
        if not _patch_runtime_forced_account_support(archive_root):
            raise RuntimeError("Downloaded proxy archive could not be patched for forced account routing")
        if not _patch_runtime_selected_account_header(archive_root):
            raise RuntimeError("Downloaded proxy archive could not expose selected account headers")
        if not _patch_runtime_auto_rotation_support(archive_root):
            raise RuntimeError("Downloaded proxy archive could not enable automatic account rotation")
        if not _patch_runtime_verbose_access_denied(archive_root):
            raise RuntimeError("Downloaded proxy archive could not be patched for verbose access-denied errors")
        if not _patch_runtime_no_request_timeout(archive_root):
            raise RuntimeError("Downloaded proxy archive could not be patched to drop its own request timeout")
        if not _patch_runtime_login_expired(archive_root):
            _log("Antigravity: could not patch the proxy to report expired Google sign-ins; reading its errors instead.")
        _write_runtime_metadata(archive_root, release, client_version)

        _copy_runtime_tree(archive_root, runtime_dir)


# Until 2026-08-16 the fork kept upstream's package version 1.7.1, then renumbered
# to 0.7.2. Runtimes cached from that period carry a label that is not comparable.
_LEGACY_UPSTREAM_PROXY_VERSION = (1, 7, 1)


def _runtime_version(runtime_dir: str) -> tuple:
    """Return a cached runtime's proxy version, or (0, 0, 0) when unknown."""
    version = (0, 0, 0)
    try:
        version = _parse_semver(str(_read_runtime_metadata(runtime_dir).get("version") or ""))
    except Exception:
        try:
            with open(os.path.join(runtime_dir, "package.json"), "r", encoding="utf-8") as f:
                version = _parse_semver(str(json.load(f).get("version") or ""))
        except Exception:
            pass
    return (0, 0, 0) if version == _LEGACY_UPSTREAM_PROXY_VERSION else version


def _latest_existing_runtime(runtime_root: str) -> Optional[str]:
    """Return the newest usable cached runtime: fork runtimes first, then version, then mtime.

    Ranking by mtime alone let a runtime downloaded from an older source (the
    GitLab fork snapshot) shadow a newer one that was already cached.
    """
    if not os.path.isdir(runtime_root):
        return None

    candidates = []
    for name in os.listdir(runtime_root):
        path = os.path.join(runtime_root, name)
        if _runtime_has_entrypoint(path):
            candidates.append((
                _runtime_has_fork_features(path),
                _runtime_version(path),
                os.path.getmtime(path),
                path,
            ))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[:3])[3]


def _cached_runtime_needs_patch(data_dir: str) -> bool:
    runtime_dir = _latest_existing_runtime(_get_proxy_runtime_root(data_dir))
    if not runtime_dir:
        return False
    try:
        metadata = _read_runtime_metadata(runtime_dir)
    except Exception:
        return True
    return (
        metadata.get("patch_version") != RUNTIME_PATCH_VERSION
        or not _runtime_has_fork_features(runtime_dir)
    )


def _release_is_older(release: Dict[str, Any], version: Any) -> bool:
    """Whether *release* would replace *version* with an older proxy (never done unless pinned)."""
    if release.get("pinned"):
        return False
    current = _parse_semver(str(version or ""))
    if current == _LEGACY_UPSTREAM_PROXY_VERSION:
        return False
    return _parse_semver(str(release.get("version") or "")) < current


def _cached_runtime_needs_update(
    data_dir: str,
    running_version: Optional[str] = None,
    force_update_check: bool = False,
) -> bool:
    """Check periodically whether a healthy cached runtime trails the fork's main branch.

    ``force_update_check`` (an explicit model refresh) skips the check interval
    and the failed-download block of this run, but still only reports an update
    when the resolved revision is newer than what runs.
    """
    global _proxy_last_update_check_at, _proxy_last_release_check

    with _proxy_update_check_lock:
        if _proxy_update_retry_blocked and not force_update_check:
            return False

    if _cached_runtime_needs_patch(data_dir):
        return True

    now = time.monotonic()
    with _proxy_update_check_lock:
        if (
            not force_update_check
            and _proxy_last_update_check_at
            and now - _proxy_last_update_check_at < PROXY_UPDATE_CHECK_INTERVAL_SECONDS
        ):
            return False
        _proxy_last_update_check_at = now

    release = _latest_proxy_release()
    with _proxy_update_check_lock:
        _proxy_last_release_check = dict(release)
    # A network failure returns the embedded fallback. Never downgrade a healthy
    # runtime merely because GitHub could not be reached for an update check.
    if not release.get("resolved"):
        return False

    if running_version:
        # The GitLab fallback can resolve to an older snapshot than the running
        # proxy: that is not an update.
        if _release_is_older(release, running_version):
            return False
        if str(running_version).strip() != str(release.get("version") or ""):
            return True

    runtime_dir = _latest_existing_runtime(_get_proxy_runtime_root(data_dir))
    if not runtime_dir:
        return False
    try:
        metadata = _read_runtime_metadata(runtime_dir)
    except Exception:
        return True
    if _release_is_older(release, metadata.get("version")):
        return False

    return (
        metadata.get("tag") != release.get("tag")
        or metadata.get("version") != release.get("version")
    )


def last_update_check() -> Dict[str, Any]:
    """The release the last proxy update check resolved: tag, version, resolved, pinned."""
    with _proxy_update_check_lock:
        return dict(_proxy_last_release_check)


def allow_proxy_update_retry_for_new_run() -> None:
    """Allow one failed proxy download to be retried by a new GUI run."""
    global _proxy_last_update_check_at, _proxy_update_retry_blocked
    with _proxy_update_check_lock:
        _proxy_update_retry_blocked = False
        _proxy_last_update_check_at = 0.0


def _block_proxy_update_retry_until_new_run() -> None:
    """Suppress failed-download retries for the remainder of the current run."""
    global _proxy_update_retry_blocked
    with _proxy_update_check_lock:
        _proxy_update_retry_blocked = True


def _patch_cached_runtime(
    runtime_dir: str,
    release: Dict[str, str],
    client_version: str,
    log_fn=None,
) -> bool:
    try:
        # Never relabel an upstream cache as the fork. A cached fallback is only
        # eligible when it already contains the fork's native model routing.
        if not _runtime_has_fork_features(runtime_dir):
            return False
        cached_metadata = _read_runtime_metadata(runtime_dir)
        cached_version = str(cached_metadata.get("version") or release["version"])
        _patch_runtime_package_json(runtime_dir, cached_version)
        if not _patch_runtime_antigravity_client_version(runtime_dir, client_version):
            return False
        if not _patch_runtime_finish_reason_mapping(runtime_dir):
            return False
        if not _patch_runtime_prompt_block_finish_reason(runtime_dir):
            return False
        if not _patch_runtime_account_reset_support(runtime_dir):
            return False
        if not _patch_runtime_forced_account_support(runtime_dir):
            return False
        if not _patch_runtime_selected_account_header(runtime_dir):
            return False
        if not _patch_runtime_auto_rotation_support(runtime_dir):
            return False
        if not _patch_runtime_verbose_access_denied(runtime_dir):
            return False
        if not _patch_runtime_no_request_timeout(runtime_dir):
            return False
        if not _patch_runtime_login_expired(runtime_dir):
            logger.debug("Antigravity: proxy runtime not patched to report expired Google sign-ins")
        cached_metadata.update({
            "client_version": client_version,
            "patch_version": RUNTIME_PATCH_VERSION,
            "updated_at": int(time.time()),
        })
        with open(_runtime_metadata_path(runtime_dir), "w", encoding="utf-8") as f:
            json.dump(cached_metadata, f, indent=2)
            f.write("\n")
        (log_fn or _log_noop)("Antigravity: patched cached proxy runtime in place.")
        return True
    except Exception as exc:
        logger.debug("Could not patch cached Antigravity proxy runtime: %s", exc)
        return False


def _report_runtime_version(data_dir: str, runtime_dir: str) -> None:
    """Make /api/status report a cached runtime's own version.

    The proxy runs with the data directory as its working directory and reports
    the version in its package.json, which _ensure_proxy_runtime first sets to
    the resolved release; a kept cached runtime must not be reported as that.
    """
    version = _runtime_version(runtime_dir)
    if version != (0, 0, 0):
        _write_proxy_runtime_package_json(data_dir, _version_to_str(version))


def _ensure_proxy_runtime(data_dir: str, log_fn=None, force_update: bool = False) -> str:
    release = _latest_proxy_release()
    client_version = _latest_antigravity_client_version()
    _write_proxy_runtime_package_json(data_dir, release["version"])

    runtime_root = _get_proxy_runtime_root(data_dir)
    runtime_name = (
        f"{_safe_runtime_segment(release['tag'])}-ag-{_safe_runtime_segment(client_version)}"
    )
    runtime_dir = os.path.join(runtime_root, runtime_name)

    # When GitHub cannot be resolved, the GitLab fork (or the embedded default)
    # may name an older proxy than one already cached. Keep the newer runtime
    # instead of downgrading to a catalog without the newest models.
    newest = _latest_existing_runtime(runtime_root)
    if (
        newest
        and os.path.normcase(newest) != os.path.normcase(runtime_dir)
        and _runtime_has_fork_features(newest)
        and _release_is_older(release, _version_to_str(_runtime_version(newest)))
    ):
        (log_fn or _log_noop)(
            f"⚠️ Antigravity: the resolved proxy {release['tag']} (v{release['version']}) is older "
            f"than the cached v{_version_to_str(_runtime_version(newest))}; keeping the cached "
            "runtime."
        )
        try:
            metadata = _read_runtime_metadata(newest)
        except Exception:
            metadata = {}
        if (
            metadata.get("patch_version") != RUNTIME_PATCH_VERSION
            or metadata.get("client_version") != client_version
        ):
            _patch_cached_runtime(newest, release, client_version, log_fn=log_fn)
        _report_runtime_version(data_dir, newest)
        return newest

    if not force_update and _runtime_metadata_matches(runtime_dir, release["tag"], client_version):
        return runtime_dir

    try:
        _download_proxy_runtime(release, client_version, runtime_dir, log_fn=log_fn)
        return runtime_dir
    except Exception as exc:
        logger.debug("Could not update Antigravity proxy runtime: %s", exc)
        existing = _latest_existing_runtime(runtime_root)
        if existing:
            if _patch_cached_runtime(existing, release, client_version, log_fn=log_fn):
                _block_proxy_update_retry_until_new_run()
                (log_fn or _log_noop)(
                    "⚠️ Antigravity: proxy download failed; using the patched cached "
                    "runtime. The download will retry on the next Run Translation "
                    f"or Extract Glossary start. Download error: {str(exc)[:500]}"
                )
                _report_runtime_version(data_dir, existing)
                return existing
            (log_fn or _log_noop)(
                f"Antigravity: using cached proxy runtime because update failed: {exc}"
            )
            _report_runtime_version(data_dir, existing)
            return existing
        raise


def _ensure_proxy_config() -> str:
    """Ensure the auto-launched proxy has a stable working/data directory.

    Shirochi-stack/antigravity-proxy stores config.json and reads package.json relative
    to process.cwd(). We launch from this dedicated directory while executing
    the downloaded proxy script by absolute path, so config/accounts stay stable
    across runtime updates.
    """
    data_dir = _get_proxy_data_dir()
    os.makedirs(data_dir, exist_ok=True)
    return data_dir


def get_proxy_url() -> str:
    """Get the Antigravity proxy URL from env or default."""
    return os.environ.get("ANTIGRAVITY_PROXY_URL", DEFAULT_PROXY_URL).rstrip("/")


def _get_proxy_port() -> int:
    try:
        parsed = urlparse(get_proxy_url())
        if parsed.port:
            return parsed.port
    except Exception:
        pass
    return 3000


def _extract_antigravity_account_id(model: str) -> Optional[int]:
    """Return the saved-account routing value for Antigravity prefixes.

    ``antigravity/`` forces the first linked proxy account. Numbered prefixes
    are additional slots, so ``antigravity1/`` forces account #2,
    ``antigravity2/`` forces account #3, and so on. ``antigravity0/`` returns
    zero to disable forced-slot routing and let the proxy rotate accounts.
    """
    clean = (model or "").strip()
    numbered = re.match(r"^antigravity(\d{1,4})(?:/|$)", clean, re.IGNORECASE)
    if numbered:
        prefix_number = int(numbered.group(1))
        return 0 if prefix_number == 0 else prefix_number + 1
    if re.match(r"^antigravity(?:/|-|$)", clean, re.IGNORECASE):
        return 1
    return None


def _strip_antigravity_provider_prefix(model: str) -> str:
    clean = (model or "").strip()
    match = re.match(r"^antigravity\d{0,4}/(.*)", clean, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    if re.match(r"^antigravity\d{0,4}$", clean, re.IGNORECASE):
        return ""
    return clean


def _account_email_for_id(account_id: Optional[int]) -> Optional[str]:
    if not account_id:
        return None
    try:
        account_index = int(account_id) - 1
    except Exception:
        return None
    if account_index < 0:
        return None

    summary = get_stored_account_summary()
    accounts = summary.get("accounts") if isinstance(summary, dict) else None
    if not isinstance(accounts, list) or account_index >= len(accounts):
        summary = get_account_summary()
        accounts = summary.get("accounts") if isinstance(summary, dict) else None
    if not isinstance(accounts, list) or account_index >= len(accounts):
        return None

    account = accounts[account_index]
    if not isinstance(account, dict):
        return None
    email = str(account.get("email") or "").strip()
    return email or None


def _build_headers(account_id: Optional[int] = None) -> Dict[str, str]:
    """Build HTTP headers for the OpenAI-compatible proxy."""
    headers = {
        "Content-Type": "application/json",
        # The upstream server currently does not validate this, but including an
        # OpenAI-shaped Authorization header keeps generic middleware happy.
        "Authorization": "Bearer sk-antigravity",
    }
    if account_id:
        email = _account_email_for_id(account_id)
        if not email:
            raise RuntimeError(
                f"Antigravity account slot #{account_id} is not linked. "
                f"Open {get_proxy_url()}{OAUTH_START_ENDPOINT} and add that Google account."
            )
        headers["X-Antigravity-Account"] = email
        headers["X-Client-Id"] = f"glossarion-antigravity{account_id}"
    elif account_id == 0:
        headers["X-Antigravity-Rotation"] = "round-robin"
    return headers


def _account_slot_log_message(account_id: int, headers: Dict[str, str]) -> str:
    email = str(headers.get("X-Antigravity-Account") or "").strip()
    if email:
        return f"🧭 Antigravity: using account slot #{account_id} ({email})"
    return f"🧭 Antigravity: using account slot #{account_id}"


def _account_slot_for_email(email: str) -> Optional[int]:
    normalized = str(email or "").strip().casefold()
    if not normalized:
        return None
    try:
        summary = get_stored_account_summary()
        accounts = summary.get("accounts") if isinstance(summary, dict) else None
    except Exception:
        accounts = None
    if not isinstance(accounts, list):
        return None
    for slot, account in enumerate(accounts, start=1):
        if not isinstance(account, dict):
            continue
        if str(account.get("email") or "").strip().casefold() == normalized:
            return slot
    return None


def _log_proxy_selected_account(resp: Any, log_fn, account_id: Optional[int]) -> None:
    """Log the account chosen by the proxy for antigravity0/ rotation."""
    if account_id != 0:
        return
    try:
        headers = getattr(resp, "headers", None)
        email = str(headers.get("X-Antigravity-Account") or "").strip()
    except Exception:
        email = ""
    if not email:
        return
    slot = _account_slot_for_email(email)
    if slot:
        (log_fn or _log_noop)(
            f"🧭 Antigravity: automatic rotation selected account slot #{slot} ({email})"
        )
    else:
        (log_fn or _log_noop)(f"🧭 Antigravity: automatic rotation selected account ({email})")


def invalidate_api_key_cache() -> None:
    """Compatibility no-op for callers from the older adapter."""
    return None


# ---------------------------------------------------------------------------
# Cancellation and auth-browser helpers
# ---------------------------------------------------------------------------

def cancel_stream() -> None:
    """Signal any active Antigravity proxy stream to abort."""
    global _cancel_generation
    with _cancel_state_lock:
        # Advancing the generation permanently invalidates requests that were
        # active at Stop time. Clearing the event for a later run must never
        # revive one of those older HTTP streams.
        _cancel_generation += 1
        _cancel_event.set()
    # Closing the live response wakes a thread blocked in SSE iteration instead
    # of waiting for the proxy/model to yield another line. It must not happen
    # on the caller's thread: Stop handlers call this (some on the GUI thread)
    # and close() can wait on the reader. shutdown() wakes the blocked recv at
    # once and takes no library lock; close() then runs on a daemon thread.
    with _active_response_lock:
        responses = list(_active_responses.values())
    if not responses:
        return

    def _abort(active):
        import socket as _socket
        for response in active:
            sock = None
            for getter in (
                lambda: response.extensions["network_stream"].get_extra_info("socket"),
                lambda: response.raw._connection.sock,
                lambda: response.raw.connection.sock,
                lambda: response.raw._fp.fp.raw._sock,
            ):
                try:
                    sock = getter()
                except Exception:
                    sock = None
                if sock is not None:
                    break
            if sock is not None:
                try:
                    sock.shutdown(_socket.SHUT_RDWR)
                except Exception:
                    pass
        for response in active:
            try:
                response.close()
            except Exception:
                pass

    try:
        import threading as _threading
        _threading.Thread(
            target=_abort, args=(responses,), name="AntigravityCancel", daemon=True,
        ).start()
    except Exception:
        pass


def reset_cancel() -> None:
    """Allow new requests without reviving an older cancelled generation."""
    with _cancel_state_lock:
        _cancel_event.clear()
    reset_auth_browser()


def reset_auth_browser() -> None:
    """Reset the auth browser flag so the browser can be re-opened."""
    global _auth_browser_opened
    with _auth_browser_lock:
        _auth_browser_opened = False


def is_cancelled() -> bool:
    return _cancel_event.is_set()


def capture_cancel_generation() -> int:
    """Return the generation a new Antigravity operation belongs to."""
    with _cancel_state_lock:
        return _cancel_generation


def is_cancel_generation_cancelled(cancel_generation: Optional[int]) -> bool:
    """Return whether Stop invalidated a particular request generation."""
    with _cancel_state_lock:
        if _cancel_event.is_set():
            return True
        return (
            cancel_generation is not None
            and int(cancel_generation) != _cancel_generation
        )


def _stop_requested(
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> bool:
    """Stop of this generation, or the caller's own ``should_stop`` (e.g. a graceful stop)."""
    if is_cancel_generation_cancelled(cancel_generation):
        return True
    if should_stop is None:
        return False
    try:
        return bool(should_stop())
    except Exception:
        return False


def _pre_send_stop_check(
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Callable[[], bool]:
    return lambda: _stop_requested(cancel_generation, should_stop)


def _raise_if_cancelled(
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> None:
    if _stop_requested(cancel_generation, should_stop):
        raise RuntimeError("Antigravity: stream cancelled by user")


def _wait_for_cancel(
    timeout: float,
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> bool:
    """Wait up to *timeout*, returning immediately when cancellation is set."""
    if _stop_requested(cancel_generation, should_stop):
        return True
    if should_stop is None:
        _cancel_event.wait(max(0.0, float(timeout)))
        return is_cancel_generation_cancelled(cancel_generation)
    # ``should_stop`` has no event to wait on: poll it in short slices.
    deadline = time.monotonic() + max(0.0, float(timeout))
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _stop_requested(cancel_generation, should_stop)
        _cancel_event.wait(min(0.1, remaining))
        if _stop_requested(cancel_generation, should_stop):
            return True


def _register_active_response(response: Any) -> None:
    if response is None:
        return
    with _active_response_lock:
        _active_responses[id(response)] = response


def _unregister_active_response(response: Any) -> None:
    if response is None:
        return
    with _active_response_lock:
        _active_responses.pop(id(response), None)


# ---------------------------------------------------------------------------
# Proxy log forwarding (SSE)
# ---------------------------------------------------------------------------
# The Bun proxy prints its per-attempt diagnostics ("[Request] Model: ...",
# "[Error] Google API (...) returned 429 (quota_exhausted): ...") only to its
# own console window, so the GUI never sees them. The proxy mirrors every
# console line to Server-Sent Events at /api/sse; Glossarion subscribes there
# and forwards error lines into the GUI log.
#
# Control with ANTIGRAVITY_FORWARD_PROXY_LOGS:
#   "errors" (default) - forward [ERROR]/[WARN] proxy console lines
#   "all"              - forward every proxy console line
#   "off"              - disable forwarding

_proxy_log_thread: Optional[threading.Thread] = None
_proxy_log_thread_lock = threading.Lock()
_proxy_log_sink = _log_noop


def _proxy_log_forward_mode() -> str:
    mode = os.environ.get("ANTIGRAVITY_FORWARD_PROXY_LOGS", "errors").strip().lower()
    if mode in ("", "1", "true", "yes", "on", "error", "errors"):
        return "errors"
    if mode in ("0", "false", "no", "off", "none"):
        return "off"
    return "all"


def _forward_proxy_log_line(line: str) -> None:
    line = (line or "").strip()
    if not line:
        return
    mode = _proxy_log_forward_mode()
    if mode == "off":
        return
    if mode == "errors":
        upper = line.upper()
        if "[ERROR]" not in upper and "[WARN]" not in upper:
            return
    sink = _proxy_log_sink
    try:
        sink(f"🛸 Antigravity proxy: {line[:2000]}")
    except Exception:
        pass


def _proxy_log_forwarder_loop() -> None:
    sse_url = f"{get_proxy_url()}/api/sse"
    while True:
        try:
            with requests.get(sse_url, stream=True, timeout=(5, None)) as resp:
                if resp.status_code == 200:
                    event_name = ""
                    data_lines: List[str] = []
                    for raw in resp.iter_lines(decode_unicode=True):
                        if raw is None:
                            continue
                        if raw == "":
                            # Blank line = end of one SSE event. Only forward
                            # live "log" events; the "init" event replays old
                            # buffered logs and is skipped.
                            if event_name == "log" and data_lines:
                                try:
                                    payload = json.loads("\n".join(data_lines))
                                    _forward_proxy_log_line(str(payload.get("message") or ""))
                                except Exception:
                                    pass
                            event_name = ""
                            data_lines = []
                            continue
                        if raw.startswith("event:"):
                            event_name = raw[len("event:"):].strip()
                        elif raw.startswith("data:"):
                            data_lines.append(raw[len("data:"):].lstrip())
        except Exception:
            pass
        # Proxy not running yet or connection dropped - retry shortly.
        time.sleep(5)


def _ensure_proxy_log_forwarder(log_fn=None) -> None:
    """Mirror proxy console errors into the caller's log function (GUI log)."""
    global _proxy_log_thread, _proxy_log_sink
    if log_fn is not None and log_fn is not _log_noop:
        _proxy_log_sink = log_fn
    if _proxy_log_forward_mode() == "off":
        return
    with _proxy_log_thread_lock:
        if _proxy_log_thread is None or not _proxy_log_thread.is_alive():
            _proxy_log_thread = threading.Thread(
                target=_proxy_log_forwarder_loop,
                name="antigravity-proxy-log-forwarder",
                daemon=True,
            )
            _proxy_log_thread.start()


def _open_auth_browser_once(proxy_url: str, log_fn=None) -> bool:
    """Open the proxy OAuth URL in the browser, but only once per session."""
    global _auth_browser_opened
    with _auth_browser_lock:
        if _auth_browser_opened:
            return False
        _auth_browser_opened = True

    _log = log_fn or _log_noop
    auth_url = f"{proxy_url}{OAUTH_START_ENDPOINT}"
    _log(f"Antigravity: opening {auth_url} for Google account linking...")
    try:
        webbrowser.open(auth_url)
    except Exception:
        pass
    return True


# ---------------------------------------------------------------------------
# Model and response conversion
# ---------------------------------------------------------------------------

def _normalize_model_name(model: str) -> str:
    """Convert Glossarion's model ids to Shirochi-stack/antigravity-proxy ids.

    Glossarion strips the public "antigravity/" provider prefix before calling
    this module. This adapter always uses the proxy's explicit "antigravity-"
    namespace so requests stay on the upstream sandbox/agent route instead of
    accidentally falling into the CLI-pool Gemini route.
    """
    clean = _strip_antigravity_provider_prefix(model)
    lower = clean.lower()

    if lower.startswith("antigravity-"):
        return clean

    # Claude, GPT-equivalent, Gemini, image, and thinking models should use the
    # explicit Antigravity model namespace from this adapter.
    if (
        lower.startswith(("claude-", "gpt-", "gemini-"))
        or "image" in lower
        or lower.startswith("anthropic/")
    ):
        return f"antigravity-{clean}"

    return clean


def _payload_for_openai_chat(
    messages: List[Dict],
    model: str,
    temperature: Optional[float],
    max_tokens: int,
    stream: bool,
) -> Dict[str, Any]:
    normalized_model = _normalize_model_name(model)
    payload = {
        "model": normalized_model,
        "messages": messages,
        "max_tokens": _clamp_max_tokens_for_model(normalized_model, max_tokens),
        "stream": stream,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def clamp_output_tokens_for_model(model: str, max_tokens: Any, default: int = 8192) -> int:
    try:
        requested = int(max_tokens)
    except Exception:
        requested = int(default)

    if requested <= 0:
        return requested

    model_lower = _normalize_model_name(model).lower()
    if "claude" in model_lower:
        return min(requested, CLAUDE_MAX_OUTPUT_TOKENS)
    if "gemini" in model_lower:
        return min(requested, GEMINI_MAX_OUTPUT_TOKENS)
    return requested


def _clamp_max_tokens_for_model(model: str, max_tokens: int) -> int:
    return clamp_output_tokens_for_model(model, max_tokens)


def _format_token_count(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return str(value)


def _token_count_or_none(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _normalize_proxy_finish_reason(value: Any) -> Optional[str]:
    """Normalize only concrete finish reasons reported by the proxy.

    Missing/unspecified metadata deliberately remains ``None``. In particular,
    this function must never infer a token-limit finish from response size or
    token usage.
    """
    if value is None:
        return None

    reason = str(value).strip()
    if not reason:
        return None

    reason_upper = reason.upper()
    reason_code = _token_count_or_none(value)
    if reason_code == 0 or "UNSPECIFIED" in reason_upper:
        return None
    if reason_code == 2 or reason_upper == "LENGTH" or (
        "MAX" in reason_upper and "TOKEN" in reason_upper
    ):
        return "length"
    if reason_code == 1 or reason_upper == "STOP" or reason_upper.endswith("_STOP"):
        return "stop"
    if reason_code in {3, 4, 6, 7, 8} or any(
        marker in reason_upper
        for marker in ("SAFETY", "RECITATION", "BLOCK", "PROHIBITED", "SPII")
    ):
        return "content_filter"
    if reason_code == 9 or "MALFORMED_FUNCTION_CALL" in reason_upper:
        return "tool_calls"
    return reason.lower()


def _log_payload_token_limit(log_fn, requested_max_tokens: Any, payload: Dict[str, Any]) -> None:
    if log_fn is None:
        return

    sent_max_tokens = payload.get("max_tokens")
    requested = _token_count_or_none(requested_max_tokens)
    sent = _token_count_or_none(sent_max_tokens)
    model = payload.get("model", "")

    if requested is not None and sent is not None and requested != sent:
        log_fn(
            "🎚️ Antigravity: max_tokens clamped "
            f"{_format_token_count(requested)} -> {_format_token_count(sent)} "
            f"(model={model})"
        )
        return

    log_fn(f"🎚️ Antigravity: max_tokens={_format_token_count(sent_max_tokens)} (model={model})")


def _parse_openai_chat_response(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize an OpenAI Chat Completions response to Glossarion's shape."""
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}

    content = message.get("content") or ""
    reported_finish_reason = choice.get("finish_reason")
    finish_reason = _normalize_proxy_finish_reason(reported_finish_reason)
    if finish_reason is None:
        raise RuntimeError(
            "Antigravity: response ended without an explicit finish_reason"
        )
    provider_finish_reason = (
        data.get("provider_finish_reason")
        if "provider_finish_reason" in data
        else reported_finish_reason
    )
    usage = data.get("usage")

    return {
        "content": content,
        "finish_reason": finish_reason,
        "provider_finish_reason": provider_finish_reason,
        "provider_block_reason": data.get("provider_block_reason"),
        "provider_block_message": data.get("provider_block_message"),
        "finish_reason_observed": True,
        "usage": usage,
        "raw_response": data,
    }


def _extract_error_message(resp: requests.Response) -> str:
    try:
        data = resp.json()
        error = data.get("error")
        if isinstance(error, dict):
            message = _quota_message_from_attempts(error.get("attempts")) or str(error.get("message") or error)
            attempts = _format_proxy_attempts(error.get("attempts"))
            return f"{message} Attempts: {attempts}" if attempts else message
        if error:
            return str(error)
    except Exception:
        pass
    return _extract_error_message_from_text((getattr(resp, "text", "") or "")[:4000])


def _extract_error_message_from_text(text: str) -> str:
    raw = str(text or "")
    try:
        data = json.loads(raw)
        error = data.get("error") if isinstance(data, dict) else None
        if isinstance(error, dict):
            message = _quota_message_from_attempts(error.get("attempts")) or str(error.get("message") or error)
            attempts = _format_proxy_attempts(error.get("attempts"))
            return f"{message} Attempts: {attempts}" if attempts else message
        if error:
            return str(error)
    except Exception:
        pass
    return raw[:1000]


def _proxy_attempt_is_rate_limit(item: Dict[str, Any]) -> bool:
    status = str(item.get("status") or "").strip()
    text = " ".join(
        str(item.get(key) or "")
        for key in ("reason", "message", "body", "code", "type")
    ).lower()
    return status == "429" or any(
        marker in text
        for marker in (
            "quota",
            "rate limit",
            "rate_limit",
            "resource_exhausted",
            "insufficient_quota",
            "too many requests",
        )
    )


def _quota_message_from_attempts(attempts: Any) -> str:
    if not isinstance(attempts, list):
        return ""
    for item in attempts:
        if not isinstance(item, dict) or not _proxy_attempt_is_rate_limit(item):
            continue
        detail = _format_proxy_attempt_detail(item)
        return f"Quota exhausted: {detail}" if detail else "Quota exhausted: upstream quota/rate limit reached."
    return ""


def _format_proxy_attempts(attempts: Any) -> str:
    if not isinstance(attempts, list):
        return ""
    quota_attempts = [
        item for item in attempts
        if isinstance(item, dict) and _proxy_attempt_is_rate_limit(item)
    ]
    visible_attempts = quota_attempts or attempts
    parts = []
    for item in visible_attempts[:8]:
        if not isinstance(item, dict):
            continue
        status = item.get("status")
        reason = item.get("reason")
        email = item.get("email") or item.get("account")
        bits = []
        if email:
            bits.append(str(email))
        if status:
            bits.append(f"HTTP {status}")
        if reason:
            bits.append(str(reason))
        detail = _format_proxy_attempt_detail(item)
        if detail:
            bits.append(detail)
        if bits:
            parts.append(" / ".join(bits))
    return "; ".join(parts)


def _format_proxy_attempt_detail(item: Dict[str, Any]) -> str:
    message = str(item.get("message") or "").strip()
    if not message:
        body = str(item.get("body") or "").strip()
        if body:
            try:
                data = json.loads(body)
                error = data.get("error") if isinstance(data, dict) else None
                if isinstance(error, dict):
                    message = str(error.get("message") or "").strip()
            except Exception:
                message = body
    if not message:
        return ""
    message = re.sub(r"\s+", " ", message)
    if len(message) > 260:
        message = message[:257].rstrip() + "..."
    return message


def _error_text_suggests_rate_limit(error_text: str) -> bool:
    lowered = (error_text or "").lower()
    return any(
        marker in lowered
        for marker in (
            "429",
            "rate limit",
            "rate_limit",
            "rate-limit",
            "quota",
            "resource_exhausted",
            "insufficient_quota",
            "all accounts failed",
            "all accounts failed or are exhausted",
            "cooldown",
            "reset after",
            "retrydelay",
            "retry delay",
        )
    )


def _health_details_have_accounts(details: Any) -> bool:
    if not isinstance(details, dict):
        return False
    accounts = details.get("accounts")
    return isinstance(accounts, list) and len(accounts) > 0


def _proxy_account_count() -> int:
    health = check_proxy_health()
    if not health.get("healthy"):
        return 0
    details = health.get("details")
    if not isinstance(details, dict):
        return 0
    accounts = details.get("accounts")
    return len(accounts) if isinstance(accounts, list) else 0


def _proxy_has_accounts() -> bool:
    return _proxy_account_count() > 0


def _error_text_suggests_account_setup(error_text: str) -> bool:
    if _error_text_suggests_rate_limit(error_text):
        return False
    lowered = (error_text or "").lower()
    return any(
        marker in lowered
        for marker in (
            "no account",
            "add account",
            "google account link required",
            "authentication timed out",
            "validation_required",
            "subscription_required",
        )
    )


def _error_text_suggests_more_accounts(error_text: str) -> bool:
    lowered = (error_text or "").lower()
    return any(
        marker in lowered
        for marker in (
            "exhausted all accounts",
            "all accounts failed",
            "quota exhausted",
            "insufficient_quota",
        )
    )


def _min_accounts_for_auth_retry(error_text: str = "", account_id: Optional[int] = None) -> int:
    del error_text  # Account-slot prefixes, not quota text, decide how many accounts are needed.
    return max(1, int(account_id or 1))


def _should_wait_for_auth(resp: requests.Response) -> bool:
    """Return True when the request likely failed because no account is linked."""
    error_text = _extract_error_message(resp)
    if _error_text_suggests_rate_limit(error_text):
        return False

    if resp.status_code in (401, 403):
        return not _proxy_has_accounts() or _error_text_suggests_account_setup(error_text)

    if resp.status_code == 429:
        return not _proxy_has_accounts() or _error_text_suggests_account_setup(error_text)

    if _error_text_suggests_account_setup(error_text):
        return True

    return False


def _should_wait_for_auth_status_error(status_code: int, error_text: str = "") -> bool:
    if _error_text_suggests_rate_limit(error_text):
        return False

    if status_code in (401, 403):
        return not _proxy_has_accounts() or _error_text_suggests_account_setup(error_text)

    if status_code == 429:
        return not _proxy_has_accounts() or _error_text_suggests_account_setup(error_text)

    return _error_text_suggests_account_setup(error_text)


class AntigravityLoginExpiredError(RuntimeError):
    """Google ended the sign-in of the account(s) a request needs: only a new sign-in helps."""

    login_expired = True

    def __init__(self, message: str, emails: Iterable[str] = ()):
        super().__init__(message)
        self.emails = [str(email) for email in emails if email]


# Google's token endpoint answers a refresh token that expired or was revoked
# with invalid_grant ("Token has been expired or revoked."); the patched proxy
# reports it as auth_expired.
_LOGIN_EXPIRED_TEXT_MARKERS = (
    "auth_expired",
    "invalid_grant",
    "expired or revoked",
    "expired or was revoked",
)


def login_expired_message(emails: Iterable[str] = ()) -> str:
    """The one message an expired Antigravity sign-in is reported with."""
    emails = [str(email) for email in emails if email]
    who = ", ".join(emails) if emails else "your Google account"
    return (
        f"Antigravity: the Google sign-in for {who} has expired or was revoked, so Google refuses its requests. "
        "Sign in again: click ⚠ Antigravity beside the model field (or Manage Models → Signed-In Sessions → "
        "Antigravity → Sign in again) and log in with the same Google account."
    )


def _account_login_expired(account: Any) -> bool:
    return isinstance(account, dict) and isinstance(account.get("authError"), dict)


def _expired_account_emails(account_id: Optional[int] = None) -> List[str]:
    """Accounts the proxy marked as signed out by Google (no network I/O).

    A numbered slot counts alone; rotation (slot 0 or none) only when every
    account is expired, since any other account can still serve the request.
    """
    try:
        accounts = _load_stored_accounts()
    except Exception:
        return []
    if account_id:
        index = int(account_id) - 1
        if 0 <= index < len(accounts) and _account_login_expired(accounts[index]):
            return [str(accounts[index].get("email") or f"account slot #{account_id}")]
        return []
    expired = [account for account in accounts if _account_login_expired(account)]
    if expired and len(expired) == len(accounts):
        return [str(account.get("email") or "unknown") for account in expired]
    return []


def _proxy_error_object(error_text: str) -> Dict[str, Any]:
    try:
        data = json.loads(str(error_text or ""))
    except Exception:
        return {}
    error = data.get("error") if isinstance(data, dict) else None
    return error if isinstance(error, dict) else {}


def _attempt_is_unauthenticated(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    text = " ".join(str(item.get(key) or "") for key in ("reason", "message")).lower()
    return str(item.get("status") or "").strip() == "401" or "unauthenticated" in text


def _login_expired_error(
    status_code: int,
    error_text: str,
    account_id: Optional[int] = None,
) -> Optional[AntigravityLoginExpiredError]:
    """Return the error to raise when a failed proxy response means the sign-in ended.

    Expired when the proxy says so (auth_expired / invalid_grant), when Google
    answered 401 for every attempt (the patched proxy has already refreshed the
    token once by then), or when the routed account carries the proxy's expired
    flag. Quota and other errors return None and keep their own handling.
    """
    text = str(error_text or "")
    lowered = text.lower()
    error = _proxy_error_object(text)
    attempts = error.get("attempts") if isinstance(error.get("attempts"), list) else []
    says_expired = any(marker in lowered for marker in _LOGIN_EXPIRED_TEXT_MARKERS) or (
        bool(attempts) and all(_attempt_is_unauthenticated(item) for item in attempts)
    )
    stored = _expired_account_emails(account_id) if says_expired or status_code in (401, 429) else []
    if not says_expired and not stored:
        return None
    emails = stored or [str(email) for email in (error.get("accounts") or []) if email]
    if not emails:
        emails = sorted({
            str(item.get("email")) for item in attempts
            if isinstance(item, dict) and item.get("email") and item.get("email") != "unknown"
        })
    if not emails and account_id:
        try:
            email = _account_email_for_id(account_id)
        except Exception:
            email = None
        emails = [email] if email else []
    return AntigravityLoginExpiredError(login_expired_message(emails), emails)


class _HttpxStreamResponseAdapter:
    """Keep an httpx.stream() context alive while exposing a response-like API."""

    def __init__(self, context_manager: Any):
        self._context_manager = context_manager
        self._response = context_manager.__enter__()
        self._closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._response.close()
        finally:
            self._context_manager.__exit__(None, None, None)


def _wait_for_auth(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    proxy_url: str,
    log_fn=None,
    max_wait: int = 180,
    poll_interval: int = 5,
    stream: bool = False,
    request_timeout: float = 300,
    prefer_httpx_stream: bool = False,
    min_account_count: int = 1,
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
):
    """Open OAuth and poll until an account is linked or timeout is reached.

    ``should_stop`` (any Stop, graceful too) ends the wait: nothing is resent yet.
    """
    _open_auth_browser_once(proxy_url, log_fn)
    _log = log_fn or _log_noop

    _log("")
    _log("Antigravity: Google account link required.")
    _log(f"Open {proxy_url}, add a Google account, then keep this window open.")
    _log(f"Waiting for account linking to complete... (timeout: {max_wait}s)")

    elapsed = 0
    while elapsed < max_wait:
        _raise_if_cancelled(cancel_generation, should_stop)
        if _wait_for_cancel(poll_interval, cancel_generation, should_stop):
            _raise_if_cancelled(cancel_generation, should_stop)
        elapsed += poll_interval

        if _proxy_account_count() >= max(1, int(min_account_count or 1)):
            _log("Antigravity: account detected, retrying request...")
            retry_resp = None
            try:
                _raise_if_cancelled(cancel_generation, should_stop)
                if stream and prefer_httpx_stream and httpx is not None:
                    retry_resp = _HttpxStreamResponseAdapter(
                        _stream_chat_with_httpx(
                            url,
                            payload,
                            headers,
                            request_timeout,
                            cancel_generation=cancel_generation,
                        )
                    )
                else:
                    retry_resp = requests.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=request_timeout,
                        stream=stream,
                    )
                    _raise_if_cancelled(cancel_generation)
                if retry_resp.status_code < 400:
                    return retry_resp
            except Exception:
                pass
            if retry_resp is not None:
                try:
                    retry_resp.close()
                except Exception:
                    pass

        _log(f"Still waiting for Antigravity account linking... ({elapsed}s / {max_wait}s)")

    return None


def _ensure_account_slot_available(
    account_id: Optional[int],
    proxy_url: str,
    log_fn=None,
    max_wait: float = 180,
    poll_interval: float = 2,
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> None:
    """Open OAuth and wait until the requested antigravityN/ account slot exists.

    Nothing has been sent yet, so ``should_stop`` (any Stop, graceful too) ends the wait.
    """
    if not account_id:
        return
    account_id = int(account_id)
    stored_accounts = get_stored_account_summary().get("accounts") or []
    if isinstance(stored_accounts, list) and len(stored_accounts) >= account_id:
        return
    if _proxy_account_count() >= account_id:
        return

    _log = log_fn or _log_noop
    _open_auth_browser_once(proxy_url, log_fn)
    _log(f"🔐 Antigravity: waiting for account slot #{account_id} to be linked...")

    elapsed = 0.0
    while elapsed < max_wait:
        _raise_if_cancelled(cancel_generation, should_stop)
        if _wait_for_cancel(poll_interval, cancel_generation, should_stop):
            _raise_if_cancelled(cancel_generation, should_stop)
        elapsed += poll_interval
        if _proxy_account_count() >= account_id:
            _log(f"✅ Antigravity: account slot #{account_id} detected.")
            return

    raise RuntimeError(
        f"Antigravity account slot #{account_id} is not linked yet.\n"
        f"Open {proxy_url}{OAUTH_START_ENDPOINT}, add the Google account, then retry."
    )


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

def _proxy_reports_unsupported(proxy_url: Optional[str] = None) -> bool:
    """Detect the upstream unsupported-version interstitial."""
    try:
        resp = requests.get(proxy_url or get_proxy_url(), timeout=5)
        text = (resp.text or "").lower()
        return "version of antigravity is no longer supported" in text
    except Exception:
        return False


def check_proxy_health() -> Dict[str, Any]:
    """Check if Shirochi-stack/antigravity-proxy is running."""
    proxy_url = get_proxy_url()

    try:
        resp = requests.get(f"{proxy_url}{STATUS_ENDPOINT}", timeout=5)
        if resp.status_code == 200:
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if _proxy_reports_unsupported(proxy_url):
                return {"healthy": False, "error": "Antigravity proxy version is no longer supported.", "details": data}
            return {"healthy": True, "details": data}
        status_error = f"HTTP {resp.status_code}"
    except requests.ConnectionError:
        return {"healthy": False, "error": "Connection refused - is antigravity-proxy running?"}
    except Exception as exc:
        status_error = str(exc)

    # Fallback for future-compatible OpenAI-only deployments.
    try:
        resp = requests.get(f"{proxy_url}{MODELS_ENDPOINT}", headers=_build_headers(), timeout=5)
        if resp.status_code == 200:
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if _proxy_reports_unsupported(proxy_url):
                return {"healthy": False, "error": "Antigravity proxy version is no longer supported.", "details": data}
            return {"healthy": True, "details": data}
    except Exception:
        pass

    if _proxy_reports_unsupported(proxy_url):
        return {"healthy": False, "error": "Antigravity proxy version is no longer supported."}

    return {"healthy": False, "error": status_error}


# ---------------------------------------------------------------------------
# Auto-launch proxy
# ---------------------------------------------------------------------------

def _candidate_executable(name: str) -> Optional[str]:
    path = shutil.which(name)
    if path:
        return path

    candidates: List[str] = []
    home = os.path.expanduser("~")

    if name == "bun":
        bun_install = os.environ.get("BUN_INSTALL", "").strip()
        if not bun_install:
            bun_install = os.path.join(home, ".bun")
        candidates.append(
            os.path.join(bun_install, "bin", "bun.exe" if sys.platform == "win32" else "bun")
        )

    if sys.platform == "win32":
        candidates.extend(
            [
                os.path.join(home, ".bun", "bin", f"{name}.exe"),
                os.path.join(home, ".bun", "bin", f"{name}.cmd"),
                os.path.join(os.environ.get("APPDATA", ""), "npm", f"{name}.cmd"),
                os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "bun", f"{name}.exe"),
            ]
        )
        if name == "npx":
            candidates.extend(
                [
                    os.path.join(os.environ.get("ProgramFiles", ""), "nodejs", "npx.cmd"),
                    os.path.join(
                        os.environ.get("LOCALAPPDATA", ""),
                        "Programs",
                        "nodejs",
                        "npx.cmd",
                    ),
                ]
            )

    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    return None


def _find_proxy_launch_command(runtime_dir: str) -> Optional[List[str]]:
    """Return a launch command for the downloaded upstream proxy runtime."""
    override = os.environ.get("ANTIGRAVITY_PROXY_LAUNCH_CMD", "").strip()
    if override:
        override = override.format(
            runtime_dir=runtime_dir,
            server=os.path.join(runtime_dir, "src", "server.ts"),
        )
        try:
            return shlex.split(override, posix=(sys.platform != "win32"))
        except Exception:
            return override.split()

    server_script = os.path.join(runtime_dir, "src", "server.ts")

    bun = _candidate_executable("bun")
    if bun:
        return [bun, "run", server_script]

    npx = _candidate_executable("npx")
    if npx:
        return [npx, "--yes", "--package", BUN_NPM_PACKAGE, "bun", "run", server_script]

    return None


def _format_command_for_log(command: List[str]) -> str:
    if sys.platform == "win32":
        return subprocess.list2cmdline(command)
    return shlex.join(command)


def _automatic_bun_install_command() -> Optional[List[str]]:
    """Return the official Bun install command for the current platform."""
    override = os.environ.get("ANTIGRAVITY_BUN_INSTALL_CMD", "").strip()
    if override:
        try:
            return shlex.split(override, posix=(sys.platform != "win32"))
        except Exception:
            return override.split()

    if sys.platform == "win32":
        powershell = _candidate_executable("powershell") or _candidate_executable("pwsh")
        if not powershell:
            return None
        return [
            powershell,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            (
                "$ErrorActionPreference = 'Stop'; "
                "Invoke-RestMethod https://bun.sh/install.ps1 | Invoke-Expression"
            ),
        ]

    curl = _candidate_executable("curl")
    bash = _candidate_executable("bash")
    if not curl or not bash:
        return None
    return [
        bash,
        "-c",
        f"{shlex.quote(curl)} -fsSL https://bun.com/install | {shlex.quote(bash)}",
    ]


def _install_bun_automatically(log_fn=None) -> Dict[str, Any]:
    """Install Bun for the current user and return a structured result."""
    _log = log_fn or _log_noop
    if not mobile_runtime.subprocesses_available() or run_logged_subprocess is None:
        return {"ok": False, "installed": False, "error": MOBILE_PROXY_HINT}
    command = _automatic_bun_install_command()
    if not command:
        error = "No supported automatic installer was found for this system."
        _log(f"❌ {error}")
        return {
            "installed": False,
            "error": error,
        }

    command_text = _format_command_for_log(command)
    _log("🧰 Bun and npx were not found. Glossarion is installing Bun automatically...")
    _log(f"▶ Running: {command_text}")

    try:
        popen_kwargs: Dict[str, Any] = {}
        if sys.platform == "win32":
            try:
                from shutdown_utils import subprocess_no_window_kwargs

                popen_kwargs.update(subprocess_no_window_kwargs())
            except Exception:
                pass
        result = run_logged_subprocess(
            command,
            log_fn=_log,
            timeout=BUN_INSTALL_TIMEOUT_SECONDS,
            env=os.environ.copy(),
            popen_kwargs=popen_kwargs,
        )
    except Exception as exc:
        error = f"Automatic Bun installation could not start: {exc}"
        _log(f"❌ {error}")
        return {"installed": False, "command": command_text, "error": error}

    output = str(result.get("output") or "No installer output was returned.")
    if result.get("timed_out"):
        error = f"Automatic Bun installation timed out after {BUN_INSTALL_TIMEOUT_SECONDS}s."
        _log(f"❌ {error}")
        return {"installed": False, "command": command_text, "error": error}
    if int(result.get("returncode", -1)) != 0:
        error = f"Bun installer exited with code {result.get('returncode')}: {output}"
        _log(f"❌ {error}")
        return {"installed": False, "command": command_text, "error": error}

    bun = _candidate_executable("bun")
    if not bun:
        error = f"The Bun installer finished, but Glossarion could not find bun. {output}"
        _log(f"❌ {error}")
        return {"installed": False, "command": command_text, "error": error}

    _log(f"✅ Bun installed successfully: {bun}")
    return {"installed": True, "command": command_text, "executable": bun}


def _proxy_launch_error(install_error: Optional[str] = None) -> str:
    if install_error:
        return (
            "Could not find Bun or npx, and Glossarion's automatic Bun installation failed.\n"
            f"Installer details: {install_error}\n"
            "Check the internet connection or security policy, then retry Antigravity Login."
        )
    return (
        "Could not find Bun or npx to launch the Antigravity proxy.\n"
        "Glossarion could not start an automatic Bun installer on this system.\n"
        "Check the internet connection or security policy, then retry Antigravity Login."
    )


def _running_status(auto_launched: bool, health: Dict[str, Any]) -> Dict[str, Any]:
    """ensure_proxy_running's result for a healthy proxy, with its version when known."""
    status: Dict[str, Any] = {"running": True, "auto_launched": auto_launched}
    version = (health.get("details") or {}).get("version")
    if version:
        status["version"] = str(version)
    return status


PROXY_START_STOPPED_ERROR = "Antigravity proxy start stopped by user."


@contextlib.contextmanager
def _proxy_launch_lock_unless_stopped(should_stop: Optional[Callable[[], bool]]):
    """Hold ``_proxy_launch_lock``; with ``should_stop``, stop waiting for it on a Stop."""
    if should_stop is None:
        with _proxy_launch_lock:
            yield
        return
    while not _proxy_launch_lock.acquire(timeout=0.2):
        if _stop_requested(None, should_stop):
            raise mobile_runtime.StopRequested()
    try:
        yield
    finally:
        _proxy_launch_lock.release()


def ensure_proxy_running(
    log_fn=None,
    notify_started: bool = True,
    force_update_check: bool = False,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Ensure the Antigravity proxy is running, auto-launching if needed.

    ``notify_started`` is disabled by callers that already own the follow-up
    action, such as a manual full catalog refresh, to avoid scheduling a second
    Antigravity-only poll for the same launch.

    ``force_update_check`` (an explicit model refresh) checks GitHub main now,
    skipping the update-check interval and an earlier failed download of this
    run; the proxy is still only replaced when that revision is newer.
    The result carries the running proxy ``version`` when it is known.

    ``should_stop`` (a request's Stop check): the caller stops waiting as soon as
    it is true and gets ``{"running": False, "cancelled": True, ...}``, whether
    the wait is for the launch lock another thread holds, a health check, an
    update check or the launch itself. A launch already under way (a proxy this
    call killed for an update) still finishes in the background; one that has
    not started is skipped.
    """
    if should_stop is None:
        return _ensure_proxy_running(log_fn, notify_started, force_update_check, None)
    should_stop = mobile_runtime.remember_stop(should_stop)
    try:
        return mobile_runtime.call_unless_stopped(
            lambda: _ensure_proxy_running(log_fn, notify_started, force_update_check, should_stop),
            should_stop,
            name="AntigravityProxyStart",
        )
    except mobile_runtime.StopRequested:
        return {
            "running": False,
            "auto_launched": False,
            "cancelled": True,
            "error": PROXY_START_STOPPED_ERROR,
        }


def _ensure_proxy_running(
    log_fn,
    notify_started: bool,
    force_update_check: bool,
    should_stop: Optional[Callable[[], bool]],
) -> Dict[str, Any]:
    """ensure_proxy_running's work; ``should_stop`` is checked before each step that
    would kill, download or launch, and while waiting for the proxy to answer."""
    global _proxy_process

    def check_stop() -> None:
        if _stop_requested(None, should_stop):
            raise mobile_runtime.StopRequested()

    _log = log_fn or _log_noop
    if not mobile_runtime.subprocesses_available():
        # Glossarion Mobile: the proxy runs on the user's PC (ANTIGRAVITY_PROXY_URL); only check it answers
        health = check_proxy_health()
        if health.get("healthy"):
            return {"running": True, "auto_launched": False}
        return {"running": False, "auto_launched": False,
                "error": f"{MOBILE_PROXY_HINT} ({get_proxy_url()}: {health.get('error') or 'no answer'})"}
    data_dir = _ensure_proxy_config()
    force_update = False

    with _proxy_launch_lock_unless_stopped(should_stop):
        check_stop()
        health = check_proxy_health()
        if health.get("healthy"):
            running_version = (health.get("details") or {}).get("version")
            if _cached_runtime_needs_update(
                data_dir, running_version, force_update_check=force_update_check,
            ):
                check_stop()  # the running proxy keeps serving; update it on the next request
                _log("🔄 Antigravity proxy update detected; restarting with the latest fork runtime...")
                _kill_proxy_by_port(_get_proxy_port())
                force_update = True
                time.sleep(2)
            else:
                return _running_status(False, health)

        if "no longer supported" in str(health.get("error", "")).lower():
            if not force_update:
                check_stop()
            _log("Antigravity proxy reports an unsupported version; updating the local proxy runtime...")
            _kill_proxy_by_port(_get_proxy_port())
            force_update = True
            time.sleep(2)

        if _proxy_process is not None:
            if _proxy_process.poll() is None:
                _log("Antigravity proxy process is running, waiting for it to become healthy...")
                for _ in range(15):
                    time.sleep(2)
                    check_stop()
                    health = check_proxy_health()
                    if health.get("healthy"):
                        if notify_started:
                            _notify_proxy_started()
                        return _running_status(True, health)
                return {
                    "running": False,
                    "auto_launched": True,
                    "error": "Proxy was launched but did not become healthy within 30s.",
                }
            _proxy_process = None

        if not force_update:
            check_stop()  # nothing was killed: skip the download and launch
        try:
            runtime_dir = _ensure_proxy_runtime(data_dir, log_fn=_log, force_update=force_update)
        except Exception as exc:
            return {
                "running": False,
                "auto_launched": False,
                "error": f"Failed to update Antigravity proxy runtime: {exc}",
            }

        if not force_update:
            check_stop()
        cmd = _find_proxy_launch_command(runtime_dir)
        if not cmd:
            install = _install_bun_automatically(log_fn=_log)
            if install.get("installed"):
                cmd = _find_proxy_launch_command(runtime_dir)
            if not cmd:
                install_error = str(
                    install.get("error")
                    or "Bun was installed, but no usable proxy launch command was found."
                )
                return {
                    "running": False,
                    "auto_launched": False,
                    "error": _proxy_launch_error(install_error),
                }

        _log(f"🚀 Auto-launching Antigravity proxy with: {' '.join(cmd)}")

        try:
            env = os.environ.copy()
            env.setdefault("BASE_URL", get_proxy_url())
            env.setdefault(
                "ACCOUNTS_FILE",
                os.path.join(data_dir, "antigravity-accounts.json"),
            )
            from proxy_token_storage import load_accounts
            # Runtime adapters are installed before migrating the account file.
            load_accounts(env["ACCOUNTS_FILE"], migrate=True)

            kwargs: Dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "stdin": subprocess.DEVNULL,
                "cwd": data_dir,
                "env": env,
            }

            if sys.platform == "win32":
                create_new_process_group = 0x00000200
                detached_process = 0x00000008
                try:
                    from shutdown_utils import subprocess_no_window_kwargs

                    kwargs.update(
                        subprocess_no_window_kwargs(
                            creationflags=create_new_process_group | detached_process
                        )
                    )
                except Exception:
                    kwargs["creationflags"] = create_new_process_group | detached_process
            else:
                kwargs["start_new_session"] = True

            _proxy_process = subprocess.Popen(cmd, **kwargs)
            _log(f"🟢 Antigravity proxy process started (PID {_proxy_process.pid}).")
        except Exception as exc:
            return {
                "running": False,
                "auto_launched": False,
                "error": f"Failed to launch proxy: {exc}",
            }

        for _ in range(30):
            time.sleep(1)
            check_stop()  # the launched proxy keeps starting; the next request waits for it
            if _proxy_process.poll() is not None:
                _proxy_process = None
                return {
                    "running": False,
                    "auto_launched": True,
                    "error": (
                        "Proxy process exited immediately. "
                        "Check that Node.js/npm or Bun is installed."
                    ),
                }
            health = check_proxy_health()
            if health.get("healthy"):
                _log("✅ Antigravity proxy is now running.")
                if notify_started:
                    _notify_proxy_started()
                return _running_status(True, health)

        return {
            "running": False,
            "auto_launched": True,
            "error": "Proxy launched but did not become healthy within 30s. Check the proxy logs.",
        }


def _kill_proxy_by_port(port: int = 3000) -> None:
    """Kill any process listening on the proxy port."""
    if not mobile_runtime.subprocesses_available():
        return  # a phone never owns the proxy process
    try:
        if sys.platform == "win32":
            try:
                from shutdown_utils import run_no_window
            except Exception:
                run_no_window = subprocess.run

            result = run_no_window(
                ["netstat", "-ano", "-p", "TCP"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            for line in result.stdout.splitlines():
                if f":{port}" in line and "LISTENING" in line:
                    parts = line.split()
                    pid = int(parts[-1])
                    run_no_window(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=5)
        else:
            subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True, timeout=5)
    except Exception:
        pass


def restart_proxy(log_fn=None) -> Dict[str, Any]:
    """Kill the running proxy and relaunch it."""
    global _proxy_process
    _log = log_fn or _log_noop
    _log("Antigravity: restarting proxy...")

    if _proxy_process is not None:
        try:
            _proxy_process.terminate()
            _proxy_process.wait(timeout=5)
        except Exception:
            try:
                _proxy_process.kill()
            except Exception:
                pass
        _proxy_process = None

    _kill_proxy_by_port(_get_proxy_port())
    time.sleep(2)
    return ensure_proxy_running(log_fn=log_fn)


def open_login(log_fn=None) -> str:
    """Ensure the proxy is running and open its Google OAuth add-account route."""
    status = ensure_proxy_running(log_fn=log_fn)
    if not status.get("running"):
        raise RuntimeError(status.get("error") or "Antigravity proxy is not running.")

    reset_auth_browser()
    proxy_url = get_proxy_url()
    auth_url = f"{proxy_url}{OAUTH_START_ENDPOINT}"
    (log_fn or _log_noop)(f"🔐 Antigravity: opening Google login at {auth_url}")
    webbrowser.open(auth_url)
    return auth_url


def open_dashboard(log_fn=None) -> str:
    """Ensure the proxy is running and open its local account dashboard."""
    status = ensure_proxy_running(log_fn=log_fn)
    if not status.get("running"):
        raise RuntimeError(status.get("error") or "Antigravity proxy is not running.")

    proxy_url = get_proxy_url()
    (log_fn or _log_noop)(f"🛸 Antigravity: opening proxy dashboard at {proxy_url}")
    webbrowser.open(proxy_url)
    return proxy_url


def _safe_account_summary(account: Dict[str, Any]) -> Dict[str, Any]:
    quota_rows = []
    for row in account.get("quota") or []:
        if not isinstance(row, dict):
            continue
        quota_rows.append(
            {
                "name": row.get("groupName") or row.get("limitName") or "Unknown",
                "left": row.get("quotaLeft") or "",
                "reset_in": row.get("resetIn") or "",
            }
        )

    model_scores = account.get("modelScores") if isinstance(account.get("modelScores"), dict) else {}
    capabilities = account.get("capabilities") if isinstance(account.get("capabilities"), dict) else {}
    unsupported = sorted(str(model) for model, allowed in capabilities.items() if allowed is False)

    return {
        "email": account.get("email") or "unknown",
        "project_id": account.get("projectId") or account.get("managedProjectId") or "",
        "health_score": account.get("healthScore"),
        "quota": quota_rows,
        "model_scores": dict(sorted(model_scores.items(), key=lambda item: str(item[0]))),
        "unsupported_models": unsupported,
        "auth_expired": _account_login_expired(account),
    }


def expired_accounts_notice(summary: Any) -> str:
    """The sign-in-again message for a summary with expired accounts, else ''."""
    accounts = summary.get("accounts") if isinstance(summary, dict) else None
    emails = [
        str(account.get("email") or "unknown")
        for account in (accounts if isinstance(accounts, list) else [])
        if isinstance(account, dict) and account.get("auth_expired")
    ]
    return login_expired_message(emails) if emails else ""


def _accounts_file_path() -> str:
    return (
        os.environ.get("ANTIGRAVITY_ACCOUNTS_FILE", "").strip()
        or os.environ.get("ACCOUNTS_FILE", "").strip()
        or os.path.join(_get_proxy_data_dir(), "antigravity-accounts.json")
    )


def _load_stored_accounts() -> List[Dict[str, Any]]:
    path = _accounts_file_path()
    if not path or not os.path.exists(path):
        return []
    try:
        from proxy_token_storage import load_accounts
    except ImportError:  # Glossarion Mobile: the accounts live on the PC that runs the proxy
        return []
    data = load_accounts(path)

    if isinstance(data, list):
        raw_accounts = data
    elif isinstance(data, dict):
        raw_accounts = data.get("accounts") or []
    else:
        raw_accounts = []

    return [
        account for account in raw_accounts
        if isinstance(account, dict) and account.get("refreshToken")
    ]


def get_stored_account_summary() -> Dict[str, Any]:
    """Return sanitized account data from the local proxy accounts file.

    This performs no network I/O and intentionally strips OAuth tokens.
    """
    try:
        accounts = [_safe_account_summary(account) for account in _load_stored_accounts()]
    except Exception as exc:
        return {
            "healthy": False,
            "stored": True,
            "error": f"Could not read stored Antigravity accounts: {exc}",
            "accounts": [],
        }

    return {
        "healthy": bool(accounts),
        "stored": True,
        "version": "stored",
        "strategy": "stored",
        "accounts": accounts,
        "error": "" if accounts else "No stored Antigravity accounts.",
    }


def get_account_summary() -> Dict[str, Any]:
    """Return sanitized proxy status for GUI logging.

    The raw proxy status includes OAuth tokens. This intentionally strips them.
    """
    health = check_proxy_health()
    if not health.get("healthy"):
        return {
            "healthy": False,
            "error": health.get("error") or "Antigravity proxy is not running.",
            "accounts": [],
        }

    details = health.get("details") if isinstance(health.get("details"), dict) else {}
    raw_accounts = details.get("accounts") if isinstance(details.get("accounts"), list) else []
    return {
        "healthy": True,
        "version": details.get("version") or "",
        "strategy": details.get("strategy") or "",
        "supported_models": details.get("supportedModels") or [],
        "accounts": [_safe_account_summary(acc) for acc in raw_accounts if isinstance(acc, dict)],
    }


def reset_account_rankings(log_fn=None) -> Dict[str, Any]:
    """Reset proxy account health, cooldowns, model scores, and unsupported flags."""
    status = ensure_proxy_running(log_fn=log_fn)
    if not status.get("running"):
        raise RuntimeError(status.get("error") or "Antigravity proxy is not running.")

    resp = requests.post(f"{get_proxy_url()}/api/accounts/reset-all", timeout=15)
    if resp.status_code >= 400:
        raise RuntimeError(f"Antigravity reset failed: HTTP {resp.status_code} - {(resp.text or '')[:500]}")
    (log_fn or _log_noop)("♻️ Antigravity: reset account rankings, cooldowns, quotas, and capability flags.")
    return get_account_summary()


def logout(log_fn=None) -> int:
    """Remove every Google account from the local proxy (its ``DELETE /api/accounts/<email>`` route, the one its
    dashboard's remove button uses, so the running proxy forgets them too). Returns how many were removed."""
    emails = [str(a.get("email") or "") for a in _load_stored_accounts()]
    emails = [email for email in dict.fromkeys(emails) if email]
    if not emails:
        return 0
    status = ensure_proxy_running(log_fn=log_fn)
    if not status.get("running"):
        raise RuntimeError(status.get("error") or "Antigravity proxy is not running.")
    from urllib.parse import quote

    for email in emails:
        resp = requests.delete(f"{get_proxy_url()}/api/accounts/{quote(email, safe='@')}", timeout=15)
        if resp.status_code >= 400:
            raise RuntimeError(f"Antigravity logout failed: HTTP {resp.status_code} - {(resp.text or '')[:500]}")
    (log_fn or _log_noop)(f"🔓 Antigravity: removed {len(emails)} account(s) from the local proxy.")
    return len(emails)


# ---------------------------------------------------------------------------
# Send request helpers
# ---------------------------------------------------------------------------

def _ensure_proxy_for_request(log_fn=None, should_stop: Optional[Callable[[], bool]] = None) -> None:
    """Run the fork update check before every new API request.

    Nothing is sent yet: ``should_stop`` (any Stop) ends the wait as a cancel.
    """
    status = ensure_proxy_running(log_fn=log_fn, should_stop=should_stop)
    if status.get("cancelled"):
        raise RuntimeError("Antigravity: proxy start cancelled by user")
    if not status.get("running"):
        raise RuntimeError(status.get("error") or "Antigravity proxy is not running.")


def _post_chat(
    payload: Dict[str, Any],
    timeout: float,
    stream: bool,
    headers: Optional[Dict[str, str]] = None,
    cancel_generation: Optional[int] = None,
) -> requests.Response:
    _raise_if_cancelled(cancel_generation)
    return requests.post(
        f"{get_proxy_url()}{CHAT_COMPLETIONS_ENDPOINT}",
        json=payload,
        headers=headers or _build_headers(),
        timeout=timeout,
        stream=stream,
    )


def _stream_chat_with_httpx(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    timeout: float,
    cancel_generation: Optional[int] = None,
):
    _raise_if_cancelled(cancel_generation)
    if httpx is None:
        raise ImportError("httpx is not installed")

    stream_headers = {
        **headers,
        "Accept": "text/event-stream",
        # Disable gzip so SSE events are yielded as the proxy flushes them.
        "Accept-Encoding": "identity",
    }
    connect_timeout = min(30.0, float(timeout)) if timeout else 30.0
    timeout_config = httpx.Timeout(timeout, connect=connect_timeout)
    return _CancellableHttpxStream(url, payload, stream_headers, timeout_config, cancel_generation)


class _PendingHttpxRequest:
    """Let Stop close an httpx request that is still waiting for response headers.

    The proxy has no timer of its own, so a slow model may not answer for minutes;
    closing the socket ends the wait here and makes the proxy abort the upstream call.
    """

    def __init__(self, client: Any):
        self._client = client

    def _transports(self) -> list:
        # The default transport plus any proxy mounts (HTTP_PROXY, the Windows
        # registry or macOS system proxy): a request may be pending in either.
        transports = []
        try:
            transports.append(self._client._transport)
        except Exception:
            pass
        try:
            transports.extend(self._client._mounts.values())
        except Exception:
            pass
        return [t for t in transports if t is not None]

    @staticmethod
    def _connection_socket(connection: Any):
        # Direct: HTTPConnection._connection._network_stream. Proxied connections
        # nest one more _connection level (Forward/Tunnel/Socks -> HTTPConnection).
        current = connection
        for _ in range(4):
            stream = getattr(current, "_network_stream", None)
            if stream is not None:
                try:
                    return stream.get_extra_info("socket")
                except Exception:
                    return None
            current = getattr(current, "_connection", None)
            if current is None:
                return None
        return None

    def close(self) -> None:
        import socket as _socket
        connections = []
        for transport in self._transports():
            try:
                connections.extend(list(transport._pool.connections))
            except Exception:
                pass
        for connection in connections:
            sock = self._connection_socket(connection)
            if sock is not None:
                try:
                    sock.shutdown(_socket.SHUT_RDWR)
                except Exception:
                    pass
        try:
            self._client.close()
        except Exception:
            pass


class _CancellableHttpxStream:
    """httpx.stream() equivalent whose request stays closable by cancel_stream()."""

    def __init__(self, url, payload, headers, timeout_config, cancel_generation=None):
        self._args = (url, payload, headers, timeout_config)
        self._cancel_generation = cancel_generation
        self._client = None
        self._pending = None
        self._stream = None

    def __enter__(self):
        url, payload, headers, timeout_config = self._args
        self._client = httpx.Client(timeout=timeout_config)
        self._pending = _PendingHttpxRequest(self._client)
        _register_active_response(self._pending)
        try:
            # Stop may have arrived before the request became closable.
            _raise_if_cancelled(self._cancel_generation)
            self._stream = self._client.stream("POST", url, json=payload, headers=headers)
            return self._stream.__enter__()
        except BaseException:
            self._cleanup()
            raise

    def __exit__(self, exc_type, exc, tb):
        try:
            if self._stream is not None:
                return self._stream.__exit__(exc_type, exc, tb)
            return False
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        _unregister_active_response(self._pending)
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass


def _raise_connection_refused() -> None:
    raise RuntimeError(
        "Antigravity proxy connection refused. "
        "Use Glossarion's Antigravity auto-launch/restart so it can update the proxy runtime, "
        f"Then open {get_proxy_url()} and add your Google account."
    )


def _format_duration_from_seconds(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _cooldown_remaining(value: Any, now: Optional[float] = None) -> str:
    try:
        expiry = float(value)
    except Exception:
        return ""
    if expiry < 10_000_000_000:
        expiry *= 1000
    remaining = expiry - ((now or time.time()) * 1000)
    if remaining <= 0:
        return ""
    return _format_duration_from_seconds(remaining / 1000)


def _model_family_terms(model: str) -> List[str]:
    lower = _normalize_model_name(model or "").lower()
    terms = []
    for term in ("gemini", "claude", "gpt"):
        if term in lower:
            terms.append(term)
    return terms


def _row_matches_model_family(row: Dict[str, Any], terms: List[str]) -> bool:
    if not terms:
        return True
    text = " ".join(
        str(row.get(key) or "")
        for key in ("groupName", "limitName", "name")
    ).lower()
    return any(term in text for term in terms)


def _format_rate_limit_context(model: str = "", account_id: Optional[int] = None) -> str:
    try:
        accounts = _load_stored_accounts()
    except Exception:
        accounts = []
    if not accounts:
        return "Antigravity quota/rate limit detail: no stored account quota metadata is available."

    terms = _model_family_terms(model)
    now = time.time()
    if account_id and 1 <= int(account_id) <= len(accounts):
        selected = [(int(account_id), accounts[int(account_id) - 1])]
    else:
        selected = list(enumerate(accounts, start=1))

    lines = []
    for slot, account in selected[:6]:
        if not isinstance(account, dict):
            continue
        account_bits = []

        cooldowns = account.get("cooldowns") if isinstance(account.get("cooldowns"), dict) else {}
        cooldown_bits = []
        for key, expiry in sorted(cooldowns.items(), key=lambda item: str(item[0])):
            key_text = str(key)
            if terms and not any(term in key_text.lower() for term in terms):
                continue
            remaining = _cooldown_remaining(expiry, now=now)
            if remaining:
                cooldown_bits.append(f"{key_text} resets in {remaining}")
        if cooldown_bits:
            account_bits.append("cooldown " + ", ".join(cooldown_bits[:3]))

        quota_rows = account.get("quota") if isinstance(account.get("quota"), list) else []
        relevant_rows = [
            row for row in quota_rows
            if isinstance(row, dict) and _row_matches_model_family(row, terms)
        ]
        if not relevant_rows and terms:
            relevant_rows = [
                row for row in quota_rows
                if isinstance(row, dict) and str(row.get("quotaLeft") or "").strip() in ("0%", "0")
            ]
        relevant_rows.sort(key=lambda row: 0 if str(row.get("quotaLeft") or "").strip() in ("0%", "0") else 1)
        quota_bits = []
        for row in relevant_rows[:3]:
            name = row.get("groupName") or row.get("limitName") or "quota"
            left = row.get("quotaLeft") or ""
            reset = row.get("resetIn") or ""
            detail = str(name)
            if left:
                detail += f" {left} left"
            if reset:
                detail += f", reset in {reset}"
            quota_bits.append(detail)
        if quota_bits:
            account_bits.append("quota " + "; ".join(quota_bits))

        if account_bits:
            email = str(account.get("email") or "").strip()
            label = f"account slot #{slot}"
            if email:
                label += f" ({email})"
            lines.append(f"{label}: " + " | ".join(account_bits))

    if not lines:
        return "Antigravity quota/rate limit detail: proxy reported quota/rate exhaustion, but no matching active cooldown or quota row was found."
    return "Antigravity quota/rate limit detail: " + " || ".join(lines)


def _format_proxy_status_message(
    status_code: int,
    error_text: str,
    payload: Optional[Dict[str, Any]] = None,
    account_id: Optional[int] = None,
) -> str:
    error_msg = _extract_error_message_from_text(error_text)
    is_rate_limit = _error_text_suggests_rate_limit(error_msg)
    display_status = 429 if is_rate_limit else status_code
    message = f"Antigravity: HTTP {display_status} - {error_msg}"
    if is_rate_limit:
        model = str((payload or {}).get("model") or "")
        message += "\n" + _format_rate_limit_context(model=model, account_id=account_id)
    return message


def _raise_for_proxy_status(
    resp: requests.Response,
    payload: Optional[Dict[str, Any]] = None,
    account_id: Optional[int] = None,
    log_fn=None,
) -> None:
    error_msg = _extract_error_message(resp)
    message = _format_proxy_status_message(resp.status_code, error_msg, payload=payload, account_id=account_id)
    if _error_text_suggests_rate_limit(error_msg):
        (log_fn or _log_noop)(message)
    raise RuntimeError(message)


def send_message(
    messages: List[Dict],
    model: str = "claude-sonnet-4-6",
    temperature: Optional[float] = 0.7,
    max_tokens: int = 8192,
    timeout: float = 300,
    log_fn=None,
    account_id: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Send a non-streaming message to Shirochi-stack/antigravity-proxy.

    ``should_stop`` ends the waits before the send (proxy start, account slot).
    """
    _raise_if_cancelled()
    proxy_url = get_proxy_url()
    url = f"{proxy_url}{CHAT_COMPLETIONS_ENDPOINT}"
    if account_id is None:
        account_id = _extract_antigravity_account_id(model)
    if account_id is None:
        account_id = 1
    payload = _payload_for_openai_chat(messages, model, temperature, max_tokens, stream=False)

    _log = log_fn or _log_noop
    pre_send_stopped = _pre_send_stop_check(capture_cancel_generation(), should_stop)
    _ensure_proxy_for_request(_log, should_stop=pre_send_stopped)
    _ensure_proxy_log_forwarder(_log)
    _ensure_account_slot_available(account_id, proxy_url, _log, should_stop=should_stop)
    headers = _build_headers(account_id)
    _log(f"🚀 Antigravity: sending to {proxy_url} (model={payload['model']})")
    if account_id:
        _log(_account_slot_log_message(account_id, headers))
    _log_payload_token_limit(_log, max_tokens, payload)

    try:
        _raise_if_cancelled()
        resp = _post_chat(payload, timeout=timeout, stream=False, headers=headers)
    except requests.ConnectionError:
        _raise_connection_refused()
    except requests.Timeout:
        raise RuntimeError(
            f"Antigravity proxy request timed out after {timeout}s. "
            "The model may need more time for long translations."
        )

    _raise_if_cancelled()
    if resp.status_code != 200:
        expired = _login_expired_error(resp.status_code, getattr(resp, "text", "") or "", account_id)
        if expired is not None:
            raise expired
    if _should_wait_for_auth(resp):
        error_text = _extract_error_message(resp)
        auth_resp = _wait_for_auth(
            url,
            payload,
            headers,
            proxy_url,
            log_fn,
            stream=False,
            request_timeout=timeout,
            min_account_count=_min_accounts_for_auth_retry(error_text, account_id),
        )
        if auth_resp is not None:
            resp = auth_resp
        else:
            _raise_if_cancelled()
            raise RuntimeError(
                f"Antigravity: authentication timed out.\n"
                f"Open {proxy_url} and add your Google account, then try again."
            )

    if resp.status_code != 200:
        _raise_for_proxy_status(resp, payload=payload, account_id=account_id, log_fn=_log)

    _log_proxy_selected_account(resp, _log, account_id)

    try:
        data = resp.json()
    except Exception as exc:
        raise RuntimeError(f"Antigravity: invalid JSON response from proxy: {exc}")

    return _parse_openai_chat_response(data)


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

def _log_text_stream(text: str, log_buf: List[str], log_fn) -> None:
    if not text:
        return

    combined = "".join(log_buf) + text
    for tag in ("</h1>", "</h2>", "</h3>", "</h4>", "</h5>", "</h6>", "</p>"):
        combined = combined.replace(tag, tag + "\n")

    if "\n" in combined:
        parts = combined.split("\n")
        for part in parts[:-1]:
            log_fn(part)
        log_buf[:] = [parts[-1]]
    else:
        log_buf[:] = [combined]
        if len(combined) > 150:
            log_fn(combined)
            log_buf.clear()


def _iter_stream_lines(resp: Any) -> Iterable[Any]:
    try:
        yield from resp.iter_lines(decode_unicode=True, chunk_size=1)
    except TypeError:
        yield from resp.iter_lines()


def _stream_error_message(event: Dict[str, Any]) -> str:
    error = event.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("code") or error.get("type") or error
        try:
            return json.dumps(error, ensure_ascii=False)
        except Exception:
            return str(message)
    if error:
        return str(error)
    return ""


def _consume_openai_stream(
    resp: Any,
    log_fn=None,
    log_stream: bool = True,
    cancel_generation: Optional[int] = None,
    max_tokens: Any = None,
    account_id: Optional[int] = None,
) -> Dict[str, Any]:
    _log = log_fn or _log_noop
    collected_content: List[str] = []
    finish_reason = None
    provider_finish_reason = None
    provider_block_reason = None
    provider_block_message = None
    usage = None
    got_first_data = False
    saw_done_marker = False
    t_start = time.time()
    log_buf: List[str] = []
    thinking_buf: List[str] = []
    thinking_started = False
    # Antigravity always streams. When its live log is visible, reasoning is
    # part of that same forced stream rather than a separately gated channel.
    stream_thinking = bool(log_stream)

    if cancel_generation is None:
        cancel_generation = capture_cancel_generation()
    _raise_if_cancelled(cancel_generation)
    _log_proxy_selected_account(resp, _log, account_id)
    _register_active_response(resp)
    try:
        try:
            resp.encoding = "utf-8"
        except Exception:
            pass

        for line in _iter_stream_lines(resp):
            if is_cancel_generation_cancelled(cancel_generation):
                resp.close()
                raise RuntimeError("Antigravity: stream cancelled by user")

            if not line:
                continue
            if isinstance(line, bytes):
                line = line.decode("utf-8", errors="replace")
            if not line.startswith("data: "):
                continue

            data_str = line[6:].strip()
            if data_str == "[DONE]":
                saw_done_marker = True
                break

            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            error_message = _stream_error_message(event)
            if error_message:
                raise RuntimeError(f"Antigravity: stream error - {error_message}")

            if not got_first_data:
                got_first_data = True
                _log(f"Antigravity: first token in {time.time() - t_start:.1f}s, streaming...")

            if event.get("usage"):
                usage = event.get("usage")
            if "provider_block_reason" in event:
                provider_block_reason = event.get("provider_block_reason")
            if "provider_block_message" in event:
                provider_block_message = event.get("provider_block_message")

            choices = event.get("choices") or []
            if not choices:
                continue

            choice = choices[0]
            delta = choice.get("delta") or {}

            reasoning = delta.get("reasoning_content") or ""
            if reasoning and log_stream and stream_thinking:
                if not thinking_started:
                    thinking_started = True
                    _log("[antigravity] Thinking...")
                _log_text_stream(reasoning, thinking_buf, _log)

            text = delta.get("content") or ""
            if text:
                collected_content.append(text)
                if log_stream:
                    _log_text_stream(text, log_buf, _log)

            reported_finish_reason = choice.get("finish_reason")
            normalized_finish_reason = _normalize_proxy_finish_reason(reported_finish_reason)
            if normalized_finish_reason is not None:
                provider_finish_reason = (
                    event.get("provider_finish_reason")
                    if "provider_finish_reason" in event
                    else reported_finish_reason
                )
                finish_reason = normalized_finish_reason

        if log_stream and thinking_buf:
            remainder = "".join(thinking_buf).strip()
            if remainder:
                _log(f"    {remainder}")

        if log_stream and log_buf:
            remainder = "".join(log_buf).strip()
            if remainder:
                _log(remainder)

        _raise_if_cancelled(cancel_generation)

    finally:
        _unregister_active_response(resp)
        try:
            resp.close()
        except Exception:
            pass

    if finish_reason is None:
        _log("❌ Antigravity: stream ended without an explicit finish_reason")
        raise RuntimeError(
            "Antigravity: stream ended without an explicit finish_reason"
        )

    terminal_usage = {}
    if isinstance(usage, dict):
        terminal_usage = {
            key: usage.get(key)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            if key in usage
        }
    terminal_metadata_emoji = "🛡️" if finish_reason == "content_filter" else "📊"
    _log(
        f"{terminal_metadata_emoji} Antigravity: terminal metadata "
        f"provider_finish_reason={provider_finish_reason!r}, "
        f"provider_block_reason={provider_block_reason!r}, "
        f"finish_reason={finish_reason!r}, max_tokens={max_tokens!r}, "
        f"usage={terminal_usage!r}"
    )
    _log(f"Antigravity: stream finished in {time.time() - t_start:.1f}s")
    return {
        "content": "".join(collected_content),
        "finish_reason": finish_reason,
        "provider_finish_reason": provider_finish_reason,
        "provider_block_reason": provider_block_reason,
        "provider_block_message": provider_block_message,
        "finish_reason_observed": True,
        "stream_done_observed": saw_done_marker,
        "usage": usage,
        "raw_response": None,
    }


def send_message_stream(
    messages: List[Dict],
    model: str = "claude-sonnet-4-6",
    temperature: Optional[float] = 0.7,
    max_tokens: int = 8192,
    timeout: float = 300,
    log_fn=None,
    log_stream: bool = True,
    account_id: Optional[int] = None,
    cancel_generation: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Send a streaming message to Shirochi-stack/antigravity-proxy.

    ``should_stop``: the caller's Stop check for the waits before anything is sent
    (proxy start, account slot, account linking); a graceful stop ends them too.
    Once the stream is open only this request's cancel generation ends it.
    """
    request_cancel_generation = (
        capture_cancel_generation()
        if cancel_generation is None
        else int(cancel_generation)
    )
    _raise_if_cancelled(request_cancel_generation)
    proxy_url = get_proxy_url()
    url = f"{proxy_url}{CHAT_COMPLETIONS_ENDPOINT}"
    if account_id is None:
        account_id = _extract_antigravity_account_id(model)
    if account_id is None:
        account_id = 1
    payload = _payload_for_openai_chat(messages, model, temperature, max_tokens, stream=True)

    _log = log_fn or _log_noop
    _ensure_proxy_for_request(
        _log, should_stop=_pre_send_stop_check(request_cancel_generation, should_stop),
    )
    _ensure_proxy_log_forwarder(_log)
    _ensure_account_slot_available(
        account_id,
        proxy_url,
        _log,
        cancel_generation=request_cancel_generation,
        should_stop=should_stop,
    )
    headers = _build_headers(account_id)
    _log(f"🌊 Antigravity: streaming from {proxy_url} (model={payload['model']})")
    if account_id:
        _log(_account_slot_log_message(account_id, headers))
    _log_payload_token_limit(_log, max_tokens, payload)

    try:
        _raise_if_cancelled(request_cancel_generation)
        with _stream_chat_with_httpx(
            url,
            payload,
            headers,
            timeout,
            cancel_generation=request_cancel_generation,
        ) as resp:
            _raise_if_cancelled(request_cancel_generation)
            if resp.status_code != 200:
                try:
                    error_text = resp.read().decode("utf-8", errors="replace")[:20000]
                except Exception:
                    error_text = ""

                expired = _login_expired_error(resp.status_code, error_text, account_id)
                if expired is not None:
                    raise expired
                if _should_wait_for_auth_status_error(resp.status_code, error_text):
                    auth_resp = _wait_for_auth(
                        url,
                        payload,
                        headers,
                        proxy_url,
                        log_fn,
                        stream=True,
                        request_timeout=timeout,
                        prefer_httpx_stream=True,
                        min_account_count=_min_accounts_for_auth_retry(error_text, account_id),
                        cancel_generation=request_cancel_generation,
                        should_stop=should_stop,
                    )
                    if auth_resp is not None:
                        return _consume_openai_stream(
                            auth_resp,
                            log_fn=log_fn,
                            log_stream=log_stream,
                            cancel_generation=request_cancel_generation,
                            max_tokens=payload.get("max_tokens"),
                            account_id=account_id,
                        )
                    _raise_if_cancelled(request_cancel_generation)
                    raise RuntimeError(
                        f"Antigravity: authentication timed out.\n"
                        f"Open {proxy_url} and add your Google account, then try again."
                    )

                message = _format_proxy_status_message(
                    resp.status_code,
                    error_text,
                    payload=payload,
                    account_id=account_id,
                )
                if _error_text_suggests_rate_limit(message):
                    _log(message)
                raise RuntimeError(message)

            try:
                return _consume_openai_stream(
                    resp,
                    log_fn=log_fn,
                    log_stream=log_stream,
                    cancel_generation=request_cancel_generation,
                    max_tokens=payload.get("max_tokens"),
                    account_id=account_id,
                )
            except RuntimeError as stream_exc:
                error_text = str(stream_exc)
                if _error_text_suggests_account_setup(error_text):
                    auth_resp = _wait_for_auth(
                        url,
                        payload,
                        headers,
                        proxy_url,
                        log_fn,
                        stream=True,
                        request_timeout=timeout,
                        prefer_httpx_stream=True,
                        min_account_count=_min_accounts_for_auth_retry(error_text, account_id),
                        cancel_generation=request_cancel_generation,
                        should_stop=should_stop,
                    )
                    if auth_resp is not None:
                        return _consume_openai_stream(
                            auth_resp,
                            log_fn=log_fn,
                            log_stream=log_stream,
                            cancel_generation=request_cancel_generation,
                            max_tokens=payload.get("max_tokens"),
                            account_id=account_id,
                        )
                    raise RuntimeError(
                        f"Antigravity: authentication timed out.\n"
                        f"Open {proxy_url} and add your Google account, then try again."
                    )
                raise

    except ImportError:
        _log("Antigravity: httpx is not installed, falling back to requests streaming.")
    except Exception as exc:
        # Stop closes a request still waiting for headers; report that as a cancel.
        if (
            not isinstance(exc, RuntimeError)
            and is_cancel_generation_cancelled(request_cancel_generation)
        ):
            raise RuntimeError("Antigravity: stream cancelled by user") from exc
        if httpx is not None and isinstance(exc, httpx.ConnectError):
            _raise_connection_refused()
        if httpx is not None and isinstance(exc, httpx.TimeoutException):
            raise RuntimeError(f"Antigravity proxy streaming request timed out after {timeout}s.")
        raise

    try:
        _raise_if_cancelled(request_cancel_generation)
        resp = _post_chat(
            payload,
            timeout=timeout,
            stream=True,
            headers=headers,
            cancel_generation=request_cancel_generation,
        )
    except requests.ConnectionError:
        _raise_connection_refused()
    except requests.Timeout:
        raise RuntimeError(f"Antigravity proxy streaming request timed out after {timeout}s.")

    try:
        _raise_if_cancelled(request_cancel_generation)
    except Exception:
        try:
            resp.close()
        except Exception:
            pass
        raise
    if resp.status_code != 200:
        try:
            expired = _login_expired_error(resp.status_code, resp.text[:20000], account_id)
        except Exception:
            expired = None
        if expired is not None:
            try:
                resp.close()
            except Exception:
                pass
            raise expired
    if _should_wait_for_auth(resp):
        error_text = _extract_error_message(resp)
        try:
            resp.close()
        except Exception:
            pass
        auth_resp = _wait_for_auth(
            url,
            payload,
            headers,
            proxy_url,
            log_fn,
            stream=True,
            request_timeout=timeout,
            min_account_count=_min_accounts_for_auth_retry(error_text, account_id),
            cancel_generation=request_cancel_generation,
            should_stop=should_stop,
        )
        if auth_resp is not None:
            resp = auth_resp
        else:
            _raise_if_cancelled(request_cancel_generation)
            raise RuntimeError(
                f"Antigravity: authentication timed out.\n"
                f"Open {proxy_url} and add your Google account, then try again."
            )

    if resp.status_code != 200:
        try:
            error_text = resp.text[:20000]
        except Exception:
            error_text = ""
        try:
            resp.close()
        except Exception:
            pass
        message = _format_proxy_status_message(
            resp.status_code,
            error_text,
            payload=payload,
            account_id=account_id,
        )
        if _error_text_suggests_rate_limit(message):
            _log(message)
        raise RuntimeError(message)

    try:
        return _consume_openai_stream(
            resp,
            log_fn=log_fn,
            log_stream=log_stream,
            cancel_generation=request_cancel_generation,
            max_tokens=payload.get("max_tokens"),
            account_id=account_id,
        )
    except RuntimeError as stream_exc:
        error_text = str(stream_exc)
        if _error_text_suggests_account_setup(error_text):
            auth_resp = _wait_for_auth(
                url,
                payload,
                headers,
                proxy_url,
                log_fn,
                stream=True,
                request_timeout=timeout,
                min_account_count=_min_accounts_for_auth_retry(error_text, account_id),
                cancel_generation=request_cancel_generation,
                should_stop=should_stop,
            )
            if auth_resp is not None:
                return _consume_openai_stream(
                    auth_resp,
                    log_fn=log_fn,
                    log_stream=log_stream,
                    cancel_generation=request_cancel_generation,
                    max_tokens=payload.get("max_tokens"),
                    account_id=account_id,
                )
            raise RuntimeError(
                f"Antigravity: authentication timed out.\n"
                f"Open {proxy_url} and add your Google account, then try again."
            )
        raise
