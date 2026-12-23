"""The pinned ffmpeg and ffprobe programs of the ``ffmpeg`` runtime package ("Video subtitles (ffmpeg)").

Static builds (ffmpeg 6.1.1) from the ``ffmpeg-static`` project's GitHub release ``b6.1.1``: one gzip-compressed
executable per tool and platform, downloaded only when the user installs the package, never bundled. The names,
sizes and SHA-256 values are the ones the Rust app uses (``rust/engine/crates/glossarion-translator/src/
ffmpeg_deps.rs``; ``tests/test_video_media.py`` fails when the two lists differ).

``runtime_packages`` downloads, checks, installs and removes them like any other package; this module only knows
the pins, how one archive is unpacked and where the installed programs are. ``video_media`` runs them.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import platform
import sys
import sysconfig
import zlib
from dataclasses import dataclass
from typing import List

VERSION = "6.1.1"
RELEASE_TAG = "b6.1.1"
RELEASE_BASE = "https://github.com/eugeneware/ffmpeg-static/releases/download"
PACKAGE_ID = "ffmpeg"
TOOLS = ("ffmpeg", "ffprobe")


class BadBinary(Exception):
    """The unpacked program is not the pinned build."""


@dataclass(frozen=True)
class Asset:
    """One release asset: ``size`` / ``sha256`` of the ``.gz``, ``binary_*`` of the program inside it."""

    tool: str
    os: str
    arch: str
    archive: str
    size: int
    sha256: str
    binary_size: int
    binary_sha256: str

    @property
    def url(self) -> str:
        return f"{RELEASE_BASE}/{RELEASE_TAG}/{self.archive}"

    @property
    def binary_name(self) -> str:
        return binary_name(self.tool, self.os)


ASSETS = (
    Asset("ffmpeg", "windows", "x86_64", "ffmpeg-win32-x64.gz", 29_581_307,
          "8883a3dffbd0a16cf4ef95206ea05283f78908dbfb118f73c83f4951dcc06d77", 82_797_568,
          "04e1307997530f9cf2fe35cba2ca7e8875ca91da02f89d6c7243df819c94ad00"),
    Asset("ffmpeg", "linux", "x86_64", "ffmpeg-linux-x64.gz", 29_354_986,
          "bfe8a8fc511530457b528c48d77b5737527b504a3797a9bc4866aeca69c2dffa", 79_826_272,
          "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"),
    Asset("ffmpeg", "linux", "aarch64", "ffmpeg-linux-arm64.gz", 25_568_691,
          "754a678672298bc68156adff58aa7385a592c2b30b1d0ae8750c45c915c4bac0", 51_134_160,
          "6bb182d0d75d23028db82e9e4f723ca69b853d055698486e6984ddb2c06fb8ce"),
    Asset("ffmpeg", "macos", "aarch64", "ffmpeg-darwin-arm64.gz", 19_246_198,
          "8923876afa8db5585022d7860ec7e589af192f441c56793971276d450ed3bbfa", 45_568_216,
          "a90e3db6a3fd35f6074b013f948b1aa45b31c6375489d39e572bea3f18336584"),
    Asset("ffmpeg", "macos", "x86_64", "ffmpeg-darwin-x64.gz", 25_296_431,
          "929b375c1182d956c51f7ac25e0b2b0411fb01f6f407aa15c9758efeb4242106", 78_862_176,
          "ebdddc936f61e14049a2d4b549a412b8a40deeff6540e58a9f2a2da9e6b18894"),
    Asset("ffprobe", "windows", "x86_64", "ffprobe-win32-x64.gz", 29_521_644,
          "f309e6223ad89d2fe54bccd420a7709b66fd27540674e92309578ed491a43c8d", 82_668_032,
          "3a7e2dc003dc2cd1472827e4c7c4f056ae1ae0ae7c5bbc580c99b49827351ba4"),
    Asset("ffprobe", "linux", "x86_64", "ffprobe-linux-x64.gz", 29_276_839,
          "25d9b6ccb05e3d9de9e04e31e2506d8dd7f9f0418981965ac6df12e8d3afd067", 79_665_792,
          "4f231a1960d83e403d08f7971e271707bec278a9ae18e21b8b5b03186668450d"),
    Asset("ffprobe", "linux", "aarch64", "ffprobe-linux-arm64.gz", 25_493_573,
          "2ab6aba60ee84412dff9188720703376cb4e7aaf7e0b5e43aa8249f2acae5bf8", 50_994_160,
          "d17ae9b4c297d48e2521ba14e417bb0537c6ff77c584cdbcd6bb0d8d0307a2e8"),
    Asset("ffprobe", "macos", "aarch64", "ffprobe-darwin-arm64.gz", 19_207_077,
          "d986a8ec7b030899fe66a8a288ed809a3543338705a3ce178cfb85869c5d80be", 45_528_808,
          "bb2db6f5d8cef919da12fbf592119a987202a8c060a886f3cab091f9cab90b64"),
    Asset("ffprobe", "macos", "x86_64", "ffprobe-darwin-x64.gz", 25_239_438,
          "d4da574d6e2e197bd259b47d69cf262df9e312af24ad960444f6d806d3d4c186", 78_780_408,
          "fa3add0ce901f7241abe0dfc0155d958fc834aca3f8ce61f87cc712ae669c1e0"),
)


def binary_name(tool: str, os_name: str = "") -> str:
    windows = os_name == "windows" if os_name else sys.platform.startswith("win")
    return tool + (".exe" if windows else "")


def current_platform() -> tuple:
    """``(os, arch)`` in the names of :data:`ASSETS`: the architecture this Python runs as (an x64 app on an ARM
    Windows runs x64 programs), the machine's own for a universal macOS build."""
    if sys.platform.startswith("win"):
        name = "windows"
    elif sys.platform == "darwin":
        name = "macos"
    else:
        name = "linux" if sys.platform.startswith("linux") else sys.platform
    tag = sysconfig.get_platform().lower()
    if "universal" in tag:
        tag = platform.machine().lower()
    if tag.endswith(("amd64", "x86_64")):
        return name, "x86_64"
    if tag.endswith(("arm64", "aarch64")):
        return name, "aarch64"
    return name, tag


def current_assets() -> List[Asset]:
    """The two downloads for this computer, or ``[]`` when there is no build for it."""
    here = current_platform()
    return [a for a in ASSETS if (a.os, a.arch) == here]


def unpack(archive: str, folder: str) -> str:
    """Unpack one downloaded ``.gz`` (its own checksum is already verified) into ``folder`` and check the program's
    pinned size and SHA-256. :class:`BadBinary` when it is another file; nothing is left then."""
    asset = next(a for a in ASSETS if a.archive == os.path.basename(archive))
    target = os.path.join(folder, asset.binary_name)
    digest, size = hashlib.sha256(), 0
    with gzip.open(archive, "rb") as source, open(target, "wb") as out:
        while True:
            try:
                chunk = source.read(1024 * 1024)
            except (gzip.BadGzipFile, EOFError, zlib.error):
                size = -1   # not a whole gzip file
                break
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            out.write(chunk)
    if size != asset.binary_size or digest.hexdigest() != asset.binary_sha256:
        os.remove(target)
        raise BadBinary(f"{asset.binary_name} does not match the pinned build")
    if os.name != "nt":
        os.chmod(target, 0o755)
    return target


def tool_path(tool: str) -> str:
    """The installed program of the package, ``""`` when the package is not installed."""
    import runtime_packages
    if runtime_packages.read_marker(PACKAGE_ID) is None:
        return ""
    path = os.path.join(runtime_packages.package_dir(PACKAGE_ID), binary_name(tool))
    return path if os.path.isfile(path) else ""
