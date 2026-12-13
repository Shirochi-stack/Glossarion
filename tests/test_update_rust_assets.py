"""Glossarion Rust (experimental, rust/ + .github/workflows/build-rust.yml) ships
R_Glossarion_Rust_v<ver>[_hotfixN]_<platform> files on the same GitHub releases. They update through the
Rust app's own updater: the PySide updater (update_core) and the Flet Mini / mobile updater never offer them."""
import os
from pathlib import Path
import sys

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'src' / 'mobile' / 'app'))
from update_core import UpdateCoreMixin

RUST_FILES = [
    'R_Glossarion_Rust_v9.16.0_Windows_x64.zip',
    'R_Glossarion_Rust_v9.16.0_MAC.dmg',
    'R_Glossarion_Rust_v9.16.0_Linux.zip',
    'R_Glossarion_Rust_v9.16.0_hotfix2_Windows_x64.zip',
    'R_Glossarion_Rust_v9.16.0_hotfix2_MAC.dmg',
    'R_Glossarion_Rust_v9.16.0_hotfix2_Linux.zip',
]
PYSIDE_FILES = [
    'Glossarion_v9.16.0.exe', 'N_Glossarion_NoCuda_v9.16.0.exe', 'Glossarion_v9.16.0_MAC.dmg',
    'Z_Glossarion_v9.16.0_Linux.zip',
]


class _Checker(UpdateCoreMixin):
    def __init__(self, platform, arch='x64'):
        self._platform, self._arch = platform, arch

    def _detect_platform(self):
        return self._platform

    def _detect_arch(self):
        return self._arch


@pytest.mark.parametrize('name', RUST_FILES)
def test_pyside_updater_never_installs_a_rust_file(name):
    assert UpdateCoreMixin._is_rust_asset(name)
    assert not UpdateCoreMixin._installable_asset_name(name)
    for platform, arch in (('windows', 'x64'), ('macos', 'arm64'), ('macos', 'x64'), ('linux', 'x64')):
        assert not _Checker(platform, arch)._compatible_update_asset({'name': name}), (platform, name)


def test_pyside_files_are_still_installable():
    assert [n for n in PYSIDE_FILES if UpdateCoreMixin._installable_asset_name(n)] == PYSIDE_FILES
    assert not any(UpdateCoreMixin._is_rust_asset(n) for n in PYSIDE_FILES)
    linux = _Checker('linux')
    release = PYSIDE_FILES + RUST_FILES
    assert [n for n in release if linux._compatible_update_asset({'name': n})] == ['Z_Glossarion_v9.16.0_Linux.zip']
    assert [n for n in release if _Checker('windows')._compatible_update_asset({'name': n})] == [
        'Glossarion_v9.16.0.exe', 'N_Glossarion_NoCuda_v9.16.0.exe']
    assert [n for n in release if _Checker('macos', 'arm64')._compatible_update_asset({'name': n})] == [
        'Glossarion_v9.16.0_MAC.dmg']


def test_flet_mini_and_mobile_updater_ignore_rust_files():
    from glossarion_mobile.services import updates as up

    for name in RUST_FILES:
        assert up.classify_asset(name) is None, name
        assert up.flet_mini_platform(name) == ('', 'unknown')
    flet = ['X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip', 'X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg',
            'X_Glossarion_Flet_Mini_v9.16.0_Linux.zip']
    assets = [{'name': n, 'size': 1, 'browser_download_url': f'https://github.com/x/y/releases/download/v9.16.0/{n}'}
              for n in RUST_FILES + flet]
    release = {'assets': assets}
    for platform, arch, expected in (('windows', 'x64', flet[0]), ('macos', 'arm64', flet[1]),
                                     ('linux', 'x64', flet[2])):
        picked = up.select_downloads(release, platform, arch).desktop
        assert picked is not None and picked.name == expected, platform
