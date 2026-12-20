"""Shared updater contracts retained across the GitHub/GitLab provider change.

The old verbatim-extraction oracle was specific to the U9 refactor. Provider
and integrity behavior now has explicit offline regression coverage alongside
the GUI-free, configuration and platform contracts here.
"""
import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))
from update_core import HeadlessUpdateChecker, UpdateCoreMixin


def test_core_remains_gui_free_and_python310_compatible():
    ast.parse((SRC / 'update_core.py').read_text(encoding='utf-8-sig'), feature_version=(3, 10))
    probe = "import sys; sys.modules['PySide6']=None; import update_core; assert 'update_manager' not in sys.modules"
    result = subprocess.run([sys.executable, '-c', probe], cwd=SRC, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_cache_skip_and_config_contract(monkeypatch):
    saves = []
    host = SimpleNamespace(config={'last_update_check_time': 123},
                           save_config=lambda **kw: saves.append(kw))
    checker = HeadlessUpdateChecker(host, '9.14.4', build_variant='Mobile')
    assert checker.CURRENT_VERSION == '9.14.4' and checker._build_variant == 'Mobile'
    assert checker._last_check_time == 123 and checker._check_cache_duration == 1800
    checker.latest_release = {'tag_name': 'v9.15.0'}
    assert checker._skip_latest_version() == 'v9.15.0'
    checker._skip_latest_version()
    assert host.config['skipped_versions'] == ['v9.15.0']
    assert saves == [{'show_message': False}] * 2
    monkeypatch.setattr('update_core.time.time', lambda: 500)
    monkeypatch.setattr(checker, '_json', lambda *a: pytest.fail('cached check made HTTP request'))
    assert checker._check_for_updates_core() == (False, None)


@pytest.mark.parametrize('name,platform,arch', [('Glossarion.exe','windows','unknown'),
    ('Glossarion_MAC.dmg','macos','arm64'), ('Glossarion_MAC_Intel.dmg','macos','x64'),
    ('Glossarion_Linux.tar.gz','linux','unknown'), ('Glossarion_Android_arm64-v8a.apk','unknown','arm64'),
    ('Glossarion_Android_x86_64_debugsigned.apk','unknown','x64')])
def test_asset_classification_contract(name, platform, arch):
    assert UpdateCoreMixin._asset_platform(name) == platform
    assert UpdateCoreMixin._asset_arch(name) == arch


@pytest.mark.parametrize('name,size,eligible', [('Glossarion.exe',60_000_000,True),
    ('Glossarion.exe',59_999_999,True), ('Glossarion.exe',1,True), ('Glossarion.exe',0,False),
    ('other.exe',60_000_000,False),
    ('../Glossarion.exe',60_000_000,False), ('Glossarion.exe','invalid',False),
    # never offered as an update: the package list, checksum sidecars, the Windows zip, Flet Mini and Rust files
    ('Glossarion_packages_manifest_cp312-win_amd64.json',4_000,False),
    ('Glossarion.exe.sha256.json',200,False), ('Glossarion_v9_Structured.zip',90_000_000,False),
    ('X_Glossarion_Flet_Mini_v9_Windows.exe',60_000_000,False),
    ('R_Glossarion_Rust_v9_Windows.exe',60_000_000,False)])
def test_requested_name_gate_without_a_size_floor(name, size, eligible):
    assert UpdateCoreMixin._eligible_update_asset({'name': name, 'size': size}) is eligible


def test_no_minimum_update_size_is_left():
    assert not hasattr(UpdateCoreMixin, 'MIN_UPDATE_SIZE')
    for name in ('update_core.py', 'update_manager.py'):
        text = (SRC / name).read_text(encoding='utf-8')
        assert 'MIN_UPDATE_SIZE' not in text and '60 MB' not in text


@pytest.mark.parametrize('name,variant', [('H_Glossarion_Heavy_v9.16.0.exe', 'Heavy'),
    ('H_Glossarion Heavy v9.16.0.exe', 'Heavy'), ('Glossarion_v9.16.0.exe', 'Standard'),
    ('Glossarion.v9.16.0.exe', 'Standard'), ('N_Glossarion_NoCuda_v9.16.0.exe', 'NoCuda (Manga)'),
    ('Glossarion_v9.16.0.zip', 'Base'), ('Glossarion_v9.16.0_hotfix2.zip', 'Base'),
    ('L_Glossarion_Lite.v9.16.0.exe', 'Lite'), ('L_Glossarion_TurboLite.v9.16.0.exe', 'TurboLite')])
def test_heavy_release_files_are_their_own_variant(name, variant):
    assert UpdateCoreMixin._asset_variant(name) == variant


@pytest.mark.parametrize('name', ['B_Glossarion_Setup_v9.16.0.exe', 'B_Glossarion_Setup_v9.16.0_hotfix1.exe',
                                  'S_Glossarion_Setup_v9.16.0.exe', 'Glossarion_Setup_v9.16.0.exe',
                                  'B_Glossarion_Setup_v9.16.0_MAC.dmg', 'B_Glossarion_Setup_v9.16.0_Linux.AppImage',
                                  'B_Glossarion_Setup_v9.16.0_hotfix1_MAC.dmg',
                                  'Glossarion_packages_manifest_cp312-win_amd64.json',
                                  'Glossarion_v9.16.0.exe.sha256.json', 'Glossarion_v9.16.0.zip.sha256.json'])
def test_setup_installer_and_manifests_are_never_updates(name):
    assert not UpdateCoreMixin._eligible_update_asset({'name': name, 'size': 10_000_000})


@pytest.mark.parametrize('name,is_base', [
    ('Glossarion_v9.15.35.zip', True), ('Glossarion_v9.15.35_hotfix2.zip', True), ('glossarion_v9.15.35.zip', True),
    ('Glossarion_v9.15.35_Lite.zip', False), ('Glossarion_v9.15.35_hotfix2_Lite.zip', False),
    ('B_Glossarion_Base_v9.15.35.zip', False), ('Glossarion_v9.15.35_hotfix.zip', False),
    ('Glossarion.v9.15.35.exe', False), ('Glossarion v9.15.35.exe', False),
    ('L_Glossarion_Lite.v9.15.35.exe', False), ('L_Glossarion_TurboLite.v9.15.35.exe', False),
    ('Z_Glossarion_v9.15.35_Linux.zip', False), ('Glossarion_v9.15.35_Linux.zip', False),
    ('Z_Glossarion_TurboLite_v9.15.35_Linux.zip', False),
    ('X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip', False), ('R_Glossarion_Rust_v9.15.35_Windows_x64.zip', False),
    ('Glossarion_v9.15.35.zip.sha256.json', False), ('B_Glossarion_Setup_v9.15.35.exe', False)])
def test_the_standard_folder_zip_is_the_base_and_nothing_else(name, is_base):
    assert UpdateCoreMixin._is_base_zip(name) is is_base


# One Windows release as it ships from v9.15.35 (GitHub turns spaces into dots), no sidecars
V35_ASSETS = ['B_Glossarion_Setup_v9.15.35.exe', 'Glossarion.v9.15.35.exe', 'Glossarion_v9.15.35.zip',
              'H_Glossarion.Heavy.v9.15.35.exe', 'L_Glossarion_Lite.v9.15.35.exe',
              'L_Glossarion_TurboLite.v9.15.35.exe', 'N_Glossarion_NoCuda.v9.15.35.exe',
              'X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip', 'R_Glossarion_Rust_v9.15.35_Windows_x64.zip',
              'Glossarion_packages_manifest_cp312-win_amd64.json', 'Z_Glossarion_v9.15.35_Linux.zip']


@pytest.mark.parametrize('variant,picked', [('Base', 'Glossarion_v9.15.35.zip'),
    ('Lite', 'L_Glossarion_Lite.v9.15.35.exe'), ('TurboLite', 'L_Glossarion_TurboLite.v9.15.35.exe'),
    ('Standard', 'Glossarion.v9.15.35.exe'), ('Heavy', 'H_Glossarion.Heavy.v9.15.35.exe'),
    ('NoCuda', 'N_Glossarion_NoCuda.v9.15.35.exe')])
def test_each_running_build_is_offered_its_own_file_of_the_new_release(variant, picked):
    class Checker(UpdateCoreMixin):
        _detect_platform = staticmethod(lambda: 'windows')
        _detect_arch = staticmethod(lambda: 'x64')
    checker = Checker()
    checker._build_variant = variant
    release = {'assets': [{'name': n, 'size': 1_000_000} for n in V35_ASSETS]}
    assert checker._pick_update_asset(release)['name'] == picked
    offered = [n for n in V35_ASSETS if checker._compatible_update_asset({'name': n})]
    if variant == 'Base':
        assert offered == ['Glossarion_v9.15.35.zip']   # never an exe that would half-replace its folder
    else:
        assert 'Glossarion_v9.15.35.zip' not in offered and picked in offered   # one-file builds keep their exes
    for never in ('B_Glossarion_Setup_v9.15.35.exe', 'Glossarion_packages_manifest_cp312-win_amd64.json',
                  'X_Glossarion_Flet_Mini_v9.15.35_Windows_x64.zip', 'R_Glossarion_Rust_v9.15.35_Windows_x64.zip',
                  'Z_Glossarion_v9.15.35_Linux.zip'):
        assert never not in offered


def test_a_github_digest_without_a_sidecar_verifies_the_folder_zip():
    """GitHub releases carry no .sha256.json sidecars from v9.15.35: the asset's own digest and size are enough."""
    checker = HeadlessUpdateChecker(SimpleNamespace(config={}, save_config=lambda **kw: None), '9.15.34',
                                    build_variant='Base')
    name, digest = 'Glossarion_v9.15.35.zip', 'ab' * 32
    url = 'https://github.com/Shirochi-stack/Glossarion/releases/download/v9.15.35/' + name
    asset = {'name': name, 'size': 366_000_000, 'digest': 'sha256:' + digest.upper(), 'browser_download_url': url}
    release = {'tag_name': 'v9.15.35', '_provider': 'github', 'assets': [asset]}
    prepared = checker._prepare_update_asset(asset, release)
    assert (prepared['_sha256'], prepared['size']) == (digest, 366_000_000)
    # neither a digest nor a sidecar: still blocked
    bare = {k: v for k, v in asset.items() if k != 'digest'}
    with pytest.raises(Exception, match='no published SHA-256'):
        checker._prepare_update_asset(bare, {**release, 'assets': [bare]})


@pytest.mark.parametrize('platform,arch,expected', [('macos', 'arm64', 'L_Glossarion_Lite_v9.16.0_MAC.dmg'),
                                                    ('linux', 'x64', 'Z_Glossarion_v9.16.0_Linux.zip')])
def test_mac_and_linux_setup_files_are_never_picked_as_the_update(platform, arch, expected):
    class Checker(UpdateCoreMixin):
        def __init__(self):
            self._build_variant = 'Lite' if platform == 'macos' else 'Standard'
        _detect_platform = staticmethod(lambda: platform)
        _detect_arch = staticmethod(lambda: arch)
    names = ['B_Glossarion_Setup_v9.16.0_MAC.dmg', 'B_Glossarion_Setup_v9.16.0_Linux.AppImage', expected]
    release = {'assets': [{'name': n, 'size': 1_000_000} for n in names]}
    checker = Checker()
    assert [n for n in names if checker._compatible_update_asset({'name': n})] == [expected]
    assert checker._pick_update_asset(release)['name'] == expected
    only_setup = {'assets': [{'name': n, 'size': 1_000_000} for n in names[:2]]}
    assert checker._pick_update_asset(only_setup) is None


def test_base_zip_is_an_update_for_a_running_base_app_only(monkeypatch):
    zip_asset = {'name': 'Glossarion_v9.16.0.zip', 'size': 366_000_000}
    assert UpdateCoreMixin._eligible_update_asset(zip_asset)
    assert UpdateCoreMixin._asset_platform(zip_asset['name']) == 'windows'

    class Checker(UpdateCoreMixin):
        def __init__(self, variant):
            self._build_variant = variant
        _detect_platform = staticmethod(lambda: 'windows')
        _detect_arch = staticmethod(lambda: 'x64')
    names = ['Glossarion_v9.16.0.zip', 'Glossarion_v9.16.0.exe', 'N_Glossarion_NoCuda_v9.16.0.exe']
    release = {'assets': [{'name': n, 'size': 1_000_000} for n in names]}
    base, standard = Checker('Base'), Checker('Standard')
    assert [n for n in names if base._compatible_update_asset({'name': n})] == names[:1]
    assert [n for n in names if standard._compatible_update_asset({'name': n})] == names[1:]
    assert base._pick_update_asset(release)['name'] == names[0]
    assert standard._pick_update_asset(release)['name'] == names[1]


@pytest.mark.parametrize('exe,variant', [(r'C:\Apps\H_Glossarion Heavy v9.16.0.exe', 'Heavy'),
    (r'C:\Apps\Glossarion v9.16.0.exe', 'Standard'), (r'C:\Apps\L_Glossarion_Lite v9.16.0.exe', 'Lite'),
    (r'C:\Apps\L_Glossarion_TurboLite v9.16.0.exe', 'TurboLite')])
def test_running_heavy_build_is_detected(monkeypatch, exe, variant):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', exe)
    monkeypatch.delattr(sys, '_MEIPASS', raising=False)
    assert UpdateCoreMixin()._detect_build_variant() == variant


def test_the_running_folder_build_is_base_and_the_same_named_one_file_exe_is_standard(monkeypatch, tmp_path):
    """The folder build's exe has the one-file Standard name ("Glossarion v<ver>.exe"): its _internal folder, which
    PyInstaller runs from (sys._MEIPASS), tells it apart; a one-file exe runs from a temporary _MEI folder."""
    app = tmp_path / 'Glossarion_v9.16.0'
    (app / '_internal').mkdir(parents=True)
    exe = app / 'Glossarion v9.16.0.exe'
    exe.write_bytes(b'MZ')
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', str(exe))
    monkeypatch.setattr(sys, '_MEIPASS', str(app / '_internal'), raising=False)
    assert UpdateCoreMixin()._detect_build_variant() == 'Base'
    # the one-file exe of the same name (even beside a stray _internal folder) unpacks to a temporary folder
    monkeypatch.setattr(sys, '_MEIPASS', str(tmp_path / '_MEI12345'), raising=False)
    assert UpdateCoreMixin()._detect_build_variant() == 'Standard'
    # not frozen, or no _internal folder: never the folder build
    monkeypatch.setattr(sys, '_MEIPASS', str(app / '_internal'), raising=False)
    (app / '_internal').rmdir()
    assert UpdateCoreMixin()._detect_build_variant() == 'Standard'
    assert not UpdateCoreMixin._is_folder_build(str(app / 'Glossarion'))   # not a Windows exe


def test_sources_keep_uniform_line_endings():
    for name in ('update_core.py', 'update_manager.py'):
        data = (SRC / name).read_bytes()
        assert data.count(b'\r\n') in (0, data.count(b'\n'))
