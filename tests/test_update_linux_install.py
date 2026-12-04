"""The PySide updater on the frozen Linux builds (Z_Glossarion[_NoCuda|_TurboLite]_v<ver>_Linux.zip, one
PyInstaller onefile binary inside, build-linux.yml) and the hand-off scripts update_core writes for it and for
Flet Mini (the Flet app's desktop builds, which the PySide updater never offers).

Process launching is mocked out; the POSIX scripts run for real under sh when one is available."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import update_core
from update_core import UpdateCoreMixin, UpdateVerificationError

RELEASE = [
    'Glossarion_v9.16.0.exe', 'N_Glossarion_NoCuda_v9.16.0.exe', 'Glossarion_v9.16.0_MAC.dmg',
    'Z_Glossarion_v9.16.0_Linux.zip', 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip',
    'Z_Glossarion_TurboLite_v9.16.0_Linux.zip', 'Glossarion_v9.16.0_Windows_Structured.zip',
    'X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip', 'X_Glossarion_Flet_Mini_v9.16.0_MAC.dmg',
    'X_Glossarion_Flet_Mini_v9.16.0_Linux.zip', 'Glossarion_v9.16.0_android_arm64-v8a.apk',
]


def _zip(path, members):
    with zipfile.ZipFile(path, 'w') as archive:
        for name, data in members.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 << 16)
            archive.writestr(info, data)
    return path


class _Checker(UpdateCoreMixin):
    def __init__(self, platform='linux', arch='x64'):
        self._platform, self._arch = platform, arch

    def _detect_platform(self):
        return self._platform

    def _detect_arch(self):
        return self._arch


def test_linux_zips_are_installable_and_flet_mini_files_never_are():
    installable = [n for n in RELEASE if UpdateCoreMixin._installable_asset_name(n)]
    assert installable == ['Glossarion_v9.16.0.exe', 'N_Glossarion_NoCuda_v9.16.0.exe', 'Glossarion_v9.16.0_MAC.dmg',
                           'Z_Glossarion_v9.16.0_Linux.zip', 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip',
                           'Z_Glossarion_TurboLite_v9.16.0_Linux.zip']
    linux = _Checker('linux')
    assert [n for n in RELEASE if linux._compatible_update_asset({'name': n})] == [
        'Z_Glossarion_v9.16.0_Linux.zip', 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip',
        'Z_Glossarion_TurboLite_v9.16.0_Linux.zip']
    # Windows and macOS choose exactly what they chose before
    assert [n for n in RELEASE if _Checker('windows')._compatible_update_asset({'name': n})] == [
        'Glossarion_v9.16.0.exe', 'N_Glossarion_NoCuda_v9.16.0.exe']
    assert [n for n in RELEASE if _Checker('macos', 'arm64')._compatible_update_asset({'name': n})] == [
        'Glossarion_v9.16.0_MAC.dmg']


@pytest.mark.parametrize('name,variant', [
    ('Z_Glossarion_v9.16.0_Linux.zip', 'Standard'),
    ('Z_Glossarion_NoCuda_v9.16.0_Linux.zip', 'NoCuda (Manga)'),
    ('Z_Glossarion_TurboLite_v9.16.0_Linux.zip', 'TurboLite'),
    ('Glossarion_v9.16.0.exe', 'Standard'),
    ('L_Glossarion_Lite_v9.16.0.exe', 'Lite'),
])
def test_asset_variant_matches_the_running_linux_build(name, variant):
    assert UpdateCoreMixin._asset_variant(name) == variant


@pytest.mark.parametrize('exe,variant', [
    ('Glossarion_v9.15.26_Linux', 'Standard'),
    ('N_Glossarion_NoCuda_v9.15.26_Linux', 'NoCuda'),
    ('L_Glossarion_TurboLite_v9.15.26_Linux', 'TurboLite'),
])
def test_running_linux_binary_variant(monkeypatch, exe, variant):
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', f'/opt/glossarion/{exe}')
    assert _Checker()._detect_build_variant() == variant
    picked = [n for n in RELEASE if n.endswith('_Linux.zip') and 'flet_mini' not in n.lower()
              and UpdateCoreMixin._asset_variant(n).replace(' (Manga)', '') == variant]
    assert len(picked) == 1


def test_safe_extract_zip_refuses_escapes_and_keeps_modes(tmp_path):
    good = _zip(tmp_path / 'good.zip', {'Glossarion_v9.16.0_Linux': b'\x7fELF'})
    dest = tmp_path / 'out'
    dest.mkdir()
    assert update_core.safe_extract_zip(str(good), str(dest)) == ['Glossarion_v9.16.0_Linux']
    if os.name != 'nt':
        assert os.stat(dest / 'Glossarion_v9.16.0_Linux').st_mode & 0o111
    for bad in ('../escape', '/abs/file', 'C:/drive', 'a/../../b'):
        archive = _zip(tmp_path / 'bad.zip', {bad: b'x'})
        with pytest.raises((UpdateVerificationError, ValueError)):
            update_core.safe_extract_zip(str(archive), str(tmp_path / 'bad_out'))
    assert not (tmp_path / 'escape').exists()


def test_linux_update_plan_stages_the_new_binary_and_writes_the_handoff(tmp_path):
    current = tmp_path / 'Glossarion_v9.15.26_Linux'
    current.write_bytes(b'old')
    update = _zip(tmp_path / 'Z_Glossarion_v9.16.0_Linux.zip', {'Glossarion_v9.16.0_Linux': b'new binary'})
    plan = UpdateCoreMixin._linux_update_plan(str(update), str(current), 4242)
    target = tmp_path / 'Glossarion_v9.16.0_Linux'
    assert plan['target'] == str(target) and plan['launch'] == str(target)
    assert Path(plan['staged']).read_bytes() == b'new binary' and plan['staged'] == str(target) + '.new'
    if os.name != 'nt':
        assert os.stat(plan['staged']).st_mode & 0o111
    script = Path(plan['script_path']).read_text(encoding='utf-8')
    assert plan['script_path'] == str(tmp_path / 'update_glossarion.sh')
    assert 'pid=4242' in script and 'kill -0' in script
    assert str(current) in script and str(update) in script  # removed after the swap
    assert [p for p in tmp_path.iterdir() if p.name.startswith('.glossarion-update-')] == []


def test_linux_update_plan_refuses_a_zip_without_one_binary(tmp_path):
    current = tmp_path / 'Glossarion_v9.15.26_Linux'
    current.write_bytes(b'old')
    two = _zip(tmp_path / 'two.zip', {'Glossarion_a': b'1', 'Glossarion_b': b'2'})
    with pytest.raises(UpdateVerificationError):
        UpdateCoreMixin._linux_update_plan(str(two), str(current), 1)
    other = _zip(tmp_path / 'other.zip', {'readme.txt': b'1'})
    with pytest.raises(UpdateVerificationError):
        UpdateCoreMixin._linux_update_plan(str(other), str(current), 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['Glossarion_v9.15.26_Linux', 'other.zip', 'two.zip']


def test_windows_handoff_script_waits_swaps_restores_and_relaunches():
    script = update_core.handoff_script('windows', 77, [(r'C:\U\stage\App', r'C:\Apps\App 100%')],
                                        [r'C:\Apps\App 100%\glossarion.exe'], remove=[r'C:\U\stage'])
    assert '\r\n' in script and 'setlocal DisableDelayedExpansion' in script
    assert 'tasklist.exe" /FI "PID eq 77"' in script and '"%SystemRoot%' + chr(92) + 'System32' + chr(92) + 'find.exe" " 77 "' in script
    assert '"C:\\Apps\\App 100%%"' in script and '"C:\\Apps\\App 100%%.old"' in script
    assert 'goto swap0_restore' in script and 'goto update_failed' in script
    # the old copy and the staging files go after the new version started, only after a swap worked, retried
    gate = script.index('if not "%swapped%"=="1" goto finish')
    assert script.index('start "" ') < gate < script.index('rmdir /s /q "C:\\U\\stage"')
    assert script.index('set "swapped=1"') < script.index(':update_failed')
    assert script.count('if %tries% GEQ 15 goto clean') == 3  # stale .old before the swap, .old after, staging
    assert 'start "" "C:\\Apps\\App 100%%\\glossarion.exe"' in script
    assert update_core.handoff_command('windows', 'x.bat') == ['cmd.exe', '/c', 'x.bat']
    assert update_core.handoff_command('linux', 'x.sh') == ['/bin/sh', 'x.sh']


def test_handoff_scripts_log_what_they_do_when_asked():
    swaps, launch = [(r'C:\U\stage\App', r'C:\Apps\App 100%')], [r'C:\Apps\App 100%\glossarion.exe']
    plain = update_core.handoff_script('windows', 77, swaps, launch, remove=[r'C:\U\stage'])
    assert 'echo [%date%' not in plain and '.log' not in plain
    script = update_core.handoff_script('windows', 77, swaps, launch, remove=[r'C:\U\stage'],
                                        log_path=r'C:\T\run 5%\handoff.log')
    log = '"C:\\T\\run 5%%\\handoff.log"'
    lines = script.split('\r\n')
    # started afresh, then appended to; the moves' messages go there too
    assert lines[2] == f'>{log} echo [%date% %time%] Glossarion update hand-off: waiting for process 77 to exit'
    assert all(not line.startswith(f'>{log}') for line in lines[3:])
    assert f'move /y "C:\\Apps\\App 100%%" "C:\\Apps\\App 100%%.old" >>{log} 2>&1' in lines
    for text in ('process 77 has exited', 'still running after 90 s', 'putting the old app back',
                 'the old version was kept', 'starting "C:\\Apps\\App 100%%\\glossarion.exe"', 'finished'):
        assert text in script, text
    # the started app never inherits the log
    assert 'start "" "C:\\Apps\\App 100%%\\glossarion.exe"' in lines
    assert script.index('starting "C:') < script.index('start "" ') < script.index('start failed')
    posix = update_core.handoff_script('linux', 77, [('/s/App', '/a/App')], ['/a/App/glossarion'],
                                       log_path='/t/my log')
    assert "if ( : > '/t/my log' ) 2>/dev/null; then exec >> '/t/my log' 2>&1; fi" in posix
    assert posix.index('exec >>') < posix.index('pid=77') < posix.index('has exited') < posix.index('set -x')
    assert posix.index('set -x') < posix.index('mv -f') and 'finished' in posix
    assert 'exec' not in update_core.handoff_script('linux', 77, [('/s/App', '/a/App')], ['/a/App/glossarion'])


@pytest.mark.skipif(os.name != 'nt', reason='runs the batch hand-off with cmd.exe')
def test_windows_handoff_script_runs_and_logs(tmp_path):
    old = tmp_path / 'App 1%'
    old.mkdir()
    (old / 'bin.txt').write_text('old', encoding='utf-8')
    staged = tmp_path / 'stage' / 'App'
    staged.mkdir(parents=True)
    (staged / 'bin.txt').write_text('new', encoding='utf-8')
    marker = tmp_path / 'launched.txt'
    log = tmp_path / 'handoff.log'
    launcher = tmp_path / 'launch.bat'  # stands in for glossarion.exe: what `start` runs once the swap is done
    launcher.write_text(f'@echo ok>"{marker}"\r\n@exit\r\n', encoding='utf-8')
    dead = subprocess.Popen(['cmd.exe', '/c', 'exit 0'])
    dead.wait()
    script = update_core.write_handoff_script('windows', str(tmp_path), dead.pid, [(str(staged), str(old))],
                                              [str(launcher)], remove=[str(tmp_path / 'stage')],
                                              log_path=str(log))
    subprocess.run(update_core.handoff_command('windows', script), check=True, timeout=60)
    assert (old / 'bin.txt').read_text(encoding='utf-8') == 'new'
    assert not (tmp_path / 'stage').exists() and not Path(str(old) + '.old').exists()
    for _ in range(100):
        if marker.exists() and not Path(script).exists():
            break
        import time
        time.sleep(0.1)
    assert marker.read_text(encoding='utf-8').strip() == 'ok' and not Path(script).exists()
    text = log.read_text(encoding='utf-8', errors='replace')
    for step in (f'waiting for process {dead.pid}', 'has exited', 'moving', 'starting', 'finished'):
        assert step in text, text
    assert 'could not' not in text and 'old version was kept' not in text, text


@pytest.mark.skipif(os.name == 'nt' or shutil.which('sh') is None, reason='needs a POSIX sh')
@pytest.mark.parametrize('logged', [False, True])
def test_posix_handoff_script_runs(tmp_path, logged):
    old = tmp_path / 'app'
    old.mkdir()
    (old / 'bin').write_text('old', encoding='utf-8')
    staged = tmp_path / 'staged'
    staged.mkdir()
    (staged / 'bin').write_text('new', encoding='utf-8')
    leftover = tmp_path / 'download.zip'
    leftover.write_bytes(b'z')
    marker = tmp_path / 'launched'
    dead = subprocess.Popen(['true'])
    dead.wait()
    log = tmp_path / 'handoff log.txt'
    script = update_core.write_handoff_script('linux', str(tmp_path), dead.pid, [(str(staged), str(old))],
                                              ['/bin/sh', '-c', f'echo ok > "{marker}"'], remove=[str(leftover)],
                                              log_path=str(log) if logged else None)
    subprocess.run(update_core.handoff_command('linux', script), check=True, timeout=30)
    if logged:
        text = log.read_text(encoding='utf-8')
        for step in (f'waiting for process {dead.pid}', 'has exited', 'mv -f', 'finished'):
            assert step in text, text
    else:
        assert not log.exists()
    assert (old / 'bin').read_text(encoding='utf-8') == 'new'
    assert not staged.exists() and not leftover.exists() and not Path(str(old) + '.old').exists()
    assert not Path(script).exists()
    for _ in range(50):
        if marker.exists():
            break
        import time
        time.sleep(0.1)
    assert marker.read_text(encoding='utf-8').strip() == 'ok'


def test_frozen_child_env_drops_the_bundles_library_path():
    env = update_core.frozen_child_env({'LD_LIBRARY_PATH': '/tmp/_MEI1', 'LD_LIBRARY_PATH_ORIG': '/opt/lib',
                                        'DYLD_LIBRARY_PATH': '/tmp/_MEI1', 'HOME': '/home/u'})
    assert env['LD_LIBRARY_PATH'] == '/opt/lib' and 'LD_LIBRARY_PATH_ORIG' not in env
    assert 'DYLD_LIBRARY_PATH' not in env and env['HOME'] == '/home/u'
    assert env['PYINSTALLER_RESET_ENVIRONMENT'] == '1'
    assert 'LD_LIBRARY_PATH' not in update_core.frozen_child_env({'LD_LIBRARY_PATH': '/tmp/_MEI1'})


# ---------------------------------------------------------------- update_manager.install_update on Linux
@pytest.fixture
def manager(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QMainWindow
    import update_manager

    app = QApplication.instance() or QApplication([])
    gui = QMainWindow()
    gui.config = {}
    saved = []
    gui.save_config = lambda **kwargs: saved.append(kwargs)
    obj = update_manager.UpdateManager(gui, str(tmp_path))
    obj._test_saved = saved
    monkeypatch.setattr(UpdateCoreMixin, 'MIN_UPDATE_SIZE', 8)
    monkeypatch.setattr(update_manager.QMessageBox, 'exec', lambda self: 0)
    yield obj
    gui.deleteLater()
    app.processEvents()


def test_frozen_linux_install_hands_off_and_exits(manager, tmp_path, monkeypatch):
    import update_manager

    current = tmp_path / 'N_Glossarion_NoCuda_v9.15.26_Linux'
    current.write_bytes(b'old')
    update = _zip(tmp_path / 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip', {'N_Glossarion_NoCuda_v9.16.0_Linux': b'new bytes'})
    data = update.read_bytes()
    manager._verified_download_asset = {'size': len(data), '_sha256': hashlib.sha256(data).hexdigest()}
    calls = []
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', str(current))
    # the onefile's library path points at its _MEI folder, which goes away with this process
    monkeypatch.setenv('LD_LIBRARY_PATH', '/tmp/_MEIabc')
    monkeypatch.delenv('LD_LIBRARY_PATH_ORIG', raising=False)
    monkeypatch.setattr(manager, '_detect_platform', lambda: 'linux')
    monkeypatch.setattr(subprocess, 'Popen', lambda args, **kw: calls.append(('launch', args, kw)) or
                        type('P', (), {'pid': 1})())
    monkeypatch.setattr(os, '_exit', lambda code: calls.append(('exit', code)))
    monkeypatch.setattr(update_manager.QDesktopServices, 'openUrl', lambda *a: pytest.fail('zip opened, not installed'))
    manager.install_update(str(update))
    assert [c[0] for c in calls] == ['launch', 'exit'] and calls[1][1] == 0
    args, kwargs = calls[0][1], calls[0][2]
    assert args == ['/bin/sh', str(tmp_path / 'update_glossarion.sh')]
    assert kwargs['start_new_session'] is True and kwargs['env']['PYINSTALLER_RESET_ENVIRONMENT'] == '1'
    assert 'LD_LIBRARY_PATH' not in kwargs['env']
    assert (tmp_path / 'N_Glossarion_NoCuda_v9.16.0_Linux.new').read_bytes() == b'new bytes'
    assert manager._test_saved  # settings saved before the exit


def test_unfrozen_linux_still_opens_the_file(manager, tmp_path, monkeypatch):
    import update_manager

    update = _zip(tmp_path / 'Z_Glossarion_v9.16.0_Linux.zip', {'Glossarion_v9.16.0_Linux': b'new bytes'})
    data = update.read_bytes()
    manager._verified_download_asset = {'size': len(data), '_sha256': hashlib.sha256(data).hexdigest()}
    opened = []
    monkeypatch.setattr(sys, 'frozen', False, raising=False)
    monkeypatch.setattr(manager, '_detect_platform', lambda: 'linux')
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: pytest.fail('source run must not self-replace'))
    monkeypatch.setattr(update_manager.QDesktopServices, 'openUrl', lambda url: opened.append(url) or True)
    manager.install_update(str(update))
    assert len(opened) == 1


def test_download_choice_count_per_platform(manager, monkeypatch):
    release = {'assets': [{'name': n} for n in (
        'Glossarion_v9.16.0.exe', 'Glossarion_v9.16.0_MAC.dmg', 'Z_Glossarion_v9.16.0_Linux.zip',
        'X_Glossarion_Flet_Mini_v9.16.0_Linux.zip', 'X_Glossarion_Flet_Mini_v9.16.0_Windows_x64.zip',
        'Glossarion_v9.16.0_android_arm64-v8a.apk')]}
    monkeypatch.setattr(manager, '_detect_platform', lambda: 'linux')
    assert manager._download_choice_count(release) == 1  # the Z_ zip only: one file, "Re-download"
    monkeypatch.setattr(manager, '_detect_platform', lambda: 'windows')
    assert manager._download_choice_count(release) == 2  # unchanged: .exe and .dmg, as before
    monkeypatch.setattr(manager, '_detect_platform', lambda: 'macos')
    assert manager._download_choice_count(release) == 2
    assert manager._download_choice_count(None) == 0
