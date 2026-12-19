"""The update end-to-end test's parts on the desktop side: update_core's test feed (loopback / local only, inert
without its variables), the pretend version, the relaunch record and marker, the PySide self-test
(update_manager.run_update_selftest) and the CI driver (src/mobile/ci/updater_e2e.py).

On POSIX the last test runs the whole driver against a fake frozen Linux build (a shell-script "binary" that
runs the real self-test with sys.frozen set): check, pick, download, verify, hand-off script, swap, restart."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
CI = SRC / 'mobile' / 'ci'
for _entry in (str(SRC), str(CI)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import requests  # noqa: E402
import update_core  # noqa: E402
from update_core import UpdateCoreMixin, UpdateVerificationError  # noqa: E402
import updater_e2e  # noqa: E402

FEED_VARS = (update_core.TEST_FEED_ENV, update_core.TEST_VERSION_ENV, update_core.SELFTEST_ENV,
             update_core.SELFTEST_MARKER_ENV, update_core.SELFTEST_PHASE_ENV)


@pytest.fixture(autouse=True)
def no_feed(monkeypatch):
    for name in FEED_VARS:
        monkeypatch.delenv(name, raising=False)


class _Checker(UpdateCoreMixin):
    def __init__(self, platform='linux', arch='x64', variant='Standard'):
        self._platform, self._arch, self._build_variant = platform, arch, variant

    def _detect_platform(self):
        return self._platform

    def _detect_arch(self):
        return self._arch


# ---------------------------------------------------------------- the feed is loopback / local only


@pytest.mark.parametrize('value', ['http://127.0.0.1:8123/', 'http://127.0.0.1:8123', 'http://localhost:9/feed/',
                                   'http://[::1]:8000/x/'])
def test_loopback_feeds_are_accepted(monkeypatch, value):
    monkeypatch.setenv(update_core.TEST_FEED_ENV, value)
    assert update_core.update_test_feed() == (value if value.endswith('/') else value + '/')


@pytest.mark.parametrize('value', ['https://127.0.0.1:8123/', 'http://example.com/', 'http://127.0.0.1.evil.com/',
                                   'http://user:pw@127.0.0.1/', 'http://10.0.0.1/', 'http://0.0.0.0/',
                                   'http://127.0.0.1/?x=1', 'ftp://127.0.0.1/', 'https://api.github.com/repos/x',
                                   'relative/folder', 'file://server/share/feed', 'http://127.0.0.1:99999/', ''])
def test_other_feeds_are_ignored(monkeypatch, value):
    monkeypatch.setenv(update_core.TEST_FEED_ENV, value)
    assert update_core.update_test_feed() is None
    assert UpdateCoreMixin._latest_release_url() == UpdateCoreMixin.GITHUB_LATEST_URL
    assert update_core.pretend_current_version('9.15.26', {update_core.TEST_FEED_ENV: value,
                                                           update_core.TEST_VERSION_ENV: '1.0.0'}) == '9.15.26'


def test_local_folder_feeds_need_an_existing_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(update_core.TEST_FEED_ENV, str(tmp_path))
    feed = update_core.update_test_feed()
    assert feed == tmp_path.resolve().as_uri() + '/'
    monkeypatch.setenv(update_core.TEST_FEED_ENV, tmp_path.resolve().as_uri())
    assert update_core.update_test_feed() == feed
    monkeypatch.setenv(update_core.TEST_FEED_ENV, str(tmp_path / 'missing'))
    assert update_core.update_test_feed() is None


def test_without_the_feed_the_updater_is_unchanged(monkeypatch):
    assert UpdateCoreMixin._latest_release_url() == 'https://api.github.com/repos/Shirochi-stack/Glossarion/releases/latest'
    assert UpdateCoreMixin._release_list_url(10) == UpdateCoreMixin.GITHUB_API_URL + '?per_page=10'
    with pytest.raises(UpdateVerificationError):
        UpdateCoreMixin._https_url('http://127.0.0.1:8000/latest.json')
    with pytest.raises(UpdateVerificationError):
        UpdateCoreMixin._asset_url('http://127.0.0.1:8000/files/Glossarion.exe', 'github')
    assert not UpdateCoreMixin._download_url_allowed('http://127.0.0.1:8000/files/x')
    assert UpdateCoreMixin._download_url_allowed('https://github.com/x/releases/download/v1/Glossarion.exe')
    assert UpdateCoreMixin._can_fallback(requests.ConnectionError())
    monkeypatch.setenv(update_core.TEST_VERSION_ENV, '1.0.0')  # without a feed the pretend version is ignored
    checker = update_core.HeadlessUpdateChecker(type('H', (), {'config': {}, 'save_config': lambda *a, **k: None})(),
                                                '9.15.26')
    assert checker.CURRENT_VERSION == '9.15.26'


def test_with_the_feed_only_its_own_urls_are_reached(monkeypatch):
    monkeypatch.setenv(update_core.TEST_FEED_ENV, 'http://127.0.0.1:8123/feed/')
    assert UpdateCoreMixin._latest_release_url() == 'http://127.0.0.1:8123/feed/latest.json'
    assert UpdateCoreMixin._release_list_url(10) == 'http://127.0.0.1:8123/feed/releases.json'
    assert UpdateCoreMixin._asset_url('http://127.0.0.1:8123/feed/files/Glossarion.exe', 'github')
    for url in ('http://127.0.0.1:8124/feed/files/x', 'http://localhost:8123/feed/files/x',
                'http://127.0.0.1:8123/other/x', 'http://127.0.0.1:8123/feed/../x', 'http://127.0.0.1:8123/feed/%2e%2e/x'):
        assert not update_core.under_test_feed(url), url
        with pytest.raises(UpdateVerificationError):
            UpdateCoreMixin._asset_url(url, 'github')
    assert not UpdateCoreMixin._can_fallback(requests.ConnectionError())  # never the GitLab mirror
    monkeypatch.setattr(requests, 'get', lambda *a, **k: pytest.fail('a request left the test feed'))
    with pytest.raises(UpdateVerificationError):
        _Checker()._get(UpdateCoreMixin.GITHUB_LATEST_URL)
    with pytest.raises(UpdateVerificationError):
        _Checker()._get('https://gitlab.com/api/v4/projects/1/releases')


def test_pretend_version_needs_the_feed_and_a_version(monkeypatch, tmp_path):
    env = {update_core.TEST_FEED_ENV: str(tmp_path), update_core.TEST_VERSION_ENV: 'v1.0.0'}
    assert update_core.pretend_current_version('9.15.26', env) == '1.0.0'
    env[update_core.TEST_VERSION_ENV] = 'not a version'
    assert update_core.pretend_current_version('9.15.26', env) == '9.15.26'


def test_the_apps_never_set_the_test_variables():
    """Only the CI driver and tests set them: no app source assigns them."""
    names = ('GLOSSARION_UPDATE_TEST_FEED', 'GLOSSARION_UPDATE_TEST_VERSION', 'TEST_FEED_ENV]', 'TEST_VERSION_ENV]')
    mentions = sorted({path.name for path in list(SRC.glob('*.py')) + list((SRC / 'mobile' / 'app').rglob('*.py'))
                       for name in names if name in path.read_text(encoding='utf-8', errors='replace')})
    # the definitions; the self-test's usage note; runtime_packages reads the feed for the package list
    assert set(mentions) <= {'update_core.py', 'update_manager.py', 'runtime_packages.py'}
    for name in mentions:
        text = (SRC / name).read_text(encoding='utf-8').replace(' ', '')
        assert not any(f'environ[{n}]=' in text or f"environ['GLOSSARION_UPDATE_{n}']=" in text
                       for n in ('TEST_FEED_ENV', 'TEST_VERSION_ENV', 'core.TEST_FEED_ENV', 'core.TEST_VERSION_ENV',
                                 'TEST_FEED', 'TEST_VERSION'))


# ---------------------------------------------------------------- picking the file


def test_the_default_file_is_this_variant_on_this_platform():
    names = ['X_Glossarion_Flet_Mini_v9.16.0_Linux.zip', 'Glossarion v9.16.0.exe', 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip',
             'Z_Glossarion_TurboLite_v9.16.0_Linux.zip', 'Z_Glossarion_v9.16.0_Linux.zip', 'tiny Glossarion.zip']
    release = {'assets': [{'name': n, 'size': 70_000_000} for n in names]}
    assert _Checker('linux', variant='Standard')._pick_update_asset(release)['name'] == 'Z_Glossarion_v9.16.0_Linux.zip'
    assert _Checker('linux', variant='NoCuda')._pick_update_asset(release)['name'] == 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip'
    assert _Checker('linux', variant='TurboLite')._pick_update_asset(release)['name'] == 'Z_Glossarion_TurboLite_v9.16.0_Linux.zip'
    assert _Checker('linux', variant='Lite')._pick_update_asset(release)['name'] == 'Z_Glossarion_NoCuda_v9.16.0_Linux.zip'
    assert _Checker('windows', variant='NoCuda')._pick_update_asset(release)['name'] == 'Glossarion v9.16.0.exe'
    assert _Checker('macos', 'arm64')._pick_update_asset(release) is None
    # no size floor: a small listed installer is offered; an empty one or a package list never is
    small = {'assets': [{'name': 'Z_Glossarion_v9.16.0_Linux.zip', 'size': 1000}]}
    assert _Checker('linux')._pick_update_asset(small)['name'] == 'Z_Glossarion_v9.16.0_Linux.zip'
    empty = {'assets': [{'name': 'Z_Glossarion_v9.16.0_Linux.zip', 'size': 0},
                        {'name': 'Glossarion_packages_manifest_cp312-linux_x86_64.json', 'size': 4000}]}
    assert _Checker('linux')._pick_update_asset(empty) is None


# ---------------------------------------------------------------- the relaunch record and the marker


def test_relaunch_record_is_taken_once_and_only_when_fresh(tmp_path, monkeypatch):
    marker = str(tmp_path / 'marker.json')
    path = update_core.write_relaunch_record(str(tmp_path), marker, '1.0.0', 'Z_Glossarion_v9.16.0_Linux.zip', 'v9.16.0')
    assert update_core.take_relaunch_record(str(tmp_path)) is None  # written by this very process
    assert not os.path.exists(path)
    data = {'schema': 1, 'marker': marker, 'updated_from': '1.0.0', 'asset': 'a', 'tag': 'v9.16.0',
            'pid': os.getpid() + 1, 'written_at': time.time()}
    Path(path).write_text(json.dumps(data), encoding='utf-8')
    assert update_core.take_relaunch_record(str(tmp_path))['updated_from'] == '1.0.0'
    assert update_core.take_relaunch_record(str(tmp_path)) is None
    for stale in ({'written_at': time.time() - 3600}, {'marker': 'relative.json'}, {'pid': 'x'}):
        Path(path).write_text(json.dumps(dict(data, **stale)), encoding='utf-8')
        assert update_core.take_relaunch_record(str(tmp_path)) is None and not os.path.exists(path)
    Path(path).write_text('{broken', encoding='utf-8')
    assert update_core.take_relaunch_record(str(tmp_path)) is None and not os.path.exists(path)


def test_marker_records_the_restart(tmp_path):
    marker = str(tmp_path / 'm' / 'marker.json')
    record = {'updated_from': '1.0.0', 'asset': 'Z_Glossarion_v9.16.0_Linux.zip', 'tag': 'v9.16.0', 'pid': 1}
    data = update_core.write_selftest_marker(marker, record, '9.16.0', executable='/x/Glossarion', variant='Standard')
    saved = json.loads(Path(marker).read_text(encoding='utf-8'))
    assert saved == data and saved['launched_by_updater'] is True and saved['pid'] == os.getpid()
    assert saved['installer_pid'] == 1 and saved['variant'] == 'Standard' and saved['version'] == '9.16.0'
    assert update_core.write_selftest_marker(marker, None, '9.16.0')['launched_by_updater'] is False


def test_selftest_switches(monkeypatch, tmp_path):
    assert update_core.selftest_requested(['app', '--update-selftest'], {})
    assert update_core.selftest_requested(['app'], {update_core.SELFTEST_ENV: '1'})
    assert not update_core.selftest_requested(['app'], {update_core.SELFTEST_ENV: '0'})
    marker = str(tmp_path / 'marker.json')
    assert update_core.selftest_marker_path({update_core.SELFTEST_MARKER_ENV: marker}) is None  # no feed
    env = {update_core.SELFTEST_MARKER_ENV: marker, update_core.TEST_FEED_ENV: 'http://127.0.0.1:1/'}
    assert update_core.selftest_marker_path(env) == marker
    assert update_core.selftest_marker_path(dict(env, **{update_core.SELFTEST_MARKER_ENV: 'rel.json'})) is None


# ---------------------------------------------------------------- a check and verified download through a feed


def _feed_with(tmp_path, platform, variant, new='9.16.0', size=4096):
    """A local folder feed whose release holds a Linux zip of ``variant`` (and decoys), via the driver's JSON."""
    feed = tmp_path / 'feed'
    (feed / 'files').mkdir(parents=True)
    package, binary = updater_e2e.pyside_names('linux', variant, new)
    real = feed / 'files' / package
    with zipfile.ZipFile(real, 'w') as archive:
        info = zipfile.ZipInfo(binary)
        info.create_system, info.external_attr = 3, 0o100755 << 16
        archive.writestr(info, os.urandom(size))
    base = feed.resolve().as_uri() + '/'
    release = updater_e2e.release_json(new, real, base, updater_e2e.decoys(package, new, platform, 'pyside'))
    updater_e2e.write_feed(feed, release)
    return feed, real


def test_a_local_feed_runs_check_pick_and_verified_download(tmp_path, monkeypatch):
    feed, real = _feed_with(tmp_path, 'linux', 'NoCuda')
    monkeypatch.setenv(update_core.TEST_FEED_ENV, str(feed))
    monkeypatch.setenv(update_core.TEST_VERSION_ENV, '1.0.0')
    monkeypatch.setattr(requests, 'get', lambda *a, **k: pytest.fail('a local feed needs no HTTP'))
    host = type('H', (), {'config': {}, 'save_config': lambda *a, **k: None})()
    checker = update_core.HeadlessUpdateChecker(host, '9.15.26', build_variant='NoCuda')
    checker._detect_platform, checker._detect_arch = (lambda: 'linux'), (lambda: 'x64')
    assert checker.CURRENT_VERSION == '1.0.0'
    available, release = checker._check_for_updates_core(force_show=True)
    assert available and release['tag_name'] == 'v9.16.0'
    asset = checker._pick_update_asset(release)
    assert asset['name'] == real.name
    target = tmp_path / 'download' / real.name
    target.parent.mkdir()
    prepared = checker._download_verified_update(asset, release, str(target), lambda *a: None, lambda: False)
    assert target.read_bytes() == real.read_bytes()
    assert prepared['_sha256'] == hashlib.sha256(real.read_bytes()).hexdigest()
    # a feed whose bytes differ from its digest is refused like a GitHub release would be
    real.write_bytes(real.read_bytes()[:-1] + b'X')
    with pytest.raises(UpdateVerificationError):
        checker._download_verified_update(asset, release, str(target) + '2', lambda *a: None, lambda: False)


def test_a_loopback_feed_serves_the_check_and_records_requests(tmp_path, monkeypatch):
    feed, real = _feed_with(tmp_path, 'linux', 'Standard')
    with updater_e2e.FeedServer(feed) as server:
        release = updater_e2e.release_json('9.16.0', real, server.url,
                                           updater_e2e.decoys(real.name, '9.16.0', 'linux', 'pyside'))
        updater_e2e.write_feed(feed, release)
        monkeypatch.setenv(update_core.TEST_FEED_ENV, server.url)
        host = type('H', (), {'config': {}, 'save_config': lambda *a, **k: None})()
        checker = update_core.HeadlessUpdateChecker(host, '9.15.26', build_variant='Standard')
        checker._detect_platform, checker._detect_arch = (lambda: 'linux'), (lambda: 'x64')
        available, release = checker._check_for_updates_core(force_show=True)
        asset = checker._pick_update_asset(release)
        checker._download_verified_update(asset, release, str(tmp_path / asset['name']), lambda *a: None, lambda: False)
    assert available and asset['name'] == real.name
    assert '/latest.json' in server.requests and f'/files/{real.name}' in server.requests
    assert not [p for p in server.requests if p.startswith('/missing/')]


# ---------------------------------------------------------------- the PySide self-test


@pytest.fixture
def frozen_linux(tmp_path, monkeypatch):
    """A fake frozen Linux build in ``tmp_path/app`` (sys.frozen, sys.executable) with launching mocked."""
    pytest.importorskip('PySide6')
    import update_manager
    app = tmp_path / 'app'
    app.mkdir()
    exe = app / 'Glossarion_v9.15.26_Linux'
    exe.write_bytes(b'old binary')
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', str(exe))
    monkeypatch.setattr(UpdateCoreMixin, '_detect_platform', staticmethod(lambda: 'linux'))
    monkeypatch.setattr(UpdateCoreMixin, '_detect_arch', staticmethod(lambda: 'x64'))
    launches = []

    class _Exit(BaseException):
        pass

    def fake_exit(code):
        launches.append(('exit', code))
        raise _Exit()

    monkeypatch.setattr(subprocess, 'Popen', lambda args, **kw: launches.append(('launch', args, kw.get('env')))
                        or type('P', (), {'pid': 4242})())
    monkeypatch.setattr(os, '_exit', fake_exit)
    return update_manager, app, exe, launches, _Exit


def test_pyside_selftest_installs_through_the_real_path_and_the_restart_writes_the_marker(tmp_path, monkeypatch,
                                                                                          frozen_linux):
    update_manager, app, exe, launches, exit_type = frozen_linux
    feed, real = _feed_with(tmp_path, 'linux', 'Standard')
    marker = tmp_path / 'marker.json'
    monkeypatch.setenv(update_core.TEST_FEED_ENV, str(feed))
    monkeypatch.setenv(update_core.TEST_VERSION_ENV, '1.0.0')
    monkeypatch.setenv(update_core.SELFTEST_MARKER_ENV, str(marker))
    monkeypatch.setenv(update_core.SELFTEST_ENV, '1')
    with pytest.raises(exit_type):
        update_manager.run_update_selftest('9.15.26')
    steps = json.loads(Path(str(marker) + '.first.json').read_text(encoding='utf-8'))['steps']
    assert [s['step'] for s in steps] == ['start', 'picked', 'downloaded', 'install']
    assert steps[0]['version'] == '1.0.0' and steps[1]['asset'] == real.name
    launch, exit_call = launches
    assert launch[1] == ['/bin/sh', str(app / 'update_glossarion.sh')] and exit_call == ('exit', 0)
    assert launch[2][update_core.SELFTEST_PHASE_ENV] == 'relaunched'
    assert launch[2]['PYINSTALLER_RESET_ENVIRONMENT'] == '1'
    assert (app / 'Glossarion_v9.16.0_Linux.new').is_file()
    record = json.loads((app / update_core.RELAUNCH_RECORD).read_text(encoding='utf-8'))
    assert record['updated_from'] == '1.0.0' and record['asset'] == real.name and record['marker'] == str(marker)
    # the restarted build (another pid) finds the record and writes the marker
    record['pid'] = os.getpid() + 1
    (app / update_core.RELAUNCH_RECORD).write_text(json.dumps(record), encoding='utf-8')
    monkeypatch.setattr(sys, 'executable', str(app / 'Glossarion_v9.16.0_Linux'))
    assert update_manager.run_update_selftest('9.16.0') == 0
    saved = json.loads(marker.read_text(encoding='utf-8'))
    assert saved['launched_by_updater'] and saved['updated_from'] == '1.0.0' and saved['tag'] == 'v9.16.0'
    assert saved['variant'] == 'Standard' and saved['version'] == '9.16.0'
    assert not (app / update_core.RELAUNCH_RECORD).exists()


def test_pyside_selftest_without_the_feed_does_nothing(tmp_path, monkeypatch, frozen_linux):
    update_manager, app, exe, launches, _ = frozen_linux
    monkeypatch.setenv(update_core.SELFTEST_ENV, '1')
    monkeypatch.setenv(update_core.SELFTEST_MARKER_ENV, str(tmp_path / 'marker.json'))
    monkeypatch.setenv(update_core.TEST_FEED_ENV, 'https://api.github.com/')
    assert update_manager.run_update_selftest('9.15.26') == 2
    assert launches == [] and not (tmp_path / 'marker.json').exists()


def test_pyside_selftest_failure_is_reported_and_leaves_no_record(tmp_path, monkeypatch, frozen_linux):
    update_manager, app, exe, launches, _ = frozen_linux
    feed, real = _feed_with(tmp_path, 'linux', 'Standard', new='9.15.26')  # not newer than the build
    marker = tmp_path / 'marker.json'
    monkeypatch.setenv(update_core.TEST_FEED_ENV, str(feed))
    monkeypatch.setenv(update_core.SELFTEST_MARKER_ENV, str(marker))
    assert update_manager.run_update_selftest('9.15.26') == 1
    steps = json.loads(Path(str(marker) + '.first.json').read_text(encoding='utf-8'))['steps']
    assert steps[-1]['step'] == 'failed' and 'no release newer' in steps[-1]['error']
    assert launches == [] and not (app / update_core.RELAUNCH_RECORD).exists() and not marker.exists()


def test_translator_gui_dispatches_the_selftest_before_the_gui_imports():
    text = (SRC / 'translator_gui.py').read_text(encoding='utf-8-sig')
    head = text[:text.index('from subtitle_processor import')]
    assert '"--update-selftest" in _early_sys.argv' in head and 'run_update_selftest(_selftest_version)' in head
    assert head.index('run_update_selftest') < head.index('if "--run-metadata-translation-worker"')
    assert update_core.SELFTEST_FLAG == '--update-selftest' and update_core.SELFTEST_ENV == 'GLOSSARION_UPDATE_SELFTEST'


# ---------------------------------------------------------------- the CI driver


def test_driver_names_versions_and_decoys():
    assert updater_e2e.bump('9.15.26') == '9.15.27' and updater_e2e.package_version('Z_Glossarion_v9.15.26_Linux.zip') == '9.15.26'
    assert updater_e2e.pyside_variant('linux', 'Z_Glossarion_NoCuda_v9.15.26_Linux.zip') == 'NoCuda'
    assert updater_e2e.pyside_variant('windows', 'L_Glossarion_TurboLite v9.15.26.exe') == 'TurboLite'
    with pytest.raises(updater_e2e.CheckError):
        updater_e2e.pyside_variant('linux', 'X_Glossarion_Flet_Mini_v9.15.26_Linux.zip')
    assert updater_e2e.pyside_names('linux', 'TurboLite', '9.15.27') == (
        'Z_Glossarion_TurboLite_v9.15.27_Linux.zip', 'L_Glossarion_TurboLite_v9.15.27_Linux')
    assert updater_e2e.flet_name('X_Glossarion_Flet_Mini_v9.15.26_MAC.dmg', '9.15.26', '9.15.27') == \
        'X_Glossarion_Flet_Mini_v9.15.27_MAC.dmg'
    decoys = updater_e2e.decoys('Z_Glossarion_v9.15.27_Linux.zip', '9.15.27', 'linux', 'pyside')
    assert 'Z_Glossarion_v9.15.27_Linux.zip' not in decoys and 'Z_Glossarion_NoCuda_v9.15.27_Linux.zip' in decoys
    assert 'X_Glossarion_Flet_Mini_v9.15.27_Linux.zip' in decoys
    assert updater_e2e.leftovers(Path('/nonexistent')) == []


def test_driver_feed_matches_what_the_updater_accepts(tmp_path):
    real = tmp_path / 'Z_Glossarion_v9.16.0_Linux.zip'
    real.write_bytes(b'x' * 1000)
    release = updater_e2e.release_json('9.16.0', real, 'http://127.0.0.1:1/', ['Glossarion v9.16.0.exe'])
    assert release['assets'][-1]['browser_download_url'] == 'http://127.0.0.1:1/files/Z_Glossarion_v9.16.0_Linux.zip'
    assert release['assets'][0]['browser_download_url'] == 'http://127.0.0.1:1/missing/Glossarion%20v9.16.0.exe'
    assert release['assets'][-1]['digest'] == 'sha256:' + hashlib.sha256(b'x' * 1000).hexdigest()
    normalised = _Checker()._normalise_release(release, 'github')
    assert normalised['tag_name'] == 'v9.16.0' and len(normalised['assets']) == 2


def test_driver_leftover_patterns(tmp_path):
    for name in ('.glossarion-update-abc', 'Glossarion.new', 'Glossarion_Flet_Mini.old', 'update_glossarion.sh',
                 'update_glossarion.bat', 'x.part', update_core.RELAUNCH_RECORD):
        (tmp_path / name).write_text('x')
    (tmp_path / 'Glossarion_v9.16.0_Linux').write_text('x')
    assert len(updater_e2e.leftovers(tmp_path)) == 7


FAKE_LAUNCHER = '''import os, sys
sys.path.insert(0, {src!r})
sys.frozen = True
sys.executable = os.path.abspath(sys.argv[1])
import update_core
from update_manager import run_update_selftest
raise SystemExit(run_update_selftest({version!r}))
'''


@pytest.mark.skipif(os.name == 'nt' or not shutil.which('sh'), reason='a fake frozen Linux build is a POSIX script')
@pytest.mark.parametrize('variant', ['Standard', 'NoCuda'])
def test_driver_end_to_end_with_a_fake_frozen_linux_build(tmp_path, variant):
    """The whole driver: install, loopback feed, the real self-test path and hand-off script, swap, restart."""
    pytest.importorskip('PySide6')
    launcher = tmp_path / 'launcher.py'
    launcher.write_text(FAKE_LAUNCHER.format(src=str(SRC), version='9.15.26'), encoding='utf-8')
    package, binary = updater_e2e.pyside_names('linux', variant, '9.15.26')
    script = f'#!/bin/sh\nexec {sys.executable!r} {str(launcher)!r} "$0" "$@"\n# padding {os.urandom(8).hex()}\n'
    built = tmp_path / 'dist' / package
    built.parent.mkdir()
    with zipfile.ZipFile(built, 'w') as archive:
        info = zipfile.ZipInfo(binary)
        info.create_system, info.external_attr = 3, 0o100755 << 16
        archive.writestr(info, script)
    env = {k: v for k, v in os.environ.items() if k not in FEED_VARS}
    result = subprocess.run([sys.executable, str(CI / 'updater_e2e.py'), 'pyside', '--platform', 'linux', '--package',
                             str(built), '--workdir', str(tmp_path / 'work'), '--first-timeout', '120',
                             '--relaunch-timeout', '120', '--keep'], capture_output=True, text=True, env=env, timeout=400)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
    assert 'OK: pyside linux updated itself from 1.0.0 to v9.15.27' in result.stdout
    installed = tmp_path / 'work' / 'installed'
    assert sorted(os.listdir(installed)) == [updater_e2e.pyside_names('linux', variant, '9.15.27')[1]]
