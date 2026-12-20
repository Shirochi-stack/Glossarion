"""The Windows folder build (Glossarion_v<ver>.zip: translatoronefileoff.spec, build-windows-base.yml) updating itself in place:
update_core stages the verified zip and writes the Windows hand-off; the swap runs for real under cmd on Windows."""
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import update_core
from update_core import UpdateCoreMixin, UpdateVerificationError

# the folder build's exe has the one-file Standard name (spaces included)
OLD_EXE, NEW_EXE = 'Glossarion v9.15.0.exe', 'Glossarion v9.16.0.exe'
MANIFEST = 'Glossarion_packages_manifest_cp312-win_amd64.json'


def _zip(path, members):
    with zipfile.ZipFile(path, 'w') as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _new_build(**extra):
    top = 'Glossarion_v9.16.0/'
    members = {top + NEW_EXE: b'new exe', top + '_internal/lib.dll': b'new lib', top + '_internal/new_only.txt': b'n',
               top + MANIFEST: b'{"new": true}'}
    members.update({top + name: data for name, data in extra.items()})
    return members


def _installed(tmp_path):
    app = tmp_path / 'Glossarion'
    (app / '_internal').mkdir(parents=True)
    (app / '_internal' / 'lib.dll').write_bytes(b'old lib')
    (app / '_internal' / 'old_only.txt').write_bytes(b'o')
    (app / OLD_EXE).write_bytes(b'old exe')
    (app / MANIFEST).write_bytes(b'{"new": false}')
    (app / 'packages' / 'cp312-win_amd64' / 'manga').mkdir(parents=True)
    (app / 'packages' / 'cp312-win_amd64' / 'manga.json').write_text('{}')
    (app / 'packages' / 'cp312-win_amd64' / 'manga' / 'cv2.pyd').write_bytes(b'pkg')
    (app / 'config.json').write_text('{"keep": 1}')
    (app / 'my notes.txt').write_text('mine')
    return app


def test_plan_swaps_program_files_only_and_the_exe_last(tmp_path):
    app = _installed(tmp_path)
    update = _zip(tmp_path / 'Glossarion_v9.16.0.zip',
                  _new_build(**{'packages/should_not_ship.txt': b'x', 'config.json': b'{"overwrite": 1}'}))
    plan = UpdateCoreMixin._base_update_plan(str(update), str(app / OLD_EXE), 4242)
    targets = [os.path.basename(t) for _s, t in plan['swaps']]
    assert targets == ['_internal', MANIFEST, NEW_EXE]
    assert all(os.path.dirname(t) == str(app) for _s, t in plan['swaps'])
    assert plan['launch'] == plan['target'] == str(app / NEW_EXE)
    assert str(update) in plan['remove'] and plan['staging'] in plan['remove'] and str(app / OLD_EXE) in plan['remove']
    script = Path(plan['script_path']).read_text(encoding='utf-8')
    assert plan['script_path'] == str(app / 'update_glossarion.bat') and 'PID eq 4242' in script
    assert 'packages' not in script.replace('_packages_', '') and 'config.json' not in script


@pytest.mark.parametrize('members,why', [
    ({'a.exe': b'x', 'b.exe': b'y'}, 'one folder'),
    ({'top/readme.txt': b'x'}, 'exe'),
    ({'top/' + NEW_EXE: b'x'}, '_internal'),
    ({'top/' + NEW_EXE: b'x', 'top/Glossarion v9.exe': b'y', 'top/_internal/a': b'z'}, 'exe'),
    ({'../escape.txt': b'x'}, 'Unsafe'),
])
def test_plan_refuses_a_zip_that_is_not_a_base_build(tmp_path, members, why):
    app = _installed(tmp_path)
    update = _zip(tmp_path / 'Glossarion_v9.16.0.zip', members)
    with pytest.raises(UpdateVerificationError, match=why):
        UpdateCoreMixin._base_update_plan(str(update), str(app / OLD_EXE), 4242)
    assert [p for p in app.iterdir() if p.name.startswith('.glossarion-update-')] == []
    assert not (tmp_path / 'escape.txt').exists()


@pytest.mark.skipif(os.name != 'nt', reason='the Base build and its hand-off are Windows batch')
def test_real_handoff_replaces_the_program_and_keeps_packages_and_settings(tmp_path):
    app = _installed(tmp_path)
    update = _zip(tmp_path / 'Glossarion_v9.16.0.zip', _new_build())
    shutil_zip = app / update.name
    shutil_zip.write_bytes(update.read_bytes())   # the app downloads the zip beside its exe
    plan = UpdateCoreMixin._base_update_plan(str(shutil_zip), str(app / OLD_EXE), 4_000_000)
    # the tested script is the planned one without its launch line (the fake exe is not a program)
    script = update_core.write_handoff_script('windows', str(app), 4_000_000, plan['swaps'], [],
                                              remove=plan['remove'])
    done = subprocess.run(update_core.handoff_command('windows', script), capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (app / NEW_EXE).read_bytes() == b'new exe' and not (app / OLD_EXE).exists()
    assert (app / '_internal' / 'lib.dll').read_bytes() == b'new lib'
    assert (app / '_internal' / 'new_only.txt').exists() and not (app / '_internal' / 'old_only.txt').exists()
    assert (app / MANIFEST).read_bytes() == b'{"new": true}'
    assert (app / 'packages' / 'cp312-win_amd64' / 'manga' / 'cv2.pyd').read_bytes() == b'pkg'
    assert (app / 'config.json').read_text() == '{"keep": 1}' and (app / 'my notes.txt').read_text() == 'mine'
    assert not shutil_zip.exists() and not Path(plan['staging']).exists()
    assert sorted(p.name for p in app.iterdir() if p.name.endswith(('.old', '.bat'))) == []

def test_setup_install_record_follows_the_new_exe_name(tmp_path):
    import json
    app = tmp_path / 'Glossarion'
    app.mkdir()
    record = {'schema_version': 1, 'app': 'pyside6', 'version': '9.15.0', 'tag': 'v9.15.0',
              'asset': 'Glossarion_v9.15.0.zip', 'exe': OLD_EXE, 'packages': ['manga'], 'shortcuts': [str(app / 'gone.lnk')]}
    (app / 'glossarion_install.json').write_text(json.dumps(record), encoding='utf-8')
    UpdateCoreMixin._repoint_setup_install(str(app), str(app / NEW_EXE), 'Glossarion_v9.16.0.zip')
    after = json.loads((app / 'glossarion_install.json').read_text(encoding='utf-8'))
    assert (after['exe'], after['version'], after['tag']) == (NEW_EXE, '9.16.0', 'v9.16.0')
    assert after['asset'] == 'Glossarion_v9.16.0.zip'
    assert after['packages'] == ['manga']
    # a hotfix zip keeps the release's version (the _hotfixN comes after it)
    UpdateCoreMixin._repoint_setup_install(str(app), str(app / NEW_EXE), 'Glossarion_v9.16.1_hotfix2.zip')
    after = json.loads((app / 'glossarion_install.json').read_text(encoding='utf-8'))
    assert (after['version'], after['tag'], after['asset']) == ('9.16.1', 'v9.16.1', 'Glossarion_v9.16.1_hotfix2.zip')
    # no record (not made by the installer): nothing is created
    other = tmp_path / 'Other'
    other.mkdir()
    assert UpdateCoreMixin._repoint_setup_install(str(other), str(other / NEW_EXE), 'x.zip') == 0
    assert not (other / 'glossarion_install.json').exists()
