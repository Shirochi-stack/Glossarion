"""GTool: the menu and UI words written in the code of a game's plugins (js/plugins/*.js, MV / MZ).

Only a string literal the code shows to the player is taken; what it compares, looks up, logs, names files
with or hands to an unknown call stays. Patched code is the same program with other texts (checked with
``node --check`` where node is installed) and every original is restored byte for byte. The setting
``gtool_translate_plugin_code`` turns it off.

Run (repository root)::

    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests/test_rpgmaker_plugin_code.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "src", ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import rpgmaker_handler as h  # noqa: E402
import rpgmaker_job  # noqa: E402
from test_rpgmaker_all_text import cmd, make_game, translate_all  # noqa: E402


def texts(code):
    plugin = h.PluginCode(code)
    return list(plugin.strings(plugin.lookups, plugin.arguments).values())


# The same cases as the tests of rust/engine/crates/glossarion-translator/src/rpg_plugin_code.rs
@pytest.mark.parametrize("code", [
    "TextManager.save = 'セーブ';",
    "const Vocab = { equip: '装備' };",
    "var item = { title: '回想' };",
    "this.drawText('体験版', 0, 0, 200);",
    "this.addCommand('回想', 'memory');",
    "$gameMessage.add(\"鍵がかかっている\");",
    "Foo.prototype.helpText = function() { return '説明です'; };",
    "class A { confirmText() { return ok ? '実行しますか？' : '戻る'; } }",
    "const labels = ['服', '靴'];",
    "Tool.prototype.name = function() { return '足踏み'; };",
    "const MAP = { 1001: ['最初の夜', 'First Night', 7] };",
])
def test_text_for_the_player_is_taken(code):
    assert texts(code)


@pytest.mark.parametrize("code", [
    "if (name === '見る') { go(); }",
    "switch (x) { case '見る': break; }",
    "var t = { '見る': 1 }; t['聞く'] = 2;",
    "if (['笑', '怒'].includes(face)) {}",
    "const FACES = ['笑顔', '怒り顔']; if (FACES.indexOf(x) >= 0) {}",
    "console.log('回想を登録しました。');",
    "throw new Error('設定が不正です。');",
    "this.addSprite('子宮_上');",
    "AudioManager.playBgm({ name: '灰の塔', pan: 0 });",
    "const SONG = { name: '灰の塔', volume: 90 };",
    "var file = '0子宮_';",
    "const BGM_LIST = [['隠れた真実', '隠れた真実', 75]];",
    "getParam(['スキップキー', 'Skip Key']);",
    "var re = /体験版/; // '説明です。'",
    "this._check = '(?:turn|ターン条件)。';",
    "Vocab.fontFace = '游ゴシック';",
    "var text = 'img/日本.png';",
    "TextManager.a = '見る'; if (x == '見る') {}",
])
def test_everything_else_stays(code):
    assert texts(code) == []


def test_patching_keeps_the_code():
    code = "/* 'x' */ TextManager.a = ' \\u6226う ';\r\nTextManager.b = `残り${n + `個${1}`}個`; x = a / b / '1';\r\n"
    plugin = h.PluginCode(code)
    assert plugin.strings(plugin.lookups, plugin.arguments) == {"L1_1": " 戦う ", "L2_1": "残り%1個"}
    patched, failed = plugin.patched({"L1_1": "It's \"a\\b\"\n", "L2_1": "%1 `${left}`"})
    assert not failed
    assert patched == ("/* 'x' */ TextManager.a = ' It\\'s \"a\\\\b\" ';\r\n"
                       "TextManager.b = `${n + `個${1}`} \\`\\${left}\\``; x = a / b / '1';\r\n")
    # a lost place holder leaves that string alone
    assert plugin.patched({"L1_1": "x", "L2_1": "none left"})[1] == ["L2_1"]
    assert plugin.patched({}) == (code, [])
    for broken in ("var a = 'あ;\n", "foo(['あ');"):  # code that cannot be read is an error, not a guess
        with pytest.raises(ValueError):
            h.PluginCode(broken)


VOCAB = """\ufeff// メニューの言葉。\r
TextManager.save = 'セーブ';\r
TextManager.count = function(n) { return `残り${n}個`; };\r
const FACES = { '笑': 1 };\r
var pages = [{ title: '扉を開けた？', symbol: 'door' }, { title: "オープニング_01" }];\r
if (mode === '戦闘') { this.drawText('戦闘', 0, 0); }\r
Window_Foo.prototype.name = function() { return '号外だ'; };\r
Window_Bar.prototype.name = function() { return '見張り'; };\r
""".encode("utf-8")
OTHER = "Scene.prototype.helpText = function() { return '説明です'; };\nif (x == '見張り') {}\n".encode("utf-8")
BROKEN = "TextManager.a = 'あ;\n".encode("utf-8")


def plugin_game(root):
    game = make_game(root)
    plugins = [{"name": n, "status": n != "Off", "description": "", "parameters": {}}
               for n in ("Vocab", "sub/Other", "Broken", "Missing", "Off")]
    js = game / "js"
    (js / "plugins.js").write_text("var $plugins =\n%s;\n" % json.dumps(plugins, ensure_ascii=False), encoding="utf-8")
    (js / "plugins" / "sub").mkdir()
    for name, raw in (("Vocab", VOCAB), ("sub/Other", OTHER), ("Broken", BROKEN), ("Off", VOCAB), ("Unlisted", VOCAB)):
        (js / "plugins" / f"{name}.js").write_bytes(raw)
    path = game / "data" / "CommonEvents.json"
    events = json.loads(path.read_text(encoding="utf-8"))
    events[1]["list"].insert(0, cmd(356, "ShowPicture 見張り台"))
    path.write_text(json.dumps(events, ensure_ascii=False), encoding="utf-8")
    return game


VOCAB_STRINGS = {"L2_1": "セーブ", "L3_1": "残り%1個", "L5_1": "扉を開けた？"}


def test_the_plugins_of_a_game(tmp_path):
    game = plugin_game(tmp_path)
    logs = []
    _version, data_dir, strings = h.extract_all(str(game), logs.append)
    code = {k: v for k, v in strings.items() if h._is_plugin_code(k)}
    # Not the scenario name, what another plugin compares, a word of a plugin command, or a disabled,
    # unlisted or unreadable plugin
    assert code == {"js/plugins/Vocab.js": VOCAB_STRINGS, "js/plugins/sub/Other.js": {"L1_1": "説明です"}}
    assert any("Could not read js/plugins/Broken.js" in line for line in logs)
    off = h.extract_all(str(game), lambda *_: None, plugin_code=False)[2]
    assert off == {k: v for k, v in strings.items() if k not in code}

    before = {p: p.read_bytes() for p in game.rglob("*") if p.is_file()}
    logs = translate_all(game, strings, data_dir)
    assert not any("failed" in line.lower() for line in logs), logs
    changed = {p.relative_to(game).as_posix() for p, raw in before.items() if p.read_bytes() != raw}
    # (GTool registers its font patch in plugins.js)
    assert {c for c in changed if c.endswith(".js")} == {*code, "js/plugins.js"}
    patched = (game / "js" / "plugins" / "Vocab.js").read_bytes()
    assert patched == (VOCAB.replace("'セーブ'".encode(), "'EN セーブ'".encode())
                       .replace("`残り".encode(), "`EN 残り".encode())
                       .replace("'扉を開けた？'".encode(), "'EN 扉を開けた？'".encode()))
    node = shutil.which("node")
    for rel in code if node else ():
        subprocess.run([node, "--check", str(game / rel)], check=True, capture_output=True)

    # the next run starts by putting the originals back, with the option off too
    again = h.extract_all(str(game), lambda *_: None, plugin_code=False)[2]
    assert again == off
    assert all(p.read_bytes() == raw for p, raw in before.items()
               if "GTool_Translation" not in p.parts and p.name != "plugins.js")


def test_enabled_plugins(tmp_path):
    path = tmp_path / "plugins.js"
    # any key order; a hand-edited file that is no JSON any more
    path.write_text('var $plugins = [{"status":true,"name":"A"},{"name":"B","status":false}];', encoding="utf-8")
    assert h._enabled_plugins(str(path)) == ["A"]
    path.write_text('var $plugins = [\n{"name":"A","status":true,"parameters":{}},\n{"name":"B","status":false},\n'
                    '{name: "C", status: true}];', encoding="utf-8")
    assert h._enabled_plugins(str(path)) == ["A", "C"]
    assert h._enabled_plugins(str(tmp_path / "none.js")) == []


def test_an_untranslated_plugin_is_not_touched(tmp_path):
    game = plugin_game(tmp_path)
    _version, data_dir, strings = h.extract_all(str(game), lambda *_: None)
    trans = h.create_translation_file(str(game), strings, lambda *_: None)
    assert h.apply_translations(data_dir, trans, lambda *_: None, version="mz", game_dir=str(game))
    assert (game / "js" / "plugins" / "Vocab.js").read_bytes() == VOCAB
    assert not (game / "GTool_Translation" / "originals_backup" / "js").exists()


def test_the_setting(tmp_path):
    enabled = rpgmaker_job.plugin_code_enabled
    assert enabled(SimpleNamespace()) and enabled(SimpleNamespace(config={}))
    assert not enabled(SimpleNamespace(config={"gtool_translate_plugin_code": False}))
    assert not enabled(SimpleNamespace(config={}, gtool_translate_plugin_code_var=False))
    # the Progress Manager lists the plugin files of a game before its first run
    game = plugin_game(tmp_path)
    shutil.rmtree(game / "GTool_Translation")
    labels = list(rpgmaker_job.game_progress_files(str(game)).values())
    assert labels[-2:] == ["Vocab.js", "Other.js"]
    assert list(rpgmaker_job.game_progress_files(str(game), plugin_code=False).values()) == labels[:-2]
