"""RPG Maker (GTool) runs in the Progress Manager: one row per data file, chunk rows under it.

The real runner (``rpgmaker_job`` + ``rpgmaker_handler``) translates a small synthetic MZ game with a
recording client; the rows come from ``progress_core.build_book_progress`` (the desktop dialog and the
Flet Book page are built from it) and the resets go through ``progress_actions``.

Run (repository root)::

    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests/test_rpgmaker_progress.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "tests"), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _headless_env import headless_owner  # noqa: E402
from parity.runner_parity import rpg_echo  # noqa: E402

ACTORS = [None, {"id": 1, "name": "留奈", "nickname": "", "profile": "元気な少女。"}]
SYSTEM = {"gameTitle": "勇者の冒険", "terms": {"basic": ["レベル"], "commands": ["戦う"], "params": [], "messages": {}}}


def _map(name, lines):
    return {"displayName": name, "events": [None, {"id": 1, "name": "村長", "pages": [{"list": [
        *(cmd for line in lines for cmd in ({"code": 101, "parameters": ["", 0, 0, 2]},  # one message each
                                            {"code": 401, "parameters": [line]})),
        {"code": 0, "parameters": []}]}]}]}


LONG_LINES = [f"第{i}の話。" + "むかしむかし、あるところに勇者がいました。" * 6 for i in range(1, 25)]


def _game(root: Path, long_map=True) -> Path:
    game = root / "My Game"
    files = {
        "data/Actors.json": ACTORS,
        "data/System.json": SYSTEM,
        "data/Items.json": [None],  # no text: not listed
        "data/MapInfos.json": [None, {"id": 1, "name": "MAP001"}],
        "data/Map001.json": _map("始まりの村", LONG_LINES if long_map else ["ようこそ。"]),
        "data/Map002.json": _map("洞窟", ["暗い洞窟だ。"]),
    }
    for rel, value in files.items():
        path = game / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    (game / "js").mkdir()
    (game / "js" / "rmmz_core.js").write_text("// core\n", encoding="utf-8")
    (game / "Game.exe").write_bytes(b"MZ")
    return game


class _Client:
    """``UnifiedClient`` stand-in: echoes, or does what ``reply(user_text)`` says."""

    reply = None
    sent: list = []

    def __init__(self, *args, **kwargs):
        pass

    def send(self, messages=None, temperature=None, max_tokens=None, **_kw):
        text = messages[-1]["content"]
        type(self).sent.append(text)
        if type(self).reply is not None:
            answer = type(self).reply(text)
            if answer is not None:
                return answer, "stop"
        return rpg_echo()(None, {"messages": messages}), "stop"

    @classmethod
    def _model_needs_api_key(cls, model):
        return True


@pytest.fixture
def owner(tmp_path, monkeypatch):
    import rpgmaker_handler
    import unified_api_client

    _Client.reply, _Client.sent = None, []
    monkeypatch.setattr(unified_api_client, "UnifiedClient", _Client)
    monkeypatch.setattr(rpgmaker_handler._get_tiktoken_encoder, "_enc", None, raising=False)
    cfg = {"model": "gpt-4o", "api_key": "sk-test-0000", "output_language": "English",
           "output_directory": str(tmp_path / "out"), "auto_update_check": False}
    with headless_owner(tmp_path / "app", monkeypatch, cfg) as built:
        built.logs = []
        built.append_log = lambda message, *a, **k: built.logs.append(str(message))
        built.batch_translation_var, built.batch_size_var = True, 1
        built.compression_factor_var, built.enable_image_translation_var = "0", False
        built.max_output_tokens = 900
        yield built


def _run(owner, game):
    owner.stop_requested = False
    return owner._process_rpgmaker_game(str(game / "Game.exe"))


def _book(owner, game):
    import progress_core

    return progress_core.build_book_progress(str(game / "Game.exe"), owner.config)


def _files(book):
    """{file name: status} of the file rows, in list order."""
    return {i["original_filename"]: i["status"] for i in book.data["chapter_display_info"]
            if "opf_position" in i and not i.get("is_chunk_progress")}


def _chunks(book, name):
    return [i for i in book.data["chapter_display_info"]
            if i.get("is_chunk_progress") and i.get("original_filename") == name]


def _strings(game):
    return json.loads((game / "GTool_Translation" / "progress.json").read_text(encoding="utf-8"))


def _progress_file(game):
    return json.loads((game / "GTool_Translation" / "translation_progress.json").read_text(encoding="utf-8"))


def test_the_files_are_listed_before_the_first_run(owner, tmp_path):
    game = _game(tmp_path)
    before = {p: p.read_bytes() for p in game.rglob("*.json")}
    book = _book(owner, game)
    assert Path(book.data["output_dir"]) == game / "GTool_Translation"
    files = _files(book)
    assert set(files) == {"Actors.json", "System.json", "Map001.json", "Map002.json"}
    assert set(files.values()) == {"not_translated"}
    assert (book.stats.total, book.stats.missing) == (4, 4)
    assert {p: p.read_bytes() for p in before} == before  # the game itself is only read
    assert not (tmp_path / "out" / "Game").exists() and not (game / "GTool_Translation" / "source_epub.txt").exists()


def test_a_run_lists_every_file_with_its_chunks(owner, tmp_path):
    game = _game(tmp_path)
    assert _run(owner, game) is True, owner.logs[-10:]
    book = _book(owner, game)
    files = _files(book)
    assert set(files.values()) == {"completed"} and len(files) == 4
    chunks = _chunks(book, "Map001.json")
    assert len(chunks) > 2 and [c["status"] for c in chunks] == ["completed"] * len(chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(1, len(chunks) + 1))
    assert {i["original_filename"] for i in book.data["chapter_display_info"] if i.get("is_chunk_progress")} == {
        "Map001.json"}  # a file sent in one piece has no chunk rows
    assert book.stats.completed == book.stats.total
    # the rows read like the game, not like chapters
    texts = [row.text for row in book.rows]
    assert any("Map001.json Chunk" in text for text in texts), texts
    assert not any("Ch.0" in text for text in texts), texts
    # model, and a readable original / translation page per file
    entry = _progress_file(game)["chapters"]["data/Map001.json"]
    assert entry["model_name"] == "gpt-4o"
    page = (game / "GTool_Translation" / entry["output_file"]).read_text(encoding="utf-8")
    assert LONG_LINES[0][:12] in page and "EN(" in page


def test_text_outside_the_data_folder_has_rows_too(owner, tmp_path):
    game = _game(tmp_path, long_map=False)
    (game / "scenario").mkdir()
    story = [{"code": 401, "indent": 0, "parameters": [line]} for line in ["昔の話。"]]
    (game / "scenario" / "Scenario.json").write_text(json.dumps({"序章": story}, ensure_ascii=False), encoding="utf-8")
    plugins = [{"name": "Menu", "status": True, "description": "", "parameters": {"Help Text": "持ち物を見る"}}]
    (game / "js" / "plugins.js").write_text(f"var $plugins =\n{json.dumps(plugins, ensure_ascii=False)};\n", encoding="utf-8")
    names = {"Actors.json", "System.json", "Map001.json", "Map002.json", "Scenario.json", "plugins.js"}
    assert _files(_book(owner, game)) == dict.fromkeys(names, "not_translated")
    assert _run(owner, game) is True, owner.logs[-10:]
    assert _files(_book(owner, game)) == dict.fromkeys(names, "completed")


def test_rows_move_to_in_progress_while_their_request_runs(owner, tmp_path):
    game = _game(tmp_path)
    seen = []

    def reply(text):
        chapters = _progress_file(game)["chapters"]
        ledger = _progress_file(game)["chapter_chunks"].get("data/Map001.json", {})
        if "むかしむかし" in text:
            seen.append((chapters["data/Map001.json"]["status"],
                         [r["status"] for _i, r in sorted(ledger["entries"].items(), key=lambda kv: int(kv[0]))]))

    _Client.reply = staticmethod(reply)
    assert _run(owner, game) is True
    assert seen and all(status == "in_progress" for status, _ in seen)
    # one worker: the running chunk, at most one whose reply is just being recorded, the rest done / waiting
    for _status, records in seen:
        assert 1 <= records.count("in_progress") <= 2, seen
        done = records.index("in_progress")
        assert records[:done] == ["completed"] * done
        assert set(records[done + records.count("in_progress"):]) <= {"pending"}, seen


def test_a_failed_request_marks_its_file_and_chunk_failed(owner, tmp_path):
    game = _game(tmp_path)
    sent = []

    def reply(text):
        if "むかしむかし" in text:
            sent.append(text)
            if len(sent) == 2:
                raise RuntimeError("rate limited")

    _Client.reply = staticmethod(reply)
    _run(owner, game)
    book = _book(owner, game)
    files = _files(book)
    assert files["Map001.json"] == "failed" and files["Actors.json"] == "completed"
    statuses = [c["status"] for c in _chunks(book, "Map001.json")]
    assert statuses.count("failed") == 1 and statuses.count("completed") == len(statuses) - 1
    record = next(r for r in _progress_file(game)["chapter_chunks"]["data/Map001.json"]["entries"].values()
                  if r["status"] == "failed")
    assert "rate limited" in record["failure_reason"]
    # the next run sends only what is missing
    _Client.reply, _Client.sent = None, []
    assert _run(owner, game) is True
    assert len(_Client.sent) == 1
    assert set(_files(_book(owner, game)).values()) == {"completed"}


def test_an_unusable_reply_is_a_failure(owner, tmp_path):
    game = _game(tmp_path, long_map=False)
    _Client.reply = staticmethod(lambda text: "Sorry, I cannot help with that.")
    _run(owner, game)
    assert set(_files(_book(owner, game)).values()) == {"failed"}


def test_stop_leaves_nothing_in_progress(owner, tmp_path):
    game = _game(tmp_path)

    def reply(text):
        if "むかしむかし" in text:
            owner.stop_requested = True

    _Client.reply = staticmethod(reply)
    _run(owner, game)
    prog = _progress_file(game)
    statuses = {e["status"] for e in prog["chapters"].values()}
    statuses |= {r["status"] for ledger in prog["chapter_chunks"].values() for r in ledger["entries"].values()}
    assert "in_progress" not in statuses
    # what was stopped is sent again, what was done is not
    done = set(_strings(game)) if (game / "GTool_Translation" / "progress.json").exists() else set()
    _Client.reply, _Client.sent = None, []
    assert _run(owner, game) is True
    assert set(_files(_book(owner, game)).values()) == {"completed"} and done <= set(_strings(game))


def _retranslate(book, rows):
    import progress_actions

    plan = progress_actions.plan_retranslation(book, rows)
    assert plan.mode == "retranslate" and plan.refusal is None
    progress_actions.apply_retranslation(book, plan)
    return plan


def test_retranslating_a_file_sends_that_file_again(owner, tmp_path):
    game = _game(tmp_path)
    _run(owner, game)
    before = _strings(game)
    book = _book(owner, game)
    row = next(i for i in book.data["chapter_display_info"] if i.get("original_filename") == "Actors.json")
    _retranslate(book, [row])
    files = _files(_book(owner, game))
    assert files["Actors.json"] == "pending" and files["Map001.json"] == "completed"
    _Client.sent = []
    assert _run(owner, game) is True
    sent = "\n".join(_Client.sent)
    assert "留奈" in sent and "むかしむかし" not in sent and "勇者の冒険" not in sent
    assert _strings(game) == before and set(_files(_book(owner, game)).values()) == {"completed"}
    assert any("strings marked for retranslation" in line for line in owner.logs)


def test_retranslating_a_chunk_sends_only_its_strings(owner, tmp_path):
    game = _game(tmp_path)
    _run(owner, game)
    book = _book(owner, game)
    chunks = _chunks(book, "Map001.json")
    _retranslate(book, [chunks[1]])
    book = _book(owner, game)
    assert [c["status"] for c in _chunks(book, "Map001.json")][:3] == ["completed", "pending", "completed"]
    record = _progress_file(game)["chapter_chunks"]["data/Map001.json"]["entries"]["2"]
    keys = [k for k in _strings(game) if k.startswith("data/Map001.json::")]
    expected = keys[keys.index(record["rpgmaker_first"]):keys.index(record["rpgmaker_last"]) + 1]
    wanted = json.loads((game / "GTool_Translation" / "translation_map.json").read_text(encoding="utf-8"))
    originals = {f"data/Map001.json::{k}": v["original"] for k, v in wanted["data/Map001.json"].items()}
    _Client.sent = []
    assert _run(owner, game) is True
    sent = "\n".join(_Client.sent)
    numbers = set(re.findall(r"第(\d+)の話", sent))
    assert numbers == {m.group(1) for k in expected if (m := re.match(r"第(\d+)の話", originals[k]))} and numbers
    assert set(_files(_book(owner, game)).values()) == {"completed"}


def test_retranslating_a_chunk_still_finds_its_strings_after_a_new_split(owner, tmp_path):
    game = _game(tmp_path)
    _run(owner, game)
    book = _book(owner, game)
    _retranslate(book, [_chunks(book, "Map001.json")[1]])
    owner.max_output_tokens = 64000  # everything fits one request now
    _Client.sent = []
    assert _run(owner, game) is True
    assert len(_Client.sent) == 1 and 0 < _Client.sent[0].count("の話。") < len(LONG_LINES)
    book = _book(owner, game)
    assert set(_files(book).values()) == {"completed"} and _chunks(book, "Map001.json") == []


def _second_long_request(answer):
    """A ``reply`` that lets ``answer(text)`` handle the second request of Map001.json; the rest is echoed."""
    sent = []

    def reply(text):
        if "むかしむかし" in text:
            sent.append(text)
            if len(sent) == 2:
                return answer(text)

    return staticmethod(reply)


def test_retranslating_a_file_drops_a_partly_answered_chunk_too(owner, tmp_path):
    game = _game(tmp_path)
    _Client.reply = _second_long_request(lambda text: "[1] Only the first one.")
    _run(owner, game)
    book = _book(owner, game)
    statuses = [c["status"] for c in _chunks(book, "Map001.json")]
    assert statuses[1] == "failed" and set(statuses) == {"completed", "failed"}
    assert "Only the first one." in _strings(game).values()
    row = next(i for i in book.data["chapter_display_info"]
               if i.get("original_filename") == "Map001.json" and not i.get("is_chunk_progress"))
    _retranslate(book, [row])
    book = _book(owner, game)
    assert _files(book)["Map001.json"] == "pending"
    assert {c["status"] for c in _chunks(book, "Map001.json")} == {"pending"}
    _Client.reply, _Client.sent = None, []
    assert _run(owner, game) is True
    assert set(re.findall(r"第(\d+)の話", "\n".join(_Client.sent))) == {str(i) for i in range(1, len(LONG_LINES) + 1)}
    assert "Only the first one." not in _strings(game).values()
    assert set(_files(_book(owner, game)).values()) == {"completed"}


def test_retranslating_a_chunk_whose_request_failed(owner, tmp_path):
    import progress_actions

    def fail(text):
        raise RuntimeError("rate limited")

    game = _game(tmp_path)
    _Client.reply = _second_long_request(fail)
    _run(owner, game)
    for _again in range(2):  # a chunk that is Pending already can be selected as well
        book = _book(owner, game)
        plan = progress_actions.plan_retranslation(book, [_chunks(book, "Map001.json")[1]])
        result = progress_actions.apply_retranslation(book, plan)
        kind, title, message = progress_actions.retranslation_result_message(result)
        assert (kind, title) == ("info", "Success"), message
        statuses = [c["status"] for c in _chunks(_book(owner, game), "Map001.json")]
        assert statuses[1] == "pending" and statuses.count("completed") == len(statuses) - 1
    _Client.reply, _Client.sent = None, []
    assert _run(owner, game) is True
    assert len(_Client.sent) == 1 and set(_files(_book(owner, game)).values()) == {"completed"}


def test_a_chunk_that_cannot_be_removed_is_named_by_its_file(owner, tmp_path, monkeypatch):
    import progress_actions

    game = _game(tmp_path)
    _run(owner, game)

    def locked(*_args):
        raise PermissionError("in use")

    monkeypatch.setattr(progress_actions, "remove_chunk_segments_from_file", locked)
    book = _book(owner, game)
    plan = progress_actions.plan_retranslation(book, [_chunks(book, "Map001.json")[1]])
    _kind, _title, message = progress_actions.retranslation_result_message(
        progress_actions.apply_retranslation(book, plan))
    assert "Map001.json chunk 2: response_Map001.html (in use)" in message and "Section" not in message


def test_a_game_translated_before_is_listed_from_its_strings(owner, tmp_path):
    game = _game(tmp_path)
    _run(owner, game)
    gtool = game / "GTool_Translation"
    (gtool / "translation_progress.json").unlink()
    strings = _strings(game)
    del strings[next(k for k in strings if k.startswith("data/System.json::"))]
    (gtool / "progress.json").write_text(json.dumps(strings, ensure_ascii=False), encoding="utf-8")
    files = _files(_book(owner, game))
    assert files.pop("System.json") == "failed" and set(files.values()) == {"completed"}


def test_two_files_of_one_name_are_two_rows(owner, tmp_path):
    from rpgmaker_job import GameProgress

    game = _game(tmp_path)
    names = ("data/Story.json", "scenario/Story.json")
    strings = {name: {"0": f"{name}の話"} for name in names}
    (game / "GTool_Translation").mkdir()
    (game / "GTool_Translation" / "translation_map.json").write_text(json.dumps(
        {name: {k: {"original": t, "translated": ""} for k, t in texts.items()} for name, texts in strings.items()}),
        encoding="utf-8")
    progress = GameProgress(str(game), strings, [{"keys": [f"{n}::0"]} for n in names], {"scenario/Story.json::0": "EN"})
    progress.begin([0])
    progress.chunk_done(0, "refused")
    assert _files(_book(owner, game)) == {"data_Story.json": "failed", "scenario_Story.json": "completed"}


def test_other_sources_keep_their_folder(owner, tmp_path):
    import progress_core

    (tmp_path / "tool").mkdir()
    (tmp_path / "tool" / "setup.exe").write_bytes(b"MZ")
    assert progress_core.rpgmaker_progress_dir(str(tmp_path / "tool" / "setup.exe")) is None
    assert progress_core.rpgmaker_progress_dir(str(tmp_path / "Book.epub")) is None
    assert progress_core.rpgmaker_file_of({"key": "x", "info": {"status": "completed"}}) == ""
