"""Glossaries PySide6 used to lose: JSON with compression on, names with a colon, Async Batch with
anything but JSON, and an edited or distant glossary extension."""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import glossary_compressor  # noqa: E402
import glossary_document  # noqa: E402
import glossary_usage  # noqa: E402

HEADER = "Glossary Columns: raw_name, translated_name, gender, description\n\n"
SOURCE = "민호는 랭크:D 의 게이트를 보았다."
ROWS = [
    {"type": "character", "raw_name": "민호", "translated_name": "Minho", "gender": "Male"},
    {"type": "terms", "raw_name": "게이트", "translated_name": "Gate"},
    {"type": "terms", "raw_name": "마왕", "translated_name": "Demon King"},
]


@pytest.fixture
def prompt(monkeypatch):
    for name in ("ADD_ADDITIONAL_GLOSSARY", "ADDITIONAL_GLOSSARY_PATH", "ENABLE_UNIFIED_GLOSSARY",
                 "COMPRESS_GLOSSARY_PROMPT", "GLOSSARY_ENABLE_RELATIONS_TRACKER", "TRANSLATION_CANCELLED",
                 "CURRENT_CHAPTER_NUM", "CURRENT_CHAPTER_FILE", "GLOSSARY_SKIP_GENDER_TRACKING"):
        monkeypatch.delenv(name, raising=False)
    import TransateKRtoEN as tk

    def build(glossary, compress=True, extension=None, source=SOURCE):
        settings = {
            "APPEND_GLOSSARY": "1", "COMPRESS_GLOSSARY_PROMPT": "1" if compress else "0",
            "ENABLE_UNIFIED_GLOSSARY": "0", "ADD_ADDITIONAL_GLOSSARY": "1" if extension else "0",
            "ADDITIONAL_GLOSSARY_PATH": str(extension or ""), "GLOSSARY_MATCH_ENGINE": "new",
            "APPEND_GLOSSARY_PROMPT": "GLOSSARY:", "MODEL": "gpt-4o-mini",
        }
        return tk.build_system_prompt("SYSTEM", str(glossary), source_text=source, settings=settings)

    return build


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return path


SHAPES = {
    "list": ROWS,
    "object": {row["raw_name"]: row["translated_name"] for row in ROWS},
    "entries": {"entries": {row["raw_name"]: row for row in ROWS}},
    "entries list": {"entries": ROWS},
    "glossary list": {"glossary": ROWS},
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("compress", [True, False])
def test_json_glossary_is_sent(prompt, tmp_path, shape, compress):
    text = prompt(write(tmp_path / "glossary.json", SHAPES[shape]), compress)
    assert "Minho" in text and "Gate" in text
    assert ("Demon King" in text) is not compress


def test_json_glossary_without_a_match_sends_nothing(prompt, tmp_path):
    for shape in SHAPES.values():
        assert prompt(write(tmp_path / "glossary.json", shape), source="아무것도 없다.") == "SYSTEM"


@pytest.mark.parametrize("compress", [True, False])
@pytest.mark.parametrize("shape", SHAPES)
def test_json_extension_adds_only_new_names(prompt, tmp_path, shape, compress):
    book = write(tmp_path / "Book/glossary.csv", HEADER + "=== CHARACTERS ===\n* 민호 = Mino [Male]\n")
    text = prompt(book, compress, write(tmp_path / "mine/more.json", SHAPES[shape]))
    assert "민호 = Mino" in text and "Gate" in text
    assert "Minho" not in text


def test_json_book_names_are_not_repeated_by_the_extension(prompt, tmp_path):
    more = write(tmp_path / "mine/more.csv", HEADER + "=== CHARACTERS ===\n* 민호 = Other\n* 랭크:D = Rank D\n")
    for shape in SHAPES.values():
        text = prompt(write(tmp_path / "Book/glossary.json", shape), extension=more)
        assert "Minho" in text and "Rank D" in text and "Other" not in text


def test_a_short_name_inside_a_longer_json_one_is_left_out():
    pieces = [json.dumps({"利奥": "Leo", "城": "Castle"}, ensure_ascii=False), HEADER + "* 埃利奥特 = Elliot\n"]
    texts = glossary_compressor.drop_covered_names(pieces, "埃利奥特到了城。", settings={"GLOSSARY_MATCH_ENGINE": "new"})
    assert json.loads(texts[0]) == {"城": "Castle"} and texts[1] == pieces[1]


def test_an_edited_extension_is_read_again(prompt, tmp_path):
    book = write(tmp_path / "Book/glossary.csv", HEADER + "=== CHARACTERS ===\n* 민호 = Minho\n")
    write(tmp_path / "Book/glossary_extension.csv", HEADER + "=== TERMS ===\n* 게이트 = Old Gate\n")
    source = write(tmp_path / "mine/more.csv", HEADER + "=== TERMS ===\n* 게이트 = New Gate\n")
    assert "New Gate" in prompt(book, extension=source) and "Old Gate" not in prompt(book, extension=source)
    source.unlink()  # the copy is what is left of it
    assert "Old Gate" in prompt(book, extension=source)


def test_the_book_gender_tracker_applies_to_a_distant_extension(prompt, tmp_path):
    book = write(tmp_path / "Book/glossary.csv", HEADER + "=== TERMS ===\n* 게이트 = Gate\n")
    source = write(tmp_path / "mine/more.csv", HEADER + "=== CHARACTERS ===\n* 민호 = Minho [Male]\n")
    seen = []
    real = glossary_compressor._load_gender_tracker
    glossary_compressor._load_gender_tracker = lambda path: seen.append(os.path.dirname(str(path))) or real(path)
    try:
        assert "Minho" in prompt(book, extension=source)
    finally:
        glossary_compressor._load_gender_tracker = real
    assert set(seen) == {str(tmp_path / "Book")}


@pytest.mark.parametrize("line,expected", [
    ("랭크:D = Rank D", ("랭크:D = Rank D", "")),
    ("랭크:D = Rank:D", ("랭크:D = Rank:D", "")),
    ("랭크:D = Rank:D [Male]: a note", ("랭크:D = Rank:D [Male]", "a note")),
    ("게이트 = Gate: note = x", ("게이트 = Gate", "note = x")),
    ("게이트 = Gate:note", ("게이트 = Gate", "note")),
    ("Gate (게이트): note = x", ("Gate (게이트)", "note = x")),
    ("Gate (게이트) [Male]: note = x", ("Gate (게이트) [Male]", "note = x")),
    ("민호 = Minho (tone: calm): a knight", ("민호 = Minho (tone: calm)", "a knight")),
    ("Gate", ("Gate", "")),
])
def test_where_the_description_starts(line, expected):
    assert glossary_usage.split_head_desc(line) == expected


def test_every_reader_keeps_a_name_with_a_colon(tmp_path):
    from extract_glossary_from_epub import _parse_token_efficient_glossary

    text = HEADER + "=== TERMS ===\n* 랭크:D = Rank D: the lowest\n* 랭크:S = Rank:S\n"
    path = write(tmp_path / "glossary.csv", text)
    want = [("랭크:D", "Rank D"), ("랭크:S", "Rank:S")]
    names = lambda rows: [(row["raw_name"], row["translated_name"]) for row in rows]  # noqa: E731
    assert names(glossary_usage.parse_glossary_file(str(path))) == want
    assert names(_parse_token_efficient_glossary(text)) == want
    assert names(glossary_document.parse_token_glossary(text.splitlines())[0]) == want
    lines = [line for line in text.splitlines() if line.startswith("* ")]
    assert [glossary_compressor._token_entry_identity(line)[:2] for line in lines] == want


GLOSSARY_FILES = {
    "glossary.csv": HEADER + "=== CHARACTERS ===\n* 민호 = Minho\n* 마왕 = Demon King\n",
    "glossary.md": HEADER + "=== CHARACTERS ===\n* 민호 = Minho\n* 마왕 = Demon King\n",
    "glossary.txt": HEADER + "=== CHARACTERS ===\n* 민호 = Minho\n* 마왕 = Demon King\n",
    "glossary.json": ROWS,
}


@pytest.mark.parametrize("name", GLOSSARY_FILES)
@pytest.mark.parametrize("compress", ["1", "0"])
def test_async_batch_sends_any_glossary(tmp_path, name, compress):
    from async_batch_core import AsyncBatchJobMixin

    env = {"MANUAL_GLOSSARY": str(write(tmp_path / name, GLOSSARY_FILES[name])), "APPEND_GLOSSARY": "1",
           "SYSTEM_PROMPT": "SYSTEM", "COMPRESS_GLOSSARY_PROMPT": compress, "MODEL": "gpt-4o-mini",
           "DISABLE_GLOSSARY_TRANSLATION": "1"}  # automatic glossary generation off
    system = object.__new__(AsyncBatchJobMixin)._prepare_chapter_messages(SOURCE, env)[0]["content"]
    assert "Minho" in system
    assert ("Demon King" in system) is (compress == "0")
