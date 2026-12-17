"""Glossary extraction runs record every dedup pass in the glossary diff history (glossary_history).

The extractor's main() with stubbed requests (test_glossary_log_numbering's harness), sequential and
batch (parallel requests) mode. See tests/test_glossary_dedup_history.py for the core API.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
TESTS = Path(__file__).resolve().parent
for folder in (SRC, TESTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import glossary_history as gh  # noqa: E402
from test_glossary_log_numbering import _run_main, isolated_numbering  # noqa: E402,F401  (autouse: isolated env)


@pytest.mark.parametrize("batch", [False, True], ids=["sequential", "batch"])
def test_extraction_main_records_every_dedup_pass(monkeypatch, tmp_path, batch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({gh.SETTING: True}), encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(config))
    _run_main(monkeypatch, tmp_path, batch)
    rows = [row for index in tmp_path.rglob("index.json")
            for row in json.loads(index.read_text(encoding="utf-8")) if row.get("kind") == "dedup"]
    assert rows and {row["operation"] for row in rows} == {"dedup_extraction"}
    contexts = [row["context"] for row in rows]
    if batch:
        assert any(c.startswith("Glossary extraction – batch 1/3 dedup") and "parallel requests" in c for c in contexts)
        assert any(c.startswith("Glossary extraction – batch 3/3 dedup") for c in contexts)
    else:
        assert "Glossary extraction – chapter 26 dedup (sequential)" in contexts
        assert "Glossary extraction – chapter 28 dedup (sequential)" in contexts
