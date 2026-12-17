"""The Minimal glossary pass records its dedup passes and its file version in the book glossary's diff history.

The real GlossaryManager.save_glossary with a fake API (test_relations_extraction's harness). See
tests/test_glossary_dedup_history.py for the core API.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
TESTS = Path(__file__).resolve().parent
for folder in (SRC, TESTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import glossary_history as gh  # noqa: E402
from test_relations_extraction import _env, _run_minimal_pass, eg, gm  # noqa: E402,F401  (fixtures)


def test_minimal_pass_records_its_dedups_and_its_file_version_in_the_book_glossary(
        eg, gm, _env, tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({gh.SETTING: True}), encoding="utf-8")
    _env.setenv("CONFIG_PATH", str(config))
    _sent, merged, glossary_dir, output = _run_minimal_pass(eg, gm, _env, tmp_path, monkeypatch, "0")
    assert merged
    rows = gh.versions(str(output.with_suffix(".csv")))
    dedups = [r for r in rows if gh.is_dedup(r)]
    assert dedups and {r["operation"] for r in dedups} == {"dedup_minimal"}
    contexts = [r["context"] for r in dedups]
    # the Minimal extractor's own dedup (run in minimal_pass/, recorded for the book's glossary)
    assert any(c.startswith("Minimal glossary pass – dedup") for c in contexts), contexts
    # and the merge into the book's glossary
    assert any(c.startswith("Minimal glossary pass – merge dedup (") and "into 0 existing" in c
               for c in contexts), contexts
    assert [r["operation"] for r in rows if not gh.is_dedup(r)][:1] == ["minimal_pass"]
    assert not (glossary_dir / "minimal_pass" / "Backups").exists()
