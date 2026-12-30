"""The Gemini 3 history checks (raw assistant messages with thought signatures) also cover Gemini 4 and Gemini ids
named by a word (owner 2026-12-19: "also fix the gemini-3 history checks for gemini 4")."""
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))


@pytest.mark.parametrize("model,expected", [
    ("gemini-3-flash", True), ("gemini-4-argon", True), ("gemini-helium", True), ("gemini-exp-1206", True),
    ("vertex/gemini-4-neon", True), ("gemini-2.5-pro", False), ("gemini-flash-latest", True), ("gpt-4o", False),
])
def test_glossary_history_keeps_thought_signatures(monkeypatch, model, expected):
    import extract_glossary_from_epub as egfe

    monkeypatch.setenv("MODEL", model)
    monkeypatch.setenv("API_TYPE", "gemini")
    raw = {"parts": [{"text": "a", "thought_signature": "sig"}]}
    history = [{"role": "user", "content": "src"},
               {"role": "assistant", "content": "a", "_raw_content_object": raw}]
    msgs = egfe.trim_context_history(history, 5)
    kept_raw = any(isinstance(m, dict) and m.get("_raw_content_object") for m in msgs)
    assert kept_raw is expected


@pytest.mark.parametrize("name,checks", [
    ("TransateKRtoEN.py", 2), ("extract_glossary_from_epub.py", 3), ("manga_translator.py", 1)])
def test_every_history_check_uses_the_shared_rule(name, checks):
    """Each 'gemini-3' history / thought-signature check also asks uses_gemini_thinking_level."""
    text = (SRC / name).read_text(encoding="utf-8")
    assert text.count("uses_gemini_thinking_level(") == checks
