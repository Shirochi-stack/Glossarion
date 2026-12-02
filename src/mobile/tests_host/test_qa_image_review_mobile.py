"""AI image QA review on mobile (owner 2026-12-02): the QA Scanner settings carry the toggle, the redo switch and the
three editable prompts (placeholders listed as on desktop), the shared core runs inside the QA scan path, and the
Images tab shows "QA failed" with the issue. Real settings schema; no network."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

import test_mobile_settings as MS  # noqa: E402  (path setup and the store / context helpers)

needs_flet = MS.needs_flet
KEYS = ("check_ai_image_review", "ai_image_review_redo", "ai_image_review_prompt",
        "ai_image_review_picture_prompt", "ai_image_redo_prompt")
PROMPTS = ("ai_image_review_prompt", "ai_image_review_picture_prompt", "ai_image_redo_prompt")


def _full(name):
    return f"qa_scanner_settings.{name}"


@needs_flet
@pytest.mark.skipif(not MS._importable("settings_schema"), reason="settings_schema is not importable")
def test_the_qa_settings_show_the_review_toggle_and_its_three_prompts_under_more_checks(tmp_path):
    from glossarion_mobile.ui.settings.section_page import SectionPage

    schema = MS.SchemaAccess()
    store = MS._memory_store(tmp_path, {}, schema)
    screen = SectionPage(MS._match("/settings/s/qa.settings"), MS._ctx(store, schema))
    screen.get_body()
    for name in KEYS:
        assert _full(name) in screen.keys, name
    titles = {title: (start, end) for title, start, end in screen.tab_ranges}
    start, end = titles["More checks"]
    in_more = screen.keys[start:end]
    assert all(_full(name) in in_more for name in KEYS)
    # after the AI truncation detector's own settings, in the order the desktop dialog has them
    assert in_more.index(_full("ai_truncation_disable_thinking")) < in_more.index(_full("check_ai_image_review"))
    assert [in_more.index(_full(name)) for name in KEYS] == sorted(in_more.index(_full(name)) for name in KEYS)
    assert screen.tile(_full("check_ai_image_review")).value() is False
    assert screen.tile(_full("ai_image_review_redo")).value() is True
    store._saver.close()


@needs_flet
@pytest.mark.skipif(not MS._importable("settings_schema"), reason="settings_schema is not importable")
def test_each_prompt_is_a_prompt_tile_with_its_default_and_its_placeholders_listed(tmp_path):
    import prompt_defaults
    from glossarion_mobile.services.prompt_placeholders import links_for_setting
    from glossarion_mobile.ui.settings.section_page import SectionPage

    schema = MS.SchemaAccess()
    store = MS._memory_store(tmp_path, {}, schema)
    screen = SectionPage(MS._match("/settings/s/qa.settings"), MS._ctx(store, schema))
    screen.get_body()
    defaults = {"ai_image_review_prompt": prompt_defaults.DEFAULT_QA_IMAGE_REVIEW_PROMPT,
                "ai_image_review_picture_prompt": prompt_defaults.DEFAULT_QA_IMAGE_REVIEW_PICTURE_PROMPT,
                "ai_image_redo_prompt": prompt_defaults.DEFAULT_QA_IMAGE_REDO_PROMPT}
    for name in PROMPTS:
        tile = screen.tile(_full(name))
        assert tile.kind == "prompt", name
        assert tile.default() == defaults[name]                      # "Default:" / Reset show the real text
        links = links_for_setting(_full(name), store)
        assert links is not None and set(links.names) == set(prompt_defaults.PROMPT_INPUT_PLACEHOLDERS[_full(name)])
    # the AI truncation prompt's default still shows in its editor after its dialog became the shared one
    truncation = schema.effective_default(_full("ai_truncation_prompt"), allow_import=True)
    assert truncation and truncation.startswith("You are a strict translation quality analyst")
    store._saver.close()


@needs_flet
@pytest.mark.skipif(not MS._importable("settings_schema"), reason="settings_schema is not importable")
def test_a_saved_prompt_and_the_toggle_reach_the_scan_settings(tmp_path):
    import qa_image_review_core as qir
    import qa_scan_runtime

    from glossarion_mobile.job_kinds import qa as qa_job

    saved = {"qa_scanner_settings": {"check_ai_image_review": True, "ai_image_review_prompt": "mine {pictures}",
                                     "ai_image_review_redo": False}}
    schema = MS.SchemaAccess()
    store = MS._memory_store(tmp_path, saved, schema)
    settings = qa_scan_runtime.normalize_qa_scan_settings(store.get("qa_scanner_settings"))
    review = qir.review_settings(qa_job.with_mobile_qa_defaults(settings, saved))
    assert review.enabled and not review.redo and review.prompt == "mine {pictures}"
    store._saver.close()


def test_the_qa_failed_status_is_a_chip_and_a_label_of_the_images_tab_model():
    import interactive_images_progress_core as ipc

    from glossarion_mobile.ui.library import progress_model

    assert ("qa_failed", ipc.STATUS_LABELS["qa_failed"]) == ("qa_failed", "QA failed")
    assert "qa_failed" in [group for group, _text, _colour in ipc.STAT_CHIPS]
    assert ipc.STATUS_GROUPS["qa_failed"] == ("qa_failed",)
    source = Path(progress_model.__file__).read_text(encoding="utf-8")
    assert "ipc.STAT_CHIPS" in source and "ipc.STATUS_GROUPS" in source    # the tab builds its chips from these
