"""Owner 2026-12-04: "Can we implement a hugging face search engine in desktop/mobile? So in mobile it can be in the
welcome screen + on device menu", and in the model dropdown "a search on hugging face option ... Basically a
redirect to the hugging face search menu".

The phone's Search Hugging Face sheet (``ui/screens/hf_search.py`` over the shared ``hf_search_core``): search,
sort, Load more, errors with Try again, one repository's quants with sizes and this phone's RAM hint, gated
repositories, and a tapped quant handed to the existing on-device flow (the download question with its size,
download, load, use, as a preset row). Its three entry points: the Welcome page cell, Model manager › On-device
(Add from Hugging Face) and the model picker (On-device tab and the Local group). A fake Hugging Face on loopback.
"""

from __future__ import annotations

import asyncio
import importlib.util

import pytest

import local_llm_fakes as fakes
from glossarion_mobile.services.local_llm import hf, presets


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not (_has("flet") and _has("msgpack")), reason="flet/msgpack not installed")

GIB = 1024 ** 3
REPO = "tester/Tiny-GGUF"
SMALL = b"S" * 4096
BIG = b"B" * 8192
MODELS = [
    {"id": REPO, "author": "tester", "downloads": 12_345, "likes": 67, "lastModified": "2026-11-30T10:00:00.000Z"},
    {"id": "other/Other-GGUF", "author": "other", "downloads": 900, "likes": 3, "lastModified": "2026-10-01T00:00:00Z"},
    {"id": "locked/Gated-GGUF", "author": "locked", "downloads": 5, "likes": 1, "gated": "manual"},
]


@pytest.fixture()
def fake_hf(monkeypatch):
    server = fakes.FakeHF()
    server.models = list(MODELS)
    server.add(REPO, {"Tiny-Q4_K_M.gguf": SMALL, "Tiny-Q8_0.gguf": BIG, "mmproj-F16.gguf": b"p" * 100})
    server.add("locked/Gated-GGUF", {"Gated-Q4_K_M.gguf": SMALL})
    monkeypatch.setattr(hf, "HF_ENDPOINT", server.url)
    yield server
    server.close()


def _walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        for name in ("controls", "content", "title", "subtitle", "leading", "trailing"):
            child = getattr(node, name, None)
            if isinstance(child, list):
                stack.extend(reversed([c for c in child if hasattr(c, "__dict__")]))
            elif child is not None and not isinstance(child, str) and hasattr(child, "__dict__"):
                stack.append(child)


def _by_key(*roots) -> dict:
    return {str(n.key): n for root in roots for n in _walk(root) if getattr(n, "key", None) is not None}


def _texts(root) -> list:
    return [n.value for n in _walk(root) if type(n).__name__ == "Text" and isinstance(getattr(n, "value", None), str)]


class _Page:
    width, height = 360, 720

    def __init__(self):
        self.shown = []

    def show_dialog(self, dialog):
        dialog.open = True
        self.shown.append(dialog)

    def update(self, *_a):
        pass


def _service(tmp_path, prefs, memory=(8 * GIB, 6 * GIB)):
    from test_local_llm_server import make_service

    service, engine = make_service(tmp_path, stems=(), prefs=prefs, memory=lambda: memory)
    return service, engine


def _flow(tmp_path, *, confirm=True, memory=(8 * GIB, 6 * GIB)):
    from glossarion_mobile.ui.screens import local_models_panel as lmp

    prefs = fakes.FakePrefs()
    service, engine = _service(tmp_path, prefs, memory)
    used, asked = [], []

    def answer(title, body, label):
        asked.append((title, body))
        return confirm

    flow = lmp.OnDeviceFlow(service=service, prefs=prefs, use_model=used.append, confirm=answer,
                            current_model=lambda: "")
    flow.page = _Page()
    return flow, prefs, service, used, asked


async def _run(flow, start):
    """Run ``start()`` with the flow's spawned tasks collected and awaited (in order, also those they spawn)."""
    tasks: list = []
    flow.spawn_fn = lambda coro: tasks.append(asyncio.ensure_future(coro)) or tasks[-1]
    result = start()
    done = 0
    while done < len(tasks):
        await tasks[done]
        done += 1
    return result, tasks


# ---- the sheet ---------------------------------------------------------------------------------------------


def test_search_lists_results_and_load_more_appends_the_next_page(tmp_path, fake_hf):
    from glossarion_mobile.ui.screens.hf_search import HfSearchSheet

    flow, *_rest = _flow(tmp_path)

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        assert isinstance(sheet, HfSearchSheet) and flow.page.shown == [sheet.dialog]
        assert sheet.dialog.key == "hf-search-sheet"
        assert [m.repo for m in sheet.results] == [REPO, "other/Other-GGUF"] and sheet.next_url
        keys = _by_key(sheet.body)
        assert keys["hf-result-facts-0"].value == "⬇ 12k · ♥ 67 · 2026-11-30"
        assert "hf-search-more" in keys and "hf-result-gated-0" not in keys
        await _run(flow, lambda: keys["hf-search-more"].on_click(None))
        assert [m.repo for m in sheet.results][-1] == "locked/Gated-GGUF" and sheet.next_url is None
        keys = _by_key(sheet.body)
        assert "hf-search-more" not in keys and keys["hf-result-gated-2"].value == "🔒 Gated"
        # the sort options are the core's, and a sort change searches again from the first page
        assert [o.key for o in sheet.sort.options] == [key for key, _l, _a in hf.SORTS]
        sheet.sort.value = "likes"
        await _run(flow, lambda: sheet.sort.on_select(None))
        assert len(sheet.results) == 2
        query = [path for path, _range in fake_hf.requests if path.startswith("/api/models?")][-1]
        assert "sort=likes" in query and "filter=gguf" in query
        # a typed query narrows the list; nothing found says so
        sheet.field.value = "other"
        await _run(flow, lambda: sheet.field.on_submit(None))
        assert [m.repo for m in sheet.results] == ["other/Other-GGUF"]
        sheet.field.value = "nothing-like-this"
        await sheet.search()
        assert _by_key(sheet.body)["hf-search-empty"].value == "No GGUF models match “nothing-like-this”."
        flow.service.stop()

    asyncio.run(scenario())


def test_a_failed_search_says_why_and_try_again_searches_again(tmp_path, fake_hf):
    flow, *_rest = _flow(tmp_path)
    fake_hf.search_status = 429

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search(query="tiny"))
        keys = _by_key(sheet.body)
        assert "rate limiting" in keys["hf-search-error"].value and not sheet.searching
        fake_hf.search_status = None
        await _run(flow, lambda: keys["hf-search-error-retry"].on_click(None))
        assert [m.repo for m in sheet.results] == [REPO] and "hf-search-error" not in _by_key(sheet.body)
        flow.service.stop()

    asyncio.run(scenario())


def test_a_repository_lists_its_quants_with_size_and_ram_hint_and_back_returns(tmp_path, fake_hf):
    from glossarion_mobile.services.local_llm import downloads as dl

    flow, *_rest = _flow(tmp_path)

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        await _run(flow, lambda: _by_key(sheet.body)["hf-result-0"].on_click(None))
        assert sheet.repo.repo == REPO and not sheet.controls_box.visible
        keys = _by_key(sheet.body)
        assert keys["hf-repo-name"].value == REPO and "hf-repo-vision" in keys
        assert [t for t in _texts(keys["hf-quant-0"])][0] == "Q4_K_M"
        assert keys["hf-quant-facts-0"].value == f"{dl.format_bytes(len(SMALL))} · ✓ fits this phone"
        assert _texts(keys["hf-quant-1"])[0] == "Q8_0" and keys["hf-quant-0"].on_click is not None
        # the result row now carries the size range too, in the quant rows' own units (decimal MB/GB)
        assert sheet._facts(sheet.repo).endswith(hf.size_range(sheet.listing().files, dl.format_bytes))
        assert sheet._facts(sheet.repo).split(" · ")[-1].startswith(dl.format_bytes(len(SMALL)))
        keys["hf-repo-back"].on_click(None)
        assert sheet.repo is None and sheet.controls_box.visible and "hf-result-0" in _by_key(sheet.body)
        requests = len(fake_hf.requests)
        sheet.open_repo(sheet.results[0])  # listed once: no new request
        assert len(fake_hf.requests) == requests and "hf-quant-0" in _by_key(sheet.body)
        flow.service.stop()

    asyncio.run(scenario())


def test_too_big_and_gated_quants_cannot_be_tapped(tmp_path, fake_hf):
    flow, *_rest = _flow(tmp_path, memory=(4000, 4000))  # a phone with almost no RAM

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        await _run(flow, lambda: sheet.open_repo(sheet.results[0]))
        keys = _by_key(sheet.body)
        assert keys["hf-quant-facts-0"].value.endswith("✕ too big for this phone")
        assert keys["hf-quant-0"].on_click is None
        gated = hf.HfModel(repo="locked/Gated-GGUF", gated=True)
        await _run(flow, lambda: sheet.open_repo(gated))
        keys = _by_key(sheet.body)
        assert "hf-repo-gated" in keys
        assert keys["hf-quant-blocked-0"].value.startswith("Gated") and keys["hf-quant-0"].on_click is None
        flow.service.stop()

    asyncio.run(scenario())


def test_a_tapped_quant_asks_with_its_size_downloads_loads_and_uses_it_as_a_preset(tmp_path, fake_hf):
    from glossarion_mobile.services.local_llm import downloads as dl

    flow, prefs, service, used, asked = _flow(tmp_path)
    picked = []

    async def scenario():
        flow.custom_used = picked.append
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        await _run(flow, lambda: sheet.open_repo(sheet.results[0]))
        await _run(flow, lambda: _by_key(sheet.body)["hf-quant-0"].on_click(None))
        assert sheet.closed and not sheet.dialog.open
        service.stop()

    asyncio.run(scenario())
    title, body = asked[0]
    assert title == "Download Tiny-GGUF · Q4_K_M?"
    assert f"Download {dl.format_bytes(len(SMALL))} from Hugging Face?" in body and "Tiny-Q4_K_M.gguf" in body
    stem = service.registry.find(REPO, "Tiny-Q4_K_M.gguf")
    assert stem and used == [f"local/{stem}"] and picked == [f"local/{stem}"]
    row = presets.load_presets(prefs)[-1]
    assert row["repo"] == REPO and row["file"] == "Tiny-Q4_K_M.gguf" and row["note"] == REPO
    assert row["mmproj"] == "mmproj-F16.gguf"  # image support downloads when an image first needs it


def test_declining_the_download_question_leaves_no_preset(tmp_path, fake_hf):
    flow, prefs, service, used, asked = _flow(tmp_path, confirm=False)
    before = presets.load_presets(prefs)

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        await _run(flow, lambda: sheet.open_repo(sheet.results[0]))
        await _run(flow, lambda: _by_key(sheet.body)["hf-quant-1"].on_click(None))
        service.stop()

    asyncio.run(scenario())
    assert asked and used == [] and presets.load_presets(prefs) == before
    assert service.registry.find(REPO, "Tiny-Q8_0.gguf") is None


def test_closing_the_sheet_drops_a_late_answer(tmp_path, fake_hf):
    flow, *_rest = _flow(tmp_path)

    async def scenario():
        flow.spawn_fn = lambda coro: coro.close()  # nothing runs on its own
        sheet = flow.open_hf_search()
        search = asyncio.ensure_future(sheet.search())
        await asyncio.sleep(0)
        sheet.close()
        await search
        assert sheet.results == [] and sheet._cancel.is_set() and not sheet.dialog.open
        flow.service.stop()

    asyncio.run(scenario())


# ---- the entry points --------------------------------------------------------------------------------------


def test_model_manager_button_opens_the_search_with_typed_words_only(tmp_path, fake_hf):
    from glossarion_mobile.ui.screens import local_models_panel as lmp

    prefs = fakes.FakePrefs()
    service, _engine = _service(tmp_path, prefs)
    page = _Page()
    panel = lmp.LocalModelsPanel(service=service, prefs=prefs, page=page)
    panel.build()
    opened = []
    panel.spawn_fn = lambda coro: opened.append(coro) or coro.close()
    button = _by_key(panel.control)["local-hf-search"]
    assert button.content == "Search Hugging Face…"
    panel.hf_field.value = "gemma 4b"
    button.on_click(None)
    assert panel.last_dialog.field.value == "gemma 4b" and page.shown == [panel.last_dialog.dialog]
    panel.hf_field.value = "unsloth/Qwen3.5-2B-GGUF"  # a repository still goes through Download
    button.on_click(None)
    assert panel.last_dialog.field.value == "" and len(opened) == 2
    # the pasted-id field and its Download stay
    assert "local-download-field" in _by_key(panel.control) and "local-download-button" in _by_key(panel.control)
    service.stop()


def test_model_picker_rows_redirect_to_the_search(tmp_path, fake_hf):
    import flet as ft

    from glossarion_mobile.ui.sheets import model_sheet as ms

    prefs = fakes.FakePrefs()
    service, _engine = _service(tmp_path, prefs)
    env = ms.SheetEnv(prefs=prefs, local_engine=service, open_local_models=lambda: None)
    sheet = ms.ModelSheet(current_model="gpt-6", models=["gpt-6", "local/fake"], env=env, tab="ondevice")
    flow = sheet.ondevice_flow()
    page = _Page()
    flow.page = page
    flow.spawn_fn = lambda coro: coro.close()
    keys = _by_key(*sheet.ondevice_list.controls)
    row = keys["ondevice-hf-search"]
    assert row.title.value == ms.HF_SEARCH_LABEL == "Search Hugging Face…"
    assert row.leading.icon == ft.Icons.SEARCH and "🔍" not in row.title.value  # one search glass, not two
    row.on_click(None)
    from glossarion_mobile.ui.screens.hf_search import HfSearchSheet

    assert isinstance(flow.last_dialog, HfSearchSheet) and page.shown == [flow.last_dialog.dialog]
    # the Local group of the Model tab: under "Get on-device models…"
    rows = sheet.local_get_rows()
    assert [r.key for r in rows] == ["model-get-local", "model-hf-search"]
    rows[1].on_click(None)
    assert len(page.shown) == 2
    # without the on-device engine the Local group keeps only its old row
    plain = ms.ModelSheet(current_model="gpt-6", env=ms.SheetEnv(open_local_models=lambda: None))
    assert [r.key for r in plain.local_get_rows()] == ["model-get-local"]
    service.stop()


def test_welcome_cell_opens_the_search_and_a_pick_counts_like_a_sign_in(tmp_path, fake_hf):
    from test_welcome_drawer_compact import _engine_kwargs, by_key, screen

    kwargs, service, _engine = _engine_kwargs(tmp_path)
    s = screen(**kwargs)
    rows = by_key(s.page_area.content)
    cell = rows["welcome-ondevice-hf-search"]
    # on the "Run on this phone" heading's own line (no "Run on" row here): page 1 keeps its height and its cells
    assert _texts(cell) == ["🔍 Hugging Face"] and cell.tooltip.startswith("Search Hugging Face")
    assert cell in rows["welcome-ondevice-heading"].controls
    assert cell.height == 48 and "welcome-run-mode-box" not in rows  # a full tap target
    assert len(rows["welcome-ondevice"].controls) == len(presets.load_presets(kwargs["prefs"])) + \
        len(presets.CUSTOM_FAMILIES)
    flow = s.ondevice_flow()
    flow.page = _Page()
    flow.confirm_fn = lambda *_a: True

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: cell.on_click(None))
        assert flow.last_dialog is sheet and flow.page.shown == [sheet.dialog]
        await _run(flow, lambda: sheet.open_repo(sheet.results[0]))
        await _run(flow, lambda: _by_key(sheet.body)["hf-quant-0"].on_click(None))
        service.stop()

    asyncio.run(scenario())
    assert s.flow.signed_in is True and "runs on this phone" in s.model_notes["local"]
    rows = by_key(s.page_area.content)
    assert s.ondevice_key(presets.load_presets(kwargs["prefs"])[-1]) in rows  # its own cell, like any preset


def test_welcome_link_shares_the_run_on_row_when_it_shows(tmp_path):
    # with "Run on" (an OpenCL phone) the 48 dp link sits beside that dropdown, not on a taller heading line
    from test_welcome_drawer_compact import _engine_kwargs, by_key, screen

    kwargs, service, _engine = _engine_kwargs(tmp_path)
    service.gpu_backend = "OpenCL"
    s = screen(**kwargs)
    rows = by_key(s.page_area.content)
    cell = rows["welcome-ondevice-hf-search"]
    assert cell.height == 48 and "welcome-ondevice-heading" not in rows
    run_row = rows["welcome-run-mode-box"].content
    assert run_row.controls[-1] is cell and run_row.controls[0].content is s.ondevice_flow().run_mode
    assert "Run on this phone (no account needed)" in _texts(rows["welcome-ondevice-box"])
    service.stop()


def test_welcome_without_the_engine_keeps_the_plain_heading():
    from test_welcome_drawer_compact import by_key, screen

    rows = by_key(screen().page_area.content)
    assert "welcome-ondevice-hf-search" not in rows and "welcome-ondevice-heading" not in rows


@pytest.mark.parametrize("name,core,phone", [
    ("Qwen3.5-2B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL", "Q4_K_XL"), ("x-TQ1_0.gguf", "TQ1_0", "TQ1_0"),
    ("gpt-oss-20b-MXFP4.gguf", "MXFP4", "MXFP4"), ("Qwen3.5-2B-Q4_K_M.gguf", "Q4_K_M", "Q4_K_M"),
    ("LFM2-350M-F16.gguf", "F16", "F16"), ("sub/odd-name.gguf", "", ""),
])
def test_one_quant_parser_for_the_desktop_search_and_the_phone(name, core, phone):
    # presets.file_quant reads the shared hf.quant_label (only Unsloth's "UD-" mark is left out on the phone)
    assert hf.quant_label(name) == core and presets.file_quant(name) == phone


def test_a_full_presets_list_still_downloads_and_uses_the_pick_without_a_preset(tmp_path, fake_hf):
    flow, prefs, service, used, asked = _flow(tmp_path)
    rows = presets.load_presets(prefs)
    rows += [dict(rows[0], name=f"Filler {n}", file=f"filler-{n}.gguf") for n in range(presets.MAX_PRESETS - len(rows))]
    presets.save_presets(prefs, rows)
    full = presets.load_presets(prefs)
    assert len(full) == presets.MAX_PRESETS
    said, picked = [], []
    flow.notify = said.append

    async def scenario():
        flow.custom_used = picked.append
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        await _run(flow, lambda: sheet.open_repo(sheet.results[0]))
        await _run(flow, lambda: _by_key(sheet.body)["hf-quant-0"].on_click(None))
        service.stop()

    asyncio.run(scenario())
    stem = service.registry.find(REPO, "Tiny-Q4_K_M.gguf")
    assert asked and stem and used == [f"local/{stem}"] and picked == [f"local/{stem}"]
    assert presets.load_presets(prefs) == full  # nothing added, nothing refused
    assert any("not saved as one" in s for s in said) and not any("Keep it to" in s for s in said)


def test_the_sheet_keeps_its_width_and_its_buttons_their_own(tmp_path, fake_hf):
    """A repository showing a line or two shrank the (loosely constrained) sheet to the text on the emulator: the
    body stretches to the sheet's width; its buttons sit in Rows so they are not stretched with it."""
    import flet as ft

    flow, *_rest = _flow(tmp_path)

    async def scenario():
        sheet, _tasks = await _run(flow, lambda: flow.open_hf_search())
        assert sheet.body.horizontal_alignment == ft.CrossAxisAlignment.STRETCH
        assert any(isinstance(c, ft.Row) and c.controls[0].key == "hf-search-more" for c in sheet.body.controls)
        await _run(flow, lambda: _by_key(sheet.body)["hf-result-0"].on_click(None))
        back_row = sheet.body.controls[0]
        assert isinstance(back_row, ft.Row) and back_row.controls[0].key == "hf-repo-back"
        flow.service.stop()

    asyncio.run(scenario())
