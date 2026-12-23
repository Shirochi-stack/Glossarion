"""``koboldpull/`` (local voices and image generation on KoboldCpp) in the Flet app, phone and Flet Mini alike.

* Search Hugging Face: voice / image repositories list their files with "Use with KoboldCpp" (the desktop dialog's
  button), making ``koboldpull/hf.co/<repo>/<file>``: a voice joins the Audio / TTS key pool, an image model becomes
  the model; gated repositories cannot be used.
* ``koboldpull/`` is a route like ``ollamapull/``: the model catalog's Local chip, the PC address (Settings › Local AI
  sets ``KOBOLDPULL_BASE_URL`` like the Ollama address sets ``OLLAMAPULL_BASE_URL``).
* The download question: ``services.kobold_confirm`` asks Yes / No on the UI loop while the worker waits.
* Read-aloud: auto-continue on by default, a ``koboldpull/`` pool voice read through ``koboldpull.speech``, a clip
  with no letters spoken with its neighbour (same language), the next chapter's first clips generated ahead, a
  re-render of the same text keeps reading, and the GPU speech engine offer (local voice) with its size.

Nothing touches the network or starts a program: HTTP, KoboldCpp and the GPU download are fakes.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic \\
        tests_host/test_koboldpull_flet_mobile.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent / "app"
SRC_DIR = HERE.parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")

import tts_core  # noqa: E402

VOICE_REPO = "tester/Kokoro-GGUF"
IMAGE_REPO = "tester/SDXL-GGUF"


def _walk(root):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        for name in ("controls", "content", "title", "actions"):
            child = getattr(node, name, None)
            if isinstance(child, list):
                stack.extend(reversed([c for c in child if hasattr(c, "__dict__")]))
            elif child is not None and not isinstance(child, str) and hasattr(child, "__dict__"):
                stack.append(child)


def _by_key(root) -> dict:
    return {str(n.key): n for n in _walk(root) if getattr(n, "key", None) is not None}


class _Page:
    def __init__(self):
        self.shown = []

    def show_dialog(self, dialog):
        dialog.open = True
        self.shown.append(dialog)

    def update(self, *_a):
        pass


class _Flow:
    def __init__(self):
        self.said, self.used = [], []
        self.use_model = self.used.append

    def say(self, message):
        self.said.append(message)

    def spawn(self, coro):
        coro.close()


def _sheet(pipeline_tag, *, gated=False, files=None):
    from glossarion_mobile.services.local_llm import hf
    from glossarion_mobile.ui.screens.hf_search import HfSearchSheet

    flow = _Flow()
    added = []
    picked = []
    sheet = HfSearchSheet(flow, on_used=picked.append, add_voice=lambda model: added.append(model) or True)
    repo = VOICE_REPO if pipeline_tag == "text-to-speech" else IMAGE_REPO
    model = hf.HfModel(repo, author="tester", pipeline_tag=pipeline_tag, gated=gated)
    sheet.repo = model
    sheet.listings[repo] = hf.RepoFiles("abc", tuple(files or (hf.HfFile("big-Q8_0.gguf", 900_000_000),
                                                             hf.HfFile("small-Q4_K_M.gguf", 300_000_000))), ())
    if hf.koboldcpp_runs(pipeline_tag):
        sheet.render(push=False)
    return sheet, flow, added, picked


# ---- Search Hugging Face ------------------------------------------------------------------------------------


def test_a_voice_repository_offers_use_with_koboldcpp_and_joins_the_tts_pool():
    from glossarion_mobile.ui.screens import hf_search

    sheet, flow, added, picked = _sheet("text-to-speech")
    keys = _by_key(sheet.body)
    assert "hf-quant-0" not in keys                                   # not the on-device quant rows
    assert keys["hf-kobold-use-0"].content == hf_search.KOBOLD_USE == "Use with KoboldCpp"
    assert hf_search.KOBOLD_NOTE in keys["hf-kobold-note"].value
    assert keys["hf-kobold-size-0"].value == "300 MB"                 # smallest first
    keys["hf-kobold-use-0"].on_click(None)
    model = f"koboldpull/hf.co/{VOICE_REPO}/small-Q4_K_M.gguf"
    assert added == [model] and flow.used == [] and picked == []
    assert "Audio / TTS key pool" in flow.said[-1] and sheet.closed


def test_an_image_repository_sets_the_model_like_the_desktop_dialog():
    sheet, flow, added, picked = _sheet("text-to-image")
    _by_key(sheet.body)["hf-kobold-use-1"].on_click(None)
    model = f"koboldpull/hf.co/{IMAGE_REPO}/big-Q8_0.gguf"
    assert flow.used == [model] and picked == [model] and added == []
    assert flow.said[-1] == f"Model set to {model} (KoboldCpp downloads it on first use)"


def test_a_gated_voice_repository_cannot_be_used_and_says_why():
    from glossarion_mobile.ui.screens import hf_search

    sheet, flow, added, picked = _sheet("text-to-speech", gated=True)
    keys = _by_key(sheet.body)
    assert keys["hf-kobold-use-0"].disabled and keys["hf-kobold-note"].value == hf_search.KOBOLD_GATED_TEXT
    assert sheet.use_kobold(sheet.kobold_files()[0]) is None and not added


def test_a_text_model_keeps_the_on_device_quant_rows():
    sheet, *_ = _sheet("text-generation")
    assert not sheet.kobold()


def test_the_voice_goes_first_in_the_tts_pool_through_the_config_store(monkeypatch):
    from glossarion_mobile.ui.screens import hf_search
    from glossarion_mobile.ui.sheets import model_sheet

    class Store(dict):
        def set(self, key, value):
            self[key] = value

    store = Store(tts_keys=[{"api_key": "k", "model": "inworld-tts-2", "enabled": True}], use_tts_keys=False)
    monkeypatch.setattr(model_sheet, "_SHEET_ENV", model_sheet.SheetEnv(store=store))
    model = "koboldpull/hf.co/a/b/voice.gguf"
    assert hf_search._add_tts_voice(model)
    assert store["use_tts_keys"] is True and store["tts_keys"][0]["model"] == model
    assert store["tts_keys"][0]["api_key"] == "" and store["tts_keys"][1]["model"] == "inworld-tts-2"


# ---- the route ------------------------------------------------------------------------------------------------


def test_koboldpull_is_a_local_route_with_a_pc_address(monkeypatch):
    from glossarion_mobile.services import model_catalog as mc
    from glossarion_mobile.state import remote_routes

    assert mc.chip_of("koboldpull") == "local" and mc.provider_label("koboldpull") == "Managed KoboldCpp"
    assert mc.excluded_route("koboldpull/hf.co/a/b/c.gguf") is None
    prefs = {}

    class Prefs:
        def get(self, key, default=None):
            return prefs.get(key, default)

        def set(self, key, value):
            prefs[key] = value

    monkeypatch.delenv("KOBOLDPULL_BASE_URL", raising=False)
    assert remote_routes.apply_url(Prefs(), "koboldpull", "192.168.1.10:5001", save=True) == "http://192.168.1.10:5001"
    assert os.environ["KOBOLDPULL_BASE_URL"] == "http://192.168.1.10:5001" and prefs["koboldpull_base_url"]
    remote_routes.apply_url(Prefs(), "koboldpull", "", save=True)
    assert "KOBOLDPULL_BASE_URL" not in os.environ


def test_local_ai_has_the_koboldcpp_address_next_to_the_ollama_one(monkeypatch):
    from glossarion_mobile.ui.screens.local_ai import LocalAiScreen

    class Store(dict):
        def set(self, key, value):
            self[key] = value

    prefs = {}

    class Prefs:
        def get(self, key, default=None):
            return prefs.get(key, default)

        def set(self, key, value):
            prefs[key] = value

    screen = LocalAiScreen(None, store=Store(), prefs=Prefs())
    body = screen.build_body()
    keys = [getattr(c, "key", None) for c in body.controls]
    assert keys.index("lan-koboldpull") == keys.index("lan-ollamapull") + 1

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"result": "KoboldCpp", "version": "1.126.2"}

    asked = []
    import requests

    monkeypatch.setattr(requests, "get", lambda url, timeout=0: asked.append(url) or Response())
    monkeypatch.delenv("KOBOLDPULL_BASE_URL", raising=False)
    screen.koboldpull_field.value = "192.168.1.10:5001"
    assert asyncio.run(screen.test_koboldpull())
    assert asked == ["http://192.168.1.10:5001/api/extra/version"]
    assert os.environ["KOBOLDPULL_BASE_URL"] == "http://192.168.1.10:5001"
    assert "KoboldCpp 1.126.2" in screen.koboldpull_status.value
    monkeypatch.delenv("KOBOLDPULL_BASE_URL", raising=False)


# ---- the download question --------------------------------------------------------------------------------------


def test_a_worker_thread_waits_for_the_yes_no_answer_on_the_ui_loop():
    from glossarion_mobile.services.kobold_confirm import KoboldConfirm

    async def scenario():
        page = _Page()
        loop = asyncio.get_running_loop()
        confirm = KoboldConfirm(page=lambda: page, loop=lambda: loop, timeout=5)
        answers = []
        worker = threading.Thread(target=lambda: answers.append(confirm("KoboldCpp download", "Voice needs 1.2 GB")))
        worker.start()
        while not page.shown:
            await asyncio.sleep(0.01)
        dialog = confirm.last_dialog
        assert dialog.dialog.key == "koboldpull-confirm" and "1.2 GB" in dialog.body
        assert (dialog.confirm_button.content, dialog.cancel_button.content) == ("Yes", "No")
        await dialog._on_confirm()
        await asyncio.to_thread(worker.join, 5)
        assert answers == [True]
        # a No, then asked on the loop itself (it would wait for itself): declined, nothing shown
        worker = threading.Thread(target=lambda: answers.append(confirm("t", "x")))
        worker.start()
        while len(page.shown) < 2:
            await asyncio.sleep(0.01)
        confirm.last_dialog._on_cancel()
        await asyncio.to_thread(worker.join, 5)
        assert answers == [True, False]
        assert confirm("t", "x") is False and len(page.shown) == 2

    asyncio.run(scenario())


def test_the_gpu_question_and_dont_ask_again():
    from glossarion_mobile.services.kobold_confirm import GpuQuestion

    class Store:
        def __init__(self):
            self.values = {}

        def set_many(self, values):
            self.values.update(values)

    async def scenario():
        page, store = _Page(), Store()
        loop = asyncio.get_running_loop()
        question = GpuQuestion(page=lambda: page, loop=lambda: loop, timeout=5, store=store)
        answers = []

        async def ask(press):
            shown = len(page.shown)
            worker = threading.Thread(target=lambda: answers.append(question("GeForce RTX 5090", 692_000_000)))
            worker.start()
            while len(page.shown) == shown:
                await asyncio.sleep(0.01)
            press()
            await asyncio.to_thread(worker.join, 5)

        await ask(lambda: question.choices["gpu"].on_click())
        assert question.choices["gpu"].content == "Use GPU (download about 692 MB)" and store.values == {}

        def remember_api():
            question.remember.value = True
            question.choices["api"].on_click()

        await ask(remember_api)
        assert store.values == {"video_transcribe_backend": "api"}
        await ask(lambda: question.last_dialog.actions[0].on_click())
        assert answers == ["gpu", "api", ""]
        assert question("GeForce", 1) == ""  # on the loop itself nobody can be asked

    asyncio.run(scenario())


def test_whisper_gets_the_memory_of_the_translation_model(monkeypatch):
    import whisper_on_device
    from glossarion_mobile.services import kobold_confirm
    from glossarion_mobile.services.local_llm import service

    freed = []
    monkeypatch.setattr(whisper_on_device, "_make_room", [None])
    kobold_confirm.install(lambda: None, lambda: None)
    monkeypatch.setattr(service, "default_service", lambda: None)
    whisper_on_device._make_room[0]()   # no engine: nothing to free
    monkeypatch.setattr(service, "default_service", lambda: type("Engine", (), {"unload": lambda self: freed.append(1)})())
    whisper_on_device._make_room[0]()
    assert freed == [1]


def test_koboldpull_asks_through_the_registered_question(monkeypatch, tmp_path):
    import koboldpull
    from glossarion_mobile.services import kobold_confirm

    seen = []
    confirm = kobold_confirm.install(page=lambda: None, loop=lambda: None)
    try:
        assert koboldpull._confirm[0] is confirm
        koboldpull.set_confirm(lambda title, text: seen.append((title, text)) or False)
        item = {"label": "tester/Kokoro-GGUF/k.gguf", "size": 350_000_000, "source": "Hugging Face",
                "target": str(tmp_path / f"k{time.time()}.gguf")}
        with pytest.raises(koboldpull.KoboldPullCancelled):
            koboldpull._ask([item], "Voice model tester/Kokoro-GGUF/k.gguf")
        assert "350 MB" in seen[0][1] and "tester/Kokoro-GGUF/k.gguf" in seen[0][1]
    finally:
        koboldpull.set_confirm(None)
        koboldpull.set_gpu_question(None)


# ---- read-aloud -------------------------------------------------------------------------------------------------


class FakePlayer:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.played = []
        self.events = []

    def play(self, path, rate):
        self.played.append(path)

    def pause(self):
        self.events.append("pause")

    def resume(self):
        self.events.append("resume")

    def stop(self):
        self.events.append("stop")


def _tts(tmp_path, html, *, config=None, calls=None, setup=None, next_html="", **extra):
    from glossarion_mobile.ui.reader.tts_view import ReaderTts

    store = dict({"tts_model": "m"}, **(config or {}))  # a voice is set: no "choose a voice" popup
    state = {"html": html, "next": 0, "marks": [], "dialogs": [], "next_html": next_html}
    calls = calls if calls is not None else []

    def synth(text, out_path):
        calls.append(text)
        Path(out_path).write_bytes(b"RIFF" + text.encode("utf-8"))

    def factory(config, output_dir):
        return synth, dict({"ok": True, "voice": "", "model": "m"}, **(setup or {}))

    async def run_io(fn, *args):
        return fn(*args)

    tts = ReaderTts(
        chapter_html=lambda: state["html"], resolve_audio=lambda src: "", mark=state["marks"].append,
        clear_mark=lambda: None, post=lambda fn, *a: fn(*a), spawn=asyncio.ensure_future, run_io=run_io,
        config_get=lambda k, d=None: store.get(k, d), config_set=store.__setitem__, config_snapshot=lambda: dict(store),
        open_keys=lambda: None, next_chapter=lambda: state.__setitem__("next", state["next"] + 1),
        update=lambda *c: None, cache_dir=str(tmp_path), player_factory=FakePlayer, synth_factory=factory,
        present_dialog=state["dialogs"].append, dismiss_dialog=lambda d: None,
        next_chapter_html=lambda: state["next_html"], **extra)
    return tts, state, store, calls


async def _until(predicate, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return False


def test_auto_continue_is_on_by_default(tmp_path):
    tts, *_ = _tts(tmp_path, "<p>Text.</p>")
    assert tts.auto_continue and tts.auto_button.selected


def test_a_clip_without_letters_is_spoken_with_the_text_after_it():
    items = [{"n": 0, "text": "001"}, {"n": 1, "text": "제1화 시작"}, {"n": 2, "text": "Body text."},
             {"n": 3, "text": "* * *"}]
    assert tts_core.join_letterless(items) == [{"n": 0, "text": "001\n제1화 시작"}, {"n": 2, "text": "Body text.\n* * *"}]
    assert tts_core.join_letterless([{"n": 0, "text": "42"}]) == [{"n": 0, "text": "42"}]
    assert tts_core.has_letters("Ünïcode") and tts_core.has_letters("가") and not tts_core.has_letters("12. — 3")


def test_a_koboldpull_voice_is_read_in_sentences_with_letterless_clips_joined(tmp_path):
    async def scenario():
        html = "<h1>001</h1><p>First sentence here. Second one follows it.</p>"
        tts, state, store, calls = _tts(tmp_path, html, setup={"model": "koboldpull/hf.co/a/b/k.gguf"})
        await tts.play_pause()
        assert await _until(lambda: len(tts.player.played) == 1)
        assert calls[0].startswith("001\n") and "First sentence" in calls[0]
        tts.dispose()

    asyncio.run(scenario())


def test_a_koboldpull_pool_voice_speaks_through_koboldpull_speech(tmp_path, monkeypatch):
    import koboldpull
    from key_pool_service import new_key_entry

    spoken = []

    def speech(model, text, output_path, **kwargs):
        spoken.append((model, text))
        path = os.path.splitext(output_path)[0] + ".wav"
        Path(path).write_bytes(b"RIFF....WAVE")
        return path

    monkeypatch.setattr(koboldpull, "speech", speech)
    model = "koboldpull/hf.co/tester/Kokoro-GGUF/k.gguf"
    config = {"use_tts_keys": True, "tts_keys": [new_key_entry("", model)]}
    synth, info = tts_core.make_live_synth(config, str(tmp_path))
    assert info["ok"] and info["model"] == model and info["ext"] == "wav"
    out = synth("Hello there.", str(tmp_path / "clip.wav"))
    assert spoken == [(model, "Hello there.")] and str(out).endswith(".wav")


def test_the_next_chapter_first_clips_are_generated_ahead_and_taken_over(tmp_path):
    async def scenario():
        calls = []
        tts, state, store, _ = _tts(tmp_path, "<p>Only paragraph.</p>", calls=calls,
                                    next_html="<p>Next chapter text.</p>")
        tts.show_strip(True)
        await tts.play_pause()
        assert await _until(lambda: "Next chapter text." in calls)    # generated while the chapter plays
        ahead = tts.read._ahead[1]
        tts.player.kwargs["on_completed"]()
        assert state["next"] == 1 and tts.continue_pending
        state["html"], state["next_html"] = "<p>Next chapter text.</p>", ""
        tts.chapter_changed()
        assert await _until(lambda: len(tts.player.played) == 2, timeout=8)
        assert tts.read.queue is ahead and calls.count("Next chapter text.") == 1
        tts.dispose()

    asyncio.run(scenario())


def test_a_re_render_of_the_same_text_keeps_reading(tmp_path):
    async def scenario():
        tts, state, store, calls = _tts(tmp_path, "<p>One.</p><p>Two.</p>")
        tts.show_strip(True)
        await tts.play_pause()
        assert await _until(lambda: len(tts.player.played) == 1)
        tts.chapter_changed()                                            # font / theme change: same text
        assert tts.read.state == tts_core.READ_PLAYING and "stop" not in tts.player.events
        state["html"] = "<p>원문.</p>"                                    # the raw toggle: other text
        tts.chapter_changed()
        assert tts.read.state == tts_core.READ_IDLE
        assert await _until(lambda: len(tts.player.played) == 2, timeout=8)   # reads what the page shows
        assert calls[-1] == "원문."
        tts.dispose()

    asyncio.run(scenario())


def test_the_gpu_engine_is_offered_once_with_its_size_before_the_local_voice_reads(tmp_path, monkeypatch):
    from glossarion_mobile.ui.reader import tts_view

    monkeypatch.setattr(tts_view, "_GPU_ASKED", [])
    installs = []

    def install(on_progress=None, on_done=None):
        installs.append(1)
        on_progress(512 * 1048576, 1024 * 1048576)
        return True

    async def scenario():
        tts, state, store, calls = _tts(
            tmp_path, "<p>Text.</p>", setup={"provider": "halgakos_local"},
            gpu_offer=lambda: "Your RTX download about 2.8 GB?", gpu_install=install)
        await tts.play_pause()
        dialog = state["dialogs"][-1]
        assert dialog.key == "reader-tts-gpu" and not tts.player.played
        keys = _by_key(dialog)
        assert keys["reader-tts-gpu-download"].content.startswith("Download (")
        assert "GB" in keys["reader-tts-gpu-download"].content
        keys["reader-tts-gpu-download"].on_click(None)
        assert installs == [1] and tts.gpu_note == "GPU speech engine 512 of 1,024 MB"
        assert "processor" in tts.status.value and "512 of 1,024 MB" in tts.status.value
        assert await _until(lambda: len(tts.player.played) == 1)
        tts.stop()
        await tts.play_pause()                                           # asked once per run
        assert len(state["dialogs"]) == 1
        assert await _until(lambda: len(tts.player.played) == 2)
        tts.dispose()

    asyncio.run(scenario())


def test_use_the_processor_reads_without_downloading(tmp_path, monkeypatch):
    from glossarion_mobile.ui.reader import tts_view

    monkeypatch.setattr(tts_view, "_GPU_ASKED", [])
    installs = []

    async def scenario():
        tts, state, store, calls = _tts(tmp_path, "<p>Text.</p>", setup={"provider": "halgakos_local"},
                                        gpu_offer=lambda: "offer", gpu_install=lambda **k: installs.append(1))
        await tts.play_pause()
        _by_key(state["dialogs"][-1])["reader-tts-gpu-processor"].on_click(None)
        assert await _until(lambda: len(tts.player.played) == 1) and not installs
        tts.dispose()

    asyncio.run(scenario())


def test_no_gpu_question_for_other_voices(tmp_path, monkeypatch):
    from glossarion_mobile.ui.reader import tts_view

    monkeypatch.setattr(tts_view, "_GPU_ASKED", [])

    async def scenario():
        tts, state, store, calls = _tts(tmp_path, "<p>Text.</p>", setup={"model": "koboldpull/hf.co/a/b/k.gguf"},
                                        gpu_offer=lambda: "offer")
        await tts.play_pause()
        assert not state["dialogs"] and await _until(lambda: len(tts.player.played) == 1)
        tts.dispose()

    asyncio.run(scenario())
