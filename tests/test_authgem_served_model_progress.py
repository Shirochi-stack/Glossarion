"""authgem/: when the Gemini app swaps the requested model, progress rows record the model that answered.

The owner's case: authgem/gemini-4-neon requested, the app answered with 3.5 Flash-Lite. The swap is
known on the first answer frame; the in-progress rows (marked with the requested model when the request
was sent) switch to the served model at once, and completed rows keep it. Nothing online: the Gemini
app's frames are trimmed copies, the request path is a fake client."""
import json
import threading
from contextlib import contextmanager

import pytest

import authgem_auth as auth
import extract_glossary_from_epub as glossary_extractor
import glossary_refinement
import TransateKRtoEN as tk
import unified_api_client as api

NEON = "authgem/gemini-4-neon"
FLASH_LITE = "authgem/gemini-3.5-flash-lite"
FLASH_LITE_ID = "0123456789abcdef"  # an id outside the picker: the app's own pick
KEY = "Single Key"
COMPACT = (",", ":")


@pytest.fixture(autouse=True)
def isolation(monkeypatch):
    for name in ("TRANSLATION_CANCELLED", "GRACEFUL_STOP", "GRACEFUL_STOP_COMPLETED", "RETRY_TIMEOUT",
                 "BATCH_TRANSLATION", "LOG_STREAM_CHUNKS", "DIRECT_TEXT_ACTIVE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THREAD_SUBMISSION_DELAY_SECONDS", "0")
    monkeypatch.setattr(api, "_save_outgoing_request", lambda *a, **kw: None, raising=False)
    monkeypatch.setattr(api, "_save_incoming_response", lambda *a, **kw: None, raising=False)
    auth._cancel_event.clear()
    api.set_current_thread_actual_request_model(None, None)
    yield
    api.set_current_thread_actual_request_model(None, None)
    auth._cancel_event.clear()


def answer_frame(text, model_id, label, chat_id="c_f25d9ecb07f4bcdd"):
    candidate = ["rc_1", [text], None, None, None, None, None, None, None, None, None, None, None, None,
                 None, None, model_id, None, None, label, True]
    inner = [None, [chat_id, "r_1"], None, None, [candidate]]
    return json.dumps([["wrb.fr", None, json.dumps(inner, separators=COMPACT)]], separators=COMPACT)


# ---------------------------------------------------------------- authgem_auth

def test_served_model_becomes_an_authgem_model_name():
    known = dict(auth.GEMINI_WEB_KNOWN_MODELS)
    # a known id: its picker name, whatever the label says
    assert auth.served_web_model(known, "e6fa609c3fa255c0", "4 Neon") == NEON
    assert auth.served_web_model({}, "56fdd199312815e2", "Hydrogen") == "authgem/gemini-4-hydrogen"
    # the live picker list wins over the known list
    assert auth.served_web_model({"gemini-5": ("aaaaaaaaaaaaaaaa", "5")}, "aaaaaaaaaaaaaaaa", "x") == "authgem/gemini-5"
    # an id outside both: the label as a name, in the style of the picker names
    assert auth.served_web_model(known, FLASH_LITE_ID, "3.5 Flash-Lite") == FLASH_LITE
    assert auth.served_web_model(known, "", "3.5 Flash") == "authgem/gemini-3.5-flash"
    assert auth.served_web_model(known, "", "") == ""


def test_the_answer_reports_the_served_model_once_on_its_first_frame():
    seen, logs = [], []
    reader = auth._WebAnswer(expect="4 Neon", log=logs.append, on_served=lambda *a: seen.append(a))
    reader.feed(answer_frame("<p>Hel", FLASH_LITE_ID, "3.5 Flash-Lite") + "\n")
    assert seen == [(FLASH_LITE_ID, "3.5 Flash-Lite")]
    reader.feed(answer_frame("<p>Hello.</p>", FLASH_LITE_ID, "3.5 Flash-Lite") + "\n")
    reader.close()
    assert seen == [(FLASH_LITE_ID, "3.5 Flash-Lite")]
    assert reader.served_id == FLASH_LITE_ID and reader.served == "3.5 Flash-Lite"
    # the existing swap line is unchanged
    assert logs == ["⚠️ AuthGem: the Gemini app swapped 4 Neon for 3.5 Flash-Lite (this Google account cannot "
                    "use 4 Neon right now); the answer comes from 3.5 Flash-Lite"]


@pytest.fixture
def fake_app(monkeypatch):
    state = {"frames": []}

    @contextmanager
    def open_page(cancel_check=None):
        yield object()

    def generate(pg, prompt, images, model_id, timeout, log, thinking="high", expect="", on_served=None):
        reader = auth._WebAnswer(expect=expect, log=log, on_served=on_served)
        for frame in state["frames"]:
            reader.feed(frame + "\n")
        reader.close()
        return reader

    monkeypatch.setattr(auth, "_open_web_page", open_page)
    monkeypatch.setattr(auth, "_web_models", lambda pg: dict(auth.GEMINI_WEB_KNOWN_MODELS))
    monkeypatch.setattr(auth, "_web_generate", generate)
    monkeypatch.setattr(auth, "_delete_web_chat", lambda pg, chat_id: None)
    return state


@pytest.mark.parametrize("model, frames, fired, served", [
    # the owner's case: 4 Neon asked for, 3.5 Flash-Lite answers
    ("gemini-4-neon", [("<p>A", FLASH_LITE_ID, "3.5 Flash-Lite"), ("<p>A.</p>", FLASH_LITE_ID, "3.5 Flash-Lite")],
     [FLASH_LITE], FLASH_LITE),
    # the model asked for answers: nothing to report
    ("gemini-4-neon", [("<p>A.</p>", "e6fa609c3fa255c0", "4 Neon")], [], NEON),
    # Auto: the model Auto picked
    ("auto", [("<p>A.</p>", "56fdd199312815e2", "4 Hydrogen")], ["authgem/gemini-4-hydrogen"],
     "authgem/gemini-4-hydrogen"),
])
def test_send_reports_the_served_model(fake_app, model, frames, fired, served):
    fake_app["frames"] = [answer_frame(*frame) for frame in frames]
    seen = []
    reply = auth.send_chat_completion_web([{"role": "user", "content": "x"}], model=model,
                                          on_served_model=seen.append)
    assert seen == fired
    assert reply["served_model"] == served
    assert reply["content"] == "<p>A.</p>"


# ---------------------------------------------------------------- unified_api_client

def make_client(monkeypatch, tmp_path, model):
    client = api.UnifiedClient("", model, str(tmp_path))
    monkeypatch.setattr(client, "_get_max_retries", lambda: 3)
    monkeypatch.setattr(client, "_is_stop_requested", lambda: False)
    monkeypatch.setattr(client, "_get_active_request_model", lambda: model)
    monkeypatch.setattr(client, "_get_active_request_key_identifier", lambda: KEY)
    return client


@pytest.mark.parametrize("requested, report_early, expected", [
    (NEON, True, FLASH_LITE),            # known on the first frame
    (NEON, False, FLASH_LITE),           # only in the final result
    ("authgem2/gemini-4-neon", True, "authgem2/gemini-3.5-flash-lite"),  # the account prefix stays
])
def test_client_records_the_served_model_on_the_request_thread(monkeypatch, tmp_path, requested, report_early,
                                                                expected):
    client = make_client(monkeypatch, tmp_path, requested)

    def send(**kw):
        if report_early:
            kw["on_served_model"](FLASH_LITE)
            assert api.get_current_thread_actual_request_model() == expected  # before the answer ends
        return {"content": "done", "finish_reason": "stop", "usage": None, "served_model": FLASH_LITE}

    monkeypatch.setattr(api, "_authgem_send_web", send)
    refreshed = []
    with api.actual_model_refresh_scope():
        client._remember_actual_request_model()  # what send() does at the provider boundary
        assert api.register_actual_model_refresher(lambda model, key: refreshed.append((model, key)))
        response = client._send_authgem([{"role": "user", "content": "x"}], None, None, None)
    assert response.content == "done"
    assert refreshed == [(expected, KEY)]  # once, although the final result reports it again
    assert api.get_current_thread_actual_request_model() == expected
    assert api.get_current_thread_actual_request_key_identifier() == KEY
    assert client.get_last_actual_request_model() == expected


def test_client_keeps_the_requested_model_when_it_answers(monkeypatch, tmp_path):
    client = make_client(monkeypatch, tmp_path, NEON)
    monkeypatch.setattr(api, "_authgem_send_web", lambda **kw: {
        "content": "done", "finish_reason": "stop", "usage": None, "served_model": NEON})
    refreshed = []
    with api.actual_model_refresh_scope():
        client._remember_actual_request_model()
        api.register_actual_model_refresher(lambda model, key: refreshed.append(model))
        client._send_authgem([{"role": "user", "content": "x"}], None, None, None)
    assert refreshed == []
    assert api.get_current_thread_actual_request_model() == NEON


def test_refreshers_need_a_request_scope():
    assert api.register_actual_model_refresher(lambda model, key: None) is False
    api.notify_actual_model_changed(FLASH_LITE)  # nothing registered, nothing raised


# ---------------------------------------------------------------- progress rows

class FakeClient:
    """A UnifiedClient as send_with_interrupt sees it: the provider boundary runs the pre-send
    callback with the requested model, then the route learns the served model mid-answer."""

    _record_served_model = api.UnifiedClient._record_served_model

    def __init__(self, requested, served, on_sent=None, on_served=None):
        self._tls = threading.local()
        self.requested = requested
        self.served = served
        self.on_sent = on_sent or (lambda: None)
        self.on_served = on_served or (lambda: None)

    def _get_thread_local_client(self):
        return self._tls

    def _remember_actual_request_model(self, model=None, key_identifier=None):
        api.set_current_thread_actual_request_model(model, key_identifier or KEY)
        self._tls.last_actual_request_model = model
        self._tls.last_actual_key_identifier = key_identifier or KEY

    def get_last_actual_request_model(self):
        return getattr(self._tls, "last_actual_request_model", None)

    def get_last_actual_request_key_identifier(self):
        return getattr(self._tls, "last_actual_key_identifier", None)

    def send(self, messages, temperature=None, max_tokens=None, context=None):
        self._remember_actual_request_model(self.requested, KEY)
        callback = getattr(self._tls, "pre_api_call_callback", None)
        if callable(callback):
            callback()
        self.on_sent()
        self._record_served_model(self.served)
        self.on_served()
        return "<p>done</p>", "stop"


def _chunk_budget():
    return {
        "initial_output_token_limit": 12000, "cached_output_token_limit": 9000, "compression_factor": 2.0,
        "safety_margin": 500, "minimum_chunk_size": 1000, "initial_chunk_size": 5750, "cached_chunk_size": 4250,
    }


def test_translation_rows_follow_the_served_model(tmp_path):
    progress = tk.ProgressManager(str(tmp_path))
    progress.prepare_chapter_chunk_progress("hash-chunks", 2, _chunk_budget(), enabled=True)
    marks = []

    def mark_on_send():  # what the translation before_send_callbacks write
        marks.append(threading.current_thread().name)
        progress.update(0, 1, "hash-1", "response_ch1.html", status="in_progress")
        model, key = tk._capture_thread_actual_request_metadata()
        progress.set_chapter_chunk_runtime_status("hash-chunks", 1, "in_progress", model_name=model,
                                                  key_identifier=key)

    def rows():
        (row,) = [info for info in progress.prog["chapters"].values() if info.get("output_file") == "response_ch1.html"]
        chunk = progress.prog["chapter_chunks"]["hash-chunks"]["entries"]["1"]
        return row["status"], row["model_name"], chunk["status"], chunk["model_name"]

    def saved_model():
        with open(progress.PROGRESS_FILE, encoding="utf-8") as handle:
            saved = json.load(handle)
        (row,) = [info for info in saved["chapters"].values() if info.get("output_file") == "response_ch1.html"]
        return row["model_name"], saved["chapter_chunks"]["hash-chunks"]["entries"]["1"]["model_name"]

    snapshots = {}
    client = FakeClient(NEON, FLASH_LITE,
                        on_sent=lambda: snapshots.update(sent=rows()),
                        on_served=lambda: snapshots.update(served=rows(), saved=saved_model()))
    result = tk.send_with_interrupt([{"role": "user", "content": "x"}], client, 0.3, 1000, lambda: False,
                                    before_send_callback=mark_on_send)
    assert result[0] == "<p>done</p>"
    assert len(marks) == 1  # marked (dispatched, announced) once: the refresh only rewrites the model
    assert snapshots["sent"] == ("in_progress", NEON, "in_progress", NEON)
    assert snapshots["served"] == ("in_progress", FLASH_LITE, "in_progress", FLASH_LITE)
    assert snapshots["saved"] == (FLASH_LITE, FLASH_LITE)  # the Progress Manager reads the file
    chunk_meta = progress.prog["chapter_chunks"]["hash-chunks"]["chunk_metadata"]["1"]
    assert chunk_meta == {"model_name": FLASH_LITE, "key_identifier": KEY}

    # send_with_interrupt installs the served model on the caller: the completed row keeps it
    assert tk._capture_thread_actual_request_metadata() == (FLASH_LITE, KEY)
    progress.update(0, 1, "hash-1", "response_ch1.html", status="completed")
    (row,) = [info for info in progress.prog["chapters"].values() if info.get("output_file") == "response_ch1.html"]
    assert row["status"] == "completed" and row["model_name"] == FLASH_LITE


def test_a_row_finished_before_the_refresh_is_left_alone(tmp_path):
    progress = tk.ProgressManager(str(tmp_path))
    with api.actual_model_refresh_scope():
        api.set_current_thread_actual_request_model(NEON, KEY)
        progress.update(0, 1, "hash-1", "response_ch1.html", status="in_progress")
        progress.update(0, 1, "hash-1", "response_ch1.html", status="failed")
        api.notify_actual_model_changed(FLASH_LITE, KEY)
    (row,) = progress.prog["chapters"].values()
    assert row["status"] == "failed" and row["model_name"] == NEON


def _glossary_context(tmp_path):
    return glossary_extractor.make_glossary_progress_context(
        progress_file=str(tmp_path / "book_glossary_progress.json"),
        output_file=str(tmp_path / "book_glossary.json"),
        chapter_positions={0: 1}, chapter_numbers={0: 1},
        chapter_filenames={0: "chapter0001.xhtml"}, total_chapters=1,
    )


def test_glossary_extraction_rows_follow_the_served_model(tmp_path):
    context = _glossary_context(tmp_path)
    completed, failed, merged, in_progress = [], [], [], []
    marks = []

    def save(**kw):
        glossary_extractor.save_progress(completed, [], merged, failed=failed, in_progress=in_progress,
                                         context=context, **kw)

    def mark_on_send():  # _mark_glossary_in_progress
        marks.append(1)
        in_progress.append(0)
        save(model_update_indices=[0])
        glossary_extractor._register_glossary_model_refresh(
            [0], in_progress, completed, lambda live: save(model_update_indices=live))

    def row():
        with open(context.progress_file, encoding="utf-8") as handle:
            info = json.load(handle)["chapters"]["0"]
        return info["status"], info["model_name"], info.get("key_identifier")

    snapshots = {}
    client = FakeClient(NEON, FLASH_LITE,
                        on_sent=lambda: snapshots.update(sent=row()),
                        on_served=lambda: snapshots.update(served=row()))
    content, finish_reason, _raw = glossary_extractor.send_with_interrupt(
        [{"role": "user", "content": "x"}], client, 0.3, 1000, lambda: False, chapter_idx=0,
        before_send_callback=mark_on_send)
    assert content == "<p>done</p>" and finish_reason == "stop"
    assert marks == [1]
    assert snapshots["sent"] == ("in_progress", NEON, KEY)
    assert snapshots["served"] == ("in_progress", FLASH_LITE, KEY)

    assert api.get_current_thread_actual_request_model() == FLASH_LITE
    in_progress.remove(0)
    completed.append(0)
    save(model_update_indices=[0])
    assert row()[:2] == ("completed", FLASH_LITE)


def test_glossary_refinement_rows_follow_the_served_model(tmp_path, monkeypatch):
    monkeypatch.setenv("GLOSSARY_REFINEMENT_ENABLED", "1")
    monkeypatch.setenv("GLOSSARY_REFINEMENT_TYPE_MODE", "all")
    monkeypatch.setenv("GLOSSARY_REFINEMENT_CHUNKING_MODE", "separate")
    monkeypatch.setenv("GLOSSARY_REFINEMENT_SKIP_DEDUPE", "1")
    monkeypatch.setenv("GLOSSARY_CUSTOM_FIELDS", "[]")
    monkeypatch.setenv("BATCH_TRANSLATION", "0")
    progress_file = tmp_path / "glossary_progress.json"

    def models():
        if not progress_file.exists():
            return set()
        data = json.loads(progress_file.read_text(encoding="utf-8"))
        return {info.get("model_name") for info in data.get("refinement", {}).values() if isinstance(info, dict)}

    snapshots = {}
    marks = []
    client = FakeClient(NEON, FLASH_LITE,
                        on_sent=lambda: snapshots.update(sent=models()),
                        on_served=lambda: snapshots.update(served=models()))

    def counted_send(*args, before_send_callback=None, **kwargs):
        def mark():
            marks.append(1)
            before_send_callback()
        return glossary_extractor.send_with_interrupt(*args, before_send_callback=mark, **kwargs)

    class Splitter:
        @staticmethod
        def count_tokens(text):
            return len(str(text or ""))

        @staticmethod
        def split_chapter(text, available_tokens, filename=None):
            return [(text, 1, 1)]

    entries = [{"type": "character", "raw_name": "김철수", "translated_name": "Kim Cheolsu"}]
    glossary_refinement.refine_glossary_entries(
        entries, client=client, temp=0.1, mtoks=4096, check_stop=lambda: False,
        chapter_splitter=Splitter(), available_tokens=100000, chunk_timeout=None,
        parse_response_fn=lambda _response: [dict(entry) for entry in entries],
        dedupe_fn=lambda values: values,
        custom_entry_types_fn=lambda: {"character": {"enabled": True, "has_gender": False}},
        send_fn=counted_send, progress_file=str(progress_file),
        output_path=str(tmp_path / "glossary.csv"), log=lambda _message: None,
    )
    assert marks == [1]
    assert NEON in snapshots["sent"]
    assert FLASH_LITE in snapshots["served"] and NEON not in snapshots["served"]
    assert models() == {FLASH_LITE}
