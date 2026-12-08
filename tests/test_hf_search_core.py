"""hf_search_core: the Hugging Face GGUF search (query, sort, pagination by the Link header, errors,
cancel), the quant / size / fit helpers and the Ollama name, against a local fake Hugging Face (no
network). The repo listing it shares with the mobile on-device downloads is covered by the mobile host
tests (tests_host/test_local_llm_hf.py, where ``services/local_llm/hf`` is this module)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

import hf_search_core as hf

GIB = 1024 ** 3


def _model(repo, downloads=10, likes=1, **extra):
    entry = {"id": repo, "author": repo.split("/")[0], "downloads": downloads, "likes": likes,
             "lastModified": "2026-11-30T10:00:00.000Z", "createdAt": "2026-10-01T10:00:00.000Z",
             "tags": ["gguf"], "pipeline_tag": "text-generation", "trendingScore": 2, "private": False,
             "gated": False}
    entry.update(extra)
    return entry


class FakeHub:
    """``/api/models`` (two pages; the first links the second), ``/api/models/<repo>/revision|tree``."""

    def __init__(self):
        self.requests = []
        self.status = None
        self.next_link = None  # overrides the Link header of page 1
        self.pages = [
            [_model("unsloth/Qwen3.5-2B-GGUF", 900, 50), _model("bartowski/gated-GGUF", 500, 9, gated="manual"),
             {"id": "not a repo id"}, _model("ggml-org/tiny-GGUF", 20, 1)],
            [_model("someone/second-page-GGUF", 5, 0)],
        ]
        # found only by a type filter (``pipeline_tag``)
        self.typed = [_model("someone/tts-GGUF", 50, 3, pipeline_tag="text-to-speech")]
        self.tree = [
            {"type": "file", "path": "Qwen3.5-2B-Q4_K_M.gguf", "size": 1, "lfs": {"oid": "a" * 64, "size": int(1.2 * GIB)}},
            {"type": "file", "path": "Qwen3.5-2B-Q8_0.gguf", "size": 1, "lfs": {"oid": "b" * 64, "size": int(2.1 * GIB)}},
            {"type": "file", "path": "mmproj-F16.gguf", "size": 1, "lfs": {"oid": "c" * 64, "size": 600_000_000}},
            {"type": "file", "path": "README.md", "size": 900},
        ]
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                hub.requests.append(self.path)
                parts = urlsplit(self.path)
                if hub.status:
                    return self._reply(hub.status, {"error": "nope"})
                if parts.path == "/api/models":
                    query = parse_qs(parts.query)
                    tag = query.get("pipeline_tag", [None])[0]

                    def keep(entry):  # a type filter keeps that task's models only
                        return tag is None or (isinstance(entry, dict) and entry.get("pipeline_tag") == tag)

                    if "cursor" in query:
                        return self._reply(200, [e for e in hub.pages[1] if keep(e)])
                    headers = {}
                    if any(keep(e) for e in hub.pages[1]):
                        link = hub.next_link or (f"{hub.url}/api/models?cursor=p2&filter=gguf"
                                                 + (f"&pipeline_tag={tag}" if tag else ""))
                        headers["Link"] = f'<{link}>; rel="next"'
                    first = hub.pages[0] + (hub.typed if tag else [])
                    return self._reply(200, [e for e in first if keep(e)], headers)
                if parts.path.endswith("/revision/main"):
                    return self._reply(200, {"sha": "abc123"})
                if "/tree/" in parts.path:
                    return self._reply(200, hub.tree)
                return self._reply(404, {})

            def _reply(self, status, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for key, value in (headers or {}).items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def hub(monkeypatch):
    fake = FakeHub()
    monkeypatch.setattr(hf, "HF_ENDPOINT", fake.url)
    monkeypatch.setattr(hf, "TIMEOUT", 5.0)
    yield fake
    fake.close()


def test_search_asks_for_gguf_models_in_the_chosen_order(hub):
    page = hf.search_models("  qwen   3.5 ", sort="likes", limit=7)
    query = parse_qs(urlsplit(hub.requests[0]).query)
    assert query["search"] == ["qwen 3.5"]
    assert query["filter"] == ["gguf"] and query["sort"] == ["likes"] and query["direction"] == ["-1"]
    assert query["limit"] == ["7"]
    assert {"downloads", "likes", "lastModified", "gated"} <= set(query["expand[]"])
    # the row that is not a repo id is dropped; the rest keep Hugging Face's order
    assert [m.repo for m in page.results] == ["unsloth/Qwen3.5-2B-GGUF", "bartowski/gated-GGUF", "ggml-org/tiny-GGUF"]
    first = page.results[0]
    assert (first.author, first.downloads, first.likes, first.updated, first.pipeline_tag) == (
        "unsloth", 900, 50, "2026-11-30", "text-generation")
    assert page.results[1].gated is True and first.gated is False


def test_empty_query_lists_everything_and_sort_keys_map_to_api_fields():
    url = hf.search_url("", "trending", 500)
    query = parse_qs(urlsplit(url).query)
    assert "search" not in query
    assert query["sort"] == ["trendingScore"] and query["limit"] == ["100"]
    assert parse_qs(urlsplit(hf.search_url("x", "updated")).query)["sort"] == ["lastModified"]
    assert parse_qs(urlsplit(hf.search_url("x", "bogus")).query)["sort"] == ["downloads"]
    assert [key for key, _label, _field in hf.SORTS] == ["downloads", "trending", "likes", "updated"]


def test_pagination_follows_the_link_header_on_the_same_endpoint_only(hub):
    page = hf.search_models("qwen")
    assert page.next_url == f"{hub.url}/api/models?cursor=p2&filter=gguf"
    second = hf.search_models(next_url=page.next_url)
    assert [m.repo for m in second.results] == ["someone/second-page-GGUF"]
    assert second.next_url is None
    hub.next_link = "https://evil.example/api/models?cursor=p2"
    assert hf.search_models("qwen").next_url is None
    with pytest.raises(hf.HfError, match="not a Hugging Face search page"):
        hf.search_models(next_url="https://evil.example/api/models?cursor=x")
    # one Link reader: a repo's tree pages and the search pages each follow only their own kind of page
    hub.next_link = f"{hub.url}/api/models/u/r/tree/abc?cursor=x"
    assert hf.search_models("qwen").next_url is None
    tree = {"Link": f'<{hub.url}/api/models/u/r/tree/abc?cursor=x>; rel="next"'}
    assert hf._next_link(tree) == f"{hub.url}/api/models/u/r/tree/abc?cursor=x"
    assert hf._next_link(tree, "/api/models?") is None


@pytest.mark.parametrize("status,message", [
    (429, "rate limiting"),
    (500, "HTTP 500"),
    (403, "refused the model search"),
])
def test_search_errors_say_why(hub, status, message):
    hub.status = status
    with pytest.raises(hf.HfError, match=message):
        hf.search_models("qwen")


def test_offline_is_a_friendly_error(monkeypatch):
    monkeypatch.setattr(hf, "HF_ENDPOINT", "http://127.0.0.1:9")  # discard port: nothing listens
    monkeypatch.setattr(hf, "TIMEOUT", 2.0)
    with pytest.raises(hf.HfError, match="Could not reach Hugging Face"):
        hf.search_models("qwen")


def test_cancel_stops_before_the_request(hub):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(hf.HfCancelled):
        hf.search_models("qwen", cancel=cancel)
    with pytest.raises(hf.HfCancelled):
        hf.list_repo(hf.HfRef("unsloth/Qwen3.5-2B-GGUF"), cancel=cancel)
    assert hub.requests == []


def test_repo_listing_gives_quants_sizes_and_the_ollama_name(hub):
    listing = hf.list_repo(hf.HfRef("unsloth/Qwen3.5-2B-GGUF"))
    assert [f.name for f in listing.files] == ["Qwen3.5-2B-Q4_K_M.gguf", "Qwen3.5-2B-Q8_0.gguf"]
    assert [p.name for p in listing.projectors] == ["mmproj-F16.gguf"]
    assert [hf.quant_label(f.name) for f in listing.files] == ["Q4_K_M", "Q8_0"]
    assert hf.size_range(listing.files) == "1.2 GB – 2.1 GB"
    assert hf.ollama_ref("unsloth/Qwen3.5-2B-GGUF", "Q4_K_M") == "hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M"


def test_gated_listing_is_explained(hub):
    hub.status = 401
    with pytest.raises(hf.HfError, match="gated or private"):
        hf.list_repo(hf.HfRef("meta-llama/Llama-4-GGUF"))


@pytest.mark.parametrize("name,quant", [
    ("Qwen3.5-0.8B-Q4_K_M.gguf", "Q4_K_M"),
    ("Qwen3.5-0.8B-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
    ("model-IQ4_XS.gguf", "IQ4_XS"),
    ("model-iq3_xxs.gguf", "IQ3_XXS"),
    ("m-BF16.gguf", "BF16"),
    ("m.f16.gguf", "F16"),
    ("Q4_K_M/big-Q4_K_M-00001-of-00002.gguf", "Q4_K_M"),
    ("gpt-oss-20b-MXFP4.gguf", "MXFP4"),
    ("Model-TQ1_0.gguf", "TQ1_0"),
    ("Qwen3-8B-q5_k_s.gguf", "Q5_K_S"),
    ("plain-model.gguf", ""),
    ("Qwen3-8B.gguf", ""),
])
def test_quant_label(name, quant):
    assert hf.quant_label(name) == quant


def test_size_texts():
    assert hf.size_text(0) == "—" and hf.size_text(None) == "—"
    assert hf.size_text(532_517_120) == "508 MB"
    assert hf.size_text(5 * GIB) == "5.0 GB"
    assert hf.size_range([]) == "—"
    assert hf.size_range([hf.HfFile("a.gguf", 2 * GIB)]) == "2.0 GB"


def test_count_texts():
    """Download and like counts, shared by the desktop dialog and the phone's search sheet."""
    assert [hf.count_text(v) for v in (0, None, 950, 1234, 12_345, 4_100_000)] == ["0", "0", "950", "1.2k", "12k", "4.1M"]


def test_fit_hint_levels():
    assert hf.fit_hint(5 * GIB, ram=32 * GIB, vram=8 * GIB) == ("gpu", "Fits in GPU memory")
    assert hf.fit_hint(10 * GIB, ram=32 * GIB, vram=8 * GIB)[0] == "ram"
    assert hf.fit_hint(10 * GIB, ram=32 * GIB)[1] == "Fits in RAM (CPU, slower)"
    assert hf.fit_hint(24 * GIB, ram=32 * GIB)[0] == "tight"
    assert hf.fit_hint(40 * GIB, ram=32 * GIB, vram=8 * GIB)[0] == "too_big"
    assert hf.fit_hint(5 * GIB) == ("unknown", "")
    assert hf.fit_hint(0, ram=32 * GIB) == ("unknown", "")


def test_ollama_name_goes_through_the_route_rules():
    import ollamapull

    name = ollamapull.normalize_pull_name(hf.ollama_ref("bartowski/Some.Model-GGUF", "IQ4_XS"))
    assert name == "hf.co/bartowski/Some.Model-GGUF:IQ4_XS"
    with pytest.raises(hf.HfError):
        hf.ollama_ref("not-a-repo", "Q4_K_M")
    with pytest.raises(hf.HfError):
        hf.ollama_ref("a/b", "Q4 K")


def test_count_int():
    assert hf.count_int("12") == 12 and hf.count_int(None) == 0 and hf.count_int(-3) == 0 and hf.count_int("x") == 0


def test_a_split_gguf_counts_all_its_shards(hub):
    # Unsloth's first shard is a few MB of header: the model is the shards together
    hub.tree = [
        {"type": "file", "path": "Q4/M-Q4_K_M-00001-of-00003.gguf", "size": 1, "lfs": {"oid": "a" * 64, "size": 10_000_000}},
        {"type": "file", "path": "Q4/M-Q4_K_M-00002-of-00003.gguf", "size": 1, "lfs": {"oid": "b" * 64, "size": 40 * GIB}},
        {"type": "file", "path": "Q4/M-Q4_K_M-00003-of-00003.gguf", "size": 1, "lfs": {"oid": "c" * 64, "size": 20 * GIB}},
        {"type": "file", "path": "Q8/M-Q8_0-00001-of-00002.gguf", "size": 1, "lfs": {"oid": "d" * 64, "size": 50 * GIB}},
        {"type": "file", "path": "Q8/M-Q8_0-00002-of-00002.gguf", "size": 1, "lfs": {"oid": "e" * 64, "size": 30 * GIB}},
        {"type": "file", "path": "M-Q2_K.gguf", "size": 1, "lfs": {"oid": "f" * 64, "size": 9 * GIB}},
    ]
    listing = hf.list_repo(hf.HfRef("unsloth/M-GGUF"))
    by_name = {f.name: f for f in listing.files}
    assert sorted(by_name) == ["M-Q2_K.gguf", "M-Q4_K_M-00001-of-00003.gguf", "M-Q8_0-00001-of-00002.gguf"]
    q4 = by_name["M-Q4_K_M-00001-of-00003.gguf"]
    assert q4.split and q4.size == 10_000_000 and q4.model_size == 10_000_000 + 60 * GIB
    assert by_name["M-Q8_0-00001-of-00002.gguf"].model_size == 80 * GIB
    plain = by_name["M-Q2_K.gguf"]
    assert not plain.split and plain.split_size == 0 and plain.model_size == 9 * GIB
    assert hf.size_range(listing.files) == "9.0 GB – 80.0 GB"


def test_the_type_filter_asks_for_the_task_tag_and_says_what_ollama_cannot_run(hub):
    # owner 2026-12-08: "filter between text, voice, vision, and image models"
    assert [key for key, _label, _tag in hf.MODEL_TYPES] == ["text", "vision", "voice", "image"]
    tags = {kind: parse_qs(urlsplit(hf.search_url("x", kind=kind)).query).get("pipeline_tag")
            for kind in ("all", "text", "vision", "voice", "image", "bogus")}
    assert tags == {"all": None, "text": ["text-generation"], "vision": ["image-text-to-text"],
                    "voice": ["text-to-speech"], "image": ["text-to-image"], "bogus": None}
    assert [m.repo for m in hf.search_models("", kind="voice").results] == ["someone/tts-GGUF"]
    assert parse_qs(urlsplit(hub.requests[-1]).query)["filter"] == ["gguf"]
    assert hf.ollama_cannot_run("text-generation") == "" and hf.ollama_cannot_run("image-text-to-text") == ""
    assert "text-to-speech" in hf.ollama_cannot_run("text-to-speech")
    assert "image generation" in hf.ollama_cannot_run("text-to-image")

def test_several_types_are_one_request_each_merged_in_the_chosen_order(hub):
    # owner 2026-12-08: "i want to be able to select multiple" (Hugging Face filters one task per request)
    hub.typed.append(_model("someone/vl-GGUF", 700, 2, pipeline_tag="image-text-to-text"))
    page = hf.search_types("", kinds=("text", "vision", "text", "bogus"), sort="downloads")
    tags = [parse_qs(urlsplit(r).query).get("pipeline_tag") for r in hub.requests]
    assert tags == [["text-generation"], ["image-text-to-text"]]
    assert [m.repo for m in page.results] == ["unsloth/Qwen3.5-2B-GGUF", "someone/vl-GGUF", "bartowski/gated-GGUF",
                                              "ggml-org/tiny-GGUF"]
    assert len(page.next_urls) == 1 and "pipeline_tag=text-generation" in page.next_urls[0]  # vision: no page 2
    more = hf.search_more(page.next_urls, sort="downloads")
    assert [m.repo for m in more.results] == ["someone/second-page-GGUF"] and more.next_urls == ()
    # none checked: every type, one request without a task
    hub.requests.clear()
    every = hf.search_types("", kinds=())
    assert "pipeline_tag" not in parse_qs(urlsplit(hub.requests[0]).query) and len(every.next_urls) == 1


def test_the_starting_types_follow_the_pool():
    assert hf.types_for_pool(None) == hf.DEFAULT_TYPES == ("text", "vision")      # the main window
    assert hf.types_for_pool("main") == hf.types_for_pool("glossary") == ("text", "vision")
    assert hf.types_for_pool("tts") == ("voice",) and hf.types_for_pool("inpainter") == ("image",)
    assert hf.types_for_pool("qa_scan") == ("vision",)
    import key_pool_service
    assert set(hf.POOL_TYPES) <= set(key_pool_service.POOL_IDS)
