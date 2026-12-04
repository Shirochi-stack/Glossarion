"""The on-device Hugging Face module is the shared backend ``hf_search_core`` (one implementation for the
desktop search and the phone's downloads): the same module object, the endpoint every function reads, and
the search the mobile Hugging Face screen calls (a local fake, no network)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import local_llm_fakes  # noqa: F401  (puts the app and src on sys.path)
from glossarion_mobile.services.local_llm import hf


def test_the_mobile_module_is_the_shared_core():
    import hf_search_core

    assert hf is hf_search_core
    from glossarion_mobile.services import local_llm

    assert local_llm.hf is hf_search_core
    for name in ("parse_ref", "list_repo", "pick_file", "search_models", "quant_label", "fit_hint", "size_text"):
        assert callable(getattr(hf, name))


def test_search_reads_the_patched_endpoint(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            seen.append(self.path)
            body = json.dumps([{"id": "unsloth/Qwen3.5-2B-GGUF", "downloads": 5, "likes": 2,
                                "lastModified": "2026-11-30T00:00:00.000Z"}]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        monkeypatch.setattr(hf, "HF_ENDPOINT", f"http://127.0.0.1:{server.server_address[1]}")
        page = hf.search_models("qwen", sort="downloads", limit=5)
    finally:
        server.shutdown()
        server.server_close()
    assert [m.repo for m in page.results] == ["unsloth/Qwen3.5-2B-GGUF"]
    assert page.results[0].updated == "2026-11-30" and page.next_url is None
    query = parse_qs(urlsplit(seen[0]).query)
    assert query["filter"] == ["gguf"] and query["search"] == ["qwen"] and query["limit"] == ["5"]
