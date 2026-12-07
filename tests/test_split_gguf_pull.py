"""Split GGUF models with ollamapull/ (owner 2026-12-07: "is there any reason why split gguf files can't be pulled by
ollama? can we resolve this?"). Hugging Face's Ollama registry refuses split quants, so Glossarion downloads the
parts itself (verified_download), gives them to Ollama as blobs and creates the model; an Ollama that refuses
split files gets them joined into one (gguf_shards). A fake Hugging Face and a fake Ollama, no network."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import gguf_shards  # noqa: E402
import hf_search_core as hf  # noqa: E402
import ollamapull  # noqa: E402

REPO = "test-user/Split-GGUF"
COMMIT = "a" * 40


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_gguf(path: Path, tensors: int = 6, alignment: int = 32) -> bytes:
    """A small GGUF v3 file: a few metadata keys (one a string array) and ``tensors`` tensors of random bytes."""
    kvs = [_string("general.architecture") + struct.pack("<I", 8) + _string("llama"),
           _string("general.alignment") + struct.pack("<II", 4, alignment),
           _string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + b"".join(_string(t) for t in "abc"),
           _string("llama.block_count") + struct.pack("<II", 4, tensors)]
    sizes = [96 + 40 * i for i in range(tensors)]
    infos, offset = b"", 0
    for i, size in enumerate(sizes):
        infos += _string(f"blk.{i}.weight") + struct.pack("<IQIQ", 1, size, 24, offset)  # type 24 = I8
        offset += (size + alignment - 1) // alignment * alignment
    header = b"GGUF" + struct.pack("<IQQ", 3, tensors, len(kvs)) + b"".join(kvs) + infos
    header += b"\0" * (-len(header) % alignment)
    data = b""
    for i, size in enumerate(sizes):
        chunk = os.urandom(size)
        data += chunk + b"\0" * (-size % alignment)
    path.write_bytes(header + data)
    return header + data


def test_split_and_merge_give_back_the_same_file(tmp_path):
    original = write_gguf(tmp_path / "model.gguf")
    parts = gguf_shards.split(str(tmp_path / "model.gguf"), 3, str(tmp_path))
    assert [Path(p).name for p in parts] == [f"model-0000{i}-of-00003.gguf" for i in (1, 2, 3)]
    second = gguf_shards.read_layout(parts[1])
    assert second.value("split.no") == 1 and second.value("general.architecture") is None  # only split.* keys
    merged = gguf_shards.merge(parts, str(tmp_path / "merged.gguf"))
    assert Path(merged).read_bytes() == original
    with pytest.raises(gguf_shards.GgufError):
        gguf_shards.merge([parts[1], parts[0], parts[2]], str(tmp_path / "wrong.gguf"))


class _Servers:
    """A fake Hugging Face (repository API + Range downloads) and a fake Ollama (blobs, create, tags)."""

    def __init__(self, shards: list, refuse_split: bool):
        self.shards = shards  # (name, bytes)
        self.blobs: dict = {}
        self.created: list = []
        self.refuse_split = refuse_split
        outer = self

        class Hub(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, value):
                body = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.startswith(f"/api/models/{REPO}/revision/"):
                    return self._json({"sha": COMMIT})
                if self.path.startswith(f"/api/models/{REPO}/tree/"):
                    return self._json([{"type": "file", "path": name, "size": len(data),
                                        "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}}
                                       for name, data in outer.shards])
                prefix = f"/{REPO}/resolve/{COMMIT}/"
                data = dict(outer.shards).get(self.path[len(prefix):]) if self.path.startswith(prefix) else None
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        class Ollama(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_HEAD(self):
                digest = self.path.rsplit("/", 1)[-1]
                self.send_response(200 if digest in outer.blobs else 404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                if self.path.startswith("/api/blobs/"):
                    digest = self.path.rsplit("/", 1)[-1]
                    assert digest == "sha256:" + hashlib.sha256(body).hexdigest()
                    outer.blobs[digest] = body
                    self.send_response(201)
                    self.end_headers()
                    return
                request = json.loads(body)
                files = request["files"]
                assert all(digest in outer.blobs for digest in files.values())
                self.send_response(200)
                self.end_headers()
                if outer.refuse_split and len(files) > 1:
                    self.wfile.write(json.dumps({"error": "split GGUF files are not supported"}).encode() + b"\n")
                    return
                outer.created.append((request["model"], files))
                self.wfile.write(json.dumps({"status": "success"}).encode() + b"\n")

        self.hub = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
        self.ollama = ThreadingHTTPServer(("127.0.0.1", 0), Ollama)
        for server in (self.hub, self.ollama):
            threading.Thread(target=server.serve_forever, daemon=True).start()

    def close(self):
        for server in (self.hub, self.ollama):
            server.shutdown()
            server.server_close()


@pytest.mark.parametrize("refuse_split", [False, True], ids=["ollama-takes-the-parts", "older-ollama-joined"])
def test_a_split_quant_is_downloaded_and_created_in_ollama(tmp_path, monkeypatch, refuse_split):
    original = write_gguf(tmp_path / "model.gguf", tensors=9)
    parts = gguf_shards.split(str(tmp_path / "model.gguf"), 3, str(tmp_path))
    shards = [(f"Model-Q4_K_M-0000{i}-of-00003.gguf", Path(p).read_bytes()) for i, p in enumerate(parts, 1)]
    servers = _Servers(shards, refuse_split)
    try:
        monkeypatch.setattr(hf, "HF_ENDPOINT", f"http://127.0.0.1:{servers.hub.server_address[1]}")
        monkeypatch.setenv("OLLAMAPULL_BASE_URL", f"http://127.0.0.1:{servers.ollama.server_address[1]}")
        monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "ollama"))
        monkeypatch.setattr(ollamapull, "_refresh_catalog", lambda: None)
        messages = []
        ollamapull.pull_model(f"ollamapull/hf.co/{REPO}:Q4_K_M", progress=messages.append)
        name = f"hf.co/{REPO}:Q4_K_M"
        assert len(servers.created) == 1 and servers.created[0][0] == name
        files = servers.created[0][1]
        if refuse_split:  # one joined file: exactly the original model
            assert list(files) == ["Model-Q4_K_M.gguf"]
            assert servers.blobs[files["Model-Q4_K_M.gguf"]] == original
            assert any("joining" in m for m in messages)
        else:
            assert list(files) == [n for n, _d in shards]
        assert any("downloading part 3/3" in m for m in messages)
        assert not ollamapull._split_folder(REPO, "Q4_K_M").exists()  # the parts are gone once Ollama has them
    finally:
        servers.close()


def test_a_whole_file_quant_still_goes_to_ollamas_own_pull(monkeypatch):
    monkeypatch.setattr(hf, "list_repo", lambda ref: hf.RepoFiles(COMMIT, (hf.HfFile("Model-Q4_K_M.gguf", 10),), ()))
    assert ollamapull._hf_split_file(f"hf.co/{REPO}:Q4_K_M") is None
    assert ollamapull._hf_split_file("qwen3.5:2b") is None  # not Hugging Face: nothing asked

    def offline(ref):
        raise hf.HfError("offline")

    monkeypatch.setattr(hf, "list_repo", offline)
    assert ollamapull._hf_split_file(f"hf.co/{REPO}:Q4_K_M") is None  # Ollama's pull decides
