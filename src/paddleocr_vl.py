"""PaddleOCR-VL 1.8 for the manga translator (the 'paddleocr-vl' OCR provider).

A 0.9B vision-language OCR model (GGUF, with its mmproj vision projector) served by llama.cpp's
``llama-server`` (CPU build, pinned). The model files and the llama.cpp archive for this machine
are manga_models registry entries: downloaded on first use (resumable, size + sha256 checked),
never bundled. Each bubble crop is sent to the local server as a PNG with the prompt "OCR:" and
the reply is the region's text. Same model, prompt and server flags as NovelDB's kpage OCR.

Where no process may be started (the Flet app: phones, Flet Mini), the app's own llama.cpp engine
reads instead (``glossarion_mobile.services.local_llm.ocr_reader``: the same model files, request
and reply, in-process); then no llama.cpp archive is downloaded.
"""

from __future__ import annotations

import base64
import os
import shutil
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
import zipfile
from typing import Callable, Optional

import manga_models
import mobile_runtime

PROMPT = "OCR:"
START_TIMEOUT = 300.0  # seconds for the server to load the model
READ_TIMEOUT = 600.0
NO_BUILD = ("PaddleOCR-VL needs llama.cpp, which has no CPU build for this machine (Intel Macs). "
            "Choose Qota-OCR or PP-OCRv5 Korean instead.")
NO_ENGINE = "PaddleOCR-VL needs the on-device llama.cpp engine, which is not in this build."


class Unavailable(RuntimeError):
    """PaddleOCR-VL cannot run here (no llama.cpp build, the server did not start)."""


def llama_spec() -> Optional[manga_models.ModelSpec]:
    """The llama.cpp archive registered for this machine, or None (no CPU build for it; phones and
    the Flet app, which read in-process)."""
    machine = manga_models.current_machine()
    for spec in manga_models.specs_for_ocr_provider(manga_models.PADDLEOCR_VL_PROVIDER):
        if spec.machine == machine:
            return spec
    return None


def _inprocess():
    """The app's in-process reader module (Flet app), or None (desktop: llama-server instead)."""
    try:
        from glossarion_mobile.services.local_llm import ocr_reader
    except ImportError:
        return None
    return ocr_reader


def available() -> Optional[str]:
    """None when PaddleOCR-VL can run here, else the reason it cannot."""
    if mobile_runtime.subprocesses_available():
        return None if llama_spec() is not None else NO_BUILD
    reader = _inprocess()
    return NO_ENGINE if reader is None else reader.status()


def _exe_name() -> str:
    return "llama-server.exe" if os.name == "nt" else "llama-server"


def _find_server(folder: str) -> Optional[str]:
    for root, _dirs, files in os.walk(folder):
        if _exe_name() in files:
            return os.path.join(root, _exe_name())
    return None


def server_path(archive: str) -> str:
    """``llama-server`` from the downloaded llama.cpp archive, unpacked once next to it."""
    folder = os.path.join(os.path.dirname(archive), f"llama.cpp-{manga_models.LLAMA_CPP_BUILD}")
    found = _find_server(folder) if os.path.isdir(folder) else None
    if found:
        return found
    unpack = tempfile.mkdtemp(dir=os.path.dirname(archive), prefix="llama-")
    try:
        if archive.endswith(".zip"):
            with zipfile.ZipFile(archive) as bundle:
                bundle.extractall(unpack)
        else:
            with tarfile.open(archive) as bundle:
                bundle.extractall(unpack, filter="data")
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.replace(unpack, folder)
    finally:
        if os.path.exists(unpack):
            shutil.rmtree(unpack, ignore_errors=True)
    found = _find_server(folder)
    if found is None:
        raise Unavailable("The llama.cpp download has no llama-server.")
    if os.name != "nt":
        os.chmod(found, 0o755)
    return found


def server_command(server: str, model: str, mmproj: str, port: int) -> list:
    return [server, "--model", model, "--mmproj", mmproj, "--host", "127.0.0.1", "--port", str(port),
            "--ctx-size", "4096", "--parallel", "1", "--temp", "0"]


def request_body(png: bytes) -> dict:
    """The chat request that reads one crop (PNG bytes)."""
    image = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image}},
        {"type": "text", "text": PROMPT}]}],
        "temperature": 0, "max_tokens": 512}


def reply_text(payload: dict) -> str:
    """The text of a chat reply, whitespace runs collapsed to one space."""
    text = ((payload.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return " ".join(str(text).split())


class Server:
    """A llama-server running PaddleOCR-VL on a free local port."""

    def __init__(self, server: str, model: str, mmproj: str, log: Optional[Callable] = None,
                 stop: Optional[Callable[[], bool]] = None):
        import requests

        if not mobile_runtime.subprocesses_available():
            raise Unavailable(NO_BUILD)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._process = subprocess.Popen(server_command(server, model, mmproj, self.port),
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         creationflags=flags)
        self._lock = threading.Lock()
        if log:
            log("🔄 Starting the PaddleOCR-VL server (llama.cpp)...")
        deadline = time.time() + START_TIMEOUT
        while time.time() < deadline:
            if self._process.poll() is not None:
                raise Unavailable("The PaddleOCR-VL server stopped while starting.")
            if stop is not None and stop():
                self.close()
                raise Unavailable("Stopped while the PaddleOCR-VL server was starting.")
            try:
                if requests.get(f"http://127.0.0.1:{self.port}/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        self.close()
        raise Unavailable("The PaddleOCR-VL server did not start within five minutes.")

    def read_png(self, png: bytes) -> str:
        import requests

        with self._lock:
            response = requests.post(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     json=request_body(png), timeout=READ_TIMEOUT)
        response.raise_for_status()
        return reply_text(response.json())

    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def close(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()


_shared_lock = threading.Lock()
_shared: Optional[Server] = None


def shared(paths: dict, log: Optional[Callable] = None, stop: Optional[Callable[[], bool]] = None):
    """The process's PaddleOCR-VL reader, started once: a llama-server, or the app's in-process engine
    where no process may be started. ``paths``: the registry key -> file of the provider's downloaded
    specs (the model, its mmproj and, for a server, this machine's llama.cpp archive)."""
    global _shared
    with _shared_lock:
        if _shared is not None and _shared.alive():
            return _shared
        reason = available()
        if reason:
            raise Unavailable(reason)
        model, mmproj = paths["paddleocr_vl_model"], paths["paddleocr_vl_mmproj"]
        if mobile_runtime.subprocesses_available():
            _shared = Server(server_path(paths[llama_spec().key]), model, mmproj, log=log, stop=stop)
        else:
            _shared = _inprocess().Reader(model, mmproj, log=log, stop=stop)
        return _shared


def release() -> None:
    """Stop the shared server (OCRManager.shutdown)."""
    global _shared
    with _shared_lock:
        server, _shared = _shared, None
    if server is not None:
        server.close()
