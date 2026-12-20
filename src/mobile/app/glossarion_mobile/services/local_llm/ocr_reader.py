"""PaddleOCR-VL on the app's own llama.cpp engine (the manga OCR provider 'paddleocr-vl').

The desktop backend (``paddleocr_vl``) serves PaddleOCR-VL with a downloaded ``llama-server``. This
app starts no processes (phones, Flet Mini), so the backend reads with this in-process reader instead:
the same GGUF model and vision projector loaded in a ``LlamaEngine`` (llama-cpp-python with libmtmd;
its llama.cpp has the ``paddleocr`` model and projector), the same chat request per bubble crop
(the crop as a PNG and the prompt "OCR:", temperature 0, at most 512 tokens) and the same reply
clean-up. ``paddleocr_vl`` imports this module lazily; on the desktop app it is not there.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

from glossarion_mobile.services.local_llm import engine as _engine

N_CTX = 4096


def status() -> Optional[str]:
    """None when this build can run PaddleOCR-VL (llama-cpp-python with libmtmd), else why not."""
    ok, reason = _engine.engine_status()
    if not ok:
        return str(reason or "The on-device engine is not in this build")
    ok, reason = _engine.vision_status()
    return None if ok else str(reason or "The on-device engine has no vision support in this build")


class Reader:
    """One loaded PaddleOCR-VL model; ``read_png`` reads one crop (calls are serialised)."""

    def __init__(self, model: str, mmproj: str, log: Optional[Callable] = None,
                 stop: Optional[Callable[[], bool]] = None):
        self._engine = _engine.LlamaEngine()
        self._stop = stop or (lambda: False)
        self._lock = threading.Lock()
        if log:
            log("🔄 Loading PaddleOCR-VL in the on-device engine...")
        self._engine.load(model, N_CTX, _engine.default_threads(), mmproj=mmproj)

    def read_png(self, png: bytes) -> str:
        import paddleocr_vl

        body = paddleocr_vl.request_body(png)
        params = {"temperature": body["temperature"], "max_tokens": body["max_tokens"]}
        with self._lock:
            text = "".join(self._engine.chat(body["messages"], params, self._stop))
        return paddleocr_vl.reply_text({"choices": [{"message": {"content": text}}]})

    def alive(self) -> bool:
        return self._engine.path is not None

    def close(self) -> None:
        self._engine.unload()
