"""AuthGPT: Stop ends a stream that is waiting for its next event (an image being drawn sends nothing for many
seconds), instead of waiting for that event to arrive."""
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

httpx = pytest.importorskip("httpx")
import authgpt_auth  # noqa: E402


class _SilentStream(BaseHTTPRequestHandler):
    """One SSE event, then nothing for 20 s."""

    def do_POST(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(b'data: {"type": "response.created"}\n\n')
        self.wfile.flush()
        time.sleep(20)

    def log_message(self, *_args):
        pass


@pytest.fixture
def silent_server():
    server = ThreadingHTTPServer(('127.0.0.1', 0), _SilentStream)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/"
    server.shutdown()


@pytest.fixture(autouse=True)
def no_cancel_left(monkeypatch):
    monkeypatch.delenv('TRANSLATION_CANCELLED', raising=False)
    authgpt_auth.reset_cancel()
    yield
    authgpt_auth.reset_cancel()


@pytest.mark.parametrize('reader', ['httpx', 'requests'])
def test_stop_ends_a_stream_that_is_waiting_for_its_next_event(silent_server, reader):
    threading.Timer(0.5, authgpt_auth.cancel_stream).start()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match='stream cancelled by user'):
        if reader == 'httpx':
            authgpt_auth._stream_with_httpx(httpx, silent_server, {}, {}, 60, started, lambda *_a: None, False)
        else:
            authgpt_auth._stream_with_requests(silent_server, {}, {}, 60, started, lambda *_a: None, False)
    assert time.monotonic() - started < 5          # not the 20 s the server stays silent


def test_a_stream_without_stop_is_not_closed_by_the_watcher(silent_server, monkeypatch):
    """No Stop: the read times out on its own (the watcher leaves it alone)."""
    started = time.monotonic()
    with pytest.raises(Exception) as caught:
        authgpt_auth._stream_with_httpx(httpx, silent_server, {}, {}, 1.5, started, lambda *_a: None, False)
    assert 'cancelled' not in str(caught.value)
    assert time.monotonic() - started >= 1.4
