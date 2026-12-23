"""The glossary every request of a whole run carries, for both apps.

``rust/engine/crates/glossarion-server/tests/fixtures/glossary_request_paths.json`` holds an invented book, its
glossary files and trackers, and the glossary text of each request a run sends: chapters (in chunks), refinement,
headers and the title. This file runs the real ``TransateKRtoEN.main()`` against a local fake server,
``glossary_request_paths.rs`` the Rust server against one of its own. After an intended change of the rules:

    python tests/test_glossary_request_paths.py --write

and read the diff of the fixture before committing it.
"""

import http.server
import json
import os
import re
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "rust/engine/crates/glossarion-server/tests/fixtures/glossary_request_paths.json"
MARK = "@@GLOSSARY@@"


def _load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def write_epub(path, files):
    with zipfile.ZipFile(path, "w") as book:
        for name, text in files.items():
            book.writestr(name, text)


NAMES = {"민호": "Minho", "수아": "Sua", "하준": "Hajun", "서린": "Seorin", "세드릭": "Cedric", "백작": "Count",
         "검은 성": "Black Castle"}
WORDS = "amber bridge candle dagger ember forest garden harbor island jungle".split()


def reply(user):
    """The fake model: a paragraph with the names for each marked source paragraph, and titles for the headers.
    The words differ between paragraphs, so that the scan before the refinement finds nothing to flag."""
    def names(text):
        return [name for raw, name in NAMES.items() if raw in text or name in text]

    lines = {}
    for mark, text in re.findall(r"[PE](\d{4})([^<]*)", user):
        words = [WORDS[(int(digit) + 3 * place) % 10] for place, digit in enumerate(mark * 6)]
        lines.setdefault(mark, f"<p>E{mark} {' '.join(names(text) + words)}.</p>")
    if lines:
        titles = [f"<h1>{' '.join(['Chapter'] + names(title))}</h1>" for title in re.findall("<h1>([^<]*)", user)]
        return "\n".join(titles[:1] + list(lines.values()))
    fields = json.loads(user[user.rindex("\n{"):user.rindex("}") + 1])
    return json.dumps({key: "The Black Castle" if key == "title" else f"Chapter {key}: Letter" for key in fields})


def request_of(system, user):
    """What the request is for, and the glossary it carries."""
    source, translated = (list(dict.fromkeys(re.findall(kind + r"(\d{4})", user))) for kind in "PE")
    if translated:
        name = f"refine {translated[0]}-{translated[-1]}"
    elif source:
        name = f"translate {source[0]}-{source[-1]}"
    else:
        name = "title" if '"title"' in user else "headers"
    return [name, system.split(MARK, 1)[1].strip() if MARK in system else None]


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        messages = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"]
        texts = ["\n".join(m["content"] for m in messages if m["role"] == role) for role in ("system", "user")]
        self.server.requests.append(texts)
        body = json.dumps({"id": "x", "object": "chat.completion", "model": "m", "created": 1,
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": reply(texts[1])}}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _drive(work, name):
    """Child process: main() rewires print, the environment and module state."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
    import run_env
    from _headless_env import headless_owner

    data = _load()
    case = next(c for c in data["cases"] if c["name"] == name)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    book = work / "Book.epub"
    write_epub(book, data["epub"])
    for file, content in {**data["files"], **case.get("files", {})}.items():
        path = work / case.get("places", {}).get(file, f"Book/{file}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                        encoding="utf-8", newline="")
    config = {
        **data["config"], **case.get("config", {}), "model": "gpt-4o-mini", "output_directory": str(work),
        "use_custom_openai_endpoint": True, "openai_base_url": f"http://127.0.0.1:{server.server_port}/v1",
    }
    config["additional_glossary_path"] = str(work / config["additional_glossary_path"])
    with pytest.MonkeyPatch.context() as patch, headless_owner(work / "app", patch, config) as owner:
        if config.get("manual_glossary_path"):
            owner.manual_glossary_path = str(work / config["manual_glossary_path"])
        env = dict(run_env.build_translation_env(owner, str(book), "sk-test"))
    os.chdir(work)
    os.environ.update({key: str(value) for key, value in env.items()})
    os.environ.update({"input_path": str(book), "EPUB_PATH": str(book), "OUTPUT_DIRECTORY": str(work),
                       "GLOSSARION_HTTP_LOG": "0", "ENABLE_POST_TRANSLATION_SCAN": "0"})
    import TransateKRtoEN

    TransateKRtoEN.main(log_callback=lambda *a: None, stop_callback=lambda: False)
    (work / "requests.json").write_text(json.dumps(server.requests), encoding="utf-8")
    os._exit(0)  # the app's pools and client threads are not this test's to wait for


def run(tmp_path, name):
    # only what a process needs to start: a setting another test left in os.environ is not this test's input
    env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "PATHEXT", "COMSPEC", "WINDIR",
                                                                "PYTHONPATH", "LD_LIBRARY_PATH", "TEMP", "TMP", "TMPDIR")}
    for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "OUTPUT_DIRECTORY", "GLOSSARION_LIBRARY_DIR",
                "GLOSSARION_DATA_DIR"):
        env[key] = str(tmp_path)
    env["PYTHONIOENCODING"] = "utf-8"
    work = Path(tmp_path) / "work"
    work.mkdir(parents=True)
    done = subprocess.run([sys.executable, __file__, "--drive", str(work), name], env=env,
                          capture_output=True, encoding="utf-8", errors="replace", timeout=400)
    out = work / "requests.json"
    assert out.exists(), (done.stdout + done.stderr)[-3000:]
    return sorted(request_of(*texts) for texts in json.loads(out.read_text(encoding="utf-8")))


@pytest.mark.parametrize("case", _load()["cases"], ids=lambda case: case["name"])
def test_requests(case, tmp_path):
    assert run(tmp_path, case["name"]) == case["requests"]


if __name__ == "__main__":
    if sys.argv[1] == "--drive":
        _drive(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "--write":
        import tempfile

        fixture = _load()
        for one in fixture["cases"]:
            with tempfile.TemporaryDirectory() as folder:
                one["requests"] = run(folder, one["name"])
        FIXTURE.write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
