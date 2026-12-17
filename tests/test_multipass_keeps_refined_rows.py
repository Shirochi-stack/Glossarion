"""A range run must not re-refine chapters that are already refined.

Reported on a multi-volume EPUB (v01_c062 / v02_c062 share chapter number 62):
right after a range run with multipass "Full + raw" started, the refined rows
of the range turned into "Completed | (model unknown)" without the refined star,
and multipass sent them again. ``migrate_to_content_hash`` re-keys every row to
its chapter number at each run start and dropped one of two rows sharing a
number; the range's translation check then auto-discovered the dropped output
as a bare completed row (no model, not refined).

The e2e test runs the real ``TransateKRtoEN.main()`` (a child process each run
set, like test_chunk_plan_change_e2e) against a local fake OpenAI-compatible
server and reads the real progress file back.
"""
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

CHAPS = 6
LINE = "그는 천천히 문을 열고 어두운 복도를 따라 걸어갔다."


def _chapter(volume, num, spine):
    return {
        "num": num,
        "actual_chapter_num": num,
        "original_basename": f"v{volume:02d}_c{num:03d}.xhtml",
        "original_filename": f"OEBPS/v{volume:02d}_c{num:03d}.xhtml",
        "spine_order": spine,
    }


def test_same_number_rows_survive_the_run_start_migration(tmp_path):
    from TransateKRtoEN import FileUtilities, ProgressManager

    progress = ProgressManager(str(tmp_path))
    v01, v02 = _chapter(1, 62, 40), _chapter(2, 62, 151)
    v01_file = FileUtilities.create_chapter_filename(v01, 62)
    v02_file = FileUtilities.create_chapter_filename(v02, 62)
    assert v01_file != v02_file
    for name in (v01_file, v02_file):
        (tmp_path / name).write_text("<p>done</p>", encoding="utf-8")
    now = time.time()
    progress.prog["chapters"] = {
        "62@40": {"actual_num": 62, "content_hash": "src-v01", "output_file": v01_file,
                  "status": "completed", "model_name": "model-a", "refinement_status": "refined",
                  "refined_at": now, "last_updated": now},
        # Older, so it loses the "62" key to the other volume's row.
        "62@151": {"actual_num": 62, "content_hash": "src-v02", "output_file": v02_file,
                   "status": "completed", "model_name": "model-b", "refinement_status": "refined",
                   "refined_at": now - 60, "last_updated": now - 60},
    }

    progress.migrate_to_content_hash([v01, v02])

    rows = {row["output_file"]: row for row in progress.prog["chapters"].values()}
    assert set(rows) == {v01_file, v02_file}
    for name, model in ((v01_file, "model-a"), (v02_file, "model-b")):
        assert rows[name]["refinement_status"] == "refined"
        assert rows[name]["model_name"] == model
        assert rows[name].get("refined_at")

    # The range's translation check finds the kept row instead of
    # auto-discovering the output as a bare completed row.
    needs, _message, found = progress.check_chapter_status(0, 62, "src-v02", str(tmp_path), chapter_obj=v02)
    assert (needs, found) == (False, v02_file)
    rows = {row["output_file"]: row for row in progress.prog["chapters"].values()}
    assert len(progress.prog["chapters"]) == 2
    assert not rows[v02_file].get("auto_discovered")

    # Refinement's base-row update (output-html hash) keeps the lifecycle.
    progress.update(0, 62, "output-hash", v02_file, status="completed", chapter_obj=v02,
                    prefer_thread_model=False)
    rows = {row["output_file"]: row for row in progress.prog["chapters"].values()}
    assert len(progress.prog["chapters"]) == 2
    assert rows[v02_file]["refinement_status"] == "refined"
    assert rows[v02_file]["model_name"] == "model-b"


def test_refinement_base_row_does_not_take_the_configured_model(tmp_path, monkeypatch):
    """The video's chapters 149-150: an unrefined "(model unknown)" row showed the
    run's model while still Completed, before its refinement request was sent."""
    from TransateKRtoEN import FileUtilities, ProgressManager

    monkeypatch.setenv("MODEL", "authgem/gemini-4-hydrogen")
    progress = ProgressManager(str(tmp_path))
    chapter = _chapter(2, 63, 152)
    name = FileUtilities.create_chapter_filename(chapter, 63)
    progress.prog["chapters"] = {
        "63": {"actual_num": 63, "content_hash": "src", "output_file": name,
               "status": "completed", "refinement_status": "not_refined", "last_updated": time.time()},
    }

    # refinement's base-row update before its skip checks and its send
    progress.update(0, 63, "output-hash", name, status="completed", chapter_obj=chapter,
                    prefer_thread_model=False)
    rows = {row["output_file"]: row for row in progress.prog["chapters"].values()}
    assert not rows[name].get("model_name")

    # a translation's own terminal write still records a model (the thread's
    # actual route when known, else the configured MODEL)
    progress.update(0, 63, "output-hash", name, status="completed", chapter_obj=chapter)
    rows = {row["output_file"]: row for row in progress.prog["chapters"].values()}
    assert rows[name].get("model_name")


# ----------------------------------------------------------------- e2e
class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    requests = []


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = json.dumps(body["messages"], ensure_ascii=False)
        refine = "TRANSLATED-" in text or "REFINED-" in text
        marks = sorted(set(re.findall(r"(?:TRANSLATED-|REFINED-|RAW-)(V\d C\d{3})", text)))
        _Server.requests.append(["refine" if refine else "translate", marks])
        mark = marks[-1] if marks else "V0 C000"
        tag = "REFINED" if refine else "TRANSLATED"
        reply = "".join(f"<p>{tag}-{mark} line {i} he walked down the dark hall.</p>\n" for i in range(8))
        raw = json.dumps({"id": "x", "object": "chat.completion", "model": "m", "created": 1,
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": reply}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def _write_epub(path):
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("multipass-volumes")
    book.set_title("Volumes")
    book.set_language("ko")
    items = []
    for volume in (1, 2):
        for num in range(1, CHAPS + 1):
            item = epub.EpubHtml(uid=f"v{volume}c{num}", title=f"제{num}화",
                                 file_name=f"v{volume:02d}_c{num:03d}.xhtml", lang="ko")
            item.content = f"<h1>제{num}화</h1>" + "".join(
                f"<p>RAW-V{volume} C{num:03d} {LINE} {k}</p>" for k in range(8))
            items.append(item)
    for item in items:
        book.add_item(item)
    book.toc = tuple(items)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav"] + items
    epub.write_epub(str(path), book)


def _rows(progress_file, volume):
    prog = json.loads(progress_file.read_text(encoding="utf-8"))
    rows = {}
    for row in prog["chapters"].values():
        match = re.search(rf"v{volume:02d}_c(\d{{3}})", str(row.get("output_file") or ""))
        if match:
            rows[match.group(1)] = [row.get("status"), row.get("model_name"), row.get("refinement_status")]
    return rows


def _spine_positions(progress_file):
    """{(volume, chapter): spine position}, read from the first run's "<num>@<spine>" row keys."""
    prog = json.loads(progress_file.read_text(encoding="utf-8"))
    positions = {}
    for key, row in prog["chapters"].items():
        match = re.search(r"v(\d{2})_c(\d{3})", str(row.get("output_file") or ""))
        if match and "@" in key:
            positions[(int(match.group(1)), int(match.group(2)))] = int(key.split("@")[1])
    return positions


def _drive(work):
    """Child process: translate, refine v02's upper half, refine all of v01, then range-run v02."""
    sys.path.insert(0, str(SRC))
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    book = work / "book.epub"
    _write_epub(book)
    server = _Server(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ.update({
        "GLOSSARION_HTTP_LOG": "0", "OUTPUT_DIRECTORY": str(work), "input_path": str(book), "EPUB_PATH": str(book),
        "API_KEY": "sk-test", "OPENAI_API_KEY": "sk-test", "USE_CUSTOM_OPENAI_ENDPOINT": "1",
        "OPENAI_CUSTOM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1", "SYSTEM_PROMPT": "Translate.",
        "MAX_OUTPUT_TOKENS": "65536", "COMPRESSION_FACTOR": "1.0", "BATCH_TRANSLATION": "1", "BATCH_SIZE": "4",
        "SEND_INTERVAL_SECONDS": "0", "THREAD_SUBMISSION_DELAY_SECONDS": "0", "ENABLE_CHUNK_PROGRESS": "1",
        "ENABLE_AUTO_GLOSSARY": "0", "AUTO_GLOSSARY_MODE": "off", "CONTEXTUAL": "0", "RETRY_TRUNCATED": "0",
        # the fake server answers plain JSON only (streaming is on by default since 2026-12-17)
        "ENABLE_STREAMING": "0",
        "RETRY_TIMEOUT": "0", "ENABLE_POST_TRANSLATION_SCAN": "0", "SKIP_EPUB_BUILD": "1",
        "USE_MULTI_API_KEYS": "0", "MULTI_API_KEYS": "[]", "MULTIPASS_REFINEMENT_MODE": "full_with_raw",
    })
    import TransateKRtoEN

    progress_file = work / "book" / "translation_progress.json"
    results = {}

    def run(name, model, multipass, chapter_range):
        os.environ.update({"MODEL": model, "MULTIPASS_MODE": "1" if multipass else "0",
                           "CHAPTER_RANGE": chapter_range, "USE_SPINE_ORDER": "1" if chapter_range else "0"})
        _Server.requests.clear()
        TransateKRtoEN.main(log_callback=lambda *a: None, stop_callback=lambda: False)
        results[name] = {"requests": list(_Server.requests), "v01": _rows(progress_file, 1),
                         "v02": _rows(progress_file, 2)}

    run("translate", "model-one", False, "")
    spine = _spine_positions(progress_file)

    def spine_range(volume, first, last):
        return f"{spine[(volume, first)]}-{spine[(volume, last)]}"

    run("refine_v02_upper", "model-two", True, spine_range(2, 4, CHAPS))
    # Refining the other volume later makes its rows the newer ones for every shared number.
    run("refine_v01", "model-v01", True, spine_range(1, 1, CHAPS))
    run("range_v02", "model-three", True, spine_range(2, 2, CHAPS))
    (work / "results.json").write_text(json.dumps(results), encoding="utf-8")
    os._exit(0)  # the app's pools and client threads are not this test's to wait for


def test_range_multipass_does_not_rerefine_refined_rows(tmp_path):
    pytest.importorskip("ebooklib")
    env = dict(os.environ)
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "OUTPUT_DIRECTORY", "GLOSSARION_LIBRARY_DIR",
                 "GLOSSARION_DATA_DIR"):
        env[name] = str(tmp_path)
    env["PYTHONIOENCODING"] = "utf-8"
    work = tmp_path / "work"
    done = subprocess.run([sys.executable, __file__, str(work)], env=env, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=600)
    assert (work / "results.json").exists(), (done.stdout + done.stderr)[-3000:]
    results = json.loads((work / "results.json").read_text(encoding="utf-8"))

    upper = [f"{num:03d}" for num in range(4, CHAPS + 1)]
    refined_v02 = results["refine_v02_upper"]["v02"]
    assert all(refined_v02[num] == ["completed", "model-two", "refined"] for num in upper), refined_v02

    final = results["range_v02"]
    sent = sorted(mark for kind, marks in final["requests"] for mark in marks if kind == "refine")
    assert sent == ["V2 C002", "V2 C003"], final["requests"]
    for num in upper:
        assert final["v02"][num] == ["completed", "model-two", "refined"], final["v02"]
    for num in ("002", "003"):
        assert final["v02"][num] == ["completed", "model-three", "refined"], final["v02"]
    assert final["v02"]["001"] == ["completed", "model-one", "not_refined"], final["v02"]
    assert all(row == ["completed", "model-v01", "refined"] for row in final["v01"].values()), final["v01"]
    # Out-of-range rows of the other volume were not dropped by the v02 run either.
    assert sorted(results["refine_v02_upper"]["v01"]) == [f"{n:03d}" for n in range(1, CHAPS + 1)]


if __name__ == "__main__":
    _drive(Path(sys.argv[1]))
