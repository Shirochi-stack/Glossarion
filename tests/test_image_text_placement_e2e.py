"""Real ``TransateKRtoEN.main()`` runs on a book with image text, against a local fake server.

Reported as "the images are at the bottom but the text is scattered everywhere" and "it translates the
already translated OCR text again if I only retranslate a chapter". Each run is a child process.
"""
import base64
import http.server
import io
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

SRC = Path(os.environ.get("GLOSSARION_TEST_SRC") or Path(__file__).resolve().parents[1] / "src")
sys.path.insert(0, str(SRC))


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    requests = []


def _answer(messages):
    from PIL import Image

    content = messages[-1]["content"]
    text, width = content if isinstance(content, str) else "", None
    if isinstance(content, list):
        for part in content:
            if part.get("type") == "image_url":
                data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                width = Image.open(io.BytesIO(data)).width
            else:
                text += part.get("text") or ""
    whole = json.dumps(messages, ensure_ascii=False)
    if width:
        if "OCR" in whole:
            _Server.requests.append(f"ocr {width}")
            return f"그림 속의 글 PIC{width} 입니다"
        _Server.requests.append(f"picture {width}")
        return f"Picture text DONE{width}."
    pictures, paragraphs = re.findall(r"PIC(\d+)", text), re.findall(r"PARA(\d+)", text)
    retranslated = re.findall(r"DONE(\d+)", text)
    _Server.requests.append("text " + " ".join([f"PIC{n}" for n in pictures] + [f"PARA{n}" for n in paragraphs]
                                               + [f"AGAIN{n}" for n in retranslated]))
    if pictures and not paragraphs:
        # a model that gathers the pictures at the end of its answer
        tags = re.findall(r"<img[^>]*>", text)
        return "\n\n".join([f"Picture text DONE{n}." for n in pictures] + tags)
    return re.sub(r"PARA(\d+)[^<]*", r"Story EN\1.", text)


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        raw = json.dumps({"id": "x", "object": "chat.completion", "model": "m", "created": 1,
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": _answer(body["messages"])}}],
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
    from PIL import Image

    book = epub.EpubBook()
    book.set_identifier("image-text")
    book.set_title("Pictures")
    book.set_language("ko")
    for width in (51, 52, 61, 62, 63):
        buffer = io.BytesIO()
        Image.new("RGB", (width, 40), (width, 90, 120)).save(buffer, "PNG")
        book.add_item(epub.EpubItem(uid=f"i{width}", file_name=f"images/p{width}.png", media_type="image/png",
                                    content=buffer.getvalue()))
    prose = " 그는 천천히 문을 열고 어두운 복도를 따라 걸어갔다. 아무도 그의 발소리를 듣지 못했다."
    mixed = epub.EpubHtml(title="제1장", file_name="chapter_001.xhtml", lang="ko")
    mixed.content = (f"<h1>제1장</h1><p>PARA1{prose}</p><p>PARA2{prose}</p><p><img src='images/p51.png'/></p>"
                     f"<p>PARA3{prose}</p><p><img src='images/p52.png'/></p><p>PARA4{prose}</p>")
    pictures = epub.EpubHtml(title="제2장", file_name="chapter_002.xhtml", lang="ko")
    pictures.content = "".join(f"<p><img src='images/p{w}.png'/></p>" for w in (61, 62, 63))
    for chapter in (mixed, pictures):
        book.add_item(chapter)
    book.toc = (mixed, pictures)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = [mixed, pictures]
    epub.write_epub(str(path), book)


def _drive(work, batch, mode, keep):
    sys.path.insert(0, str(SRC))
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    book = work / "book.epub"
    _write_epub(book)
    server = _Server(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ.update({
        "GLOSSARION_HTTP_LOG": "0", "OUTPUT_DIRECTORY": str(work), "input_path": str(book), "EPUB_PATH": str(book),
        "MODEL": "gpt-4o-mini", "API_KEY": "sk-test", "OPENAI_API_KEY": "sk-test",
        "USE_CUSTOM_OPENAI_ENDPOINT": "1", "OPENAI_CUSTOM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
        "SYSTEM_PROMPT": "Translate.", "USE_MULTI_API_KEYS": "0", "MULTI_API_KEYS": "[]",
        "MAX_OUTPUT_TOKENS": "65536", "BATCH_TRANSLATION": batch, "BATCH_SIZE": "3",
        "SEND_INTERVAL_SECONDS": "0", "IMAGE_API_DELAY": "0", "THREAD_SUBMISSION_DELAY_SECONDS": "0",
        "ENABLE_AUTO_GLOSSARY": "0", "AUTO_GLOSSARY_MODE": "off", "CONTEXTUAL": "0", "RETRY_TRUNCATED": "0",
        "ENABLE_STREAMING": "0", "RETRY_TIMEOUT": "0", "ENABLE_POST_TRANSLATION_SCAN": "0", "SKIP_EPUB_BUILD": "1",
        "ENABLE_IMAGE_TRANSLATION": "1", "OUTPUT_MODE": mode, "VISION_OCR_KEEP_IMAGES": "1" if keep == "keep" else "0",
        "HIDE_IMAGE_TRANSLATION_LABEL": "0" if keep == "labels" else "1",
        "EMERGENCY_IMAGE_RESTORE": "1" if keep == "restore" else "0",
    })
    import TransateKRtoEN

    results = []
    for _ in range(2):
        TransateKRtoEN.main(log_callback=lambda *a: None, stop_callback=lambda: False)
        pages = {}
        for name in sorted((work / "book").glob("*chapter_00*.*html")):
            pages[name.name] = name.read_text(encoding="utf-8")
            name.unlink()  # sends the chapter back to the queue
        results.append({"requests": list(_Server.requests), "pages": pages})
        _Server.requests.clear()
    (work / "results.json").write_text(json.dumps(results), encoding="utf-8")
    os._exit(0)


@pytest.mark.parametrize("batch", ["0", "1"])
@pytest.mark.parametrize("mode, keep", [
    ("vision", "labels"), ("text", "labels"),
    # "Hide labels and remove OCR images" is on by default: reported as "now the images are missing"
    ("vision", "keep"), ("vision", "restore"), ("vision", "hide"),
])
def test_image_text_stays_with_its_image(tmp_path, batch, mode, keep):
    pytest.importorskip("ebooklib")
    env = dict(os.environ)
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "OUTPUT_DIRECTORY", "GLOSSARION_LIBRARY_DIR",
                 "GLOSSARION_DATA_DIR"):
        env[name] = str(tmp_path)
    env["PYTHONIOENCODING"] = "utf-8"
    work = tmp_path / "work"
    done = subprocess.run([sys.executable, __file__, str(work), batch, mode, keep], env=env,
                          capture_output=True, encoding="utf-8", errors="replace", timeout=400)
    log = done.stdout + done.stderr
    assert (work / "results.json").exists(), log[-3000:]
    first, second = json.loads((work / "results.json").read_text(encoding="utf-8"))

    for run in (first, second):
        mixed = next(text for name, text in run["pages"].items() if "001" in name)
        marks = re.findall(r"EN\d|001_img_\d\.png|DONE5\d", mixed)
        expected = ["EN1", "EN2", "001_img_1.png", "DONE51", "EN3", "001_img_2.png", "DONE52", "EN4"]
        if keep == "hide":  # neither setting asks for the pictures
            expected = [mark for mark in expected if "img" not in mark]
        assert marks == expected, mixed
        assert "<details" not in mixed
        assert "OCR" not in mixed  # the kept picture is not the temporary copy the model was shown
        assert not any("AGAIN" in request for request in run["requests"]), run["requests"]
        if keep == "keep":
            pictures = next(text for name, text in run["pages"].items() if "002" in name)
            marks = re.findall(r"002_img_\d\.png|DONE6\d", pictures)
            assert marks == ["002_img_1.png", "DONE61", "002_img_2.png", "DONE62", "002_img_3.png", "DONE63"], pictures

    # the prose is translated again, its finished images are not
    again = [request for request in second["requests"] if re.search(r"5\d|PARA", request)]
    assert again == ["text PARA1 PARA2 PARA3 PARA4"], second["requests"]
    # a page that is only images is translated again when it is asked for (Text mode copies such a page)
    assert mode == "text" or any(re.search(r"6\d", request) for request in second["requests"]), second["requests"]


if __name__ == "__main__":
    _drive(Path(sys.argv[1]), *sys.argv[2:])
