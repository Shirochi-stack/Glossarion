"""The Enhanced (html2text) refinement texts are two editable prompts, not fixed sentences.

``refinement_enhanced_system_prompt`` / ``refinement_enhanced_user_prefix`` (defaults: the former fixed texts).
What is saved is what is sent, a blank one sends nothing, and the Refinement Prompt dialog's Reset puts the
default back. The request test runs the real ``TransateKRtoEN.main()`` in a child process (like
test_multipass_keeps_refined_rows) against a local fake OpenAI-compatible server.
"""
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

SYSTEM_KEY, PREFIX_KEY = "refinement_enhanced_system_prompt", "refinement_enhanced_user_prefix"
SYSTEM_ENV, PREFIX_ENV = SYSTEM_KEY.upper(), PREFIX_KEY.upper()

#: The texts that were fixed in the code before 2026-12-22, word for word.
FORMER_SYSTEM = (
    "For this request, the input is the translated chapter converted through the Enhanced html2text extraction "
    "path, so it may be markdown/plain text with preserved HTML snippets such as images or ruby. Refine that "
    "markdown/plain text directly, preserve its structure and any embedded valid HTML snippets, and return only "
    "the refined markdown/plain text. Do not wrap it in a full HTML document.")
FORMER_PREFIX = ("Refine only this enhanced extraction markdown/plain text. Return only the refined markdown/plain "
                 "text.\n\n")


def test_defaults_are_the_former_fixed_texts():
    import refinement_prompts
    import settings_schema

    assert refinement_prompts.DEFAULT_REFINEMENT_ENHANCED_SYSTEM_PROMPT == FORMER_SYSTEM
    assert refinement_prompts.DEFAULT_REFINEMENT_ENHANCED_USER_PREFIX == FORMER_PREFIX
    assert settings_schema.effective_default(SYSTEM_KEY) == FORMER_SYSTEM
    assert settings_schema.effective_default(PREFIX_KEY) == FORMER_PREFIX


@pytest.mark.parametrize("config, expected", [
    ({}, (FORMER_SYSTEM, FORMER_PREFIX)),
    ({SYSTEM_KEY: "Mine {target_lang}", PREFIX_KEY: " Only this:\n\n"}, ("Mine {target_lang}", " Only this:\n\n")),
    ({SYSTEM_KEY: "", PREFIX_KEY: ""}, ("", "")),
])
def test_a_run_exports_the_saved_texts(tmp_path, monkeypatch, config, expected):
    from _headless_env import run_envs

    env = run_envs(tmp_path, monkeypatch, config)["translation"]
    assert (env[SYSTEM_ENV], env[PREFIX_ENV]) == expected


# ----------------------------------------------------------------- the request
class _Handler(http.server.BaseHTTPRequestHandler):
    refinements = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        refine = any("TRANSLATED" in str(m["content"]) for m in body["messages"])
        if refine:
            _Handler.refinements.append(body["messages"])
        word = "REFINED" if refine else "TRANSLATED"
        reply = "\n\n".join(f"{word} line {i}, he walked down the dark hall." for i in range(8))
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
    book.set_identifier("enhanced-refinement")
    book.set_title("Enhanced")
    book.set_language("ko")
    item = epub.EpubHtml(uid="c1", title="제1화", file_name="c001.xhtml", lang="ko")
    item.content = "<h1>제1화</h1>" + "".join(
        f"<p>그는 천천히 문을 열고 어두운 복도를 따라 걸어갔다. {k}</p>" for k in range(8))
    book.add_item(item)
    book.toc = (item,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = [item]
    epub.write_epub(str(path), book)


CASES = {
    "default": {},
    "custom": {SYSTEM_ENV: "Markdown into {target_lang}.", PREFIX_ENV: "Only this:\n\n\n"},
    "blank": {SYSTEM_ENV: "", PREFIX_ENV: ""},
}


def _drive(work):
    """Child process: translate and Full-refine a one-chapter book with Enhanced extraction, once per case."""
    work.mkdir(parents=True, exist_ok=True)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    os.environ.update({
        "GLOSSARION_HTTP_LOG": "0", "API_KEY": "sk-test", "OPENAI_API_KEY": "sk-test", "MODEL": "model-one",
        "USE_CUSTOM_OPENAI_ENDPOINT": "1", "OPENAI_CUSTOM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1",
        "SYSTEM_PROMPT": "Translate.", "OUTPUT_LANGUAGE": "German", "MAX_OUTPUT_TOKENS": "65536",
        "COMPRESSION_FACTOR": "1.0", "SEND_INTERVAL_SECONDS": "0", "THREAD_SUBMISSION_DELAY_SECONDS": "0",
        "ENABLE_AUTO_GLOSSARY": "0", "AUTO_GLOSSARY_MODE": "off", "CONTEXTUAL": "0", "RETRY_TRUNCATED": "0",
        "ENABLE_STREAMING": "0", "RETRY_TIMEOUT": "0", "ENABLE_POST_TRANSLATION_SCAN": "0", "SKIP_EPUB_BUILD": "1",
        "USE_MULTI_API_KEYS": "0", "MULTI_API_KEYS": "[]", "MULTIPASS_MODE": "1", "MULTIPASS_REFINEMENT_MODE": "full",
        "TEXT_EXTRACTION_METHOD": "enhanced", "USE_HTML2TEXT": "1", "REFINEMENT_SYSTEM_PROMPT": "BASE",
        "REFINEMENT_USER_PROMPT": "",
    })
    import TransateKRtoEN

    results = {}
    for name, case in CASES.items():
        folder = work / name
        folder.mkdir()
        os.chdir(folder)
        book = folder / "book.epub"
        _write_epub(book)
        for key in (SYSTEM_ENV, PREFIX_ENV):
            os.environ.pop(key, None)
        os.environ.update({"OUTPUT_DIRECTORY": str(folder), "input_path": str(book), "EPUB_PATH": str(book), **case})
        _Handler.refinements.clear()
        TransateKRtoEN.main(log_callback=lambda *a: None, stop_callback=lambda: False)
        results[name] = list(_Handler.refinements)
    (work / "results.json").write_text(json.dumps(results), encoding="utf-8")
    os._exit(0)  # the app's pools and client threads are not this test's to wait for


def test_the_configured_texts_are_what_the_refinement_request_carries(tmp_path):
    pytest.importorskip("ebooklib")
    pytest.importorskip("html2text")
    # only what a process needs to start: a setting another test left in os.environ is not this test's input
    env = {k: v for k, v in os.environ.items() if k.upper() in ("SYSTEMROOT", "PATH", "PATHEXT", "COMSPEC", "WINDIR",
                                                                "PYTHONPATH", "LD_LIBRARY_PATH", "TEMP", "TMP", "TMPDIR")}
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "OUTPUT_DIRECTORY", "GLOSSARION_LIBRARY_DIR",
                 "GLOSSARION_DATA_DIR"):
        env[name] = str(tmp_path)
    env["PYTHONIOENCODING"] = "utf-8"
    work = tmp_path / "work"
    done = subprocess.run([sys.executable, __file__, str(work)], env=env, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=600)
    assert (work / "results.json").exists(), (done.stdout + done.stderr)[-3000:]
    results = json.loads((work / "results.json").read_text(encoding="utf-8"))

    texts = {}
    for name, requests in results.items():
        assert len(requests) == 1, (name, requests)
        assert [m["role"] for m in requests[0]] == ["system", "user"], requests[0]
        texts[name] = tuple(m["content"] for m in requests[0])
    source = texts["blank"][1]
    assert source.startswith("TRANSLATED line 0"), source  # nothing in front of the chapter text
    assert texts == {
        "default": (f"BASE\n\n{FORMER_SYSTEM}", FORMER_PREFIX + source),
        "custom": ("BASE\n\nMarkdown into German.", "Only this:\n\n\n" + source),
        "blank": ("BASE", source),
    }


# ----------------------------------------------------------------- the desktop dialog
@pytest.fixture
def enhanced_tab(monkeypatch):
    """TranslatorGUI's real Refinement Prompt dialog on its Enhanced tab, the two texts edited."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QPushButton, QTabWidget, QTextEdit, QWidget

    app = QApplication.instance() or QApplication([])
    import qt_widget_helpers
    import review_dialog
    from test_refinement_prompt_profiles import _placeholder_members, _refinement_dialog_method

    monkeypatch.setattr(qt_widget_helpers, "saved_beep", lambda: None)
    monkeypatch.setattr(review_dialog, "confirm_prompt_profile_action", lambda *_: True)

    class Owner(QWidget):
        def __init__(self):
            super().__init__()
            self.config, self.base_dir = {}, ""
            self.default_refinement_enhanced_system_prompt = FORMER_SYSTEM
            self.default_refinement_enhanced_user_prefix = FORMER_PREFIX
            self.refinement_enhanced_system_prompt = "Edited system"
            self.refinement_enhanced_user_prefix = "Edited prefix\n"

        def save_config(self, show_message=True):
            pass

        def append_log(self, text):
            pass

        def _update_refinement_prompt_button_style(self):
            pass

    Owner.show_refinement_prompt_dialog = _refinement_dialog_method()
    for name, value in _placeholder_members().items():
        setattr(Owner, name, value)
    owner = Owner()
    owner.show_refinement_prompt_dialog()
    dialog = owner._refinement_prompt_dialog
    tabs = dialog.findChild(QTabWidget)
    tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Enhanced"))
    system, prefix = tabs.currentWidget().findChildren(QTextEdit)
    yield owner, system, prefix, {b.text(): b for b in dialog.findChildren(QPushButton)}
    dialog.close()
    dialog.deleteLater()
    owner.deleteLater()
    for _ in range(3):  # a dialog left to the end of the session crashes Linux CI at exit
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_dialog_saves_blank_texts_as_blank(enhanced_tab):
    owner, system, prefix, buttons = enhanced_tab
    assert (system.toPlainText(), prefix.toPlainText()) == ("Edited system", "Edited prefix\n")
    system.setPlainText("New system")
    prefix.setPlainText("New prefix\n\n")
    buttons["💾 Save"].click()
    assert (owner.config[SYSTEM_KEY], owner.config[PREFIX_KEY]) == ("New system", "New prefix\n\n")
    system.clear()
    prefix.clear()
    buttons["💾 Save"].click()
    assert (owner.config[SYSTEM_KEY], owner.config[PREFIX_KEY]) == ("", "")
    assert (owner.refinement_enhanced_system_prompt, owner.refinement_enhanced_user_prefix) == ("", "")


@pytest.mark.parametrize("label", ["🔄 Reset to Default", "🔄 Reset All to Default"])
def test_dialog_reset_restores_the_defaults(enhanced_tab, label):
    owner, system, prefix, buttons = enhanced_tab
    buttons[label].click()
    assert (system.toPlainText(), prefix.toPlainText()) == (FORMER_SYSTEM, FORMER_PREFIX)
    buttons["💾 Save"].click()
    assert (owner.config[SYSTEM_KEY], owner.config[PREFIX_KEY]) == (FORMER_SYSTEM, FORMER_PREFIX)


if __name__ == "__main__":
    _drive(Path(sys.argv[1]))
