"""Auto Redaction: listed words go out as <Context_0001> and come back; the glossary is left alone."""
import json
import os
import types

import pytest

import auto_redaction as ar


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setenv("CONFIG_FILE", str(path))
    stamp = [1_000_000_000]

    def write(**values):
        path.write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
        stamp[0] += 10
        os.utime(path, (stamp[0], stamp[0]))
    return write


def _redact(words, *texts):
    messages = [{"role": "user", "content": text} for text in texts]
    out, redaction = ar.redact_with(ar.compile_words(words), messages)
    return [m["content"] for m in out], redaction


def test_words_become_placeholders_and_come_back_exactly():
    text = "<p>김철수는 Annual Ann, john\n smith, JOHN &lt;John&gt;</p>"
    (out,), redaction = _redact(["김철수", "Ann", "John Smith", "John"], text)
    for gone in ("김철수", "Ann,", "john", "JOHN", "John"):
        assert gone not in out
    assert "Annual" in out and ">는" in out          # a whole Latin word; a Korean particle stays
    assert redaction.count == 5
    assert redaction.restore(out) == text


@pytest.mark.parametrize("form", ["&lt;Context_{n:04d}&gt;", "<context_{n}>", "< Context_{n:04d} >", "Context_{n:04d}",
                                  "<Context_{n:04d}></Context_{n:04d}>", "\\u003cContext_{n:04d}\\u003e"])
def test_changed_placeholders_are_restored(form):
    _, redaction = _redact(["비밀단어"], "비밀단어")
    number, = redaction.mapping
    assert redaction.restore(form.format(n=number)) == "비밀단어"
    assert redaction.restore("<Context_99999999>") == "<Context_99999999>"


def test_literal_placeholders_tags_and_glossary_blocks_stay():
    ar.register_glossary_text("* 용사이름 = Hero")
    text = "<Context_0001> <title>Title</title> 용사이름\n\n* 용사이름 = Hero"
    (out,), redaction = _redact(["title", "용사이름"], text)
    assert out.startswith("<Context_0001> <title><Context_") and out.endswith("\n\n* 용사이름 = Hero")
    assert redaction.count == 2
    assert redaction.restore(out) == text


def test_a_word_keeps_its_number_between_requests():
    (first,), _ = _redact(["유나"], "유나 왔다")
    (second,), _ = _redact(["유나", "민수"], "민수, 유나")
    assert first.split()[0] in second


def test_word_list_rules(tmp_path):
    words = []
    assert ar.add_word(words, "  John   Smith ") and words == ["John Smith"]
    assert not ar.add_word(words, "john smith") and not ar.add_word(words, " ")
    assert ar.merge_word_lines(words, ["#tag\n", "\n", "JOHN SMITH\n", "서울\n"]) == (2, 1)
    assert ar.edit_word(words, "서울", "부산") and not ar.edit_word(words, "부산", "#TAG")
    for encoding in ("utf-8", "utf-8-sig", "utf-16"):
        path = tmp_path / f"{encoding}.txt"
        path.write_text("서울\n두 단어\n", encoding=encoding)
        assert [ar.clean_word(line) for line in ar.read_word_file(path)] == ["서울", "두 단어"]


def test_off_by_default_and_skips_the_glossarys_requests(config):
    messages = [{"role": "user", "content": "김철수"}]
    config(auto_redaction_words=["김철수"])
    assert ar.redact_messages(messages) == (messages, None)
    config(auto_redaction_words=["김철수"], auto_redaction_enabled=True)
    assert ar.redact_messages(messages, "glossary") == (messages, None)
    out, redaction = ar.redact_messages(messages, "translation")
    assert "김철수" not in out[0]["content"] and messages[0]["content"] == "김철수"
    assert ar.restore_saved(out[0]["content"], json.loads(json.dumps(redaction.saved()))) == "김철수"
    config(auto_redaction_words=[], auto_redaction_enabled=True)
    assert ar.redact_messages(messages) == (messages, None)


def _client(monkeypatch, reply, context="translation"):
    import unified_api_client as uac

    client = uac.UnifiedClient.__new__(uac.UnifiedClient)
    client.context = context
    monkeypatch.setattr(uac.UnifiedClient, "_get_thread_local_client", lambda self: types.SimpleNamespace())
    sent = []

    def respond(self, messages, *args, **kwargs):
        sent.append(messages)
        return reply(messages)
    monkeypatch.setattr(uac.UnifiedClient, "_get_response_once", respond)
    monkeypatch.setattr(uac.UnifiedClient, "_sign_in_scope", lambda self: __import__("contextlib").nullcontext())
    return uac, client, sent


def test_the_client_sends_placeholders_and_returns_the_words(config, monkeypatch):
    config(auto_redaction_words=["김철수"], auto_redaction_enabled=True)
    raw = {"parts": [{"text": "김철수 전"}]}
    messages = [{"role": "system", "content": "Translate 김철수"},
                {"role": "assistant", "content": "", "_raw_content_object": raw},
                {"role": "user", "content": [{"type": "text", "text": "김철수 왔다"},
                                             {"type": "image_url", "image_url": {"url": "data:김철수"}}]}]
    import unified_api_client as uac_module
    uac, client, sent = _client(monkeypatch, lambda m: uac_module.UnifiedResponse(
        content=m[2]["content"][0]["text"] + "!", finish_reason="stop",
        raw_content_object={"parts": [{"text": m[2]["content"][0]["text"]}]}))
    response = client._get_response(messages, 0.3, 100, None, "r")
    out = sent[0]
    assert "김철수" not in json.dumps([out[0], out[1], out[2]["content"][0]], ensure_ascii=False)
    assert out[1]["content"].endswith(" 전") and "_raw_content_object" not in out[1]
    assert out[2]["content"][1] == messages[2]["content"][1]
    assert len(out) == 3                                    # nothing is added to the request
    assert response.content == "김철수 왔다!"
    assert response.raw_content_object["parts"][0]["text"] == "김철수 왔다"
    assert messages[0]["content"] == "Translate 김철수"      # the caller's messages are not changed


def test_a_broken_off_stream_hands_over_the_real_words(config, monkeypatch):
    config(auto_redaction_words=["김철수"], auto_redaction_enabled=True)
    import unified_api_client as uac_module

    def fail(messages):
        raise uac_module.UnifiedClientError("cut", details={"partial_content": messages[0]["content"]})
    _uac, client, _sent = _client(monkeypatch, fail)
    with pytest.raises(uac_module.UnifiedClientError) as error:
        client._get_response([{"role": "user", "content": "김철수 왔다"}], 0.3, 100, None, "r")
    assert error.value.details["partial_content"] == "김철수 왔다"


def test_async_batches_restore_from_the_job(monkeypatch):
    core = pytest.importorskip("async_batch_core")
    owner = next(c for c in vars(core).values() if isinstance(c, type) and "retrieve_results" in vars(c))
    out, redaction = ar.redact_with(ar.compile_words(["김철수"]), [{"role": "user", "content": "김철수 왔다"}])
    job = types.SimpleNamespace(provider="openai", output_file="f", status=core.AsyncAPIStatus.COMPLETED, metadata=json.loads(json.dumps(
        {"chapter_mapping": {"c1": {"auto_redaction": redaction.saved()}}})))
    processor = owner.__new__(owner)
    processor.jobs = {"j": job}
    monkeypatch.setattr(owner, "_retrieve_openai_results",
                        lambda self, job: [{"custom_id": "c1", "content": out[0]["content"]},
                                           {"custom_id": "c2", "content": "plain"}])
    assert [r["content"] for r in processor.retrieve_results("j")] == ["김철수 왔다", "plain"]


def test_the_glossary_of_a_translation_prompt_is_registered(config):
    """Every place that puts a glossary into a prompt marks it as one."""
    import pathlib
    src = pathlib.Path(ar.__file__).parent
    for name in ("TransateKRtoEN.py", "image_job.py", "manga_translator.py", "manga_editor_core.py", "async_batch_core.py"):
        assert "register_glossary_text(" in (src / name).read_text(encoding="utf-8"), name


@pytest.mark.parametrize("word, text, sent", [
    ("나는 문을 열었다.", "<p>나는 <b>문을</b> 열었다.</p>", "<p>#</p>"),
    ("漢字を読む", "<p><ruby>漢字<rt>かんじ</rt></ruby>を読む</p>", "<p>#</p>"),
    ("を読む漢字", "<p>を読む<ruby>漢字<rt>かんじ</rt></ruby></p>", "<p>#</p>"),
    ("A & B 회사", "<p>A &amp; B 회사</p>", "<p>#</p>"),
    ("하나 둘", "<p>하나&nbsp;<b>둘</b></p>", "<p>#</p>"),
    # not across paragraphs, and never half of a tag pair
    ("김철수", "<p>김</p><p>철수</p>", "<p>김</p><p>철수</p>"),
    ("나다", "<i>가나</i>다", "<i>가나</i>다"),
])
def test_a_whole_line_is_found_with_markup_in_it(word, text, sent):
    redaction = ar.Redaction(ar.compile_words([word]))
    out = redaction.redact(text)
    number = next(iter(redaction.mapping), 0)
    assert out == sent.replace("#", f"<Context_{number:04d}>")
    assert redaction.restore(out) == text


def test_lines_added_in_a_reader():
    config = {ar.WORDS_KEY: ["Seoul"]}
    lines = ["  김철수가  말했다. ", "seoul", ""]
    assert ar.add_lines(config, lines) == (1, 1)
    assert config == {ar.WORDS_KEY: ["김철수가 말했다.", "Seoul"]}          # the switch is not touched
    assert ar.add_lines(config, lines) == (0, 2)
    assert ar.added_message(["가 나"], 1, True) == "Added to auto redaction: 가 나"
    assert ar.added_message(["가 나"], 1, False).endswith("(Auto Redaction is off in Settings)")
    assert ar.added_message(["가 나"], 0, True) == "Already in the redaction list: 가 나"
    assert ar.added_message(["a", "b"], 2, True) == "Added 2 lines to auto redaction"
    assert ar.added_message([" "], 0, True) == "There is no text here to add"


def test_a_mark_is_the_inverse_of_the_page():
    assert ar.mark_colours("#1e1e1e") == ("#e1e1e1", "#1e1e1e")
    assert ar.mark_colours("#f4ecd8") == ("#0b1327", "#f4ecd8")
    assert ar.mark_colours("#808080")[0] == "#000000" and ar.mark_colours("#707070")[0] == "#ffffff"
    assert ar.mark_colours(None) == ar.mark_colours("#1e1e1e")


def test_the_words_a_reader_marks():
    words = ["Ann", "이서연", "Ann Lee"]
    assert ar.marked_words({ar.ENABLED_KEY: True, ar.WORDS_KEY: words}) == words
    assert ar.marked_words({ar.ENABLED_KEY: False, ar.WORDS_KEY: words}) == []   # they are sent: no mark
    text = "ann  lee met Annual Ann. 이서연은"
    assert [text[a:b] for a, b in ar.mark_ranges(text, words)] == ["ann  lee", "Ann", "이서연"]
    assert ar.mark_ranges(text, []) == []


def test_the_pyside6_reader_saves_the_line():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt
    from PySide6.QtWidgets import QApplication, QTextBrowser, QWidget

    import epub_library

    app = QApplication.instance() or QApplication([])

    class Gui(QWidget):
        config = {}
        saves = []

        def save_config(self, show_message=True):
            self.saves.append(dict(self.config))

    class Reader(QWidget):
        _config = {}
        _chrome_palette = lambda self: None
        _get_theme = lambda self: {"bg": "#faf9f6"}
        _redaction_config = epub_library.EpubReaderDialog._redaction_config
        _mark_redacted_words = epub_library.EpubReaderDialog._mark_redacted_words
        _show_reader_note = epub_library.EpubReaderDialog._show_reader_note
        _redact_line_at = epub_library.EpubReaderDialog._redact_line_at
        _add_redaction_lines = epub_library.EpubReaderDialog._add_redaction_lines

    gui = Gui()
    reader = Reader(gui)
    browser = reader._reader = reader._reader_stack = QTextBrowser(reader)
    gui.config = {ar.ENABLED_KEY: True}
    try:
        browser.resize(600, 300)
        gui.setAttribute(Qt.WA_DontShowOnScreen, True)
        gui.show()                        # a hidden page has no layout
        browser.setHtml("<p>첫 <b>줄</b>입니다.</p><p>둘째 줄<br>셋째 줄</p>")
        app.processEvents()
        cursor = browser.document().find("셋째")
        cursor.clearSelection()
        reader._redact_line_at(browser, browser.cursorRect(cursor).center())
        assert gui.saves[-1] == {ar.ENABLED_KEY: True, ar.WORDS_KEY: ["셋째 줄"]}
        # feedback: a message on the page, and the line marked
        assert reader._reader_note.isVisibleTo(reader) and "셋째 줄" in reader._reader_note.text()
        marks = browser.extraSelections()
        assert [m.cursor.selectedText() for m in marks] == ["셋째 줄"]
        assert marks[0].format.background().color().name() == ar.mark_colours("#faf9f6")[0]
        reader._redact_line_at(browser, QPoint(30, browser.cursorRect(browser.document().find("첫")).center().y()))
        assert gui.config[ar.WORDS_KEY] == ["첫 줄입니다.", "셋째 줄"] == reader._config[ar.WORDS_KEY]
        browser.selectAll()
        reader._redact_line_at(browser, QPoint(5, 5))
        assert gui.config[ar.WORDS_KEY] == ["둘째 줄", "첫 줄입니다.", "셋째 줄"]
    finally:
        gui.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


def test_the_desktop_window(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

    import multi_api_key_manager as manager

    app = QApplication.instance() or QApplication([])
    saves = []
    gui = types.SimpleNamespace(config={}, save_config=lambda **kwargs: saves.append(dict(gui.config)),
                                _auto_redaction_btn=QPushButton())
    manager.open_auto_redaction(gui)   # Other Settings' button and the EPUB reader's menu
    dialog = gui._auto_redaction_dialog
    manager.open_auto_redaction(gui)
    assert gui._auto_redaction_dialog is dialog and dialog.isVisible()
    try:
        assert not dialog.enable_cb.isChecked() and dialog.patterns == []
        path = tmp_path / "words.txt"
        path.write_text("John Smith\n서울\njohn smith\n", encoding="utf-8")
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
        dialog._load_patterns_from_file()
        assert dialog.patterns == ["John Smith", "서울"]          # the case is kept
        dialog.enable_cb.setChecked(True)
        dialog._save_and_close()
        assert saves[-1] == {"auto_redaction_words": ["John Smith", "서울"], "auto_redaction_enabled": True}
        assert gui._auto_redaction_btn.text() == ar.button_text(True)
    finally:
        dialog.deleteLater()
        gui._auto_redaction_btn.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
