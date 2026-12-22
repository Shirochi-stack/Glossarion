"""The desktop side of video inputs: the two questions, their thread bridge and the video's Progress Manager page."""
from __future__ import annotations

import json
import os
import sys
import threading
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _path in (str(ROOT / "tests"), str(ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

import subtitle_settings as ss  # noqa: E402
import video_subtitle_job as vj  # noqa: E402
from parity import progress_legacy as pl  # noqa: E402
from test_video_subtitle_job import CASES, videos_of  # noqa: E402


@pytest.fixture(autouse=True)
def delete_widgets_after_test():
    from PySide6.QtCore import QCoreApplication, QEvent

    app = pl.qapp()
    before = list(app.topLevelWidgets())
    yield
    vj.set_question(None)
    for widget in app.topLevelWidgets():
        if not any(widget is known for known in before):
            widget.hide()
            widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def window(**config):
    from PySide6.QtWidgets import QWidget

    made = QWidget()
    made.config, made.saved = config, 0

    def save_config(show_message=True):
        made.saved += 1

    made.save_config = save_config
    return made


def test_the_source_dialog():
    import video_subtitle_dialogs as vd

    question = ss.source_question(videos_of(CASES["sources"][4]), ss.load({}))[1]
    question.rows.append(ss.SourceRow("Track 9 · PGS"))
    dialog = vd.SourceDialog(question, window())
    buttons = dialog.choices.buttons()
    assert [button.isEnabled() for button in buttons] == [True, True, False, True]   # pictures can't be picked
    assert dialog.answer() == ss.SourceAnswer(question.selected, "auto", False)
    buttons[-1].click()
    dialog.others.setCurrentIndex(dialog.others.findData("ja"))
    dialog.dont_ask.click()
    assert dialog.answer() == ss.SourceAnswer(ss.TRANSCRIBE, "ja", True)
    # one video: the row is not there, so the saved language stays
    saved = {"video_subtitle_source_language": "ja"}
    single = ss.source_question(videos_of(CASES["sources"][0]), ss.load(saved))[1]
    dialog = vd.SourceDialog(single, window())
    assert dialog.others is None and dialog.answer().other_language == "ja"


def test_the_options_dialog():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog

    import transcription_core
    import video_subtitle_dialogs as vd

    owner = window(output_language="English", video_output_languages=["Korean", "English"])
    dialog = vd.OptionsDialog(ss.options_question(owner.config, ss.load(owner.config), True), owner)
    assert dialog.answer() == ss.OptionsAnswer("local", "auto", "mux", ["Korean", "English"], False)
    tree = dialog.languages
    tree.insertTopLevelItem(0, tree.takeTopLevelItem(1))   # dragged
    tree.itemClicked.emit(tree.topLevelItem(2), 1)         # a click on the name ticks it
    assert dialog.ticked() == ["English", "Korean", tree.topLevelItem(2).text(1)]
    for row in range(3):
        tree.topLevelItem(row).setCheckState(0, Qt.Unchecked)
    dialog.ok.click()
    assert dialog.result() != QDialog.Accepted and dialog.warning.text() == ss.NO_LANGUAGE
    tree.topLevelItem(0).setCheckState(0, Qt.Checked)
    dialog.backends.buttons()[1].click()
    dialog.ok.click()
    assert dialog.result() != QDialog.Accepted and dialog.warning.text() == transcription_core.NO_API_KEYS
    owner.config["transcription_keys"] = [{"model": "groq/whisper-large-v3"}]   # added in the keys window
    dialog.question.api_entry = ss.first_api_entry(owner.config)
    dialog.outputs.buttons()[1].click()
    dialog.ok.click()
    assert dialog.result() == QDialog.Accepted
    assert dialog.answer() == ss.OptionsAnswer("api", "auto", "files", ["English"], False)
    hidden = vd.OptionsDialog(ss.options_question({}, ss.load({}), False), owner)
    assert hidden.backends is None and hidden.answer().backend == "local"


def test_a_worker_asks_on_the_window_thread(monkeypatch):
    import video_subtitle_dialogs as vd
    from hf_search_dialog import install_kobold_confirm

    owner, asked = window(), []

    def shown(dialog):
        asked.append((type(dialog).__name__, threading.current_thread() is threading.main_thread()))
        return 1

    monkeypatch.setattr(vd.SourceDialog, "exec", shown)
    monkeypatch.setattr(vd.OptionsDialog, "exec", shown)
    install_kobold_confirm(owner)
    result = []

    def work():
        settings, choices, changed = vj.ask(owner.config, videos_of(CASES["sources"][0]))
        vj._question[1](changed)
        result.append(choices)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    pl.pump(10, until=lambda: not thread.is_alive(), timeout=20)
    assert asked == [("SourceDialog", True), ("OptionsDialog", True)]
    assert result[0][0].index == 3 and owner.config["video_subtitle_source"] == "existing" and owner.saved == 1


def test_the_progress_manager_shows_a_video(tmp_path, monkeypatch):
    from run_env import RunEnvMixin
    import video_media as vm

    video = tmp_path / "ep01.mkv"
    video.write_text("x", "utf-8")
    folder = tmp_path / "out" / "ep01"
    host = pl.make_host(pl.current_rg(), {"output_directory": str(tmp_path / "out")})
    for name in ("_resolve_translation_output_dir", "_subtitle_zip_output_info"):
        setattr(host, name, types.MethodType(getattr(RunEnvMixin, name), host))
    host.selected_files = [str(video)]
    monkeypatch.delenv("OUTPUT_DIRECTORY", raising=False)

    def opened():
        host.force_retranslation()
        made = host._multi_file_retranslation_dialog
        pl.pump(10, until=lambda: not made._multi_file_tabs_building, timeout=20)
        return made

    before = opened()
    assert before.windowTitle() == "Progress Manager" and before._pm_file_combo.count() == 1
    assert before._pm_translation_stack.widget(0).shown == []

    settings = ss.VideoSettings(languages=["English", "Korean"])
    vj.begin(str(folder), str(video), ss.TRANSCRIBE, settings)
    (folder / "source").mkdir()
    (folder / "source/ep01.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", "utf-8")
    vj.change_record(str(folder), lambda r: (
        r["source"].update(state="transcribed", file="ep01.srt"),
        r.update(parts=[{"start": 0, "end": 60, "status": "done", "cues": [[1000, 2000, "Hi"]]},
                        {"start": 60, "end": 90, "status": "failed", "error": "HTTP 500"}]),
        r["languages"][0].update(status="done", file="ep01.en.srt")))
    made = opened()
    combo = made._pm_file_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["🎬 ep01.mkv", "ep01.mkv · English", "ep01.mkv · Korean"]
    assert opened() is made   # the same pages: the window is kept
    page = made._pm_translation_stack.widget(0)
    texts = [(page.rows.topLevelItem(i).text(0).strip(), page.rows.topLevelItem(i).text(1))
             for i in range(page.rows.topLevelItemCount())]
    assert texts == [("Subtitles", "✅ Transcribed"), ("Audio part 1 · 0:00 to 1:00", "✅ Done"),
                     ("Audio part 2 · 1:00 to 1:30", "❌ Failed"), ("English", "✅ Done"), ("Korean", "⬜ Pending"),
                     ("Output: Video with translated subtitles added (no re-encode)", "⬜ Pending")]
    assert not page.parts.isEnabled() and not page.languages.isEnabled() and page.output.isEnabled()
    page.rows.topLevelItem(1).setSelected(True)
    assert page.parts.isEnabled()
    page.parts.click()
    record = vj.load_record(str(folder))
    assert record["parts"][0] == {"start": 0, "end": 60, "status": "pending"} and record["parts"][1]["status"] == "failed"
    assert record["source"]["state"] == "pending" and record["languages"][0]["status"] == "pending"
    vj.change_record(str(folder), lambda r: r["languages"][0].update(status="done"))
    page.refresh()
    page.rows.clearSelection()
    page.rows.topLevelItem(3).setSelected(True)
    page.languages.click()
    assert vj.load_record(str(folder))["languages"][0]["status"] == "pending"
    # the output again: refused while a job runs, else written from the finished languages
    vj.change_record(str(folder), lambda r: r["languages"][0].update(status="done"))
    (folder / "ep01.en.srt").write_text("1\n00:00:01,000 --> 00:00:02,000\nHi\n", "utf-8")
    muxed = []
    monkeypatch.setattr(vm, "probe", lambda path, cancel=None: vm.MediaInfo(path=path, streams=[
        vm.Stream(index=0, position=0, kind="video", codec="h264", language="", title="", flags=())]))
    monkeypatch.setattr(vm, "mux", lambda info, tracks, out, container="same", **kw: muxed.append(
        [track.language for track in tracks]) or Path(out).write_text("video", "utf-8"))
    monkeypatch.setattr(host, "_is_any_process_running", lambda: True, raising=False)
    page.refresh()
    assert not page.output.isEnabled()
    page.make_output()
    assert muxed == []
    monkeypatch.setattr(host, "_is_any_process_running", lambda: False, raising=False)
    page.refresh()
    page.output.click()
    assert muxed == [["English"]] and vj.load_record(str(folder))["output"]["file"] == "ep01.translated.mkv"
    assert json.dumps(vj.stage_rows(str(folder), vj.load_record(str(folder)))[-1], ensure_ascii=False).count("Video written") == 1