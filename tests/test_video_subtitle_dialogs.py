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


def test_the_options_dialog(monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog

    import subtitle_style_dialog as sd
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
    # the style editor's answer goes with the others
    style = {"video_subtitle_style_mode": "custom", "video_subtitle_style": "Style: Default,Impact,72"}
    monkeypatch.setattr(sd, "edit_style", lambda parent, values, output_format: {**values, **style})
    dialog.style_row.button.click()
    assert dialog.style_row.text.text() == "Impact 72, #FFFFFF, outline 3"
    assert dialog.answer().style == {**ss.style_values(ss.load({})), **style}
    hidden = vd.OptionsDialog(ss.options_question({}, ss.load({}), False), owner)
    assert hidden.backends is None and hidden.answer().backend == "local"


def test_the_style_editor(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    import subtitle_style as st
    import subtitle_style_dialog as sd

    owner = window()
    owner.setStyleSheet("QSpinBox { background: red; } QLabel { color: white; }")
    dialog = sd.StyleDialog(ss.style_values(ss.load({})), "same", owner)
    assert "SpinBox" not in dialog.styleSheet() and not dialog.form.isEnabled()
    assert dialog.values() == ss.style_values(ss.load({}))
    dialog.mode.setCurrentIndex(1)
    assert dialog.form.isEnabled() and dialog.note.text() == st.NOTES["same"]
    dialog.fields["size"].setValue(72)
    dialog.fields["bold"].click()
    dialog.fields["alignment"].setCurrentIndex(7)
    dialog.override.click()
    values = dialog.values()
    shown = st.editor_values(values["video_subtitle_style"])
    assert (shown["size"], shown["bold"], shown["alignment"]) == (72, True, 8)
    assert values["video_subtitle_style_mode"] == "custom" and values["video_subtitle_override_styles"] is True
    # "Load ASS style": a file with two styles asks which
    styles = json.loads((ROOT / "tests/fixtures/subtitle_style_cases.json").read_text("utf-8"))["texts"]["ass"]
    (tmp_path / "mine.ass").write_text(styles, "utf-8")
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: (a[3][1], True))
    dialog.use_style_file(str(tmp_path / "mine.ass"))
    assert dialog.line == st.with_values(st.load_styles(str(tmp_path / "mine.ass"))[1][1], {})
    said = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, text: said.append(text))
    (tmp_path / "font.ttf").write_text("x")
    dialog.use_font_file(str(tmp_path / "font.ttf"))
    assert said == [st.ERR_FONT.format(name="font.ttf")] and not dialog.values()["video_subtitle_font_file"]
    monkeypatch.setattr(st, "font_family", lambda path: "My Font")
    dialog.use_font_file(str(tmp_path / "font.ttf"))
    assert dialog.values()["video_subtitle_font_file"].endswith("font.ttf")
    assert st.editor_values(dialog.line)["font"] == "My Font"
    dialog.reset.click()
    assert dialog.values()["video_subtitle_style"] == ""
    dialog.preview.grab()
    # what a format drops is grey
    srt = sd.StyleDialog({**values}, "srt", owner)
    assert srt.fields["bold"].isEnabled() and not srt.fields["size"].isEnabled() and not srt.override.isEnabled()


def test_the_settings_section(monkeypatch):
    import other_settings
    import subtitle_style_dialog as sd
    import video_subtitle_dialogs as vd

    owner = window(output_language="English")
    for name in ("_create_styled_checkbox", "_disable_spinbox_mousewheel"):
        setattr(owner, name, types.MethodType(getattr(other_settings, name), owner))
    monkeypatch.setattr(other_settings, "_create_preview_pool_button",
                        lambda gui, pool, text, tooltip=None, parent=None: sd.StyleDialog._button(pool + text, lambda: None))
    section = other_settings._create_subtitles_section(owner, owner)
    config = owner.config
    assert section.title() == ss.SECTION_TITLE and owner.video_subtitle_ask_again_checkbox.isChecked()
    assert owner.video_output_languages_label.text() == "the output language (English)"
    assert not owner.video_container_warning_label.isHidden()
    owner.video_subtitle_ask_again_checkbox.click()
    for combo, row in ((owner.video_subtitle_source_combo, 2), (owner.video_subtitle_source_language_combo, 1),
                       (owner.video_output_container_combo, 1), (owner.video_subtitle_output_format_combo, 2)):
        combo.setCurrentIndex(row)
    assert config["video_subtitle_ask_again"] is False and config["video_subtitle_source"] == "transcribe"
    assert config["video_subtitle_source_language"] == ss.audio_languages()[1][0]
    assert config["video_output_container"] == "mkv" and owner.video_container_warning_label.isHidden()
    monkeypatch.setattr(vd.LanguagesDialog, "exec", lambda dialog: (
        dialog.languages.topLevelItem(1).setCheckState(0, _checked()), vd.QDialog.Accepted)[1])
    owner.video_output_languages_btn.click()
    assert len(config["video_output_languages"]) == 2
    beeps = []
    monkeypatch.setattr(vd, "saved_beep", lambda: beeps.append(1))
    languages = vd.LanguagesDialog(config, owner)
    for row in range(2):
        languages.languages.topLevelItem(row).setCheckState(0, vd.Qt.Unchecked)
    languages.ok.click()   # nothing ticked: it says so and stays open
    assert languages.result() != vd.QDialog.Accepted and languages.warning.text() == ss.NO_LANGUAGE and not beeps
    languages.languages.topLevelItem(0).setCheckState(0, vd.Qt.Checked)
    languages.ok.click()
    assert languages.result() == vd.QDialog.Accepted and beeps == [1]
    assert owner.video_output_languages_label.text() == ", ".join(config["video_output_languages"])
    asked = []
    monkeypatch.setattr(sd, "edit_style", lambda parent, values, output_format: (
        asked.append(output_format), {**values, "video_subtitle_style_mode": "custom"})[1])
    owner.video_subtitle_style_row.button.click()
    assert asked == ["ass"] and config["video_subtitle_style_mode"] == "custom"
    # a question's answers show here too
    vd.install(owner, lambda function, _default: function)
    vj._question[1]({"video_output_mode": "files", "video_subtitle_style_mode": "keep"})
    assert owner.video_output_mode_combo.currentData() == "files"
    assert owner.video_subtitle_style_row.text.text() == "the subtitles' own look"


def test_the_ocr_settings(monkeypatch):
    import other_settings
    import qt_widget_helpers
    import subtitle_ocr as so
    import subtitle_style_dialog as sd

    owner = window(qa_scan_keys=[{"api_key": "k", "model": "gpt-4o"}, {"api_key": "k", "model": "deepseek-chat"}])
    for name in ("_create_styled_checkbox", "_disable_spinbox_mousewheel"):
        setattr(owner, name, types.MethodType(getattr(other_settings, name), owner))
    pools = []
    asked = []
    monkeypatch.setattr(qt_widget_helpers, "open_qa_prompt_editor",
                        lambda _parent, _title, label, text, default, on_save, *, second, about: (
                            asked.append((label, text == default, second[0], second[1] == second[2], about)),
                            on_save(label, second[0])))
    monkeypatch.setattr(other_settings, "_create_preview_pool_button", lambda gui, pool, text, tooltip=None, parent=None: (
        pools.append((pool, text)), sd.StyleDialog._button(text, lambda: None))[1])
    owner.section = other_settings._create_subtitles_section(owner, owner)
    config, models = owner.config, owner.video_ocr_model_combo
    assert ("qa_scan", so.KEYS_BUTTON) in pools

    def rows():
        return [(models.itemData(row), models.itemText(row)) for row in range(models.count())]

    assert rows() == so.model_choices(config) + [("custom", so.CUSTOM_LABEL)] and "video_ocr_model" not in config
    # what Vision Keys uses can always be set, also while a model on this computer reads
    assert owner.video_ocr_language_combo.isEnabled() and owner.video_ocr_prompts_btn.isEnabled()
    assert owner.video_ocr_workers_spin.isEnabled() and owner.video_ocr_delay_spin.isEnabled()
    # the dialog's stylesheet restyles a plain QSpinBox: both are the same kind
    assert type(owner.video_ocr_workers_spin) is type(owner.video_ocr_delay_spin)
    owner.video_ocr_language_combo.setCurrentIndex(owner.video_ocr_language_combo.findData("japanese"))
    models.setCurrentIndex(models.findData("pool:gpt-4o"))
    assert (config["video_ocr_model"], config["video_ocr_language"]) == ("pool:gpt-4o", "japanese")
    detector = owner.video_ocr_checkboxes["video_ocr_use_detector"]
    assert not detector.isEnabled() and not owner.video_ocr_language_combo.isEnabled()
    owner.video_ocr_workers_spin.setValue(9)
    owner.video_ocr_delay_spin.setValue(1.5)
    for box in owner.video_ocr_checkboxes.values():
        assert box.isChecked()
        box.setChecked(False)
    owner.video_ocr_prompts_btn.click()
    assert asked == [(so.SYSTEM_PROMPT_LABEL, True, so.USER_PROMPT_LABEL, True, so.PROMPTS_TIP)]
    assert config["video_ocr_workers"] == 9 and isinstance(config["video_ocr_workers"], int)
    assert so.load(config) == so.OcrSettings("pool:gpt-4o", "japanese", False, False, False, False, so.SYSTEM_PROMPT_LABEL,
                                             so.USER_PROMPT_LABEL, 9, 1.5)
    # a model of the user's own
    edit = owner.video_ocr_custom_edit
    models.setCurrentIndex(models.findData("custom"))
    assert not edit.isHidden() and config["video_ocr_model"] == "pool:gpt-4o"
    edit.setText("just-a-name")
    edit.editingFinished.emit()
    assert owner.video_ocr_custom_error.text() == so.ERR_CUSTOM_ID and not owner.video_ocr_custom_error.isHidden()
    edit.setText("https://huggingface.co/me/ocr/tree/main/ja")
    edit.editingFinished.emit()
    assert config["video_ocr_model"] == "hf:me/ocr/ja" and models.currentText() == "Hugging Face: me/ocr/ja"
    assert edit.isHidden() and owner.video_ocr_custom_error.isHidden() and detector.isEnabled() is True
    # another window changed the settings
    config["video_ocr_model"] = "auto"
    owner._refresh_subtitles_section()
    assert models.currentData() == "auto" and owner.video_ocr_workers_spin.value() == 9


def _checked():
    from PySide6.QtCore import Qt

    return Qt.Checked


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
    assert made is before   # the button never builds a video's window again: it gets the new languages
    pl.pump(10, until=lambda: len(made._tab_data) == 2, timeout=20)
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
    # picture subtitles: their own row and button
    vj.change_record(str(folder), lambda r: (
        r["languages"][0].update(status="done"), r["source"]["choice"].update(kind="ocr", index=1),
        r.update(parts=[], pictures=[{"start": 0, "end": 1, "file": "0.png", "status": "done", "text": "Hi", "error": ""}])))
    page.refresh()
    assert page.rows.topLevelItem(1).text(0) == "Subtitle pictures" and page.parts.isHidden()
    assert not page.pictures.isHidden() and page.pictures.isEnabled()
    page.pictures.click()
    record = vj.load_record(str(folder))
    assert record["pictures"][0]["status"] == record["languages"][0]["status"] == "pending"
    vj.change_record(str(folder), lambda r: (r.pop("pictures"), r["source"]["choice"].update(kind="transcribe")))
    page.refresh()
    assert page.pictures.isHidden() and not page.parts.isHidden()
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