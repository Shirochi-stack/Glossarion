"""The subtitle style and the output formats: the cases Rust and the desktop's TypeScript pass too."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import subtitle_style as st  # noqa: E402

CASES = json.loads((ROOT / "tests/fixtures/subtitle_style_cases.json").read_text("utf-8"))


@pytest.mark.parametrize("case", CASES["editor"], ids=range(len(CASES["editor"])))
def test_the_editor(case):
    assert st.editor_values(case["line"]) == case["values"]
    line = st.with_values(case["line"], case["change"])
    assert line == case["result"] and st.with_values(line, st.editor_values(line)) == line
    assert st.summary("custom", line) == case["summary"] and st.active_style("custom", line) == case["active"]
    assert st.active_style("custom", line, True) == line   # "Override styles" takes the plain style too
    assert st.active_style("keep", line, True) == "" and st.summary("keep", line) == st.KEEP_SUMMARY
    assert set(case["values"]) == {key for key, _label, _kind in st.EDITOR_FIELDS}


def test_the_styles_of_a_file(tmp_path):
    for case in CASES["styles"]:
        assert [list(row) for row in st.styles_of(case["text"])] == case["styles"]
    path = tmp_path / "mine.ass"
    path.write_text(CASES["texts"]["ass"], "utf-16")
    assert [name for name, _line in st.load_styles(str(path))] == ["Default", "Sign"]
    path.write_text("no styles", "utf-8")
    with pytest.raises(ValueError, match="mine.ass has no styles"):
        st.load_styles(str(path))


@pytest.mark.parametrize("case", CASES["conversions"], ids=lambda c: f"{c['source']}-{c['format']}-{c['style'][7:14]}")
def test_conversions(case):
    text = CASES["texts"][case["source"]]
    style = st.active_style("custom", case["style"], case["override"])
    made = st.convert(text, case["extension"], case["format"], style, case["override"])
    assert made == (text if case.get("unchanged") else case["text"], case["to"])


def test_a_styled_vtt_in_a_video():
    for case in CASES["video_tracks"]:
        assert st.video_track(case["source"], case["style"]) == case["text"]


def test_what_a_format_keeps():
    kept = {fmt: [key for key, _label, _kind in st.EDITOR_FIELDS if st.applies(key, fmt)] for fmt in ("ass", "srt", "vtt")}
    assert len(kept["ass"]) == len(st.EDITOR_FIELDS) and kept["srt"] == ["bold", "italic", "underline", "color"]
    assert "box" in kept["vtt"] and "size" not in kept["vtt"]
    # what a styled VTT brings into a video is what the editor offers for VTT
    look = st.with_values(CASES["conversions"][1]["style"], {"box": True, "outline_opacity": 40})
    track = next(line for line in st.video_track("WEBVTT\n", look).split("\n") if line.startswith("Style:"))
    plain = st.editor_values("")
    assert {key for key, value in st.editor_values(track).items() if value != plain[key]} <= set(kept["vtt"])
    assert set(st.NOTES) == set(dict(st.FORMATS))


def test_the_settings_schema_says_the_same():
    import settings_schema
    import subtitle_settings as ss

    labels = {"ask_again": ss.ASK_AGAIN_LABEL, "source": ss.SOURCE_LABEL, "source_language": ss.LANGUAGE_LABEL,
              "output_format": ss.FORMAT_LABEL, "override_styles": st.OVERRIDE_LABEL, "style": st.STYLE_LABEL}
    for name, label in labels.items():
        spec = settings_schema.spec("video_subtitle_" + name)
        assert spec.label == label.rstrip(":") and spec.section == "other.subtitles"
    for name, tip in (("ask_again", ss.ASK_AGAIN_TIP), ("source", ss.SOURCE_TIP), ("source_language", ss.LANGUAGE_TIP),
                      ("output_format", ss.FORMAT_TIP), ("override_styles", " ".join(st.OVERRIDE_TIP.split()))):
        assert settings_schema.spec("video_subtitle_" + name).tooltip == tip
    assert settings_schema.spec(st.FORMAT_KEY).choices == st.FORMATS
    assert settings_schema.spec("video_output_container").choices == ss.CONTAINERS


def test_a_font_file(tmp_path):
    with pytest.raises(ValueError, match="font.ttf is not a font file"):
        (tmp_path / "font.ttf").write_text("x")
        st.font_family(str(tmp_path / "font.ttf"))
    fonts = sorted((ROOT / "src").glob("**/*.ttf")) + sorted((ROOT / "rust").glob("**/*.ttf"))
    if fonts:
        assert st.font_family(str(fonts[0]))