"""Image translations stay at their images, and a retranslated chapter does not translate them again."""
import contextlib
import io
import os
import re
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("bs4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image

import TransateKRtoEN as tk
import image_translator as it

PAGE = (
    "<html><head><title>t</title></head><body><h1>Chapter 1</h1>"
    "<p>First paragraph of the story text.</p><p><img src=\"images/a.png\"/></p>"
    "<p>Second paragraph of the story text.</p><p><img src=\"images/b.png\"/></p>"
    "<p>Third paragraph of the story text.</p></body></html>"
)


class _Vision:
    """translate_image() stand-in: one translation per picture."""

    def __init__(self, root):
        self.output_dir = str(root)
        self.images_dir = str(root / "images")
        self.ocr_dir = str(root / "OCR")
        self.calls = []
        os.makedirs(self.images_dir, exist_ok=True)
        for name in ("a.png", "b.png"):
            Image.new("RGB", (4, 4)).save(os.path.join(self.images_dir, name))

    def extract_images_from_chapter(self, html):
        return it.ImageTranslator.extract_images_from_chapter(self, html)

    def set_current_chapter(self, n):
        pass

    def translate_image(self, path, context="", check_stop_fn=None, combined_ocr_prefix=""):
        name = os.path.basename(path)
        self.calls.append(name)
        return (f'<div class="image-with-translation"><img src="images/{name}"/>'
                f'<div class="image-translation"><p>TEXT OF {name}</p></div></div>')

    def load_progress(self):
        return {}

    def save_translation_log(self, *a):
        pass


@pytest.fixture
def planned(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_API_DELAY", "0")
    monkeypatch.delenv("OUTPUT_MODE", raising=False)
    monkeypatch.delenv("HIDE_IMAGE_TRANSLATION_LABEL", raising=False)

    def run(page=PAGE):
        plan = tk.ImageTranslationPlan()
        vision = _Vision(tmp_path)
        body, translations = tk.process_chapter_images(page, 1, vision, plan=plan)
        return plan, body, translations
    return run


def _order(html, *needles):
    places = [html.index(n) for n in needles]
    assert places == sorted(places), html


def test_the_text_request_never_gets_image_translations(planned):
    plan, body, translations = planned()
    assert len(translations) == 2
    assert "TEXT OF a.png" in body
    assert "TEXT OF" not in plan.page_html
    assert plan.page_html.count("<img") == 2
    assert plan.has_text()


def test_each_translation_is_put_under_its_image(planned):
    plan, _, _ = planned()
    out = plan.place(plan.page_html.replace("paragraph", "PARAGRAPH"))
    _order(out, "First PAR", "images/a.png", "TEXT OF a.png", "Second PAR", "images/b.png", "TEXT OF b.png", "Third PAR")
    assert out.count("<img") == 2


def test_images_the_model_dropped_go_back_between_the_same_paragraphs(planned):
    plan, _, _ = planned()
    out = plan.place(re.sub(r"<p><img[^>]*></p>", "", plan.page_html))
    _order(out, "First par", "TEXT OF a.png", "Second par", "TEXT OF b.png", "Third par")


def test_neighbouring_images_keep_their_order_when_one_is_dropped(planned):
    page = PAGE.replace('<p>Second paragraph of the story text.</p>', '')
    for dropped in ("a.png", "b.png"):
        plan, _, _ = planned(page)
        out = plan.place(re.sub(rf'<p><img src="images/{dropped}"/></p>', "", plan.page_html))
        _order(out, "First par", "TEXT OF a.png", "TEXT OF b.png", "Third par")


def test_a_page_without_body_tag_gets_each_translation_once(planned):
    page = re.search(r"<body>(.*)</body>", PAGE).group(1)
    plan, _, _ = planned(page)
    out = plan.place(plan.page_html)
    assert out.count("TEXT OF a.png") == 1 and out.count("<img") == 2
    _order(out, "First par", "TEXT OF a.png", "Second par")


def test_the_same_picture_twice(planned):
    plan, body, _ = planned(PAGE.replace("b.png", "a.png"))
    for html in (body, plan.place(plan.page_html)):
        assert html.count("TEXT OF a.png") == 2
        assert [m.start() for m in re.finditer("TEXT OF a.png", html)][1] > html.index("Second par")


def test_inline_pictures_are_not_sent_as_text_and_come_back(planned):
    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, "PNG")
    import base64
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    plan, _, translations = planned(PAGE.replace("images/b.png", data))
    assert len(translations) == 2
    assert "base64" not in plan.page_html
    out = plan.place(plan.page_html)
    _order(out, "Second par", "TEXT OF datauri", "Third par")
    assert "inline-image-" not in out


def test_an_image_only_page_has_no_text_left(planned):
    plan, _, _ = planned('<html><body><p><img src="images/a.png"/></p></body></html>')
    assert not plan.has_text()


# --- several pictures read and translated as one text (Vision mode) ---------------------------

SOURCE = '<img src="1.png" />\nfirst source text\n\n<img src="2.png" />\nsecond source text\n\n<img src="3.png" />\nthird source text'


def test_combined_text_in_place_is_left_alone():
    done = SOURCE.replace("source", "translated")
    assert tk._keep_combined_images_in_place(done, SOURCE) == done


@pytest.mark.parametrize("answer", [
    'AAAA first\n\nBBBB second\n\nCCCC third\n\n<img src="1.png"/>\n<img src="2.png"/>\n<img src="3.png"/>',
    'AAAA first\n\nBBBB second\n\nCCCC third',
    '<img src="1.png"/>\n<img src="1.png"/>\nAAAA first\n\n<img src="3.png"/>\nBBBB second\n\nCCCC third',
    '<p>AAAA first</p><p>BBBB second</p><p>CCCC third</p><p><img src="1.png"/></p><p><img src="2.png"/></p><p><img src="3.png"/></p>',
])
def test_combined_text_scattered_images_go_back(answer):
    out = tk._keep_combined_images_in_place(answer, SOURCE)
    assert out.count("<img") == 3, out
    _order(out, "1.png", "AAAA", "2.png", "BBBB", "3.png", "CCCC")


def test_combined_text_with_other_paragraph_count():
    answer = 'AAAA one\n\nAAAA two\n\nBBBB one\n\nBBBB two\n\nCCCC one\n\nCCCC two\n\n<img src="1.png"/><img src="2.png"/><img src="3.png"/>'
    out = tk._keep_combined_images_in_place(answer, SOURCE)
    _order(out, "1.png", "AAAA one", "AAAA two", "2.png", "BBBB one", "BBBB two", "3.png", "CCCC one")


# --- reuse of finished image translations -----------------------------------------------------

class _Client:
    model = "m"

    def set_output_filename(self, name):
        pass


@pytest.fixture
def translator(tmp_path, monkeypatch):
    for key in ("MODEL", "TEXT_EXTRACTION_METHOD", "EXTRACTION_MODE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("RETRY_TRUNCATED", "0")
    sent = []
    reply = {"text": "Hello there", "finish": "stop"}

    def send(client, messages, *a, **k):
        sent.append(messages)
        return reply["text"], reply["finish"]

    monkeypatch.setattr(it, "send_text_with_interrupt", send)
    t = it.ImageTranslator(_Client(), str(tmp_path), system_prompt="SYS")
    monkeypatch.setattr(t, "_prepare_vision_ocr_translation_prompt", lambda text, stop: t.system_prompt)
    return t, sent, reply


def test_same_image_text_is_not_translated_twice(translator):
    t, sent, _ = translator
    assert t._translate_ocr_text("source text", "", None) == "Hello there"
    with t.reusing_saved_translations(True):
        assert t._translate_ocr_text("source text", "", None) == "Hello there"
        assert len(sent) == 1
        t.system_prompt = "OTHER"  # another prompt, glossary entry or language asks again
        t._translate_ocr_text("source text", "", None)
        assert len(sent) == 2
    # a page that is only images is translated anew
    t._translate_ocr_text("source text", "", None)
    assert len(sent) == 3


def test_truncated_image_translation_is_not_reused(translator):
    t, sent, reply = translator
    reply["finish"] = "length"
    with t.reusing_saved_translations(True):
        t._translate_ocr_text("source text", "", None)
        t._translate_ocr_text("source text", "", None)
    assert len(sent) == 2


def test_saved_ocr_text_belongs_to_one_image(translator):
    t, _, _ = translator
    t._save_ocr_text("text of ten", kind="single", image_basename="page_img_10.png", image_idx=10, chapter_num=1)
    assert t._load_saved_ocr_text(kind="single", image_basename="page_img_1.png", image_idx=1, chapter_num=1) is None
    # the same picture saved under another place is still found
    assert t._load_saved_ocr_text(kind="single", image_basename="page_img_10.png", image_idx=9, chapter_num=1) == "text of ten"


def test_pages_with_prose_reuse_and_image_pages_do_not(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_API_DELAY", "0")
    vision = _Vision(tmp_path)
    flags = []

    @contextlib.contextmanager
    def scope(enabled):
        flags.append(enabled)
        yield
    vision.reusing_saved_translations = scope
    tk.process_chapter_images(PAGE, 1, vision)
    tk.process_chapter_images('<body><h1>Title</h1><img src="images/a.png"/></body>', 1, vision)
    assert flags == [True, True, False]
