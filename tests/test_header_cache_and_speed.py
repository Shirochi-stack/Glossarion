"""Header cache numbering (translated_headers.txt), and the speed fixes around it: the image map repair,
the Interactive Images chapter classification, the header update and the stoppable EPUB write."""
import os
import zipfile

import pytest

import translate_headers_standalone as ths
from test_image_reference_map import inventory, page, sources
import image_reference_map as tracking


def _numbered(*chapters):
    """numbered_source_headers for spine documents given as (basename, header or None)."""
    mapping = {name: title for name, title in chapters if title}
    return ths.numbered_source_headers(mapping, [f"OEBPS/Text/{name}.xhtml" for name, _ in chapters])


def test_numbers_count_only_chapters_with_a_header():
    numbered = _numbered(("notice1", None), ("chapter1", "1. A"), ("notice2", None), ("chapter2", "2. B"))
    assert numbered == {1: ("chapter1", "1. A"), 2: ("chapter2", "2. B")}


def test_cached_entries_follow_their_output_file_when_a_chapter_is_inserted():
    # the cache was written before "chapter0a" was added to the source EPUB
    source = {1: "1. A", 2: "2. B", 3: "3. C"}
    trans = {1: "1. Alpha", 2: "2. Beta", 3: "3. Gamma"}
    outs = {1: "chapter1", 2: "chapter2", 3: "chapter3"}
    numbered = _numbered(("chapter1", "1. A"), ("chapter0a", "1.5 New"), ("chapter2", "2. B"), ("chapter3", "3. C"))
    new_source, new_trans, new_outs = ths.rekey_header_cache(source, trans, outs, numbered)
    assert new_trans == {1: "1. Alpha", 3: "2. Beta", 4: "3. Gamma"}
    assert new_outs == {1: "chapter1", 3: "chapter2", 4: "chapter3"}
    assert set(numbered) - set(new_source) == {2}   # the inserted chapter is the new one to translate


def test_an_entry_whose_source_header_changed_is_left_out():
    numbered = _numbered(("chapter1", "1. 53층"), ("chapter2", "2. B"))
    new_source, new_trans, _ = ths.rekey_header_cache({1: "1. 43층", 2: "2. B"}, {1: "x", 2: "y"},
                                                      {1: "chapter1", 2: "chapter2"}, numbered)
    assert new_trans == {2: "y"} and 1 not in new_source


def test_align_moves_translations_to_this_runs_numbers_and_never_to_another_chapter():
    current = {1: {"filename": "response_chapter1.html", "source_title": "1. A"},
               2: {"filename": "response_chapter0a.html", "source_title": "1.5 New"},
               3: {"filename": "response_chapter2.html", "source_title": "2. B"}}
    aligned = ths.align_cached_headers({1: "1. Alpha", 2: "2. Beta", 9: "lost"}, current,
                                       {1: "chapter1", 2: "chapter2", 9: "chapter9"},
                                       {1: "1. A", 2: "2. B", 9: "9. Z"})
    assert aligned == {1: "1. Alpha", 3: "2. Beta"}
    # an old entry without an output file keeps its number only when it is the same chapter
    assert ths.align_cached_headers({2: "2. Beta"}, current, {}, {2: "2. B"}) == {}


def test_write_header_cache_round_trips_and_marks_missing_translations_failed(tmp_path):
    path = tmp_path / "translated_headers.txt"
    ths.write_header_cache(str(path), {1: "1. A", 2: "2. B"}, {1: "1. Alpha"}, {1: "chapter1", 2: "chapter2"})
    source, trans, outs = ths.load_translations_from_file(str(path), lambda _m: None)
    assert source == {1: "1. A", 2: "2. B"} and trans == {1: "1. Alpha"}
    assert outs == {1: "chapter1", 2: "chapter2"}


def test_a_missing_output_file_is_filled_in_only_when_the_header_matches():
    spine = ["OEBPS/Text/notice.xhtml", "OEBPS/Text/chapter1.xhtml", "OEBPS/Text/chapter2.xhtml"]
    mapping = {"chapter1": "1. A", "chapter2": "2. B"}
    files = ["response_chapter1.html", "response_chapter2.html"]
    # number 2 is spine place 2 (chapter1), whose header is not this entry's: the header decides
    assert ths.discover_output_file(2, "2. B", spine, mapping, files) == "chapter2"
    assert ths.discover_output_file(2, "1. A", spine, mapping, files) == "chapter1"
    assert ths.discover_output_file(1, "9. Unknown", spine, mapping, files) == ""


def _epub(path, chapters):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip")
        zf.writestr("META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                    '<rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        items = "".join(f'<item id="{n}" href="Text/{n}.xhtml" media-type="application/xhtml+xml"/>'
                        for n, _ in chapters)
        refs = "".join(f'<itemref idref="{n}"/>' for n, _ in chapters)
        zf.writestr("OEBPS/content.opf", '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
                    f'{items}</manifest><spine>{refs}</spine></package>')
        for name, title in chapters:
            heading = f"<h1>{title}</h1>" if title else ""
            zf.writestr(f"OEBPS/Text/{name}.xhtml", f"<html><body>{heading}<p>text</p></body></html>")


def test_apply_existing_translations_after_a_chapter_was_added_to_the_source(tmp_path):
    """The reported bug: a chapter added to the source EPUB moved every later cached title one chapter down."""
    epub_path = tmp_path / "book.epub"
    _epub(epub_path, [("chapter1", "1. A"), ("chapter0a", "Notice"), ("chapter2", "2. B"), ("chapter3", "3. C")])
    out = tmp_path / "out"
    out.mkdir()
    for name, title in [("chapter1", "1. Alpha"), ("chapter2", "2. Beta"), ("chapter3", "3. Gamma")]:
        (out / f"response_{name}.html").write_text(f"<html><body><h1>{title}</h1><p>t</p></body></html>",
                                                    encoding="utf-8")
    cache = out / "translated_headers.txt"
    # written by a run before "chapter0a" existed: chapter2 was number 2 then
    ths.write_header_cache(str(cache), {1: "1. A", 2: "2. B", 3: "3. C"},
                           {1: "1. Alpha", 2: "2. Beta", 3: "3. Gamma"},
                           {1: "chapter1", 2: "chapter2", 3: "chapter3"})
    result = ths.apply_existing_translations(str(epub_path), str(out), str(cache), True, lambda _m: None)
    for name, title in [("chapter1", "1. Alpha"), ("chapter2", "2. Beta"), ("chapter3", "3. Gamma")]:
        assert f"<h1>{title}</h1>" in (out / f"response_{name}.html").read_text(encoding="utf-8")
    assert result["response_chapter2.html"] == "2. Beta"


def test_repair_saves_the_image_map_once_for_all_repaired_pages(tmp_path, monkeypatch):
    inventory(tmp_path, {"OEBPS/Images/ill5.jpg": b"old"}, {"ill5.jpg": "Section0005_img_1.jpg"})
    pages = [page(tmp_path, f"response_Section{n:04d}.xhtml", ["Section0005_img_1.jpg"]) for n in range(5, 10)]
    (tmp_path / "response_Plain.xhtml").write_text("<html><body><p>no images</p></body></html>", encoding="utf-8")
    tracking.snapshot_before_refresh(tmp_path)
    inventory(tmp_path, {"OEBPS/Images/ill6.jpg": b"old", "OEBPS/Images/ill5.jpg": b"new"},
              {"ill6.jpg": "Section0006_img_1.jpg", "ill5.jpg": "Section0005_img_1.jpg"})
    saves = []
    real_save = tracking._save
    monkeypatch.setattr(tracking, "_save", lambda folder, data: (saves.append(1), real_save(folder, data)))
    assert tracking.repair_image_references(tmp_path) == 5
    assert all(sources(p) == ["images/Section0006_img_1.jpg"] for p in pages)
    assert len(saves) <= 2   # it was two saves for every repaired page
    state = tracking._load(tmp_path)
    assert state["pages"]["response_Plain.xhtml"] == {} and not state.get("repairs")


def test_a_picture_repeated_on_a_gallery_page_resolves_to_the_copy_the_page_links(tmp_path):
    """A newer EPUB renamed its image files and repeated each chapter picture on a notice page: the old picture
    matches two identical current copies, and the one the chapter already links to is the answer."""
    inventory(tmp_path, {"170.png": b"pic"}, {"170.png": "chapter0001_img_1.png"})
    chapter = page(tmp_path, "response_chapter0001.html", ["chapter0001_img_1.png"])
    tracking.snapshot_before_refresh(tmp_path)
    inventory(tmp_path, {"OEBPS/Images/60.png": b"pic", "OEBPS/Images/179.png": b"pic"},
              {"60.png": "chapter_notice0005_img_1.png", "179.png": "chapter0001_img_1.png"})
    log = []
    assert tracking.repair_image_references(tmp_path, log=log.append) == 0
    assert sources(chapter) == ["images/chapter0001_img_1.png"]
    assert not [line for line in log if "Unresolved" in line]


def test_reextraction_keeps_pictures_the_new_epub_dropped_until_the_chapter_is_retranslated(tmp_path):
    import Chapter_Extractor as ce
    epub_path = tmp_path / "book.epub"
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("META-INF/container.xml",
                    '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
                    '<rootfile full-path="OEBPS/content.opf"/></rootfiles></container>')
        zf.writestr("OEBPS/content.opf",
                    '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
                    '<item id="n" href="Text/chapter_notice0004.xhtml" media-type="application/xhtml+xml"/>'
                    '<item id="c" href="Text/chapter0001.xhtml" media-type="application/xhtml+xml"/>'
                    '</manifest><spine><itemref idref="n"/><itemref idref="c"/></spine></package>')
        zf.writestr("OEBPS/Text/chapter_notice0004.xhtml", "<html><body><p>pictures removed</p></body></html>")
        zf.writestr("OEBPS/Text/chapter0001.xhtml", '<html><body><img src="../Images/179.png"/></body></html>')
        zf.writestr("OEBPS/Images/179.png", b"kept-picture")
    out = tmp_path / "out"
    (out / "images").mkdir(parents=True)
    (out / "images" / "chapter_notice0004_img_1.png").write_bytes(b"removed-picture")
    (out / "images" / "chapter0001_img_1.png").write_bytes(b"kept-picture")
    notice = out / "response_chapter_notice0004.html"
    notice.write_text('<html><body><img src="images/chapter_notice0004_img_1.png"/></body></html>', encoding="utf-8")
    (out / "response_chapter0001.html").write_text(
        '<html><body><img src="images/chapter0001_img_1.png"/></body></html>', encoding="utf-8")
    with zipfile.ZipFile(epub_path) as zf:
        # the dropped picture is kept; the one the new EPUB still has is refreshed as before
        assert ce._unmapped_workspace_image_filenames(zf, str(out)) == {"chapter_notice0004_img_1.png"}
        notice.write_text("<html><body><p>retranslated</p></body></html>", encoding="utf-8")
        assert ce._unmapped_workspace_image_filenames(zf, str(out)) == set()


def test_referencing_pages_are_the_pages_that_name_each_image(tmp_path):
    data = {"version": 1, "parents": {"a": {}, "b": {}, "c": {}}, "current": {}, "pending": False,
            "pages": {"p2": {"x": "a", "y": "b"}, "p1": {"z": "a"}, "p3": {}}}
    tracking._save(tmp_path, data)
    assert [data["parents"][k]["referencing_pages"] for k in "abc"] == [["p1", "p2"], ["p2"], []]


def test_reading_image_links_skips_parsing_and_matches_the_html_parser():
    from bs4 import BeautifulSoup
    html = ('<html><body><p style="background: url(\'../Images/bg.png\')">x</p><img src="../Images/a.jpg"/>'
            '<svg><image xlink:href="../Images/b.jpg"/></svg><img src="https://example.com/c.jpg"/></body></html>')
    expected = [url for url, _ in tracking._references(BeautifulSoup(html, "html.parser"))]
    assert tracking._reference_urls(html) == expected
    assert tracking._reference_urls("<html><body><p>only text</p></body></html>") == []


@pytest.mark.parametrize("html, quick", [
    ("<html><head><title>T</title></head><body><h1>1. Title</h1><p>본문 텍스트</p></body></html>", True),
    ("<html><body><h1>1. Title</h1><img src='a.jpg'/></body></html>", False),
    ("<html><head><title>Only title</title></head><body><h2>Heading</h2><!-- comment text --></body></html>", False),
    ("<html><body><script>var text = 1;</script><p>&nbsp;</p></body></html>", False),
])
def test_quick_body_text_check_agrees_with_the_glossary_classification(tmp_path, html, quick):
    import interactive_images_progress_core as ipc
    from epub_special_files import classify_glossary_html_document
    assert ipc._has_body_text(html.encode("utf-8")) is quick
    path = tmp_path / "response_c.html"
    path.write_text(html, encoding="utf-8")
    ipc._STRUCTURE_CACHE.clear()
    assert ipc._structural_kind(str(path)) == classify_glossary_html_document(html.encode("utf-8"))["structural_kind"]


def test_stop_ends_the_epub_write_and_keeps_the_previous_file(tmp_path):
    import epub_converter as ec
    from ebooklib import epub

    def book():
        b = epub.EpubBook()
        b.set_identifier("id")
        b.set_title("T")
        b.set_language("en")
        chapters = []
        for i in range(12):
            c = epub.EpubHtml(title=f"c{i}", file_name=f"c{i}.xhtml", lang="en")
            c.content = f"<h1>c{i}</h1><p>text</p>"
            b.add_item(c)
            chapters.append(c)
        b.toc = chapters
        b.add_item(epub.EpubNcx())
        b.add_item(epub.EpubNav())
        b.spine = ["nav"] + chapters
        return b

    out = tmp_path / "book.epub"
    ec._write_epub_stoppable(str(out), book(), {"epub3": True}, lambda: False)
    with zipfile.ZipFile(out) as zf:
        assert zf.testzip() is None and "mimetype" in zf.namelist()
    before = out.read_bytes()
    checks = []
    with pytest.raises(ec._EpubWriteStopped):
        ec._write_epub_stoppable(str(out), book(), {"epub3": True},
                                 lambda: checks.append(1) or len(checks) > 5)
    assert out.read_bytes() == before
    assert os.listdir(tmp_path) == ["book.epub"]


def test_an_epub_open_in_another_program_is_overwritten_in_place(tmp_path, monkeypatch):
    """Windows refuses to rename over an open file (WinError 5) but lets it be overwritten."""
    import epub_converter as ec
    from ebooklib import epub
    b = epub.EpubBook()
    b.set_identifier("id")
    b.set_title("T")
    b.set_language("en")
    c = epub.EpubHtml(title="c", file_name="c.xhtml", lang="en")
    c.content = "<h1>c</h1><p>text</p>"
    b.add_item(c)
    b.toc = [c]
    b.add_item(epub.EpubNcx())
    b.add_item(epub.EpubNav())
    b.spine = ["nav", c]
    out = tmp_path / "book.epub"
    out.write_bytes(b"old")

    def refuse(*_args):
        raise PermissionError(5, "Access is denied")

    monkeypatch.setattr(ec.os, "replace", refuse)
    ec._write_epub_stoppable(str(out), b, {"epub3": True}, lambda: False)
    with zipfile.ZipFile(out) as zf:
        assert zf.testzip() is None
    assert os.listdir(tmp_path) == ["book.epub"]


def test_batch_header_prompt_default_keeps_the_chapter_number_entirely_in_the_target_language():
    import metadata_defaults as md

    assert len(md.OLD_BATCH_HEADER_PROMPT) == 420 and len(md.DEFAULT_BATCH_HEADER_PROMPT) == 446
    assert md.DEFAULT_BATCH_HEADER_PROMPT == md.OLD_BATCH_HEADER_PROMPT.replace(
        "- Preserve the chapter number format exactly as shown.\n",
        "- Preserve the chapter number format exactly as shown entirely in {target_lang}.\n")
    fresh = {}
    md.ensure_metadata_prompt_defaults(fresh)
    assert fresh["batch_header_prompt"] == md.DEFAULT_BATCH_HEADER_PROMPT


def test_saved_old_batch_header_default_is_upgraded_but_edited_prompts_stay():
    import metadata_defaults as md

    # config load (ensure_metadata_prompt_defaults): the exact old default, also with CRLF, becomes the new one
    for saved in (md.OLD_BATCH_HEADER_PROMPT, md.OLD_BATCH_HEADER_PROMPT.replace("\n", "\r\n")):
        config = {"batch_header_prompt": saved}
        md.ensure_metadata_prompt_defaults(config)
        assert config["batch_header_prompt"] == md.DEFAULT_BATCH_HEADER_PROMPT
    # the new default and any edited text, even one character different, stay as they are
    for saved in (md.DEFAULT_BATCH_HEADER_PROMPT, md.OLD_BATCH_HEADER_PROMPT + " ", " " + md.OLD_BATCH_HEADER_PROMPT,
                  md.OLD_BATCH_HEADER_PROMPT.replace("accurately", "faithfully"), ""):
        config = {"batch_header_prompt": saved}
        assert md.upgrade_old_batch_header_prompt(config) is False
        md.ensure_metadata_prompt_defaults(config)
        assert config["batch_header_prompt"] == saved
