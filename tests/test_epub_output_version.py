"""The compiled EPUB's package version and navigation for each EPUB Layout / NCX-only setting.

User report (Rust GUI): the translated EPUB came out as EPUB 2 where PySide6 gives EPUB 3, with the
EPUB Layout setting on Auto. PySide6's compile (ebooklib) always writes ``<package version="3.0">``
with ``dcterms:modified`` and ``toc.ncx``; the layout mode only chooses the ``Text/`` folder (Auto:
``Text/`` hrefs in the source OPF manifest) and ``nav.xhtml`` is left out when navigation is
NCX-only (``FORCE_NCX_ONLY`` or the ``Text/`` layout). The Rust test
``package_is_epub3_for_every_layout_like_pyside`` (glossarion-core ``epub_compiler.rs``) asserts
the same matrix on the same two sources.

Run (repository root)::

    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests/test_epub_output_version.py
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import epub_converter  # noqa: E402

_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="{version}" unique-identifier="uid">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Book</dc:title><dc:language>zh</dc:language><dc:identifier id="uid">x</dc:identifier></metadata>
<manifest>{nav}<item id="c1" href="{dir}chapter1.xhtml" media-type="application/xhtml+xml"/>
<item id="c2" href="{dir}chapter2.xhtml" media-type="application/xhtml+xml"/></manifest>
<spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>
"""


def _workspace(root: Path, source_epub3: bool) -> Path:
    if source_epub3:
        opf = _OPF.format(version="3.0", dir="",
                          nav='<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>')
    else:
        opf = _OPF.format(version="2.0", dir="Text/",
                          nav='<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>')
    root.mkdir()
    (root / "content.opf").write_text(opf, encoding="utf-8")
    for i in (1, 2):
        (root / f"response_chapter{i}.html").write_text(
            f"<html><head><title>Chapter {i}</title></head><body><h1>Chapter {i}</h1><p>Text {i}.</p></body></html>",
            encoding="utf-8",
        )
    return root


@pytest.mark.parametrize("force_ncx", [True, False])
@pytest.mark.parametrize("mode", ["auto", "epub2", "epub3"])
@pytest.mark.parametrize("source_epub3", [False, True])
def test_package_is_always_epub3(tmp_path, monkeypatch, source_epub3, mode, force_ncx):
    monkeypatch.setenv("EPUB_LAYOUT_MODE", mode)
    monkeypatch.setenv("FORCE_NCX_ONLY", "1" if force_ncx else "0")
    monkeypatch.setenv("DISABLE_AUTOMATIC_COVER_CREATION", "1")
    compiler = epub_converter.EPUBCompiler(str(_workspace(tmp_path / "book", source_epub3)),
                                           log_callback=lambda _msg: None)
    compiler.compile()
    assert compiler.last_epub_output_path
    with zipfile.ZipFile(compiler.last_epub_output_path) as book:
        names = book.namelist()
        opf = book.read("EPUB/content.opf").decode("utf-8")
    assert re.search(r'<package[^>]*\bversion="3\.0"', opf), opf
    assert "dcterms:modified" in opf
    assert any(n.endswith("toc.ncx") for n in names)
    text_dir = mode == "epub2" or (mode == "auto" and not source_epub3)
    assert any("/Text/" in n for n in names) == text_dir
    assert any(n.endswith("nav.xhtml") for n in names) == (not (force_ncx or text_dir))
