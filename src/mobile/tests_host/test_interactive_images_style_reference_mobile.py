"""Tools > Interactive Images > Characters on the Flet app: the Art style reference card (the desktop Characters
page's Art style box): the dropdown with the shared choices, the thumbnail of the chosen picture, and Your own image
copied into the app's data folder (a picked file's path may not last on a phone).

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_style_reference_mobile.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")

import interactive_images_core as core  # noqa: E402


def _base():
    name = "_glossarion_interactive_images_base"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_interactive_images_mobile.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _screen(tmp_path, picks=None, store=None):
    base = _base()
    files = base._u7()._tools().FakeFiles(picks=picks or [])
    screen, ctx, store, jobs = base._screen(tmp_path, files=files, store=store)
    ctx.data_dir = str(tmp_path / "appdata")
    return screen, ctx, store


def test_the_card_shows_the_shared_choices_and_the_default_picture(tmp_path):
    async def scenario():
        screen, ctx, store = _screen(tmp_path)
        try:
            dropdown = screen.style_ref_dropdown
            assert [(o.key, o.text) for o in dropdown.options] == list(core.STYLE_REFERENCE_OPTIONS[:-1])
            assert dropdown.value == "halgakos_human" and not screen.style_ref_pick.visible
            # the card is on the Characters page, before the book's own art-style images
            card = next(c for c in screen.characters_bottom if getattr(c, "key", "") == "ix-style-card")
            assert card is not None
            data = await screen.load_style_thumb()
            assert data and screen.style_ref_thumb.content.src == data
            assert screen.style_ref_thumb.tooltip.endswith("halgakos_human.jpg")
            # another built-in picture: stored at once under the shared desktop key, its own thumbnail
            assert await screen.set_style_reference("lilith") == "lilith"
            assert store[core.STYLE_REFERENCE_KEY] == "lilith"
            assert screen.style_ref_thumb.tooltip.endswith("lilith.jpg") and screen.style_ref_thumb.content.src
            assert await screen.set_style_reference("none") == "none"
            assert store[core.STYLE_REFERENCE_KEY] == "none" and not screen.style_ref_thumb.visible
            assert core.style_reference_file(store) is None
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_your_own_image_is_copied_into_the_app_data_folder(tmp_path):
    own = tmp_path / "picked.png"
    own.write_bytes(_base()._png())

    async def scenario():
        screen, ctx, store = _screen(tmp_path, picks=[[str(own)]])
        try:
            # chosen with no file yet: the picker opens and the copy is remembered
            assert await screen.set_style_reference("custom") == "custom"
            stored = store[core.STYLE_REFERENCE_PATH_KEY]
            assert stored == os.path.join(ctx.data_dir, core.STYLE_REFERENCE_FOLDER, "art_style_reference.png")
            assert Path(stored).read_bytes() == own.read_bytes()
            assert store[core.STYLE_REFERENCE_KEY] == "custom" and screen.style_ref_pick.visible
            assert screen.style_ref_thumb.content.src
            # the picked file may go away (a phone's cache): the copy still works
            own.unlink()
            assert core.style_reference_file(store) == stored
            # no file picked (cancelled): nothing changes
            assert await screen.pick_style_reference() is None
            assert store[core.STYLE_REFERENCE_PATH_KEY] == stored
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_file_that_is_no_picture_is_refused(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_text("not a picture", encoding="utf-8")

    async def scenario():
        screen, ctx, store = _screen(tmp_path, picks=[[str(bad)]])
        try:
            assert await screen.pick_style_reference() is None
            assert not store.get(core.STYLE_REFERENCE_PATH_KEY)
            assert any("Not a PNG, JPEG or WebP image" in note for note in ctx.notes)
        finally:
            screen.dispose()

    asyncio.run(scenario())


def test_a_missing_own_image_shows_as_not_found(tmp_path):
    async def scenario():
        store = {core.STYLE_REFERENCE_KEY: "custom", core.STYLE_REFERENCE_PATH_KEY: str(tmp_path / "gone.png")}
        screen, ctx, store = _screen(tmp_path, store=store)
        try:
            assert await screen.load_style_thumb() is None
            assert screen.style_ref_thumb.content.value == "Image not found"
        finally:
            screen.dispose()

    asyncio.run(scenario())
