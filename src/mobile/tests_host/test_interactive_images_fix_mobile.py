"""Gallery › picture viewer › 🛠 Fix this image… on mobile (the desktop ``FixImageDialog`` / ``start_fix``): the
viewer's chapter-picture buttons in the desktop order, the Fix sheet's presets (built-ins editable in place with
💾 Save, Reset to default, your own presets saved and deleted), and the job: exactly the box text goes to the image
model through the shared ``interactive_images_runner.fix_image``, Stop leaves the picture unchanged.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_interactive_images_fix_mobile.py
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import os
import sys
import threading
import types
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
import interactive_images_runner as runner  # noqa: E402
from glossarion_mobile.ui.library import thumbs  # noqa: E402

HANDS = "Hands and fingers"


def _load(name, file):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _base():
    return _load("_glossarion_interactive_images_mobile", "test_interactive_images_mobile.py")


def _solid(color, size=(8, 8)):
    from io import BytesIO

    from PIL import Image
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _pixel(path):
    from PIL import Image
    with Image.open(path) as picture:
        return picture.convert("RGB").getpixel((1, 1))


class Painter:
    """A recording image client (tests/test_interactive_images_fix.py's): answers with ``reply``; ``on_send`` runs
    while the request is in flight."""

    def __init__(self, reply=None, on_send=None):
        self.reply = reply if reply is not None else _solid((250, 250, 250))
        self.on_send = on_send
        self.sent: list = []

    def factory(self, kind, model, config, output_dir):
        painter = self

        class Client:
            def __init__(self):
                self.tls = threading.local()
                self._forced_image_output_aspect_ratio = "unset"

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, temperature=None, max_tokens=None, context=None):
                painter.sent.append({"kind": kind, "model": model, "context": context, "messages": messages})
                if painter.on_send is not None:
                    painter.on_send()
                self.tls._last_generated_image_bytes = painter.reply
                return "", "stop"

        return Client()


def _sent_text(painter):
    content = painter.sent[-1]["messages"][-1]["content"]
    return [part["text"] for part in content if part.get("type") == "text"]


def _run_job(spec, config, painter, monkeypatch, *, stop_on_send=False, env=None):
    from glossarion_mobile import job_kinds

    monkeypatch.setattr(runner, "_default_client_factory", painter.factory)
    monkeypatch.setattr(runner, "configure_image_key_pool", lambda config, log: None)
    u7 = _base()._u7()
    owner = types.SimpleNamespace(config=config)
    job = u7.FakeCtx(owner, params=spec.params, inputs=spec.inputs, config=config,
                     host=types.SimpleNamespace(emit=lambda kind, **data: None))
    job.stop = False
    if stop_on_send:
        painter.on_send = lambda: setattr(job, "stop", True)
    if env is not None:
        painter_send = painter.on_send

        def record():
            env.append(os.environ.get("SEND_INTERVAL_SECONDS"))
            if painter_send is not None:
                painter_send()
        painter.on_send = record
    return job, job_kinds.get_kind("interactive_images").run(job)


def _gallery(tmp_path, **kwargs):
    from glossarion_mobile.ui.tools.interactive_images import fix_image_submitter

    base = _base()
    holder: dict = {}

    async def fix(image, prompt):   # the Tools screen's submitter on the gallery's own ctx (its FakeJobs)
        return await fix_image_submitter(holder["ctx"], holder["folder"], "Gallery", "bid1")(image, prompt)

    gallery, ctx, folder = base._gallery(tmp_path, fix_image=fix, **kwargs)
    holder.update(ctx=ctx, folder=str(folder))
    ctx.store.update(base.CONFIG)
    return gallery, ctx, folder


# ---------------------------------------------------------------------------------------------
# The viewer's buttons
# ---------------------------------------------------------------------------------------------

def test_the_viewer_shows_fix_this_image_in_the_desktop_order(tmp_path):
    async def regenerate(image):
        return "job-r"

    async def scenario():
        gallery, ctx, _folder = _gallery(tmp_path, regenerate_image=regenerate, open_chapter=lambda image: None)
        await gallery.load()
        first = next(i for i in gallery.visible() if i.kind == "image")
        viewer = gallery.open_viewer(first)
        row = [c for c in viewer.column.controls[-1].controls if c.visible]
        # Go to chapter, Fix this image…, Regenerate image, Delete … Save image…, Close (the desktop ImageViewerDialog)
        assert row[:4] == [viewer.chapter_button, viewer.fix_button, viewer.regenerate_image_button,
                           viewer.delete_button]
        assert row[-1] is viewer.save_button and viewer.column.controls[0].controls[-1] is viewer.close_button
        assert viewer.fix_button.content == "🛠 Fix this image…" and not viewer.fix_button.disabled
        sheet = viewer.fix_image()
        assert sheet is gallery.fix_sheet and sheet.file == first.file
        sheet.close()
        # a GIF: Fix is there but off, with the reason
        viewer.show_image(dataclasses.replace(first, media="gif"))
        assert viewer.fix_button.visible and viewer.fix_button.disabled
        assert "GIF" in viewer.fix_button.tooltip and viewer.fix_image() is None
        viewer.close()
        # no fix job (another host): hidden
        plain = _base()._gallery(tmp_path / "other")[0]
        await plain.load()
        other = plain.open_viewer(next(i for i in plain.visible() if i.kind == "image"))
        assert not other.fix_button.visible
        other.close()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------------------------
# The Fix sheet's presets
# ---------------------------------------------------------------------------------------------

def test_the_fix_sheet_edits_a_built_in_in_place_and_resets_it(tmp_path):
    async def scenario():
        gallery, ctx, _folder = _gallery(tmp_path)
        await gallery.load()
        sheet = gallery.fix_image(next(i for i in gallery.visible() if i.kind == "image"))
        names = [o.text for o in sheet.preset_dd.options]
        assert names == core.fix_preset_names({}) and sheet.preset_name() == core.fix_default_preset()
        sheet.select(HANDS)
        default = core.fix_builtin_presets()[HANDS]
        assert sheet.text() == default and sheet.delete_button.disabled
        assert sheet.reset_button.visible and sheet.reset_button.disabled      # equal to the built-in: off
        sheet.editor.value = "Five fingers on each hand, please."
        sheet._update_reset()
        assert not sheet.reset_button.disabled                                 # the box differs: on
        assert sheet.keep_text()
        assert ctx.store[core.FIX_BUILTIN_OVERRIDES_KEY] == {HANDS: "Five fingers on each hand, please."}
        assert ctx.store.get(core.FIX_USER_PRESETS_KEY, {}) == {}             # no copy as one of yours
        sheet.select(core.fix_default_preset())
        sheet.select(HANDS)
        assert sheet.text() == "Five fingers on each hand, please." and not sheet.reset_button.disabled
        assert sheet.reset_preset()
        assert sheet.text() == default and sheet.reset_button.disabled
        assert ctx.store[core.FIX_BUILTIN_OVERRIDES_KEY] == {}
        # an own preset: no Reset to default, 🗑 on
        assert await sheet.save_preset("My hands") == "My hands"
        assert ctx.store[core.FIX_USER_PRESETS_KEY] == {"My hands": default}
        assert sheet.preset_name() == "My hands" and not sheet.reset_button.visible
        assert not sheet.delete_button.disabled
        assert await sheet.save_preset(HANDS) is None and "built-in" in sheet.note.value   # a built-in name
        sheet.close()

    asyncio.run(scenario())


def test_an_own_preset_is_saved_from_the_name_prompt_and_deleted_after_the_question(tmp_path):
    async def scenario():
        gallery, ctx, _folder = _gallery(tmp_path)
        await gallery.load()
        sheet = gallery.fix_image(next(i for i in gallery.visible() if i.kind == "image"))
        sheet.editor.value = "Fix the left eye."
        ctx.extras["answers"] = ["Eyes"]                                         # the name prompt
        assert await sheet.save_preset() == "Eyes"
        assert ("prompt", "Save Fix Preset", "") in ctx.extras["asked"]
        assert [o.text for o in sheet.preset_dd.options][-1] == "Eyes" and sheet.text() == "Fix the left eye."
        sheet.editor.value = "Fix both eyes."
        assert sheet.keep_text() and ctx.store[core.FIX_USER_PRESETS_KEY] == {"Eyes": "Fix both eyes."}
        ctx.extras["answers"] = [False]                                          # No: kept
        assert await sheet.delete_preset() is False and "Eyes" in ctx.store[core.FIX_USER_PRESETS_KEY]
        ctx.extras["answers"] = [True]
        assert await sheet.delete_preset() is True
        assert ctx.extras["asked"][-1] == ("ask", "Delete Fix Preset", "Delete the preset 'Eyes'?")
        assert ctx.store[core.FIX_USER_PRESETS_KEY] == {}
        assert "Eyes" not in [o.text for o in sheet.preset_dd.options]
        assert sheet.preset_name() == core.fix_default_preset()
        sheet.select(HANDS)
        assert await sheet.delete_preset() is False                             # a built-in is never deleted
        sheet.close()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------------------------

def test_fix_sends_exactly_the_box_text_and_the_edited_built_in_is_what_is_sent(tmp_path, monkeypatch):
    async def scenario():
        from glossarion_mobile.services.jobs import JobState

        gallery, ctx, folder = _gallery(tmp_path)
        await gallery.load()
        image = next(i for i in gallery.visible() if i.kind == "image")
        viewer = gallery.open_viewer(image)
        sheet = gallery.fix_image(image)
        sheet.select(HANDS)
        edited = "  Five fingers on each hand.\nKeep the rest as it is.  "
        sheet.editor.value = edited
        job = await sheet.fix()
        assert job == "job1" and sheet._page is None                           # started: the sheet closed
        # Fix kept the text as the built-in's (owner decision: the built-ins are editable in place)
        assert ctx.store[core.FIX_BUILTIN_OVERRIDES_KEY] == {HANDS: edited}
        assert ctx.store[core.FIX_LAST_PRESET_KEY] == HANDS
        spec = ctx.jobs.specs[0]
        assert spec.kind == "interactive_images" and spec.inputs == (str(folder),)
        assert spec.params == {"fix_image": {"file": image.file, "prompt": edited}}
        assert gallery.note.value.startswith("🛠 Fixing " + image.file)
        # the job runs the shared fix_image on the owner config: the text as written goes out
        painter = Painter()
        delays: list = []
        config = {**_base().CONFIG, "batch_translation": True, "batch_size": 3, "delay": 7}
        run, result = _run_job(spec, config, painter, monkeypatch, env=delays)
        assert result == {"ok": True, "outputs": []}, run.logs
        assert _sent_text(painter) == [edited]                                   # nothing added or trimmed
        assert len(delays) == 1 and float(delays[0]) == 7.0                     # the API call delay applies
        assert _pixel(os.path.join(core.interactive_dir(str(folder)), image.file)) == (250, 250, 250)
        # the job list reports the end: the gallery and the open viewer read the picture again
        shown = viewer._stamp
        assert shown != thumbs.file_stamp(image.path)                           # the viewer still shows the old one
        ctx.jobs.finish(job, state=JobState.DONE, result=run.results)
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert not gallery.note.visible
        assert viewer._stamp == thumbs.file_stamp(image.path)                   # the fixed picture is shown
        viewer.close()

    asyncio.run(scenario())


def test_stop_leaves_the_picture_unchanged(tmp_path, monkeypatch):
    async def scenario():
        from glossarion_mobile.services.jobs import JobState

        gallery, ctx, folder = _gallery(tmp_path)
        await gallery.load()
        image = next(i for i in gallery.visible() if i.kind == "image")
        path = os.path.join(core.interactive_dir(str(folder)), image.file)
        before = Path(path).read_bytes()
        sheet = gallery.fix_image(image)
        job = await sheet.fix()
        painter = Painter()
        run, result = _run_job(ctx.jobs.specs[0], dict(_base().CONFIG), painter, monkeypatch, stop_on_send=True)
        assert result == {"ok": None, "outputs": []} and run.results["fix_image"]["stopped"] is True
        assert painter.sent and Path(path).read_bytes() == before              # sent, then stopped: unchanged
        ctx.jobs.finish(job, state=JobState.CANCELLED, result=run.results)
        for _ in range(20):
            await asyncio.sleep(0.01)
        assert gallery.note.value == f"The fix of {image.file} was stopped; the picture is unchanged."

    asyncio.run(scenario())


def test_an_empty_text_is_refused_and_a_job_that_did_not_start_keeps_the_sheet(tmp_path):
    async def scenario():
        gallery, ctx, _folder = _gallery(tmp_path)
        await gallery.load()
        sheet = gallery.fix_image(next(i for i in gallery.visible() if i.kind == "image"))
        sheet.editor.value = "   "
        assert await sheet.fix() is None and sheet.note.value == "Write what to fix first."
        assert not ctx.jobs.specs

        async def refuse(image, prompt):
            return None
        gallery._fix_image = refuse
        sheet.editor.value = "Fix it."
        assert await sheet.fix() is None and "could not start" in sheet.note.value
        sheet.close()

    asyncio.run(scenario())
