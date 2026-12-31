"""INTERACTIVE_IMAGES: the Interactive Images step on a translated book (desktop Progress Manager ›
Interactive Images › ▶ Build pending / the row menu's Build / Retry; mobile Book page › Images).

Runs ``interactive_images_runner.run_interactive_images`` on the job's owner config, exactly as the
desktop worker thread does: per chapter plan (text model) -> place with placeholder sources -> text
check -> images (image model, with reference images) -> text check -> atomic write -> progress entry.
A failed or rejected chapter keeps its file; the translation output is never touched otherwise.
Recompiling afterwards (``interactive_images_recompile_after``) uses the owner's own compile methods
(``interactive_images_runner.owner_recompiler``), like the desktop.

inputs: the book's output folder. params: ``keys`` (output file names; absent = every chapter that needs
a build). With ``css_request`` instead (Styles › New from prompt): the profile's CSS prompt is sent to the
text model (``interactive_images_runner.generate_stylesheet``) and the scoped stylesheet is the job's result
(``interactive_css``); no book is needed. With ``references`` (Tools › Interactive Images › Characters:
``{"names": [...] | None, "steps": ["profile", "art"] | ["additional_art"] | ["sheet"], "regenerate": bool}``, with
``"sheets": {character: {picture: parent picture or None}}`` for Regenerate sheet and ``"pictures": [[picture, crop box
or None]]`` of the one name for Create reference sheet: ``create_picture_sheets``) the book's character profiles and
reference art are made without a translation (``interactive_images_runner.build_character_references``); the
counts are the job's ``references`` result. With ``regenerate_image`` (``{"file": <picture>}``: the Gallery viewer's
Regenerate image) one chapter picture is drawn again (``interactive_images_runner.regenerate_image``); the old picture
is kept as a version. With ``fix_image`` (``{"file", "prompt"}``: the Gallery's Fix this image…) the picture is sent
back to the image model with the prompt as written and replaced (``interactive_images_runner.fix_image``). With
``redraw_images`` (``{"files": [...], "prompt": str | None}``: the Gallery's Fix selected / Regenerate selected) several
pictures are redrawn at the same time (``interactive_images_runner.redraw_images``; None = regenerate). With
``expand_style_reference`` (Characters › Expand Art style reference) one new picture is drawn in the selected art style
and joins the Expanded references in the app's settings (``interactive_images_runner.expand_style_reference``). With
``create_reference_sheet`` (a picture's path: Characters › Create Reference sheet) a reference sheet of the character in
it is drawn and joins them too (``interactive_images_runner.create_reference_sheet``).
"""

from __future__ import annotations

import contextlib
import os
import threading
from typing import Any

__all__ = ["KINDS", "run"]

ICON = "IMAGE"


class _CtxStop:
    """A stop event that follows the job's Stop (checked between requests by the shared runner)."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._event = threading.Event()

    def is_set(self) -> bool:
        return self._event.is_set() or bool(self.ctx.stop_requested())

    def set(self) -> None:
        self._event.set()


def run(ctx: Any) -> dict:
    from glossarion_mobile.services.jobs import JobError

    try:
        import interactive_images_core as core
        import interactive_images_progress_core as ipc
        import interactive_images_runner as runner
    except ImportError as exc:
        raise JobError(f"Interactive Images is not in this build ({exc}).") from exc
    owner = ctx.owner
    config = getattr(owner, "config", None) or ctx.config
    request = str(ctx.params.get("css_request") or "").strip()
    if request:
        # Styles › ✨ New from prompt: the profile's CSS prompt on the text model (desktop
        # InteractiveStylesDialog._new_from_prompt); the screen stores the reply as a user preset
        ctx.phase("Writing the style")
        try:
            css, warnings = runner.generate_stylesheet(config, request, output_dir=ctx.output_dir)
        except Exception as exc:
            raise JobError(f"The text model did not return a stylesheet: {exc}") from exc
        if not str(css or "").strip():
            raise JobError("The text model returned no CSS.")
        ctx.set_result(interactive_css={"css": css, "warnings": list(warnings), "request": request})
        return {"ok": True, "outputs": []}
    folders = [str(p) for p in ctx.inputs if p]
    if not folders or not os.path.isdir(folders[0]):
        raise JobError("The book has no output folder (translate it first)")
    folder = folders[0]
    ctx.set_output_dir(folder)
    references = ctx.params.get("references")
    if isinstance(references, dict):
        return _run_references(ctx, core, ipc, runner, owner, config, folder, references)
    redraw = ctx.params.get("regenerate_image")
    if isinstance(redraw, dict):
        return _run_regenerate_image(ctx, core, runner, owner, config, folder, str(redraw.get("file") or ""))
    fix = ctx.params.get("fix_image")
    if isinstance(fix, dict):
        return _run_fix_image(ctx, core, runner, owner, config, folder, str(fix.get("file") or ""),
                              str(fix.get("prompt") or ""))
    several = ctx.params.get("redraw_images")
    if isinstance(several, dict):
        return _run_redraw_images(ctx, core, runner, owner, config, folder, [str(f) for f in several.get("files") or ()],
                                  several.get("prompt"))
    if ctx.params.get("expand_style_reference"):
        return _run_expand_style(ctx, core, runner, owner, config, folder)
    picture = ctx.params.get("create_reference_sheet")
    if picture:
        return _run_expand_style(ctx, core, runner, owner, config, folder, str(picture))
    keys = ctx.params.get("keys")
    rules = ipc.glossary_skip_rules(config, owner)   # chapters glossary extraction skips are not built
    if ctx.params.get("tts_only"):
        return _run_tts(ctx, core, ipc, runner, owner, config, folder, keys)
    total = len(keys) if keys is not None else len(ipc.pending_keys(ipc.open_progress(folder, rules)))
    done = [0]
    ctx.phase("Illustrating")
    ctx.host.emit("progress", label="Illustrating", completed=0, total=total)

    def on_progress(_key: str, _status: str) -> None:
        done[0] += 1
        ctx.host.emit("progress", label="Illustrating", completed=min(done[0], total), total=total)

    result = runner.run_interactive_images(
        config, folder, keys, log=ctx.log, stop_event=_CtxStop(ctx), on_progress=on_progress,
        recompile=runner.owner_recompiler(owner), batch=runner.batch_settings_from_owner(owner),
        glossary_path=core.find_book_glossary(folder, owner) or "", skip_rules=rules)
    summary = {"processed": result.processed, "completed": result.completed, "failed": result.failed,
               "rejected": result.rejected, "skipped": result.skipped, "images": result.images,
               "stopped": result.stopped}
    ctx.set_result(interactive_images=summary)
    if result.no_image_model:
        return {"ok": False, "outputs": [], "error": result.no_image_model}
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    if result.errors and not result.processed:
        return {"ok": False, "outputs": [], "error": "; ".join(result.errors[:3])}
    ctx.phase("Interactive Images done")
    return {"ok": True, "outputs": []}


def _run_tts(ctx: Any, core: Any, ipc: Any, runner: Any, owner: Any, config: Any, folder: str, keys: Any) -> dict:
    """The TTS tab's Generate / Redo: ``runner.run_tts_only`` (narration only, through the TTS key pool)."""
    total = len(keys) if keys is not None else len(
        [row for row in ipc.tts_rows(ipc.open_progress(folder, ipc.glossary_skip_rules(config, owner)))
         if row.status not in ("tts_completed", "skipped", "waiting")])
    done = [0]
    ctx.phase("Narrating")
    ctx.host.emit("progress", label="Narrating", completed=0, total=total)

    def on_progress(_key: str, _status: str) -> None:
        done[0] += 1
        ctx.host.emit("progress", label="Narrating", completed=min(done[0], max(total, 1)), total=total)

    result = runner.run_tts_only(
        config, folder, keys, log=ctx.log, stop_event=_CtxStop(ctx), on_progress=on_progress,
        recompile=runner.owner_recompiler(owner), batch=runner.batch_settings_from_owner(owner))
    ctx.set_result(interactive_images_tts={"done": result.tts_done, "failed": result.tts_failed,
                                           "stopped": result.stopped})
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    if result.errors and not result.tts_done:
        return {"ok": False, "outputs": [], "error": "; ".join(result.errors[:3])}
    ctx.phase("Narration done")
    return {"ok": True, "outputs": []}


def _run_regenerate_image(ctx: Any, core: Any, runner: Any, owner: Any, config: Any, folder: str, file: str) -> dict:
    """Gallery › Regenerate image: ``params["regenerate_image"]`` = ``{"file": <picture>}`` runs
    ``interactive_images_runner.regenerate_image`` (the desktop gallery's job): the picture drawn again from its own
    record, paced by the translation's batch settings; the old picture is kept as a version."""
    ctx.phase(f"Regenerating {file}")
    result = runner.regenerate_image(
        config, folder, file, stop_event=_CtxStop(ctx), log=ctx.log, batch=runner.batch_settings_from_owner(owner),
        glossary_path=core.find_book_glossary(folder, owner) or "", recompile=runner.owner_recompiler(owner))
    ctx.set_result(regenerate_image={"file": result.file, "version": result.version, "versions": result.versions,
                                     "stopped": result.stopped, "error": result.error})
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    if result.error:
        return {"ok": False, "outputs": [], "error": result.error}
    ctx.phase("Picture regenerated")
    return {"ok": True, "outputs": []}


def _run_fix_image(ctx: Any, core: Any, runner: Any, owner: Any, config: Any, folder: str, file: str,
                   prompt: str) -> dict:
    """Gallery › Fix this image: ``params["fix_image"]`` = ``{"file", "prompt"}`` runs
    ``interactive_images_runner.fix_image`` (the desktop ``start_fix``) with the prompt exactly as written, on the
    owner's config. Its one image request is paced like Regenerate image's: the translation's batch settings put the
    API call delay in the client's environment while it runs (``fix_image`` takes no ``batch`` of its own)."""
    ctx.phase(f"Fixing {file}")
    _parallel, env_batch = runner.split_batch(runner.batch_settings_from_owner(owner),
                                              core.settings_from_config(config).image_workers)
    with (runner._batch_environment(env_batch) if env_batch is not None else contextlib.nullcontext()):
        result = runner.fix_image(config, folder, file, prompt, stop_event=_CtxStop(ctx), log=ctx.log,
                                  recompile=runner.owner_recompiler(owner))
    ctx.set_result(fix_image={"file": result.file, "stopped": result.stopped, "error": result.error,
                              "references": result.references, "recompiled": result.recompiled})
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    if result.error:
        return {"ok": False, "outputs": [], "error": result.error}
    ctx.phase("Picture fixed")
    return {"ok": True, "outputs": []}


def _run_redraw_images(ctx: Any, core: Any, runner: Any, owner: Any, config: Any, folder: str, files: list,
                       prompt: Any) -> dict:
    """Gallery › Fix selected / Regenerate selected: ``interactive_images_runner.redraw_images`` with one progress step
    per picture. A failed picture does not fail the job unless every one failed."""
    label = "Regenerating pictures" if prompt is None else "Fixing pictures"
    total, done, lock = len(files), [0], threading.Lock()
    ctx.phase(label)
    ctx.host.emit("progress", label=label, completed=0, total=total)

    def on_result(_result: Any) -> None:
        with lock:
            done[0] += 1
            ctx.host.emit("progress", label=label, completed=done[0], total=total)

    result = runner.redraw_images(
        config, folder, files, None if prompt is None else str(prompt), stop_event=_CtxStop(ctx), log=ctx.log,
        batch=runner.batch_settings_from_owner(owner), glossary_path=core.find_book_glossary(folder, owner) or "",
        recompile=runner.owner_recompiler(owner), on_result=on_result)
    ctx.set_result(redraw_images={"done": result.done, "total": len(result.results) or total, "fix": prompt is not None,
                                  "failed": [[item.file, str(item.error)] for item in result.failed],
                                  "stopped": bool(result.stopped), "error": result.error,
                                  "summary": result.summary()})
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    if result.error or not result.done:
        return {"ok": False, "outputs": [], "error": result.summary()}
    ctx.phase(result.summary())
    return {"ok": True, "outputs": []}


def _run_expand_style(ctx: Any, core: Any, runner: Any, owner: Any, config: Any, folder: str,
                      picture: str = "") -> dict:
    """Expand Art style reference, or Create Reference sheet of ``picture``. The new picture joins the Expanded
    references here, not in the screen, which may be closed by then."""
    ctx.phase("Creating the reference sheet" if picture else "Expanding the art style reference")
    options = {"stop_event": _CtxStop(ctx), "log": ctx.log, "batch": runner.batch_settings_from_owner(owner)}
    store = getattr(getattr(ctx, "service", None), "config_store", None)

    def drawn(path: str) -> None:
        if store is None:
            return
        # the gallery as it is saved now: the settings may have changed while the picture was drawn
        values = {key: store.get(key) for key in (core.STYLE_REFERENCE_EXPANDED_KEY,
                                                  core.STYLE_REFERENCE_EXPANDED_PATH_KEY, core.STYLE_REFERENCE_KEY)}
        (core.add_reference_sheet if picture else core.set_expanded_style_reference)(values, path)
        store.set_many({key: value for key, value in values.items() if value is not None})
        store.flush()

    if picture:
        result = runner.create_reference_sheet(config, folder, picture, **options)
        if result.ok:
            drawn(result.path)
    else:   # each picture joins as soon as it is drawn
        result = runner.expand_style_reference(config, folder, count=ctx.params.get("count") or 1, on_path=drawn,
                                               **options)
    ctx.set_result(**{"create_reference_sheet" if picture else "expand_style_reference": {
        "path": result.path, "stopped": result.stopped, "error": result.error,
        "drawn": len(result.paths), "wanted": result.wanted}})
    if result.ok:
        ctx.phase("Reference sheet created" if picture else "Art style reference expanded")
        return {"ok": True, "outputs": []}
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    return {"ok": False, "outputs": [], "error": result.error or "no picture was made"}


def _run_references(ctx: Any, core: Any, ipc: Any, runner: Any, owner: Any, config: Any, folder: str,
                    references: dict) -> dict:
    """Tools > Interactive Images > Characters: ``params["references"]`` = ``{"names": [...] | None, "steps":
    ["profile", "art"] | ["additional_art"], "regenerate": bool, "versions": int (optional)}`` runs ``interactive_images_runner.build_character_references`` (the
    desktop Characters menu's worker) without a translation; the counts are the job's ``references`` result."""
    names = references.get("names")
    names = [str(n) for n in names if str(n or "").strip()] if names is not None else None
    steps = tuple(s for s in (references.get("steps") or ("profile", "art"))
                  if s in ("profile", "art", runner.ADDITIONAL_ART_STEP, runner.REGENERATE_SHEET_STEP))
    regenerate = bool(references.get("regenerate"))
    # Regenerate sheet (from…): {character: {picture: parent picture or None}}
    sheets = references.get("sheets")
    sheets = {str(name): dict(pictures) for name, pictures in sheets.items() if isinstance(pictures, dict)} \
        if isinstance(sheets, dict) else None
    # Regenerate art ▾: that many new versions of the art (each its own version; as many at once as the batch allows)
    try:
        versions = max(1, int(references.get("versions") or 1))
    except (TypeError, ValueError):
        versions = 1
    pictures = references.get("pictures")   # Create reference sheet: [[picture of names[0], crop box or None]]
    rules = ipc.glossary_skip_rules(config, owner)
    glossary = core.find_book_glossary(folder, owner) or ""
    if names is not None:
        total = len(names)
    else:
        total = len(core.selected_reference_characters(core.load_glossary_entries(folder, glossary or None, owner, config), config,
                                                       core.load_references(folder)))
    finished, lock = [], threading.Lock()
    ctx.phase("Character references")
    ctx.host.emit("progress", label="Character references", completed=0, total=total)

    def on_progress(name: str, status: str) -> None:
        if status == "start":
            ctx.phase(f"Character references: {name}")
            return
        with lock:
            finished.append(name)   # (twice when a character's profile failed and its art was still drawn)
            ctx.set_result(references_finished=list(finished))   # these cards stop saying "working…"
            ctx.host.emit("progress", label="Character references", completed=min(len(set(finished)), max(total, 1)),
                          total=total)

    if pictures:
        result = runner.create_picture_sheets(config, folder, names[0], pictures, stop_event=_CtxStop(ctx), log=ctx.log,
                                              on_progress=on_progress, batch=runner.batch_settings_from_owner(owner))
        note = core.picture_sheet_note(result.images, result.failed, result.stopped,
                                       result.no_image_model or (result.errors or [""])[0], result.as_version)
        ctx.set_result(references={"images": result.images, "failed": result.failed, "stopped": result.stopped,
                                   "note": note})
        if result.stopped or ctx.stop_requested():
            return {"ok": None, "outputs": []}
        if not result.images:
            return {"ok": False, "outputs": [], "error": note}
        ctx.phase(note)
        return {"ok": True, "outputs": []}

    result = runner.build_character_references(
        config, folder, names, regenerate=regenerate, steps=steps, stop_event=_CtxStop(ctx), log=ctx.log,
        on_progress=on_progress, glossary_path=glossary, batch=runner.batch_settings_from_owner(owner),
        skip_rules=rules, sheets=sheets or None, **({"versions": versions} if versions > 1 else {}))
    ctx.set_result(references={"profiles": result.profiles, "images": result.images, "skipped": result.skipped,
                               "failed": result.failed, "stopped": result.stopped,
                               "no_image_model": result.no_image_model, "errors": list(result.errors)})
    if result.no_image_model and not (result.profiles or result.images):
        return {"ok": False, "outputs": [], "error": result.no_image_model}
    if result.stopped or ctx.stop_requested():
        return {"ok": None, "outputs": []}
    if result.errors and not (result.profiles or result.images):
        return {"ok": False, "outputs": [], "error": "; ".join(result.errors[:3])}
    ctx.phase("Character references done")
    return {"ok": True, "outputs": []}


KINDS = {
    "interactive_images": {"verb": "Illustrating", "icon": ICON, "stop_kind": "translation", "run": run},
}
