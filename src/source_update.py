"""Update EPUB: replace a book's source EPUB with a newer one (any file name).

A book's output folder is named after its source file, so a renamed edition
("... 1-1200.epub" after "... 1-1000.epub") would start a new, empty book.  Update
EPUB keeps the book: the current source is renamed to ``<name>.epub.bak`` (``.bak2``,
``.bak3`` ... when one exists), the new file is copied in under the current name,
and the Progress Manager refresh runs on it, the same one a replacement under the
same name gets.  The output folder, progress, glossary, Interactive Images and
history stay attached; translated chapters keep their status, QA and output.

Shared by PySide6 and the Flet app (the Rust app has its own port).  GUI-free:
``plan_update`` reads both files and returns the confirmation summary,
``apply_update`` does the change.  Both raise :class:`UpdateRefused` with the text
to show when the update is not possible.
"""

import os
import shutil
import zipfile
from dataclasses import dataclass, field
from typing import Any, List

import progress_core

TITLE = "Update EPUB"
BUTTON_LABEL = "🔄️ Update Existing EPUB"
TOOLTIP = (
    "Replace this book's source EPUB with a newer one (any file name). "
    "Translated chapters keep their progress; the old file is kept as .bak."
)
PICK_TITLE = "Pick the new EPUB for this book"
CONFIRM_BUTTON = "Update"
CANCEL_BUTTON = "Cancel"

REFUSE_NO_BOOK = "Select a book (one EPUB file) first."
REFUSE_RUNNING = (
    "A translation or glossary job is running. "
    "Stop it or wait for it to finish, then update the EPUB."
)
REFUSE_SOURCE_NOT_EPUB = "Update EPUB works on EPUB books only: {name}"
REFUSE_SOURCE_MISSING = "This book's source EPUB was not found:\n{path}"
REFUSE_SAME_FILE = (
    "The picked file is this book's current source EPUB. Pick the newer EPUB."
)
REFUSE_NOT_EPUB = "The picked file is not a readable EPUB:\n{name}"
FAILED = "The EPUB could not be updated:\n{error}"
DONE = (
    "Updated {name} from {new_name}.\n"
    "The old file is kept as {backup_name}."
)

#: Statuses of a matched row that mean "not started" (the chapter has no progress).
_NOT_PROGRESSED = frozenset({'', 'unknown', 'pending', 'not_translated'})
#: Missing chapter file names listed in the summary (the rest is counted).
MISSING_LISTED = 5


class UpdateRefused(Exception):
    """The update is not possible; ``str(exc)`` is the message to show."""


@dataclass
class UpdatePlan:
    """What Update EPUB will do (the confirmation summary)."""

    source_path: str
    new_path: str
    output_dir: str
    backup_path: str
    old_chapters: int
    new_chapters: int
    kept: int
    new: int
    missing: int
    missing_files: List[str] = field(default_factory=list)

    @property
    def old_name(self):
        return os.path.basename(self.source_path)

    @property
    def new_name(self):
        return os.path.basename(self.new_path)

    @property
    def backup_name(self):
        return os.path.basename(self.backup_path)

    @property
    def text(self):
        return summary_text(self)


@dataclass
class UpdateResult:
    plan: UpdatePlan
    backup_path: str
    #: The refreshed Progress Manager state (None when the book has no output folder).
    book: Any = None

    @property
    def message(self):
        return DONE.format(
            name=self.plan.old_name,
            new_name=self.plan.new_name,
            backup_name=os.path.basename(self.backup_path),
        )


def _chapters(count):
    return f"{count} chapter{'' if count == 1 else 's'}"


def summary_text(plan):
    """The confirmation text shown before anything changes."""
    lines = [
        "Update the source EPUB of this book?",
        "",
        f"Current file: {plan.old_name} ({_chapters(plan.old_chapters)})",
        f"New file: {plan.new_name} ({_chapters(plan.new_chapters)})",
        "",
        f"Kept (translated chapters found in the new file): {plan.kept}",
        f"New chapters (pending): {plan.new}",
        f"Missing from the new file: {plan.missing}"
        + (" (their translations stay in the output folder)" if plan.missing else ""),
    ]
    if plan.missing_files:
        listed = ", ".join(plan.missing_files[:MISSING_LISTED])
        more = len(plan.missing_files) - MISSING_LISTED
        lines.append(f"  {listed}" + (f" (+{more} more)" if more > 0 else ""))
    lines += [
        "",
        f"The current file is renamed to {plan.backup_name} and the new file is "
        "copied in under the current name, so the output folder, progress, "
        "glossary and history stay with this book.",
    ]
    return "\n".join(lines)


def backup_path_for(source_path):
    """``<name>.epub.bak``, or ``.bak2``, ``.bak3`` ... when that file exists."""
    base = f"{source_path}.bak"
    if not os.path.lexists(base):
        return base
    number = 2
    while os.path.lexists(f"{base}{number}"):
        number += 1
    return f"{base}{number}"


def _same_file(a, b):
    try:
        if os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def _job_runs(owner, job_running):
    if callable(job_running):
        try:
            if job_running():
                return True
        except Exception:
            pass
    elif job_running:
        return True
    return progress_core.any_job_running(owner)


def _spine(owner, path):
    """The EPUB's spine documents, or None when it is not a readable EPUB."""
    if not str(path).lower().endswith('.epub') or not os.path.isfile(path):
        return None
    try:
        if not zipfile.is_zipfile(path):
            return None
    except OSError:
        return None
    spine, _order = progress_core.read_spine(owner, path)
    return spine or None


def _progressed_rows(owner, source_path, output_dir):
    """``{identity: original file name}`` of the spine rows that have progress."""
    data = progress_core.read_only_view_data(owner, source_path, output_dir)
    rows = {}
    for info in data.get('chapter_display_info') or []:
        if 'opf_position' not in info or info.get('is_chunk_progress'):
            continue
        if str(info.get('status') or '') in _NOT_PROGRESSED:
            continue
        key = info.get('progress_key')
        identity = (
            ('key', str(key)) if key is not None
            else ('out', os.path.normcase(str(info.get('output_file') or '')))
        )
        rows.setdefault(identity, info.get('original_filename') or info.get('key') or '')
    return rows


def check_refusal(source_path, new_path=None, *, owner=None, job_running=None):
    """The refusal message for these files, or None (``new_path`` None: the book only)."""
    owner = owner if owner is not None else progress_core.ProgressOwner({})
    if not source_path:
        return REFUSE_NO_BOOK
    if not str(source_path).lower().endswith('.epub'):
        return REFUSE_SOURCE_NOT_EPUB.format(name=os.path.basename(str(source_path)))
    if not os.path.isfile(source_path):
        return REFUSE_SOURCE_MISSING.format(path=source_path)
    if _job_runs(owner, job_running):
        return REFUSE_RUNNING
    if new_path is None:
        return None
    if _same_file(source_path, new_path):
        return REFUSE_SAME_FILE
    if _spine(owner, new_path) is None:
        return REFUSE_NOT_EPUB.format(name=os.path.basename(str(new_path)))
    return None


def plan_update(source_path, new_path, *, config=None, owner=None, output_dir=None,
                job_running=None):
    """Read both EPUBs and the book's progress; return the :class:`UpdatePlan`.

    Chapters are matched to the book's progress with the Progress Manager's rules
    (the same matching its refresh uses): ``kept`` counts the new file's chapters
    that match a chapter with progress, ``new`` the rest of the new file, ``missing``
    the chapters with progress the new file no longer has (their output stays).
    """
    owner = owner if owner is not None else progress_core.ProgressOwner(dict(config or {}))
    refusal = check_refusal(source_path, new_path, owner=owner, job_running=job_running)
    if refusal:
        raise UpdateRefused(refusal)
    if output_dir is None:
        output_dir = progress_core.resolve_output_dir(owner, source_path)
    old_spine = _spine(owner, source_path) or []
    new_spine = _spine(owner, new_path) or []
    if os.path.isdir(output_dir):
        before = _progressed_rows(owner, source_path, output_dir)
        after = _progressed_rows(owner, new_path, output_dir)
    else:
        before, after = {}, {}
    kept = len(after)
    missing_files = [name for identity, name in before.items() if identity not in after]
    return UpdatePlan(
        source_path=str(source_path),
        new_path=str(new_path),
        output_dir=str(output_dir),
        backup_path=backup_path_for(str(source_path)),
        old_chapters=len(old_spine),
        new_chapters=len(new_spine),
        kept=kept,
        new=max(0, len(new_spine) - kept),
        missing=len(missing_files),
        missing_files=missing_files,
    )


def apply_update(plan, *, config=None, owner=None, job_running=None, refresh=True):
    """Rename the current source to ``.bak``, copy the new file in, refresh the book.

    The refusals are checked again (a job may have started while the summary was
    shown).  Never deletes anything: when the copy fails the original is put back.
    ``refresh`` runs the Progress Manager refresh (``build_book_progress``) on the
    book's folder; its result is ``UpdateResult.book``.
    """
    owner = owner if owner is not None else progress_core.ProgressOwner(dict(config or {}))
    refusal = check_refusal(plan.source_path, plan.new_path, owner=owner, job_running=job_running)
    if refusal:
        raise UpdateRefused(refusal)
    backup = backup_path_for(plan.source_path)
    try:
        os.replace(plan.source_path, backup)
    except OSError as exc:
        raise UpdateRefused(FAILED.format(error=exc)) from exc
    try:
        shutil.copyfile(plan.new_path, plan.source_path)
    except OSError as exc:
        try:
            if os.path.exists(plan.source_path):
                os.remove(plan.source_path)
            os.replace(backup, plan.source_path)
        except OSError:
            pass
        raise UpdateRefused(FAILED.format(error=exc)) from exc
    result = UpdateResult(plan=plan, backup_path=backup)
    if refresh and os.path.isdir(plan.output_dir):
        try:
            result.book = progress_core.build_book_progress(
                plan.source_path, owner=owner, fixed_output_dir=plan.output_dir,
            )
        except Exception as exc:  # the file is updated; a later refresh catches up
            print(f"⚠️ Update EPUB: progress refresh failed: {exc}")
    print(
        f"🔄 Update EPUB: {plan.old_name} now holds {plan.new_name} "
        f"(kept {plan.kept}, new {plan.new}, missing {plan.missing}); "
        f"old file kept as {os.path.basename(backup)}"
    )
    return result
