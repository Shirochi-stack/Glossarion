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
to show when the update is not possible.  The Progress Manager's "+ Update EPUB"
tab shows ``current_files`` (before a pick) and ``compare_update`` (both panels:
new / overwritten / deleted / unchanged HTML files, with the plan to apply).
"""

import os
import posixpath
import shutil
import zipfile
from dataclasses import dataclass, field
from typing import Any, List, Optional

import progress_core
from epub_package import find_epub_opf_member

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


def _progressed_index(rows):
    """``{identity: row}`` of the spine rows (Progress Manager rows) that have progress."""
    index = {}
    for info in rows or []:
        if 'opf_position' not in info or info.get('is_chunk_progress'):
            continue
        if str(info.get('status') or '') in _NOT_PROGRESSED:
            continue
        key = info.get('progress_key')
        identity = (
            ('key', str(key)) if key is not None
            else ('out', os.path.normcase(str(info.get('output_file') or '')))
        )
        index.setdefault(identity, info)
    return index


def _view_rows(owner, source_path, output_dir):
    """The Progress Manager rows of ``source_path`` against ``output_dir`` (read-only)."""
    data = progress_core.read_only_view_data(owner, source_path, output_dir)
    return list(data.get('chapter_display_info') or [])


def _source_refusal(source_path):
    """The book-side refusals: no book, the source is not an EPUB, it is missing."""
    if not source_path:
        return REFUSE_NO_BOOK
    if not str(source_path).lower().endswith('.epub'):
        return REFUSE_SOURCE_NOT_EPUB.format(name=os.path.basename(str(source_path)))
    if not os.path.isfile(source_path):
        return REFUSE_SOURCE_MISSING.format(path=source_path)
    return None


def check_refusal(source_path, new_path=None, *, owner=None, job_running=None):
    """The refusal message for these files, or None (``new_path`` None: the book only)."""
    owner = owner if owner is not None else progress_core.ProgressOwner({})
    refusal = _source_refusal(source_path)
    if refusal:
        return refusal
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
    return _read_update(
        source_path, new_path, config=config, owner=owner, output_dir=output_dir,
        job_running=job_running,
    )[0]


def _read_update(source_path, new_path, *, config=None, owner=None, output_dir=None,
                 job_running=None):
    """``(plan, old_spine, new_spine, old_rows, new_rows)``: everything both EPUBs give.

    ``old_rows``/``new_rows`` are the Progress Manager rows of each file against the
    book's output folder (empty when it has none).  :func:`plan_update` and
    :func:`compare_update` share this read, so the tab reads each file once.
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
        old_rows = _view_rows(owner, source_path, output_dir)
        new_rows = _view_rows(owner, new_path, output_dir)
    else:
        old_rows, new_rows = [], []
    before = {
        identity: info.get('original_filename') or info.get('key') or ''
        for identity, info in _progressed_index(old_rows).items()
    }
    after = _progressed_index(new_rows)
    kept = len(after)
    missing_files = [name for identity, name in before.items() if identity not in after]
    plan = UpdatePlan(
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
    return plan, old_spine, new_spine, old_rows, new_rows


# ---------------------------------------------------------------------------
# The Progress Manager's "+ Update EPUB" tab: the Current / After update panels
# ---------------------------------------------------------------------------

TAB_TITLE = "+ Update EPUB"
PICK_BUTTON = "Pick new EPUB…"
CURRENT_PANEL = "Current"
AFTER_PANEL = "After update"
LOADING = "Reading the EPUB files…"

#: Row statuses.  ``STATUS_CURRENT`` is a Current row before a new EPUB is picked.
STATUS_CURRENT = ''
STATUS_NEW = 'new'
STATUS_OVERWRITTEN = 'overwritten'
STATUS_DELETED = 'deleted'
STATUS_UNCHANGED = 'unchanged'
#: Row text colours (green new, orange overwritten, red deleted; others the default).
STATUS_COLOURS = {
    STATUS_NEW: '#2e9e44',
    STATUS_OVERWRITTEN: '#e8890c',
    STATUS_DELETED: '#d93a3a',
}
COUNTS = "{new} new · {overwritten} overwritten · {deleted} deleted · {unchanged} unchanged"
WARNING_OVERWRITTEN = (
    "Warning: {count} current HTML file{s} will be overwritten with different content"
)
WARNING_TRANSLATED = " ({translated} translated)"


@dataclass
class FileRow:
    """One HTML/XHTML file of a panel, in spine order."""

    #: The spine href (as the OPF writes it).
    name: str
    #: STATUS_NEW / STATUS_OVERWRITTEN / STATUS_DELETED / STATUS_UNCHANGED / STATUS_CURRENT.
    status: str = STATUS_CURRENT
    #: The matched file's href on the other side ('' when none).
    counterpart: str = ''
    #: The current chapter's Progress Manager status ('' when not started or unknown).
    #: After-update rows show their matched current chapter's status.
    translation: str = ''
    #: Spine index.
    position: int = 0


@dataclass
class Comparison:
    """The two panels of the tab and their counts."""

    source_path: str
    new_path: str = ''
    output_dir: str = ''
    current: List[FileRow] = field(default_factory=list)
    after: List[FileRow] = field(default_factory=list)
    #: The :class:`UpdatePlan` for :func:`apply_update` (None before a file is picked).
    plan: Optional[UpdatePlan] = None

    def _count(self, rows, status):
        return sum(1 for row in rows if row.status == status)

    @property
    def new(self):
        return self._count(self.after, STATUS_NEW)

    @property
    def overwritten(self):
        return self._count(self.current, STATUS_OVERWRITTEN)

    @property
    def deleted(self):
        return self._count(self.current, STATUS_DELETED)

    @property
    def unchanged(self):
        return self._count(self.current, STATUS_UNCHANGED)

    @property
    def overwritten_translated(self):
        return sum(
            1 for row in self.current
            if row.status == STATUS_OVERWRITTEN and row.translation
        )

    @property
    def counts_text(self):
        """``N new · N overwritten · N deleted · N unchanged`` ('' before a pick)."""
        if self.plan is None:
            return ''
        return COUNTS.format(
            new=self.new, overwritten=self.overwritten,
            deleted=self.deleted, unchanged=self.unchanged,
        )

    @property
    def warning_text(self):
        """The orange warning line, or '' when no current file is overwritten."""
        count = self.overwritten
        if not count:
            return ''
        text = WARNING_OVERWRITTEN.format(count=count, s='' if count == 1 else 's')
        translated = self.overwritten_translated
        if translated:
            text += WARNING_TRANSLATED.format(translated=translated)
        return text + "."

    @property
    def confirm_text(self):
        """The one confirmation before Update: the counts, the warning, the plan summary."""
        if self.plan is None:
            return ''
        head = [self.counts_text]
        if self.warning_text:
            head.append(self.warning_text)
        return "\n".join(head) + "\n\n" + self.plan.text


def _zip_files(path):
    """``(opf folder, {member: (crc32, size)})`` of an EPUB, from its zip directory.

    The CRC-32 and size the zip stores for every member fingerprint the file bytes
    without decompressing anything, so comparing 1000+ chapters stays instant.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            opf = find_epub_opf_member(zf) or ''
            members = {
                info.filename: (info.CRC, info.file_size)
                for info in zf.infolist() if not info.filename.endswith('/')
            }
    except (OSError, zipfile.BadZipFile, ValueError):
        return '', {}
    return posixpath.dirname(opf), members


def _member_path(base, href):
    href = str(href or '').replace('\\', '/')
    return posixpath.normpath(posixpath.join(base, href)) if base else posixpath.normpath(href)


def _fingerprint(members, folded, member):
    found = members.get(member)
    if found is None:
        real = folded.get(member.lower())
        found = members.get(real) if real else None
    return found


def _file_rows(spine, base):
    rows = []
    for index, chapter in enumerate(spine):
        href = chapter.get('href') or chapter.get('filename') or ''
        rows.append(FileRow(name=str(href), position=int(chapter.get('position', index))))
    paths = [_member_path(base, row.name) for row in rows]
    return rows, paths


def _translation_by_position(rows):
    """``{spine index: status}`` of the Progress Manager rows that have progress."""
    statuses = {}
    for info in rows or []:
        if 'opf_position' not in info or info.get('is_chunk_progress'):
            continue
        status = str(info.get('status') or '')
        if status in _NOT_PROGRESSED:
            continue
        statuses.setdefault(info['opf_position'], status)
    return statuses


def _basename(path):
    return path.rsplit('/', 1)[-1].lower()


def _match_files(old_paths, new_paths, old_rows, new_rows):
    """``{old index: new index}``: the same file in both EPUBs.

    First the chapters the Progress Manager matches to the same progress entry
    (Update EPUB's own matching, :func:`plan_update`), then the exact path inside
    the EPUB, then the file name (case-folded) when it is unique on both sides —
    the order the Rust app's row matching uses.
    """
    pairs = {}
    taken = set()
    old_index = _progressed_index(old_rows)
    for identity, info in _progressed_index(new_rows).items():
        old = old_index.get(identity)
        if old is None:
            continue
        i, j = old.get('opf_position'), info.get('opf_position')
        if i is None or j is None or i in pairs or j in taken:
            continue
        if i < len(old_paths) and j < len(new_paths):
            pairs[i] = j
            taken.add(j)
    by_path = {}
    for i, path in enumerate(old_paths):
        if i not in pairs:
            by_path.setdefault(path, i)
    for j, path in enumerate(new_paths):
        if j in taken:
            continue
        i = by_path.get(path)
        if i is not None and i not in pairs:
            pairs[i] = j
            taken.add(j)
    new_base_count = {}
    for path in new_paths:
        new_base_count[_basename(path)] = new_base_count.get(_basename(path), 0) + 1
    for j, path in enumerate(new_paths):
        if j in taken or new_base_count.get(_basename(path)) != 1:
            continue
        base = _basename(path)
        candidates = [
            i for i, old in enumerate(old_paths)
            if i not in pairs and _basename(old) == base
        ]
        if len(candidates) == 1:
            pairs[candidates[0]] = j
            taken.add(j)
    return pairs


def current_files(source_path, *, config=None, owner=None, output_dir=None):
    """The Current panel alone (before a new EPUB is picked): a :class:`Comparison`.

    Rows have ``STATUS_CURRENT`` and, when the book has an output folder, their
    translation status.  Raises :class:`UpdateRefused` when the book is not an EPUB
    or its file is missing (a running job does not stop the preview).
    """
    owner = owner if owner is not None else progress_core.ProgressOwner(dict(config or {}))
    refusal = _source_refusal(source_path)
    if refusal:
        raise UpdateRefused(refusal)
    if output_dir is None:
        output_dir = progress_core.resolve_output_dir(owner, source_path)
    spine = _spine(owner, source_path) or []
    view_rows = _view_rows(owner, source_path, output_dir) if os.path.isdir(output_dir) else []
    base, _members = _zip_files(source_path)
    rows, _paths = _file_rows(spine, base)
    statuses = _translation_by_position(view_rows)
    for row in rows:
        row.translation = statuses.get(row.position, '')
    return Comparison(source_path=str(source_path), output_dir=str(output_dir), current=rows)


def compare_update(source_path, new_path, *, config=None, owner=None, output_dir=None,
                   job_running=None):
    """Both panels for ``new_path``: a :class:`Comparison` with its ``plan``.

    Current rows are ``deleted`` (gone after the update), ``overwritten`` (the
    same file with different bytes) or ``unchanged``; After-update rows are
    ``new``, ``overwritten`` or ``unchanged``.  Refuses exactly like
    :func:`plan_update`.  Reads the zip directories only (no HTML is parsed).
    """
    owner = owner if owner is not None else progress_core.ProgressOwner(dict(config or {}))
    plan, old_spine, new_spine, old_view, new_view = _read_update(
        source_path, new_path, owner=owner, output_dir=output_dir, job_running=job_running,
    )
    old_base, old_members = _zip_files(source_path)
    new_base, new_members = _zip_files(new_path)
    old_folded = {name.lower(): name for name in old_members}
    new_folded = {name.lower(): name for name in new_members}
    current, old_paths = _file_rows(old_spine, old_base)
    after, new_paths = _file_rows(new_spine, new_base)
    statuses = _translation_by_position(old_view)
    for row in current:
        row.translation = statuses.get(row.position, '')
        row.status = STATUS_DELETED
    for row in after:
        row.status = STATUS_NEW
    for i, j in _match_files(old_paths, new_paths, old_view, new_view).items():
        old_row, new_row = current[i], after[j]
        same = (
            _fingerprint(old_members, old_folded, old_paths[i])
            == _fingerprint(new_members, new_folded, new_paths[j])
        )
        status = STATUS_UNCHANGED if same else STATUS_OVERWRITTEN
        old_row.status = new_row.status = status
        old_row.counterpart, new_row.counterpart = new_row.name, old_row.name
        new_row.translation = old_row.translation
    return Comparison(
        source_path=str(source_path),
        new_path=str(new_path),
        output_dir=plan.output_dir,
        current=current,
        after=after,
        plan=plan,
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
