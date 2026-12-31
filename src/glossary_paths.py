# -*- coding: utf-8 -*-
"""Shared helpers for per-book glossary storage."""

import os
from subtitle_processor import SUBTITLE_EXTENSIONS
import shutil
import sys
import threading


_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}

try:
    from relations_tracking import (
        TRACKER_SUFFIX as RELATIONS_TRACKER_SUFFIX,
        is_tracker_file as _is_relations_tracker_file,
    )
except ImportError:  # a bundle without the Relations Tracker
    RELATIONS_TRACKER_SUFFIX = "_relations_tracker.json"

    def _is_relations_tracker_file(name):
        base = os.path.basename(str(name or "")).lower()
        return base == "relations_tracker.json" or base.endswith(RELATIONS_TRACKER_SUFFIX)


def is_relations_tracker_file(name) -> bool:
    """True for a relations tracker sidecar (``*_relations_tracker.json`` / ``relations_tracker.json``)."""
    return _is_relations_tracker_file(name)


try:
    from description_tracking import (
        TRACKER_SUFFIX as DESCRIPTION_TRACKER_SUFFIX,
        is_tracker_file as _is_description_tracker_file,
    )
except ImportError:  # a bundle without the Description tracker
    DESCRIPTION_TRACKER_SUFFIX = "_description_tracker.json"

    def _is_description_tracker_file(name):
        base = os.path.basename(str(name or "")).lower()
        return base == "description_tracker.json" or base.endswith(DESCRIPTION_TRACKER_SUFFIX)


def is_description_tracker_file(name) -> bool:
    """True for a Description tracker sidecar (``*_description_tracker.json`` / ``description_tracker.json``)."""
    return _is_description_tracker_file(name)


_LEGACY_GLOSSARY_SUFFIXES = (
    "_glossary_progress.json",
    "_glossary_history.json",
    "_gender_tracker.json",
    RELATIONS_TRACKER_SUFFIX,
    DESCRIPTION_TRACKER_SUFFIX,
    "_glossary.json",
    "_glossary.csv",
    "_glossary.txt",
    "_glossary.md",
)

_AUTO_GLOSSARY_RENAME_SUFFIXES = (
    "_glossary.csv",
    "_glossary.json",
    "_glossary.txt",
    "_glossary.md",
    "_glossary_progress.json",
    "_gender_tracker.json",
    RELATIONS_TRACKER_SUFFIX,
    DESCRIPTION_TRACKER_SUFFIX,
    "_glossary_history.json",
)

_BACKGROUND_MIGRATION_LOCK = threading.Lock()
_BACKGROUND_MIGRATION_THREADS = {}

GLOSSARY_INPUT_SOURCE_EXTENSIONS = frozenset(
    {".epub", ".zip", ".txt", ".pdf", *SUBTITLE_EXTENSIONS}
)
SUBTITLE_INPUT_EXTENSIONS = frozenset(SUBTITLE_EXTENSIONS)


def resolve_glossary_input_sources(
    input_paths,
    fallback_path=None,
    subtitle_info_resolver=None,
):
    """Return deduplicated input identities used for glossary matching.

    Extracted SRT/ASS/LRC members are mapped back to their source ZIP when the
    session's subtitle resolver provides an ``archive_path``.
    """
    try:
        paths = [str(path) for path in (input_paths or []) if path]
    except Exception:
        paths = []
    if not paths and fallback_path:
        paths = [str(fallback_path)]

    sources = []
    seen = set()
    for path in paths:
        source_path = path
        ext = os.path.splitext(path)[1].lower()
        if ext in SUBTITLE_INPUT_EXTENSIONS and callable(subtitle_info_resolver):
            try:
                info = subtitle_info_resolver(path)
                archive_path = (
                    str(info.get("archive_path") or "").strip()
                    if isinstance(info, dict)
                    else ""
                )
                if archive_path:
                    source_path = archive_path
                    ext = os.path.splitext(source_path)[1].lower()
            except Exception:
                pass

        if ext not in GLOSSARY_INPUT_SOURCE_EXTENSIONS:
            continue

        try:
            source_path = os.path.abspath(source_path)
            key = os.path.normcase(os.path.normpath(source_path))
        except Exception:
            key = source_path.casefold()
        if key in seen:
            continue
        seen.add(key)
        sources.append(source_path)

    return sources


def _mac_app_support_dir() -> str:
    return os.path.join(
        os.path.expanduser("~"),
        "Library",
        "Application Support",
        "Glossarion",
    )


def _fallback_dir_from_path(path: str) -> str:
    if not path:
        return ""
    path = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.isdir(path):
        return path
    return os.path.dirname(path)


def _cwd_needs_writable_fallback() -> bool:
    try:
        cwd = os.path.abspath(os.getcwd())
    except Exception:
        return True
    try:
        if cwd == os.path.abspath(os.sep):
            return True
        return not os.access(cwd, os.W_OK)
    except Exception:
        return True


def _default_glossary_base(fallback_base: str = None) -> str:
    if sys.platform == "darwin" and _cwd_needs_writable_fallback():
        fallback_dir = _fallback_dir_from_path(fallback_base)
        return fallback_dir or _mac_app_support_dir()
    return os.getcwd()


def resolve_shared_glossary_dir(shared_glossary_dir: str = None, fallback_base: str = None, create: bool = False) -> str:
    """Resolve the shared Glossary folder without accidentally targeting root.

    Packaged macOS apps can start with cwd set to ``/``. A relative
    ``Glossary`` path would then become ``/Glossary``, which is read-only on
    modern macOS. In that case, use the source file's directory when supplied,
    otherwise the app's writable Application Support directory.
    """
    raw = str(shared_glossary_dir or "").strip()
    base = _default_glossary_base(fallback_base)
    root_glossary = os.path.abspath(os.path.join(os.path.abspath(os.sep), "Glossary"))

    if raw:
        expanded = os.path.expanduser(raw)
        if sys.platform == "darwin" and os.path.abspath(expanded) == root_glossary:
            path = os.path.join(base, "Glossary")
        elif os.path.isabs(expanded):
            path = expanded
        else:
            path = os.path.join(base, expanded)
    else:
        path = os.path.join(base, "Glossary")

    path = os.path.abspath(path)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def _safe_log(logger, message: str):
    if not logger:
        return
    try:
        logger(message)
    except Exception:
        pass


def _files_are_identical(path_a: str, path_b: str) -> bool:
    try:
        if os.path.getsize(path_a) != os.path.getsize(path_b):
            return False
        with open(path_a, "rb") as file_a, open(path_b, "rb") as file_b:
            return file_a.read() == file_b.read()
    except Exception:
        return False


def _unique_legacy_destination(dst: str) -> str:
    if not os.path.exists(dst):
        return dst
    stem, ext = os.path.splitext(dst)
    candidate = f"{stem}_legacy{ext}"
    if not os.path.exists(candidate):
        return candidate
    counter = 2
    while True:
        candidate = f"{stem}_legacy_{counter}{ext}"
        if not os.path.exists(candidate):
            return candidate
        counter += 1


def glossary_book_base_from_output(output_path_or_name: str) -> str:
    """Return the book base name from a glossary output filename/path."""
    raw_name = os.path.basename(str(output_path_or_name or ""))
    lower_name = raw_name.lower()
    for suffix in _LEGACY_GLOSSARY_SUFFIXES:
        if lower_name.endswith(suffix):
            return raw_name[:-len(suffix)] or "book"

    stem, ext = os.path.splitext(raw_name)
    name = stem if ext.lower() in {".json", ".csv", ".txt", ".md"} else raw_name
    for suffix in ("_glossary_progress", "_glossary_history", "_gender_tracker",
                   os.path.splitext(RELATIONS_TRACKER_SUFFIX)[0], os.path.splitext(DESCRIPTION_TRACKER_SUFFIX)[0],
                   "_glossary"):
        if name.lower().endswith(suffix):
            return name[:-len(suffix)] or "book"
    return name or "book"


def legacy_glossary_base_from_filename(filename: str) -> str:
    """Return the book base for a flat legacy glossary filename, or empty."""
    name = os.path.basename(str(filename or ""))
    lower_name = name.lower()
    for suffix in _LEGACY_GLOSSARY_SUFFIXES:
        if lower_name.endswith(suffix):
            base = name[:-len(suffix)]
            return base.strip() or ""
    return ""


def legacy_glossary_backup_base_from_filename(filename: str) -> str:
    """Return the book base for a legacy glossary backup filename, or empty."""
    base = legacy_glossary_base_from_filename(filename)
    if base:
        return base
    name = os.path.basename(str(filename or ""))
    marker = "_glossary_"
    idx = name.lower().find(marker)
    if idx > 0:
        return name[:idx].strip()
    return ""


def sanitize_glossary_folder_name(name: str) -> str:
    """Make a book title safe for use as a folder name while preserving Unicode."""
    raw = str(name or "").strip()
    cleaned = []
    for ch in raw:
        if ord(ch) < 32 or ch in '<>:"/\\|?*':
            cleaned.append("_")
        else:
            cleaned.append(ch)
    folder = "".join(cleaned).strip(" .")
    while "__" in folder:
        folder = folder.replace("__", "_")
    if not folder:
        folder = "book"
    if folder.upper() in _WINDOWS_RESERVED_NAMES:
        folder = f"{folder}_book"
    return folder[:150].rstrip(" .") or "book"


def get_book_glossary_dir(shared_glossary_dir: str, book_name: str, create: bool = True, fallback_base: str = None) -> str:
    """Return Glossary/<book>/, creating it by default."""
    root = resolve_shared_glossary_dir(shared_glossary_dir, fallback_base=fallback_base)
    folder = sanitize_glossary_folder_name(book_name)
    path = os.path.join(root, folder)
    if create:
        os.makedirs(path, exist_ok=True)
    return path


def get_book_glossary_path(shared_glossary_dir: str, book_name: str, filename: str, create: bool = True, fallback_base: str = None) -> str:
    return os.path.join(
        get_book_glossary_dir(shared_glossary_dir, book_name, create=create, fallback_base=fallback_base),
        os.path.basename(filename),
    )


def own_book_glossaries(output_glossary_path: str) -> list:
    """Where the book of an output folder's ``glossary.csv`` copy keeps its own glossary: ``Glossary/<book>/
    <book>_glossary.csv`` under the output folder override, beside the output folder, then under the app folder.
    Empty for a glossary with another name."""
    path = os.path.abspath(str(output_glossary_path or ""))
    if os.path.splitext(os.path.basename(path))[0].lower() != "glossary":
        return []
    folder = os.path.dirname(path)
    book = os.path.basename(folder)
    if not book:
        return []
    roots = [os.environ.get("OUTPUT_DIRECTORY", "").strip(), os.path.dirname(folder)]
    try:
        from app_paths import _get_app_dir
        roots.append(_get_app_dir())
    except Exception:
        pass
    found = []
    for root in roots:
        if not root:
            continue
        base = os.path.join(os.path.abspath(root), "Glossary", sanitize_glossary_folder_name(book), f"{book}_glossary")
        candidate = next((base + ext for ext in (".csv", ".json") if os.path.isfile(base + ext)), base + ".csv")
        if candidate not in found:
            found.append(candidate)
    return found


def glossary_with_sidecar(glossary_path: str, *sidecar_paths) -> str:
    """``glossary_path`` when a file one of ``sidecar_paths`` (``glossary path -> tracker path``) names exists for it,
    else the first of :func:`own_book_glossaries` with one, else ``glossary_path``."""
    path = str(glossary_path or "")

    def tracked(candidate):
        return any(os.path.isfile(sidecar(candidate) or "") for sidecar in sidecar_paths)
    if not path or tracked(path):
        return path
    return next((own for own in own_book_glossaries(path) if tracked(own)), path)


def rename_auto_glossary_artifacts_for_book_rename(shared_glossary_dirs, old_book_name: str, new_book_name: str, logger=None):
    """Rename generated glossary artifacts after a source book file rename.

    Only known auto-generated glossary filenames are moved, and existing
    destinations are never overwritten. Returns a dict with ``moved``,
    ``conflicts``, and ``errors`` lists of path tuples.
    """
    result = {"moved": [], "conflicts": [], "errors": []}

    old_base = glossary_book_base_from_output(old_book_name)
    new_base = glossary_book_base_from_output(new_book_name)
    if not old_base or not new_base or old_base == new_base:
        return result

    old_folder = sanitize_glossary_folder_name(old_base)
    new_folder = sanitize_glossary_folder_name(new_base)

    roots = []
    seen_roots = set()
    for raw_root in shared_glossary_dirs or []:
        if not raw_root:
            continue
        try:
            root = resolve_shared_glossary_dir(raw_root)
            key = os.path.normcase(os.path.normpath(os.path.abspath(root)))
        except Exception:
            continue
        if key in seen_roots:
            continue
        seen_roots.add(key)
        roots.append(root)

    def _add_dir(items, seen, path, dst_dir):
        try:
            key = os.path.normcase(os.path.normpath(os.path.abspath(path)))
        except Exception:
            return
        if key in seen:
            return
        seen.add(key)
        items.append((path, dst_dir))

    for root in roots:
        if not os.path.isdir(root):
            continue

        candidate_dirs = []
        seen_dirs = set()
        _add_dir(candidate_dirs, seen_dirs, root, root)
        _add_dir(
            candidate_dirs,
            seen_dirs,
            os.path.join(root, old_folder),
            os.path.join(root, new_folder),
        )
        if old_base != old_folder:
            _add_dir(
                candidate_dirs,
                seen_dirs,
                os.path.join(root, old_base),
                os.path.join(root, new_folder),
            )

        for src_dir, dst_dir in candidate_dirs:
            if not os.path.isdir(src_dir):
                continue
            for suffix in _AUTO_GLOSSARY_RENAME_SUFFIXES:
                src = os.path.join(src_dir, f"{old_base}{suffix}")
                if not os.path.isfile(src):
                    continue
                dst = os.path.join(dst_dir, f"{new_base}{suffix}")
                try:
                    if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
                        continue
                    if os.path.exists(dst):
                        result["conflicts"].append((src, dst))
                        _safe_log(
                            logger,
                            f"Skipped glossary rename because destination exists: {os.path.basename(src)} -> {os.path.basename(dst)}",
                        )
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    os.rename(src, dst)
                    result["moved"].append((src, dst))
                except Exception as exc:
                    result["errors"].append((src, dst, str(exc)))
                    _safe_log(logger, f"Glossary rename failed for {src}: {exc}")

            try:
                if src_dir != root and os.path.isdir(src_dir) and not os.listdir(src_dir):
                    os.rmdir(src_dir)
            except Exception:
                pass

    return result


def migrate_legacy_glossary_files(shared_glossary_dir: str, book_name: str, logger=None):
    """Move old flat Glossary/<book>_* files into Glossary/<book>/.

    Existing destination files are left untouched to avoid overwriting user edits.
    Returns a list of ``(source, destination)`` pairs that were moved.
    """
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    if not os.path.isdir(root):
        return []

    base = glossary_book_base_from_output(book_name)
    book_dir = get_book_glossary_dir(root, base, create=True)
    filenames = [
        f"{base}_glossary.json",
        f"{base}_glossary.csv",
        f"{base}_glossary.txt",
        f"{base}_glossary.md",
        f"{base}_glossary_progress.json",
        f"{base}_gender_tracker.json",
        f"{base}{RELATIONS_TRACKER_SUFFIX}",
        f"{base}{DESCRIPTION_TRACKER_SUFFIX}",
        f"{base}_glossary_history.json",
    ]

    moved = []
    for filename in filenames:
        src = os.path.join(root, filename)
        dst = os.path.join(book_dir, filename)
        if not os.path.isfile(src):
            continue
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if os.path.exists(dst):
            if _files_are_identical(src, dst):
                try:
                    os.remove(src)
                    moved.append((src, dst))
                    _safe_log(logger, f"Removed duplicate legacy glossary file: {os.path.basename(src)}")
                    continue
                except Exception as exc:
                    _safe_log(logger, f"Legacy glossary duplicate cleanup failed for {src}: {exc}")
                    continue
            dst = _unique_legacy_destination(dst)
            _safe_log(logger, f"Legacy glossary migration found existing destination; preserving old file as: {os.path.basename(dst)}")
        try:
            shutil.move(src, dst)
            moved.append((src, dst))
            _safe_log(logger, f"Moved legacy glossary file: {os.path.basename(src)} -> {os.path.basename(book_dir)}/")
        except Exception as exc:
            _safe_log(logger, f"Legacy glossary migration failed for {src}: {exc}")
    return moved


def discover_legacy_glossary_bases(shared_glossary_dir: str):
    """Return every book base that still has flat legacy files in Glossary/."""
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    if not os.path.isdir(root):
        return []

    bases = set()
    for filename in os.listdir(root):
        path = os.path.join(root, filename)
        if not os.path.isfile(path):
            continue
        base = legacy_glossary_base_from_filename(filename)
        if base:
            bases.add(glossary_book_base_from_output(base))
    return sorted(bases, key=lambda value: value.casefold())


def _legacy_migration_quick_check(root: str) -> bool:
    """Cheap top-level check for old flat files/shared backup folder."""
    try:
        for filename in os.listdir(root):
            path = os.path.join(root, filename)
            if os.path.isfile(path) and legacy_glossary_base_from_filename(filename):
                return True
            if os.path.isdir(path) and filename.strip().lower() == "backups":
                return True
    except Exception:
        return False
    return False


def migrate_all_legacy_glossary_files(shared_glossary_dir: str, logger=None, backup_root: str = None):
    """Run a cheap legacy migration check for a Glossary folder."""
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    if not os.path.isdir(root):
        return []
    if not _legacy_migration_quick_check(root):
        return []

    moved = []
    moved.extend(migrate_shared_glossary_backups(root, logger=logger))
    bases = discover_legacy_glossary_bases(root)
    for base in bases:
        moved.extend(migrate_legacy_glossary_files(root, base, logger=logger))

    if moved:
        _safe_log(logger, f"Glossary migration sweep completed: moved/repaired {len(moved)} file(s)")
    return moved


def migrate_shared_glossary_backups(shared_glossary_dir: str, logger=None):
    """Move legacy shared Glossary/Backups files into per-book Backups folders."""
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    backup_dir = os.path.join(root, "Backups")
    if not os.path.isdir(backup_dir):
        return []

    moved = []

    def _move_backup_file(src_path: str, base: str, timestamp_folder: str = None):
        if not base or not os.path.isfile(src_path):
            return
        book_backup_dir = os.path.join(get_book_glossary_dir(root, base, create=True), "Backups")
        if timestamp_folder:
            book_backup_dir = os.path.join(book_backup_dir, os.path.basename(timestamp_folder))
        os.makedirs(book_backup_dir, exist_ok=True)
        dst_path = os.path.join(book_backup_dir, os.path.basename(src_path))
        if os.path.exists(dst_path):
            if _files_are_identical(src_path, dst_path):
                try:
                    os.remove(src_path)
                    moved.append((src_path, dst_path))
                    _safe_log(logger, f"Removed duplicate shared glossary backup: {os.path.basename(src_path)}")
                    return
                except Exception as exc:
                    _safe_log(logger, f"Shared glossary backup duplicate cleanup failed for {src_path}: {exc}")
                    return
            dst_path = _unique_legacy_destination(dst_path)
        try:
            shutil.move(src_path, dst_path)
            moved.append((src_path, dst_path))
            _safe_log(logger, f"Moved shared glossary backup: {os.path.basename(src_path)} -> {base}/Backups/")
        except Exception as exc:
            _safe_log(logger, f"Shared glossary backup migration failed for {src_path}: {exc}")

    for name in list(os.listdir(backup_dir)):
        path = os.path.join(backup_dir, name)
        if os.path.isfile(path):
            base = legacy_glossary_backup_base_from_filename(name)
            _move_backup_file(path, base)
            continue
        if not os.path.isdir(path):
            continue
        for filename in list(os.listdir(path)):
            src_path = os.path.join(path, filename)
            if not os.path.isfile(src_path):
                continue
            base = legacy_glossary_backup_base_from_filename(filename)
            _move_backup_file(src_path, base, timestamp_folder=name)
        try:
            if os.path.isdir(path) and not os.listdir(path):
                os.rmdir(path)
        except Exception:
            pass

    try:
        if os.path.isdir(backup_dir) and not os.listdir(backup_dir):
            os.rmdir(backup_dir)
    except Exception:
        pass

    return moved


def start_background_glossary_migration(shared_glossary_dir: str, logger=None, backup_root: str = None):
    """Start a daemon-thread migration sweep for the shared Glossary folder."""
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    with _BACKGROUND_MIGRATION_LOCK:
        existing = _BACKGROUND_MIGRATION_THREADS.get(root)
        if existing and existing.is_alive():
            return existing

        def _run():
            try:
                migrate_all_legacy_glossary_files(root, logger=logger)
            except Exception as exc:
                _safe_log(logger, f"Glossary migration sweep failed: {exc}")

        thread = threading.Thread(target=_run, name="GlossaryMigrationSweep", daemon=True)
        _BACKGROUND_MIGRATION_THREADS[root] = thread
        thread.start()
        return thread


def repair_nested_glossary_folder(shared_glossary_dir: str, book_name: str, logger=None):
    """Repair accidental Glossary/<book>/Glossary/<book>/ nesting."""
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    base = glossary_book_base_from_output(book_name)
    book_dir = get_book_glossary_dir(root, base, create=True)
    nested_dir = os.path.join(book_dir, "Glossary", sanitize_glossary_folder_name(base))
    if not os.path.isdir(nested_dir):
        return []

    moved = []
    for filename in os.listdir(nested_dir):
        src = os.path.join(nested_dir, filename)
        dst = os.path.join(book_dir, filename)
        if not os.path.isfile(src):
            continue
        if os.path.exists(dst):
            _safe_log(logger, f"Nested glossary repair skipped existing file: {dst}")
            continue
        try:
            shutil.move(src, dst)
            moved.append((src, dst))
            _safe_log(logger, f"Moved nested glossary file: {filename} -> {os.path.basename(book_dir)}/")
        except Exception as exc:
            _safe_log(logger, f"Nested glossary repair failed for {src}: {exc}")

    for empty_dir in (nested_dir, os.path.dirname(nested_dir)):
        try:
            if os.path.isdir(empty_dir) and not os.listdir(empty_dir):
                os.rmdir(empty_dir)
        except Exception:
            pass
    return moved


def repair_misplaced_glossary_backup(shared_glossary_dir: str, book_name: str, backup_root: str = None, logger=None):
    """Move accidental Glossary/<book>/Glossary_Backup files into book-owned storage."""
    root = resolve_shared_glossary_dir(shared_glossary_dir)
    base = glossary_book_base_from_output(book_name)
    book_dir = get_book_glossary_dir(root, base, create=True)
    misplaced_dir = os.path.join(book_dir, "Glossary_Backup")
    if not os.path.isdir(misplaced_dir):
        return []

    moved = []
    for filename in os.listdir(misplaced_dir):
        src = os.path.join(misplaced_dir, filename)
        if not os.path.isfile(src):
            continue
        file_base = legacy_glossary_base_from_filename(filename)
        if file_base and sanitize_glossary_folder_name(file_base).casefold() == sanitize_glossary_folder_name(base).casefold():
            target_dir = book_dir
        else:
            target_dir = os.path.join(book_dir, "Backups")
        os.makedirs(target_dir, exist_ok=True)
        dst = os.path.join(target_dir, filename)
        if os.path.exists(dst):
            try:
                if _files_are_identical(src, dst):
                    os.remove(src)
                    moved.append((src, dst))
                    _safe_log(logger, f"Removed duplicate misplaced glossary backup: {filename}")
                    continue
            except Exception:
                pass
            dst = _unique_legacy_destination(dst)
        try:
            shutil.move(src, dst)
            moved.append((src, dst))
            _safe_log(logger, f"Moved misplaced glossary backup: {filename} -> {os.path.relpath(target_dir, book_dir)}/")
        except Exception as exc:
            _safe_log(logger, f"Misplaced glossary backup repair failed for {src}: {exc}")

    try:
        if os.path.isdir(misplaced_dir) and not os.listdir(misplaced_dir):
            os.rmdir(misplaced_dir)
    except Exception:
        pass
    return moved


def migrate_legacy_named_files(shared_dir: str, folder_name: str, filenames, logger=None):
    """Move specific flat files into ``shared_dir/<folder_name>/``.

    This is used by glossary-adjacent stores whose filenames do not use the
    standard ``*_glossary`` suffix, such as manga glossary backups.
    """
    root = os.path.abspath(shared_dir or _default_glossary_base())
    if not os.path.isdir(root):
        return []

    target_dir = get_book_glossary_dir(root, folder_name, create=True)
    moved = []
    for filename in filenames or []:
        filename = os.path.basename(str(filename or ""))
        if not filename:
            continue
        src = os.path.join(root, filename)
        dst = os.path.join(target_dir, filename)
        if not os.path.isfile(src):
            continue
        if os.path.exists(dst):
            if _files_are_identical(src, dst):
                try:
                    os.remove(src)
                    moved.append((src, dst))
                    _safe_log(logger, f"Removed duplicate legacy file: {os.path.basename(src)}")
                    continue
                except Exception as exc:
                    _safe_log(logger, f"Legacy duplicate cleanup failed for {src}: {exc}")
                    continue
            dst = _unique_legacy_destination(dst)
            _safe_log(logger, f"Legacy file migration found existing destination; preserving old file as: {os.path.basename(dst)}")
        try:
            shutil.move(src, dst)
            moved.append((src, dst))
            _safe_log(logger, f"Moved legacy file: {os.path.basename(src)} -> {os.path.basename(target_dir)}/")
        except Exception as exc:
            _safe_log(logger, f"Legacy file migration failed for {src}: {exc}")
    return moved
