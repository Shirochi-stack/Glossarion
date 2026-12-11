"""Glossary change history: every saved version of a glossary, with GitHub-style diffs between them.

An extension of the Glossary Editor's backups (``glossary_files`` / ``glossary_document``), off until the
user turns on ``glossary_diff_tracking``. Each time a tracked glossary changes on disk, this module stores
the new file as one version in ``<glossary folder>/Backups/History/<file name>/``:

* ``index.json``: the versions, oldest first (id, time, operation, entry count, +added / -removed / ~modified
  against the version before);
* ``<id>.json.gz``: the file's text and the entries the Glossary Editor reads from it.

Versions are recorded after every editor save (Save, edits, Delete, Clean, Trim, Filter, Undo / Redo,
Restore), after a glossary extraction, before any editor change when the file changed elsewhere since the
last version (a translation's auto-glossary, another program), and when the history is opened. A version
equal to the newest one is never stored twice.

The diffs are computed on demand: :func:`diff_entries` (per entry, keyed by the raw name, with the fields
that changed) and :func:`diff_lines` (the file's lines, in hunks like a GitHub diff). Qt-free: the desktop
dialog (``glossary_history_dialog``) and the Flet tool (``ui/tools/glossary_history``) share it.
"""
from __future__ import annotations

import difflib
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import types
from typing import Any, Iterable, Optional

SETTING = "glossary_diff_tracking"
MAX_SETTING = "glossary_diff_max_versions"
DEFAULT_MAX = 500
INDEX = "index.json"

#: what a version's ``operation`` says, shown in both history screens
OPERATION_LABELS = {
    "baseline": "Tracking started",
    "editor_save": "Saved in the Glossary Editor",
    "extraction": "Glossary extraction",
    "outside": "Changed outside the editor",
    "restore_version": "Restored an earlier version",
    "opened": "Found when the history was opened",
}
#: filter groups for the version list: label -> operations
OPERATION_FILTERS = {
    "All changes": None,
    "Editor saves": ("editor_save",),
    "Extractions": ("extraction",),
    "Outside changes": ("outside", "opened"),
    "Restores": ("restore_version",),
}
CHANGE_KINDS = ("added", "removed", "modified")
_NAME_FIELDS = ("raw_name", "original_name", "name", "raw", "key")
_lock = threading.RLock()


def enabled(config: Optional[dict]) -> bool:
    return bool((config or {}).get(SETTING, False))


def max_versions(config: Optional[dict]) -> int:
    try:
        return max(0, int((config or {}).get(MAX_SETTING, DEFAULT_MAX)))
    except (TypeError, ValueError):
        return DEFAULT_MAX


def history_dir(glossary_path: str) -> str:
    """``<glossary folder>/Backups/History/<file name>`` (the editor's Backups folder)."""
    folder, name = os.path.split(os.path.abspath(glossary_path))
    return os.path.join(folder, "Backups", "History", name)


def operation_label(operation: str) -> str:
    return OPERATION_LABELS.get(operation, operation.replace("_", " ").capitalize())


# ---------------------------------------------------------------------------------------------- storage
def _read_index(folder: str) -> list[dict]:
    try:
        with open(os.path.join(folder, INDEX), encoding="utf-8") as f:
            data = json.load(f)
        return [row for row in data if isinstance(row, dict) and row.get("id")]
    except (OSError, ValueError):
        return []


def _write_json_atomic(path: str, data: Any, *, gz: bool = False) -> None:
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        raw = json.dumps(data, ensure_ascii=False, indent=None if gz else 1).encode("utf-8")
        with os.fdopen(fd, "wb") as f:
            f.write(gzip.compress(raw) if gz else raw)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError:
        return None
    return raw.decode("utf-8-sig", errors="replace")


def _parse_entries(path: str, config: dict) -> Any:
    """What the Glossary Editor loads from ``path`` (a list of entries, or a mapping for dict glossaries)."""
    try:
        import glossary_document
        doc = types.SimpleNamespace()
        glossary_document.reparse_glossary_file(doc, path, dict(config or {}))
        return doc.current_glossary_data
    except Exception:
        return None


def versions(glossary_path: str) -> list[dict]:
    """The recorded versions, newest first, each with its ``label``."""
    rows = _read_index(history_dir(glossary_path))
    for row in rows:
        row["label"] = operation_label(row.get("operation", ""))
    return list(reversed(rows))


def load_version(glossary_path: str, version_id: str) -> dict:
    """``{'text', 'entries', ...}`` of one version (empty text and entries when it is gone)."""
    try:
        with open(os.path.join(history_dir(glossary_path), f"{version_id}.json.gz"), "rb") as f:
            return json.loads(gzip.decompress(f.read()).decode("utf-8"))
    except (OSError, ValueError):
        return {"text": "", "entries": []}


def record(glossary_path: str, operation: str, config: Optional[dict], *, force: bool = False,
           note: str = "") -> Optional[dict]:
    """Store the file as a new version when tracking is on (or ``force``) and it differs from the newest one.

    Returns the new index row, or None. Never raises: a failure here must not break a save."""
    if not glossary_path or not (force or enabled(config)):
        return None
    try:
        with _lock:
            return _record(glossary_path, operation, config or {}, note)
    except Exception:
        return None


def _record(glossary_path: str, operation: str, config: dict, note: str) -> Optional[dict]:
    text = _read_text(glossary_path)
    if text is None:
        return None
    folder = history_dir(glossary_path)
    rows = _read_index(folder)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if rows and rows[-1].get("sha") == digest:
        return None
    entries = _parse_entries(glossary_path, config)
    previous = load_version(glossary_path, rows[-1]["id"]).get("entries") if rows else None
    counts = {kind: 0 for kind in CHANGE_KINDS}
    if rows:
        for change in diff_entries(previous, entries):
            counts[change["kind"]] += 1
    else:
        counts["added"] = len(_keyed(entries))
    now = time.time()
    version_id = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}"
    while any(row["id"] == version_id for row in rows):
        version_id += "_"
    row = {"id": version_id, "time": now, "operation": operation, "sha": digest, "size": len(text.encode("utf-8")),
           "entries": len(_keyed(entries)), **counts}
    if note:
        row["note"] = note
    _write_json_atomic(os.path.join(folder, f"{version_id}.json.gz"),
                       {"text": text, "entries": entries, "path": os.path.abspath(glossary_path)}, gz=True)
    rows.append(row)
    limit = max_versions(config)
    if limit and len(rows) > limit:
        for old in rows[:-limit]:
            try:
                os.unlink(os.path.join(folder, f"{old['id']}.json.gz"))
            except OSError:
                pass
        rows = rows[-limit:]
    _write_json_atomic(os.path.join(folder, INDEX), rows)
    row = dict(row, label=operation_label(operation))
    return row


def catch_up(glossary_path: str, config: Optional[dict], operation: str = "outside") -> Optional[dict]:
    """Record the file when it changed since the newest version (a change made outside the editor).
    The first version of a glossary is its ``baseline``."""
    if not glossary_path or not enabled(config) or not os.path.isfile(glossary_path):
        return None
    has_history = bool(_read_index(history_dir(glossary_path)))
    return record(glossary_path, operation if has_history else "baseline", config)


def set_enabled(config: dict, on: bool, glossary_path: str = "") -> Optional[dict]:
    """Turn tracking on or off in ``config`` (the caller saves it); turning it on records the open
    glossary as the baseline."""
    config[SETTING] = bool(on)
    return catch_up(glossary_path, config) if on and glossary_path else None


def clear(glossary_path: str) -> None:
    shutil.rmtree(history_dir(glossary_path), ignore_errors=True)


def restore(glossary_path: str, version_id: str, config: Optional[dict]) -> Optional[dict]:
    """Write a version's text back over the glossary, then record it as a new version (the current
    file is recorded first, so nothing is lost)."""
    data = load_version(glossary_path, version_id)
    if not data.get("text"):
        raise ValueError("That version is no longer in the history.")
    record(glossary_path, "outside", config, force=True)
    folder = os.path.dirname(os.path.abspath(glossary_path))
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(data["text"])
        os.replace(tmp, glossary_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return record(glossary_path, "restore_version", config, force=True, note=version_id)


# ---------------------------------------------------------------------------------------------- diffs
def _entry_name(entry: dict) -> str:
    for field in _NAME_FIELDS:
        value = entry.get(field)
        if value not in (None, ""):
            return str(value)
    return ""


def _keyed(entries: Any) -> dict[str, dict]:
    """``{key: entry}``. Keys are the raw name (``name #2`` for a repeated one); a dict glossary's
    ``{raw: translated}`` pairs become entries."""
    if isinstance(entries, dict):
        source = entries.get("entries") if isinstance(entries.get("entries"), dict) else entries
        items = []
        for raw, value in source.items():
            if isinstance(value, dict):
                items.append({"raw_name": raw, **value})
            else:
                items.append({"raw_name": raw, "translated_name": value})
        entries = items
    keyed: dict[str, dict] = {}
    for index, entry in enumerate(entries or ()):
        if not isinstance(entry, dict):
            continue
        name = _entry_name(entry) or f"(entry {index + 1})"
        key, n = name, 1
        while key in keyed:
            n += 1
            key = f"{name} #{n}"
        keyed[key] = entry
    return keyed


def _fields(entry: dict) -> dict[str, str]:
    return {str(k): "" if v is None else (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
            for k, v in entry.items() if not str(k).startswith("_") or str(k) == "_section"}


def diff_entries(old: Any, new: Any) -> list[dict]:
    """Per-entry changes from ``old`` to ``new``, in the new file's order (removed ones where they were).

    Each change: ``kind`` (added / removed / modified), ``key``, ``raw``, ``type``, ``translated`` (new, or old
    for a removed one), ``old_translated``, ``fields`` ([(field, old, new)] that differ; every field for an
    added or removed entry)."""
    before, after = _keyed(old), _keyed(new)
    changes: list[dict] = []

    def change(kind, key, entry, other=None):
        a = _fields(other or {}) if kind != "added" else {}
        b = _fields(entry) if kind != "removed" else {}
        if kind == "removed":
            a = _fields(entry)
        names = list(dict.fromkeys([*a, *b]))
        fields = [(name, a.get(name, ""), b.get(name, "")) for name in names if a.get(name, "") != b.get(name, "")]
        source = entry
        return {"kind": kind, "key": key, "raw": _entry_name(source) or key,
                "type": str(source.get("type", "") or (other or {}).get("type", "") or ""),
                "translated": str(source.get("translated_name", "") or ""),
                "old_translated": str((other or entry).get("translated_name", "") or "") if kind != "added" else "",
                "fields": fields}

    old_keys, new_keys = list(before), list(after)
    matcher = difflib.SequenceMatcher(None, old_keys, new_keys, autojunk=False)
    for _tag, i1, i2, j1, j2 in matcher.get_opcodes():
        # removed entries come before the added ones at the same place, like a line diff
        for key in old_keys[i1:i2]:
            if key not in after:
                changes.append(change("removed", key, before[key]))
        for key in new_keys[j1:j2]:
            if key not in before:
                changes.append(change("added", key, after[key]))
            elif _fields(before[key]) != _fields(after[key]):
                changes.append(change("modified", key, after[key], before[key]))
    return changes


def filter_changes(changes: Iterable[dict], kinds: Optional[Iterable[str]] = None,
                   types_: Optional[Iterable[str]] = None, query: str = "",
                   field: str = "") -> list[dict]:
    """The changes of the chosen kinds and entry types whose raw / translated names, or any changed
    value, contain ``query`` (case-insensitive); ``field`` keeps only changes to that field."""
    kinds = set(kinds) if kinds is not None else None
    types_ = {t.lower() for t in types_} if types_ is not None else None
    needle = (query or "").strip().lower()
    result = []
    for item in changes:
        if kinds is not None and item["kind"] not in kinds:
            continue
        if types_ is not None and (item.get("type") or "").lower() not in types_:
            continue
        if field and not any(name == field for name, _a, _b in item["fields"]):
            continue
        if needle:
            hay = " ".join([item["raw"], item["translated"], item["old_translated"],
                            *(f"{a} {b}" for _n, a, b in item["fields"])]).lower()
            if needle not in hay:
                continue
        result.append(item)
    return result


def change_counts(changes: Iterable[dict]) -> dict[str, int]:
    counts = {kind: 0 for kind in CHANGE_KINDS}
    for item in changes:
        counts[item["kind"]] += 1
    return counts


def entry_types(changes: Iterable[dict]) -> list[str]:
    return sorted({item["type"] for item in changes if item.get("type")}, key=str.lower)


def changed_fields(changes: Iterable[dict]) -> list[str]:
    return list(dict.fromkeys(name for item in changes for name, _a, _b in item["fields"]))


def diff_lines(old_text: str, new_text: str, context: int = 3) -> list[dict]:
    """The file diff as GitHub shows it: ``hunk`` headers, then ``context`` / ``added`` / ``removed`` lines
    with their old and new line numbers (``old`` / ``new``, None where a side has no line)."""
    a = (old_text or "").splitlines()
    b = (new_text or "").splitlines()
    rows: list[dict] = []
    for group in difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(context):
        first, last = group[0], group[-1]
        rows.append({"kind": "hunk", "old": None, "new": None,
                     "text": f"@@ -{first[1] + 1},{last[2] - first[1]} +{first[3] + 1},{last[4] - first[3]} @@"})
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                for offset in range(i2 - i1):
                    rows.append({"kind": "context", "old": i1 + offset + 1, "new": j1 + offset + 1,
                                 "text": a[i1 + offset]})
                continue
            for i in range(i1, i2):
                rows.append({"kind": "removed", "old": i + 1, "new": None, "text": a[i]})
            for j in range(j1, j2):
                rows.append({"kind": "added", "old": None, "new": j + 1, "text": b[j]})
    return rows


def compare(glossary_path: str, newer_id: str, older_id: Optional[str] = None, context: int = 3) -> dict:
    """``{'changes', 'lines', 'newer', 'older'}`` between two versions; without ``older_id`` the version
    before ``newer_id`` (an empty glossary for the first one), with ``""`` an empty glossary. Either id may be
    ``"current"``: the file now. ``context`` is the unchanged lines kept around each line change."""
    rows = list(reversed(versions(glossary_path)))
    ids = [row["id"] for row in rows]

    def side(version_id):
        if not version_id:
            return {"text": "", "entries": []}
        if version_id == "current":
            return {"text": _read_text(glossary_path) or "", "entries": _parse_entries(glossary_path, {})}
        return load_version(glossary_path, version_id)

    if older_id is None and newer_id in ids:
        position = ids.index(newer_id)
        older_id = ids[position - 1] if position else ""
    elif older_id is None:
        older_id = ids[-1] if newer_id == "current" and ids else ""
    older, newer = side(older_id), side(newer_id)
    return {"changes": diff_entries(older.get("entries"), newer.get("entries")),
            "lines": diff_lines(older.get("text", ""), newer.get("text", ""), context),
            "newer": newer_id, "older": older_id or None}


def changes_as_text(changes: Iterable[dict]) -> str:
    """The entry changes as plain text (Copy), one block per entry."""
    out = []
    marks = {"added": "+", "removed": "-", "modified": "~"}
    for item in changes:
        head = f"{marks[item['kind']]} [{item['type'] or '-'}] {item['raw']}"
        if item["kind"] == "modified" and item["old_translated"] != item["translated"]:
            head += f": {item['old_translated']} -> {item['translated']}"
        elif item["translated"] or item["old_translated"]:
            head += f": {item['translated'] or item['old_translated']}"
        out.append(head)
        if item["kind"] == "modified":
            for name, a, b in item["fields"]:
                if name != "translated_name":
                    out.append(f"    {name}: {a!s} -> {b!s}")
    return "\n".join(out)


def lines_as_text(lines: Iterable[dict]) -> str:
    marks = {"hunk": "", "context": " ", "added": "+", "removed": "-"}
    return "\n".join(f"{marks[row['kind']]}{row['text']}" for row in lines)


def format_time(stamp: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp))
