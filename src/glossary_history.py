"""Glossary change history: every saved version of a glossary, with GitHub-style diffs between them.

An extension of the Glossary Editor's backups (``glossary_files`` / ``glossary_document``), off until the
user turns on ``glossary_diff_tracking``. Each time a tracked glossary changes on disk, this module stores
the new file as one version in ``<glossary folder>/Backups/History/<file name>/``:

* ``index.json``: the versions, oldest first (id, time, operation, entry count, +added / -removed / ~modified
  against the version before);
* ``<id>.json.gz``: the file's text and the entries the Glossary Editor reads from it.

Versions are recorded after every editor save (Save, edits, Delete, Clean, Trim, Filter, Undo / Redo,
Restore), after a glossary extraction, a glossary refinement and a minimal glossary pass, before any editor
change when the file changed elsewhere since the last version (a translation's auto-glossary, another
program), and when the history is opened. A version equal to the newest one is never stored twice.

Deduplication passes are versions too (``kind: "dedup"``, :func:`record_dedup` / :func:`run_dedup`): every
time a run deduplicates the glossary's entries in memory (each extraction batch, each refinement type, the
minimal pass merge, a Single Pass chapter, ...), even from parallel requests, the entries before and after
that pass are stored with its ``context`` ("Glossary refinement - character entries dedup (3/3 chunks)"), so
its diff is exactly what the pass removed, merged or changed. They are not file snapshots: the file versions
compare with the file version before them, and "never store the same file twice" only looks at those.

The diffs are computed on demand: :func:`diff_entries` (per entry, keyed by the raw name, with the fields
that changed) and :func:`diff_lines` (the file's lines, in hunks like a GitHub diff). Qt-free: the desktop
dialog (``glossary_history_dialog``) and the Flet tool (``ui/tools/glossary_history``) share it.
"""
from __future__ import annotations

import copy
import difflib
import gzip
import hashlib
import json
import os
import re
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
    "refinement": "Glossary refinement",
    "minimal_pass": "Minimal glossary pass",
    "unified": "Unified",  # a unified glossary write; its context says which merge or rebuild
}
#: the runs that deduplicate entries or can be stopped: operation suffix -> short source name
RUN_SOURCES = {
    "extraction": "Extraction",
    "refinement": "Refinement",
    "minimal": "Minimal pass",
    "auto_glossary": "Auto-glossary",
    "single_pass": "Single Pass",
    "image_glossary": "Image glossary",
    "vision_ocr": "Vision OCR",
    "manga": "Manga",
    "editor": "Editor",
    "unified": "Unified",
}
DEDUP_KIND = "dedup"
STOP_KIND = "stop"
#: kinds that are not file versions: kind -> (short tag, operation prefix)
PASS_KINDS = {DEDUP_KIND: ("Dedup", "dedup_"), STOP_KIND: ("Stop", "stop_")}
# deduplication passes (kind "dedup"): before -> after of one pass; stops (kind "stop"): the glossary when a
# run started -> the glossary when a stop flag ended it. Neither is a file version.
for _suffix, _source in RUN_SOURCES.items():
    OPERATION_LABELS[f"dedup_{_suffix}"] = f"Dedup: {_source}"
    if _suffix != "editor":
        OPERATION_LABELS[f"stop_{_suffix}"] = f"Stop: {_source}"
DEDUP_OPERATIONS = tuple(op for op in OPERATION_LABELS if op.startswith("dedup_"))
STOP_OPERATIONS = tuple(op for op in OPERATION_LABELS if op.startswith("stop_"))
FILE_OPERATIONS = tuple(op for op in OPERATION_LABELS if op not in DEDUP_OPERATIONS + STOP_OPERATIONS)
#: filter groups for the version list: label -> operations
OPERATION_FILTERS = {
    "All changes": None,
    "File versions only": FILE_OPERATIONS,
    "Editor saves": ("editor_save",),
    "Extractions": ("extraction",),
    "Glossary refinement": ("refinement",),
    "Minimal glossary pass": ("minimal_pass",),
    "Outside changes": ("outside", "opened"),
    "Restores": ("restore_version",),
    "Unified: all": ("unified", "dedup_unified", "stop_unified"),
    "Dedup: all": DEDUP_OPERATIONS,
    "Dedup: chunks only": DEDUP_OPERATIONS,
    "Hide chunk versions": None,
    **{OPERATION_LABELS[op]: (op,) for op in DEDUP_OPERATIONS},
    "Stops: all": STOP_OPERATIONS,
    **{OPERATION_LABELS[op]: (op,) for op in STOP_OPERATIONS},
}
#: the filters that also look at a version's ``chunk`` (one chunk of a run): label -> keep chunk versions?
CHUNK_FILTERS = {"Dedup: chunks only": True, "Hide chunk versions": False}


def in_filter(row: dict, label: str) -> bool:
    """Whether the version list's kind filter ``label`` (an :data:`OPERATION_FILTERS` key) keeps ``row``."""
    wanted = OPERATION_FILTERS.get(label)
    if wanted is not None and row.get("operation") not in wanted:
        return False
    if label in CHUNK_FILTERS and bool(row.get("chunk")) != CHUNK_FILTERS[label]:
        return False
    return True


def what_matches(row: dict, text: str) -> bool:
    """The What filter: every word of ``text`` (any case) is in the version's title or full context."""
    words = str(text or "").lower().split()
    if not words:
        return True
    haystack = " ".join(str(row.get(key) or "") for key in ("label", "full_label", "context", "note")).lower()
    haystack = haystack or version_details(row).lower()
    return all(word in haystack for word in words)
CHANGE_KINDS = ("added", "removed", "modified")
_NAME_FIELDS = ("raw_name", "original_name", "name", "raw", "key")
_lock = threading.RLock()
_saved_settings_cache: dict = {"key": None, "value": {}}


def enabled(config: Optional[dict]) -> bool:
    return bool((config or {}).get(SETTING, False))


def _saved_settings() -> dict:
    """The tracker's settings from the saved config.json, for runs that hold no config dict (an extraction
    batch, a refinement chunk, the translation's auto-glossary). ``CONFIG_PATH`` (what the extraction reads)
    when it is set, else the app's config file. Re-read only when the file changes; never raises."""
    try:
        candidates = [os.environ.get("CONFIG_PATH") or ""]
        try:
            import app_paths
            candidates.append(app_paths.config_file_path())
        except Exception:
            pass
        for path in candidates:
            if not path:
                continue
            try:
                stat = os.stat(path)
            except OSError:
                continue
            key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
            cache = _saved_settings_cache
            if cache["key"] != key:
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                data = data if isinstance(data, dict) else {}
                cache["value"] = {name: data[name] for name in (SETTING, MAX_SETTING) if name in data}
                cache["key"] = key
            return cache["value"]
    except Exception:
        pass
    return {}


def _settings(config: Optional[dict]) -> dict:
    return config if config is not None else _saved_settings()


def is_dedup(row: Optional[dict]) -> bool:
    return bool(row) and row.get("kind") == DEDUP_KIND


def is_stop(row: Optional[dict]) -> bool:
    return bool(row) and row.get("kind") == STOP_KIND


def is_pass(row: Optional[dict]) -> bool:
    """A deduplication pass or a stop: a before -> after of a run, not a file version (never restored)."""
    return bool(row) and row.get("kind") in PASS_KINDS


def version_details(row: dict) -> str:
    """A version's full description (tooltips, the comparison header): its operation and its whole context."""
    label = operation_label(row.get("operation", ""))
    context = str(row.get("context") or "").strip()
    return f"{label} · {context}" if context else label


#: the context words a short title drops: the tag says them already, or a shorter word says the same
_SHORTER = (
    (r"\s*\b(?:dedup|deduplication)\b", ""),
    (r"\bstopped(?: by (?:the )?user)?\s*", ""),
    (r"\bgraceful stop\b", "graceful"),
    (r"\s*\(stop\)", ""),
    (r"\bHTML files\b", "files"),
    (r"\b(parallel|sequential) requests?\b", r"\1"),
    (r"\bchunk\(s\)", "chunks"),
    (r"(\d+) pass entries into (\d+) existing", r"\1 into \2"),
    (r"\bwith (\d+) of (\d+) entry types done\b", r"\1/\2 types done"),
    (r"\(\s*\)", ""),
    (r"\s{2,}", " "),
)


def version_title(row: dict) -> str:
    """The version lists' one-line title, every fact once: a deduplication pass or a stop is its tag, the run
    and the phase ("Dedup · Extraction batch 3/12 (4 files, parallel)", "Stop · Refinement character entries
    (2 of 5 chunks done)"); any other version is its operation. :func:`version_details` has the full context."""
    kind = PASS_KINDS.get(row.get("kind"))
    operation = str(row.get("operation", ""))
    context = str(row.get("context") or "").strip()
    if not kind:
        return version_details(row)
    tag, prefix = kind
    suffix = operation[len(prefix):] if operation.startswith(prefix) else operation
    head, sep, phase = context.partition(" – ")
    if not sep:
        head, phase = "", context
    source = RUN_SOURCES.get(suffix, operation_label(operation))
    source += "".join(f" {part}" for part in re.findall(r"\[[^\]]*\]", head))  # a unified glossary's group
    for pattern, repl in _SHORTER:
        phase = re.sub(pattern, repl, phase, flags=re.IGNORECASE)
    phase = phase.strip(" –-")
    return f"{tag} · {source} {phase}" if phase else f"{tag} · {source}"


def glossary_file_for(output_path: str, *, prefer_csv: bool = True) -> str:
    """The file a run's history is kept for: the ``.csv`` beside a ``.json`` output (what the extraction
    writes and the Glossary Editor opens) when it exists, else the JSON when that exists; before either is
    written, the CSV (``prefer_csv``) or ``output_path``."""
    if not output_path:
        return output_path
    stem, ext = os.path.splitext(output_path)
    if ext.lower() != ".json":
        return output_path
    csv_path = stem + ".csv"
    if os.path.isfile(csv_path):
        return csv_path
    if os.path.isfile(output_path) or not prefer_csv:
        return output_path
    return csv_path


def max_versions(config: Optional[dict]) -> int:
    """Versions to keep (0 = unlimited): of the file versions, and as many deduplication passes."""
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


def _write_bytes_atomic(path: str, raw: bytes) -> None:
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _write_json_atomic(path: str, data: Any, *, gz: bool = False) -> None:
    raw = json.dumps(data, ensure_ascii=False, indent=None if gz else 1).encode("utf-8")
    _write_bytes_atomic(path, gzip.compress(raw) if gz else raw)


def _new_id(rows: list[dict], folder: str, now: float) -> str:
    """A version id unique in the index and on disk (two versions in one millisecond get ``_2``, ``_3``...)."""
    base = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int(now * 1000) % 1000:03d}"
    taken = {row["id"] for row in rows}
    version_id, n = base, 1
    while version_id in taken or os.path.exists(os.path.join(folder, f"{version_id}.json.gz")):
        n += 1
        version_id = f"{base}_{n}"
    return version_id


def _prune(rows: list[dict], folder: str, config: dict) -> list[dict]:
    """Keep the newest ``max_versions`` file versions, as many deduplication passes and as many stops (a run's
    many passes must not push the file versions out)."""
    limit = max_versions(config)
    if not limit:
        return rows
    drop: set = set()
    for kind in (None, *PASS_KINDS):
        group = [row for row in rows if (row.get("kind") if is_pass(row) else None) == kind]
        if len(group) > limit:
            drop.update(row["id"] for row in group[:-limit])
    for version_id in drop:
        try:
            os.unlink(os.path.join(folder, f"{version_id}.json.gz"))
        except OSError:
            pass
    return [row for row in rows if row["id"] not in drop]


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
    """The recorded versions, newest first, each with its one-line ``label`` (:func:`version_title`), its
    ``full_label`` (:func:`version_details`, the whole context) and ``operation_label``."""
    rows = _read_index(history_dir(glossary_path))
    for row in rows:
        row["operation_label"] = operation_label(row.get("operation", ""))
        row["label"] = version_title(row)
        row["full_label"] = version_details(row)
    return list(reversed(rows))


def load_version(glossary_path: str, version_id: str) -> dict:
    """``{'text', 'entries', ...}`` of one version (empty text and entries when it is gone)."""
    try:
        with open(os.path.join(history_dir(glossary_path), f"{version_id}.json.gz"), "rb") as f:
            return json.loads(gzip.decompress(f.read()).decode("utf-8"))
    except (OSError, ValueError):
        return {"text": "", "entries": []}


def record(glossary_path: str, operation: str, config: Optional[dict], *, force: bool = False,
           note: str = "", context: str = "") -> Optional[dict]:
    """Store the file as a new version when tracking is on (or ``force``) and it differs from the newest one.

    Returns the new index row, or None. Never raises: a failure here must not break a save. Without a
    ``config`` (a run that holds none) the saved config.json says whether tracking is on."""
    if not glossary_path:
        return None
    try:
        config = _settings(config)
        if not (force or enabled(config)):
            return None
        with _lock:
            return _record(glossary_path, operation, config or {}, note, context)
    except Exception:
        return None


def _file_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if not is_pass(row)]


def _record(glossary_path: str, operation: str, config: dict, note: str, context: str = "") -> Optional[dict]:
    text = _read_text(glossary_path)
    if text is None:
        return None
    folder = history_dir(glossary_path)
    rows = _read_index(folder)
    file_rows = _file_rows(rows)  # deduplication passes and stops are not file versions
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if file_rows and file_rows[-1].get("sha") == digest:
        return None
    entries = _parse_entries(glossary_path, config)
    previous = load_version(glossary_path, file_rows[-1]["id"]).get("entries") if file_rows else None
    counts = {kind: 0 for kind in CHANGE_KINDS}
    if file_rows:
        for change in diff_entries(previous, entries):
            counts[change["kind"]] += 1
    else:
        counts["added"] = len(_keyed(entries))
    now = time.time()
    version_id = _new_id(rows, folder, now)
    row = {"id": version_id, "time": now, "operation": operation, "sha": digest, "size": len(text.encode("utf-8")),
           "entries": len(_keyed(entries)), **counts}
    if note:
        row["note"] = note
    if context:
        row["context"] = str(context).strip()
    _write_json_atomic(os.path.join(folder, f"{version_id}.json.gz"),
                       {"text": text, "entries": entries, "path": os.path.abspath(glossary_path)}, gz=True)
    rows.append(row)
    rows = _prune(rows, folder, config)
    _write_json_atomic(os.path.join(folder, INDEX), rows)
    return dict(row, label=version_title(row))


# ---------------------------------------------------------------------------------------------- dedup passes
def dedup_tracking(glossary_path: str, config: Optional[dict] = None) -> bool:
    """Whether a deduplication pass on ``glossary_path``'s entries is recorded (tracking on). Never raises."""
    try:
        return bool(glossary_path) and enabled(_settings(config))
    except Exception:
        return False


def dedup_snapshot(glossary_path: str, entries: Any, config: Optional[dict] = None) -> Optional[list]:
    """A copy of the entries before a deduplication pass (the pass may change them in place), or None when
    tracking is off: then nothing is copied."""
    if not dedup_tracking(glossary_path, config):
        return None
    try:
        return copy.deepcopy(list(entries or ()))
    except Exception:
        return None


def _entries_text(entries: Any) -> str:
    """A pass's entries as text for the File diff tab: one JSON object per line."""
    if isinstance(entries, dict):
        return json.dumps(entries, ensure_ascii=False, indent=1, default=str)
    return "\n".join(json.dumps(entry, ensure_ascii=False, default=str) for entry in (entries or ()))


def record_dedup(glossary_path: str, before_entries: Any, after_entries: Any, config: Optional[dict] = None, *,
                 operation: str = "dedup_extraction", context: str = "", chunk: str = "") -> Optional[dict]:
    """Record one deduplication pass on ``glossary_path``'s entries as a version (``kind: "dedup"``): its
    ``before_entries`` and ``after_entries``, so its diff is what that pass removed, merged or changed, with
    the caller's ``context`` (which run, batch, chunk or phase). Recorded even when it changed nothing.

    Safe from parallel requests: the work is done outside the lock, which only covers the id and the index.
    ``chunk`` ("2/3") marks one chunk's pass of a run (the request's own chunk number, so chunks finishing out
    of order keep theirs); the "chunks" filters show or hide those.

    Returns the new index row, or None; never raises. Tracking off: nothing is done."""
    return _record_pass(DEDUP_KIND, glossary_path, before_entries, after_entries, config, operation, context, chunk)


def _record_pass(kind: str, glossary_path: str, before_entries: Any, after_entries: Any, config: Optional[dict],
                 operation: str, context: str, chunk: str = "") -> Optional[dict]:
    """A before -> after version of ``kind`` (a deduplication pass or a stop). Never raises."""
    if not glossary_path or before_entries is None:
        return None
    try:
        config = _settings(config)
        if not enabled(config):
            return None
        before = before_entries if isinstance(before_entries, (list, dict)) else list(before_entries)
        after = after_entries if isinstance(after_entries, (list, dict)) else list(after_entries or ())
        counts = change_counts(diff_entries(before, after))
        folder = history_dir(glossary_path)
        context = str(context or "").strip()
        blob = gzip.compress(json.dumps({
            "kind": kind, "operation": operation, "context": context, "path": os.path.abspath(glossary_path),
            "text": _entries_text(after), "entries": after,
            "before_text": _entries_text(before), "before_entries": before,
        }, ensure_ascii=False, default=str).encode("utf-8"))
        with _lock:
            rows = _read_index(folder)
            now = time.time()
            version_id = _new_id(rows, folder, now)
            row = {"id": version_id, "time": now, "operation": operation, "kind": kind, "context": context,
                   "entries": len(_keyed(after)), "entries_before": len(_keyed(before)), **counts}
            if chunk:
                row["chunk"] = str(chunk)
            _write_bytes_atomic(os.path.join(folder, f"{version_id}.json.gz"), blob)
            rows.append(row)
            rows = _prune(rows, folder, config)
            _write_json_atomic(os.path.join(folder, INDEX), rows)
        return dict(row, label=version_title(row))
    except Exception:
        return None


def run_dedup(dedupe_fn, entries: Any, glossary_path: str, *, operation: str, context: str = "",
              config: Optional[dict] = None, chunk: str = "") -> Any:
    """``dedupe_fn(entries)``, recorded as a deduplication pass (:func:`record_dedup`) when tracking is on.
    With tracking off it is only the call. The pass's own errors reach the caller as before."""
    before = dedup_snapshot(glossary_path, entries, config)
    after = dedupe_fn(entries)
    if before is not None:
        record_dedup(glossary_path, before, after, config, operation=operation, context=context, chunk=chunk)
    return after


# ---------------------------------------------------------------------------------------------- stops
def stop_reason() -> str:
    """How the run was stopped, for a stop's context: "graceful stop" (the first Stop click lets the requests
    running finish) or "stop"."""
    return "graceful stop" if os.environ.get("GRACEFUL_STOP") == "1" else "stop"


def stop_context(source: str, where: str = "", reason: Optional[str] = None) -> str:
    """A stop's context: "<source> – stopped <where> (graceful stop)"."""
    where = str(where or "").strip()
    return f"{source} – stopped" + (f" {where}" if where else "") + f" ({reason or stop_reason()})"


def record_stop(glossary_path: str, before_entries: Any, after_entries: Any, config: Optional[dict] = None, *,
                operation: str, source: str, where: str = "", reason: Optional[str] = None) -> Optional[dict]:
    """Record a run a stop flag ended (``kind: "stop"``): the glossary when it started -> what it left behind,
    for a run that holds both in memory (:class:`RunStop` reads the file instead). Never raises; tracking off:
    nothing is done."""
    if before_entries is None or not dedup_tracking(glossary_path, config):
        return None
    return _record_pass(STOP_KIND, glossary_path, before_entries, after_entries, config, operation,
                        stop_context(source, where, reason))


class RunStop:
    """The glossary when a run started, so a stop flag that ends the run records what the run left behind: a
    version (``kind: "stop"``) of the glossary at the start -> the glossary at the stop, named
    "<source> – stopped <where> (graceful stop)". The run sets :attr:`where` as it goes ("after batch 3/10").

    With tracking off nothing is read or kept, and :meth:`record` does nothing. Never raises. One stop is
    recorded per run even when several threads see the flag."""

    def __init__(self, glossary_path: str, operation: str, source: str = "", config: Optional[dict] = None):
        self.path, self.operation, self.source, self.config = glossary_path, operation, source, config
        self.where = ""
        self.start: Any = None
        self._done = False
        try:
            if dedup_tracking(glossary_path, config):
                self.start = self._entries_now()
        except Exception:
            self.start = None

    @property
    def tracking(self) -> bool:
        return self.start is not None

    def _entries_now(self) -> Any:
        if not os.path.isfile(self.path):
            return []
        entries = _parse_entries(self.path, _settings(self.config))
        return [] if entries is None else entries

    def record(self, where: str = "", entries: Any = None, reason: Optional[str] = None) -> Optional[dict]:
        """Record the stop: the start -> ``entries`` (default: the glossary file now). Once per run."""
        if self.start is None:
            return None
        try:
            with _lock:
                if self._done:
                    return None
                self._done = True
            after = self._entries_now() if entries is None else entries
            return _record_pass(STOP_KIND, self.path, self.start, after, self.config, self.operation,
                                stop_context(self.source, where or self.where, reason))
        except Exception:
            return None


def catch_up(glossary_path: str, config: Optional[dict], operation: str = "outside") -> Optional[dict]:
    """Record the file when it changed since the newest file version (a change made outside the editor).
    The first file version of a glossary is its ``baseline``. Without a ``config`` the saved one decides."""
    config = _settings(config)
    if not glossary_path or not enabled(config) or not os.path.isfile(glossary_path):
        return None
    has_history = bool(_file_rows(_read_index(history_dir(glossary_path))))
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
    if data.get("kind") in PASS_KINDS:
        raise ValueError("A deduplication pass or a stop is not a saved file and cannot be restored; "
                         "restore a file version instead.")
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
    """``{'changes', 'lines', 'newer', 'older'}`` between two versions; without ``older_id`` the file version
    before ``newer_id`` (an empty glossary for the first one), or for a deduplication pass the entries before
    that pass (``dedup_before`` is then True); with ``""`` an empty glossary. Either id may be ``"current"``:
    the file now. ``context`` is the unchanged lines kept around each line change."""
    rows = list(reversed(versions(glossary_path)))
    by_id = {row["id"]: row for row in rows}
    file_ids = [row["id"] for row in rows if not is_pass(row)]

    def side(version_id):
        if not version_id:
            return {"text": "", "entries": []}
        if version_id == "current":
            return {"text": _read_text(glossary_path) or "", "entries": _parse_entries(glossary_path, {})}
        return load_version(glossary_path, version_id)

    if older_id is None and is_pass(by_id.get(newer_id)):
        newer = side(newer_id)
        older = {"text": newer.get("before_text", ""), "entries": newer.get("before_entries")}
        return {"changes": diff_entries(older["entries"], newer.get("entries")),
                "lines": diff_lines(older["text"], newer.get("text", ""), context),
                "newer": newer_id, "older": None, "dedup_before": True,
                "pass_kind": by_id[newer_id].get("kind")}
    if older_id is None and newer_id in file_ids:
        position = file_ids.index(newer_id)
        older_id = file_ids[position - 1] if position else ""
    elif older_id is None:
        older_id = file_ids[-1] if newer_id == "current" and file_ids else ""
    older, newer = side(older_id), side(newer_id)
    return {"changes": diff_entries(older.get("entries"), newer.get("entries")),
            "lines": diff_lines(older.get("text", ""), newer.get("text", ""), context),
            "newer": newer_id, "older": older_id or None}


def comparison_title(result: dict, labels: dict, newer_id: str) -> str:
    """The detail header of a version compared with what came before it (both history screens): the
    previous version, the first version, or a deduplication pass's entries before it."""
    if result.get("dedup_before"):
        if result.get("pass_kind") == STOP_KIND:
            return f"The glossary when the run started → at the stop {labels[newer_id]}"
        return f"Before → after the deduplication pass {labels[newer_id]}"
    older = result.get("older")
    return f"{labels.get(older, older)} → {labels[newer_id]}" if older else f"{labels[newer_id]}: the first version"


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
