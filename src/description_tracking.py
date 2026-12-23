"""Description tracker: the earlier descriptions of glossary entries.

Glossary deduplication, the merge of a new extraction into an existing glossary and glossary refinement keep one
description per entry and drop the others. With the Description tracker on (Glossary Refinement settings, off by
default), every description they drop for an entry of a selected type (Characters / All / Custom, the Glossary
Compliance entry-type filter) is kept in ``<book>_description_tracker.json`` next to the book's glossary (the
relations tracker's folder and stem rule):

    {"version": 1, "updated_at": "...",
     "entries": {"<tracker key of the raw name>": {
         "raw_name": "...", "translated_name": "...", "type": "character",
         "previous": [{"text": "...", "source": "dedup|merge|refinement|update", "chapter": 12,
                       "recorded_at": "..."}]}}}

``previous`` is oldest first, each distinct text once (whitespace and case ignored), never the entry's current
description, at most :data:`MAX_PREVIOUS` texts. Glossary refinement sends them as an extra
``previous_descriptions`` column and Interactive Images "Generate profile" adds them to the entry's glossary text
(data only; no added instruction sentences), the newest "Max previous descriptions" of them
(``glossary_description_tracker_max``, :func:`max_previous`).

Pure stdlib at load (the Interactive Images core imports it inside its functions).
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional

ENV_ENABLE = "GLOSSARY_DESCRIPTION_TRACKER"
ENV_MODE = "GLOSSARY_DESCRIPTION_TRACKER_MODE"
ENV_CUSTOM_TYPES = "GLOSSARY_DESCRIPTION_TRACKER_CUSTOM_TYPES"
ENV_MAX = "GLOSSARY_DESCRIPTION_TRACKER_MAX"

CONFIG_ENABLE = "glossary_description_tracker"
CONFIG_MODE = "glossary_description_tracker_mode"
CONFIG_CUSTOM_TYPES = "glossary_description_tracker_custom_types"
CONFIG_MAX = "glossary_description_tracker_max"

MODES = ("characters", "all", "custom")
DEFAULT_MODE = "characters"
#: "Max previous descriptions": how many earlier descriptions refinement and Generate profile get (the newest;
#: -1 = all, 0 = none). It never limits what the tracker file keeps.
DEFAULT_MAX = 3

TRACKER_SUFFIX = "_description_tracker.json"
TRACKER_BASENAME = "description_tracker.json"
TRACKER_VERSION = 1

#: the extra column glossary refinement sends (and strips from the reply)
FIELD = "previous_descriptions"
#: the most earlier descriptions kept per entry (the oldest go first): bounds the token cost
MAX_PREVIOUS = 8
#: how the earlier descriptions are joined in one cell
SEPARATOR = " | "

SOURCES = ("dedup", "merge", "refinement", "update")

_TRUE_VALUES = ("1", "true", "yes", "on")

_CONFIG_FOR_ENV = {
    ENV_ENABLE: CONFIG_ENABLE,
    ENV_MODE: CONFIG_MODE,
    ENV_CUSTOM_TYPES: CONFIG_CUSTOM_TYPES,
    ENV_MAX: CONFIG_MAX,
}

#: This process's lock for description trackers (one load -> modify -> write at a time).
TRACKER_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _setting(settings: Optional[Mapping[str, Any]], env_name: str) -> Any:
    """Value from a request snapshot (ENV names) or a config dict (config keys), else os.environ."""
    if isinstance(settings, Mapping):
        if env_name in settings and settings.get(env_name) is not None:
            return settings.get(env_name)
        config_name = _CONFIG_FOR_ENV.get(env_name)
        if config_name and config_name in settings and settings.get(config_name) is not None:
            return settings.get(config_name)
    return os.environ.get(env_name)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in _TRUE_VALUES


def tracking_enabled(settings: Optional[Mapping[str, Any]] = None) -> bool:
    return _truthy(_setting(settings, ENV_ENABLE))


def max_previous(settings: Optional[Mapping[str, Any]] = None) -> int:
    """"Max previous descriptions": how many earlier descriptions of an entry refinement and Interactive Images
    Generate profile get (-1 = all, 0 = none; unset or unreadable = :data:`DEFAULT_MAX`)."""
    value = _setting(settings, ENV_MAX)
    try:
        number = int(str(value).strip()) if value is not None and not isinstance(value, bool) else DEFAULT_MAX
    except (TypeError, ValueError):
        return DEFAULT_MAX
    return -1 if number < 0 else number


def newest(items: Iterable[Any], limit: int) -> List[Any]:
    """The newest ``limit`` of ``items`` (oldest first, so the last ones), still oldest first; a negative
    ``limit`` keeps them all, 0 none."""
    items = list(items or ())
    if limit < 0:
        return items
    return items[-limit:] if limit else []


def _type_list(value: Any) -> List[str]:
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = text.strip("[]").split(",")
        else:
            value = text.split(",")
    if not isinstance(value, (list, tuple, set)):
        return []
    out: List[str] = []
    for item in value:
        name = str(item or "").strip().strip("'\"").strip().lower()
        if name and name not in out:
            out.append(name)
    return out


def selected_mode(settings: Optional[Mapping[str, Any]] = None):
    """``(mode, custom types)``: Characters / All / Custom and the ticked types of Custom."""
    mode = str(_setting(settings, ENV_MODE) or "").strip().lower()
    if mode not in MODES:
        mode = DEFAULT_MODE
    return mode, _type_list(_setting(settings, ENV_CUSTOM_TYPES))


def _entry_types(settings: Optional[Mapping[str, Any]], entry_types: Any) -> Optional[Dict[str, Any]]:
    """The glossary's entry-type configuration: ``entry_types``, else the config's ``custom_entry_types``, else
    the extraction's ``GLOSSARY_CUSTOM_ENTRY_TYPES``; None = the Glossary Manager's defaults."""
    if isinstance(entry_types, dict) and entry_types:
        return entry_types
    if isinstance(settings, Mapping) and isinstance(settings.get("custom_entry_types"), dict) \
            and settings.get("custom_entry_types"):
        return dict(settings["custom_entry_types"])
    raw = os.environ.get("GLOSSARY_CUSTOM_ENTRY_TYPES")
    if raw:
        try:
            value = json.loads(raw)
        except ValueError:
            value = None
        if isinstance(value, dict) and value:
            return value
    return None


def type_selected(kind: Any, settings: Optional[Mapping[str, Any]] = None, entry_types: Any = None) -> bool:
    """True when glossary type ``kind`` is one the tracker keeps: Characters = every type with "Include gender
    field" on (``glossary_document.entry_type_has_gender``), All = every type, Custom = the ticked ones (the
    Emergency Glossary Compliance filter)."""
    mode, custom = selected_mode(settings)
    kind = str(kind or "").strip().lower() or "character"
    if mode == "characters":
        from glossary_document import entry_type_has_gender
        return entry_type_has_gender(kind, _entry_types(settings, entry_types))
    from glossary_name_check import entry_type_allowed
    return entry_type_allowed(kind, mode, custom)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def tracker_key(raw_name: Any) -> str:
    """The relations / gender tracker key rule (stripped, case-folded raw name)."""
    return str(raw_name or "").strip().casefold()


def tracker_path_for_glossary(glossary_path: Any) -> str:
    """``X_glossary.csv`` -> ``X_description_tracker.json``; ``glossary.*`` -> ``description_tracker.json``
    (next to the relations tracker)."""
    if not glossary_path:
        return ""
    from relations_tracking import TRACKER_SUFFIX as RELATIONS_SUFFIX, tracker_path_for_glossary as relations_path
    path = relations_path(str(glossary_path))
    if os.path.basename(path).lower() == "relations_tracker.json":
        return os.path.join(os.path.dirname(path), TRACKER_BASENAME)
    return path[: -len(RELATIONS_SUFFIX)] + TRACKER_SUFFIX


def is_tracker_file(name: Any) -> bool:
    base = os.path.basename(str(name or "")).lower()
    return base == TRACKER_BASENAME or base.endswith(TRACKER_SUFFIX)


def empty_tracker() -> Dict[str, Any]:
    return {"version": TRACKER_VERSION, "entries": {}}


def load_tracker(path: Optional[str]) -> Dict[str, Any]:
    """The tracker at ``path``; a missing or unreadable file is an empty tracker."""
    if not path or not os.path.isfile(path):
        return empty_tracker()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return empty_tracker()
    if not isinstance(data, dict) or not isinstance(data.get("entries"), dict):
        return empty_tracker()
    data["version"] = TRACKER_VERSION
    return data


def tracker_guard(tracker_path: Optional[str]):
    """Context manager holding the tracker for one load -> modify -> write (this process's lock plus a lock file
    per tracker, like the relations tracker)."""
    import gender_tracking
    return gender_tracking.tracker_file_guard(tracker_path or "", TRACKER_LOCK)


def write_tracker(path: str, tracker: Dict[str, Any]) -> None:
    """Stamp and atomically write the tracker (call it inside :func:`tracker_guard`)."""
    if not path or not isinstance(tracker, dict):
        return
    import gender_tracking
    tracker["version"] = TRACKER_VERSION
    tracker["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    gender_tracking.atomic_write_json(path, tracker)


# ---------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------

def _norm(text: Any) -> str:
    return " ".join(str(text or "").split())


def _same(a: Any, b: Any) -> bool:
    return _norm(a).casefold() == _norm(b).casefold()


def _entry_key(entry: Mapping[str, Any]) -> str:
    return tracker_key(entry.get("raw_name") or entry.get("translated_name"))


def _slot(tracker: Dict[str, Any], entry: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    key = _entry_key(entry)
    if not key:
        return None
    entries = tracker.setdefault("entries", {})
    slot = entries.get(key)
    if not isinstance(slot, dict):
        slot = {"previous": []}
        entries[key] = slot
    for field in ("raw_name", "translated_name", "type"):
        value = _norm(entry.get(field))
        if value:
            slot[field] = value
    if not isinstance(slot.get("previous"), list):
        slot["previous"] = []
    return slot


def record_previous(tracker: Dict[str, Any], entry: Mapping[str, Any], old_text: Any, *, source: str,
                    chapter: Any = None) -> bool:
    """Keep ``old_text`` as an earlier description of ``entry`` (the entry it now belongs to). Nothing happens when
    it is empty, is the entry's current description or is kept already. Returns True when ``tracker`` changed."""
    text = _norm(old_text)
    if not text or _same(text, entry.get("description")):
        return False
    slot = _slot(tracker, entry)
    if slot is None:
        return False
    previous = slot["previous"]
    if any(isinstance(item, dict) and _same(item.get("text"), text) for item in previous):
        return False
    item: Dict[str, Any] = {"text": text, "source": source if source in SOURCES else "update",
                            "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        if chapter is not None and str(chapter).strip() != "":
            item["chapter"] = int(chapter)
    except (TypeError, ValueError):
        pass
    previous.append(item)
    del previous[:-MAX_PREVIOUS]
    return True


def forget_current(tracker: Dict[str, Any], entry: Mapping[str, Any]) -> bool:
    """Remove ``entry``'s current description from its earlier ones (a description that came back). Returns True
    when ``tracker`` changed."""
    key = _entry_key(entry)
    slot = (tracker.get("entries") or {}).get(key) if key else None
    if not isinstance(slot, dict) or not isinstance(slot.get("previous"), list):
        return False
    current = entry.get("description")
    kept = [item for item in slot["previous"] if not (isinstance(item, dict) and _same(item.get("text"), current))]
    if len(kept) == len(slot["previous"]):
        return False
    slot["previous"] = kept
    return True


def previous_descriptions(tracker: Optional[Mapping[str, Any]], raw_name: Any, current: Any = "") -> List[str]:
    """The earlier descriptions kept for ``raw_name``, oldest first, without ``current``."""
    key = tracker_key(raw_name)
    slot = ((tracker or {}).get("entries") or {}).get(key) if key else None
    if not isinstance(slot, dict):
        return []
    out: List[str] = []
    for item in slot.get("previous") or ():
        text = _norm(item.get("text") if isinstance(item, dict) else item)
        if text and not _same(text, current) and all(not _same(text, seen) for seen in out):
            out.append(text)
    return out


def refinement_cell(tracker: Optional[Mapping[str, Any]], entry: Mapping[str, Any],
                    settings: Optional[Mapping[str, Any]] = None) -> str:
    """The ``previous_descriptions`` cell of ``entry``: its newest :func:`max_previous` earlier descriptions
    (oldest first) joined with ``' | '``."""
    return SEPARATOR.join(newest(previous_descriptions(tracker, entry.get("raw_name") or entry.get("translated_name"),
                                                       entry.get("description") or ""), max_previous(settings)))


def has_entries(tracker: Optional[Mapping[str, Any]]) -> bool:
    return any(isinstance(slot, dict) and slot.get("previous")
               for slot in ((tracker or {}).get("entries") or {}).values())


def tracker_for_glossary(glossary_path: Any, settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The tracker next to ``glossary_path`` when the Description tracker is on, else an empty tracker."""
    if not glossary_path or not tracking_enabled(settings):
        return empty_tracker()
    return load_tracker(tracker_path_for_glossary(glossary_path))


def _entry_dict(entry: Any) -> Optional[Dict[str, Any]]:
    return entry if isinstance(entry, dict) else None


def record_replaced(glossary_path: Any, before_entries: Iterable[Any], after_entries: Iterable[Any], *,
                    source: str, settings: Optional[Mapping[str, Any]] = None, entry_types: Any = None,
                    chapter: Any = None, dedup_log: Optional[Iterable[Any]] = None) -> int:
    """Keep the descriptions ``after_entries`` lost from ``before_entries`` (a deduplication, a merge or a
    refinement of the glossary at ``glossary_path``): each entry whose description changed keeps its old one, and
    each entry that was dropped gives its description to the entry it was merged into (``dedup_log``'s
    ``{"kept", "dropped"}`` raw names and the optional ``"replaced"`` one, else the same raw name). Only entries of the selected types, only with the
    tracker on. The tracker is locked and written once. Returns how many descriptions were kept."""
    if not glossary_path or not tracking_enabled(settings):
        return 0
    before = [e for e in (_entry_dict(x) for x in before_entries or ()) if e is not None]
    after = [e for e in (_entry_dict(x) for x in after_entries or ()) if e is not None]
    if not before:
        return 0
    after_by_key: Dict[str, Dict[str, Any]] = {}
    after_texts: Dict[str, List[str]] = {}
    for entry in after:
        key = _entry_key(entry)
        if key:
            after_by_key.setdefault(key, entry)
            after_texts.setdefault(key, []).append(_norm(entry.get("description")))
    kept_for: Dict[str, str] = {}
    for item in dedup_log or ():
        if isinstance(item, Mapping):
            kept = tracker_key(item.get("kept"))
            # "dropped": the row folded in; "replaced": the row a preferred duplicate replaced (its raw name can
            # differ from the kept one)
            for name in (item.get("dropped"), item.get("replaced")):
                dropped = tracker_key(name)
                if dropped and kept and dropped != kept:
                    kept_for.setdefault(dropped, kept)
    pending = []
    for entry in before:
        old_text = _norm(entry.get("description"))
        if not old_text:
            continue
        key = _entry_key(entry)
        if any(_same(text, old_text) for text in after_texts.get(key, ())):
            continue   # still the description of an entry of that name (a kept gender variant, say)
        target = after_by_key.get(key)
        if target is None or target is entry:
            hop, seen = key, set()
            while target is None and hop in kept_for and hop not in seen:
                seen.add(hop)
                hop = kept_for[hop]
                target = after_by_key.get(hop)
        if target is None or _same(target.get("description"), old_text):
            continue
        if not type_selected(target.get("type") or entry.get("type"), settings, entry_types):
            continue
        pending.append((target, old_text))
    if not pending:
        return 0
    path = tracker_path_for_glossary(glossary_path)
    count = 0
    with tracker_guard(path):
        tracker = load_tracker(path)
        for target, old_text in pending:
            if record_previous(tracker, target, old_text, source=source, chapter=chapter):
                count += 1
        changed = bool(count)
        for target in {id(t): t for t, _ in pending}.values():
            changed = forget_current(tracker, target) or changed
        if changed:
            write_tracker(path, tracker)
    return count


def strip_field(entry: Any) -> Any:
    """``entry`` without the ``previous_descriptions`` column (a model's echo of it never reaches the glossary)."""
    if isinstance(entry, dict):
        entry.pop(FIELD, None)
    return entry
