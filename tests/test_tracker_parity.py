"""The Relations & Gender Tracker, for both apps.

``rust/engine/crates/glossarion-core/tests/fixtures/trackers.json`` holds invented trackers, the steps
done to them and what PySide6 gives. This file checks the Python side against it,
``tracker_fixture.rs`` the Rust side. After an intended change of the rules:

    python tests/test_tracker_parity.py --write

and read the diff of the fixture before committing it.
"""

import contextlib
import copy
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

import pytest

import GlossaryManager
import extract_glossary_from_epub as extractor
import gender_tracking
import relations_tracking

FIXTURES = os.path.join(ROOT, "rust", "engine", "crates", "glossarion-core", "tests", "fixtures")
FIXTURE = os.path.join(FIXTURES, "trackers.json")
# A tracker as Python writes it: Rust writes the same file.
WRITTEN = os.path.join(FIXTURES, "relations_tracker.json")

ENV = {
    "GLOSSARY_ENABLE_RELATIONS_TRACKER": "1",
    "GLOSSARY_RELATIONS_FIELD": "relations",
    "GLOSSARY_SKIP_GENDER_TRACKING": "0",
    "EPUB_PATH": "",
}
UNSET = ("GLOSSARY_CUSTOM_ENTRY_TYPES", "GLOSSARY_RELATIONS_HISTORY_MODE", "GLOSSARY_GENDER_NOISE_THRESHOLD",
         "GLOSSARY_GENDER_TRACKING_BIAS", "CURRENT_CHAPTER_NUM", "CURRENT_CHAPTER_FILE")


def _load():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


def _plain(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


def _read(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _comparable(tracker):
    """Without the time of the write and the temporary folder's paths. Python goes through the
    wordings of a deleted record in no fixed order, so which of two spellings it ignores varies."""
    tracker = copy.deepcopy(tracker)
    for key in ("updated_at", "glossary_path"):
        tracker.pop(key, None)
    ignored = tracker.get("edits", {}).get("ignored")
    if ignored:
        for record in ignored:
            record["label"] = record["label"].casefold()
        ignored.sort(key=lambda r: (r["entry"], r["target"], r["label"], str(r.get("chapter_num"))))
    return tracker


class Book:
    """A glossary in a temporary folder with its two trackers."""

    def __init__(self, folder, case):
        self.glossary = os.path.join(folder, case.get("file", "glossary.csv"))
        self.paths = {
            "relations": relations_tracking.tracker_path_for_glossary(self.glossary),
            "gender": gender_tracking.tracker_path_for_glossary(self.glossary),
        }
        for kind, path in self.paths.items():
            if kind in case:
                with open(path, "w", encoding="utf-8") as out:
                    json.dump(case[kind], out, ensure_ascii=False, indent=2)
        self.edits = {}

    def tracker(self, kind):
        load = relations_tracking.load_tracker if kind == "relations" else gender_tracking.load_tracker
        return load(self.paths[kind])


def _edit(book, name, args):
    """An edit of the relations tracker file; ``result`` is what the edit function answers."""
    function = getattr(relations_tracking, name)
    edit = relations_tracking.edit_tracker(book.paths["relations"], lambda tracker: function(tracker, **args))
    book.edits["relations"] = edit
    return {"written": edit["changed"], "result": edit["result"]}


def _set_gender(book, args):
    edit = relations_tracking.set_gender(book.glossary, **args)
    book.edits["gender"] = edit
    return {"written": edit["changed"], "result": bool(edit["result"])}


def _undo(book, kind):
    edit = book.edits[kind]
    done = (relations_tracking.undo_edit(book.paths[kind], edit) if kind == "relations"
            else relations_tracking.undo_gender_edit(book.glossary, edit))
    return {"undone": done["undone"], "reason": done.get("reason", "")}


def _printed(call):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        call()
    return out.getvalue().splitlines()


def _record_chapters(book, args):
    units = args["units"]
    return _printed(lambda: extractor.update_relations_tracker_for_group(
        copy.deepcopy(args["rows"]), book.glossary,
        [(u["index"], u["text"]) for u in units], args["fallback"], source_path=args.get("source_path"),
        chapter_positions={u["index"]: u["num"] for u in units},
        chapter_filenames={u["index"]: u["file"] for u in units},
    ))


def _record_chapter(book, args):
    chapter = {"chapter_index": args["index"], "chapter_num": args["num"], "chapter_file": args["file"],
               "source_path": args.get("source_path")}
    if args.get("gender"):
        extractor.update_gender_tracker(copy.deepcopy(args["rows"]), book.glossary, **chapter)
    return _printed(lambda: extractor.update_relations_tracker(copy.deepcopy(args["rows"]), book.glossary, **chapter))


def _refine(book, args):
    path = book.paths["relations"]
    tracker = relations_tracking.load_tracker(path)
    stats = relations_tracking.record_refinement_links(tracker, copy.deepcopy(args["rows"]), glossary_path=book.glossary)
    if stats["pairs"]:
        relations_tracking.write_tracker(path, tracker)
    return stats


def _sync(book, args):
    extractor.sync_gender_tracker_with_glossary(args["glossary"], book.glossary)
    return extractor.sync_relations_tracker_with_glossary(args["glossary"], book.glossary)


def _inject(book, args):
    settings = {"GLOSSARY_ENABLE_RELATIONS_TRACKER": "1", "GLOSSARY_RELATIONS_FIELD": args.get("field", "relations"),
                "GLOSSARY_RELATIONS_HISTORY_MODE": args.get("mode", "previous")}
    text, stats = relations_tracking.inject_relations_column(
        args["glossary"], book.glossary, args["chapter"], settings=settings)
    return {"text": text, "log": relations_tracking.relations_log_line(stats)}


def _graph(book, args):
    graph = relations_tracking.build_graph(
        book.tracker("relations"), args.get("glossary"), args.get("chapter"), args.get("show_unlisted", False),
        args.get("mode", "previous"), gender_tracker=book.tracker("gender") if args.get("gender") else None,
        include_gender_only=args.get("gender_only", False), **args.get("view", {}))
    for node in graph["nodes"]:
        node.setdefault("gender_only", False)  # only said with a gender tracker
    text = relations_tracking.edge_label_text
    graph["texts"] = [[text(e), text(e, True), relations_tracking.edge_description_lines(e, str.upper)]
                      for e in graph["edges"]]
    return graph


def _character(book, args):
    """What the diagram shows for one name."""
    relations, name, chapter = book.tracker("relations"), args["raw_name"], args.get("chapter")
    gender = relations_tracking.gender_history(book.tracker("gender"), name, chapter, args.get("glossary_gender", ""))
    return {
        "history": relations_tracking.character_history(relations, name, chapter),
        "descriptions": relations_tracking.descriptions_shown(relations, name, chapter, args.get("glossary")),
        "gender": gender,
        "gender_text": relations_tracking.gender_history_text(gender),
    }


def _collapse(book, args):
    """What a save makes of the glossary's rows with the gender tracker."""
    rows, merged = extractor.resolve_glossary_gender_variants(copy.deepcopy(args["glossary"]), book.glossary)
    return {"rows": [extractor._strip_private_glossary_keys(row) for row in rows], "merged": merged}


OPS = {
    "record_chapter": _record_chapter,
    "record_chapters": _record_chapters,
    "record_refinement_links": _refine,
    "sync": _sync,
    "set_gender": _set_gender,
    "undo_relations": lambda book, args: _undo(book, "relations"),
    "undo_gender": lambda book, args: _undo(book, "gender"),
    "decisions": lambda book, args: extractor.set_gender_tracker_decisions(book.glossary, args),
    "collapse": _collapse,
    "inject": _inject,
    "graph": _graph,
    "character": _character,
    "refinement_cells": lambda book, args: relations_tracking.refinement_cells(book.tracker("relations")),
    "groups": lambda book, args: relations_tracking.same_character_groups(book.tracker("relations")),
    "labels": lambda book, args: relations_tracking.relation_labels(book.tracker("relations"), **args),
    "bounds": lambda book, args: relations_tracking.diagram_chapter_bounds(
        book.tracker("relations"), book.tracker("gender")),
    "known_names": lambda book, args: relations_tracking.known_names(
        book.tracker("relations"), args.get("glossary"), book.tracker("gender")),
}


def _run_step(book, step):
    op, args = step["op"], step.get("args", {})
    if op in OPS:
        return _plain(OPS[op](book, args))
    return _plain(_edit(book, op, args))


def _order(kind, tracker):
    if kind == "gender":
        return list(tracker["entries"])
    return [[key, list(item["relations"]) if isinstance(item, dict) else []] for key, item in tracker["entries"].items()]


# steps that only read: the trackers left are not worth a copy
READING = {"collapse", "inject", "graph", "character", "refinement_cells", "groups", "labels", "bounds", "known_names"}


def run_tracker(case):
    """The answer of every step, and the trackers left, with the order of their names. ``story``: the
    steps every such case starts with."""
    with tempfile.TemporaryDirectory() as folder:
        book = Book(folder, case)
        for step in _load()["story"] if case.get("story") else ():
            _run_step(book, step)
        results = [_run_step(book, step) for step in case["steps"]]
        if all(step["op"] in READING for step in case["steps"]):
            return {"results": results}
        left = {}
        for kind, path in book.paths.items():
            if os.path.exists(path):
                tracker = _read(path)
                left[kind] = _comparable(tracker)
                left[f"{kind}_order"] = _order(kind, tracker)
    return {"results": results, "left": left}


def run_cell(case):
    return [list(pair) for pair in relations_tracking.parse_relations_cell(case["text"])]


def run_labels(case):
    return relations_tracking.labels_equivalent(case["a"], case["b"])


def run_answer(case):
    """A Minimal answer without its relations column, and the cells taken off."""
    sink = {"field": case["field"], "columns": case["columns"], "cells": [],
            "known": {relations_tracking.tracker_key(name) for name in case.get("known", ())}}
    lines = GlossaryManager._detach_relations_cells(case["lines"], case["sep"], sink)
    return {"lines": lines, "cells": [list(cell) for cell in sink["cells"]]}


def run_fields(case):
    """Custom Glossary Fields after the tracker is turned on and off, and the name problem of a rename."""
    fields, name = case["fields"], case.get("name", "relations")
    column = relations_tracking.enable_field_name(fields, name)
    turned_on = relations_tracking.apply_relations_field(fields, True, column)
    rename = case.get("rename", "ties")
    return {
        "on": turned_on,
        "off": relations_tracking.apply_relations_field(turned_on, False, column),
        "renamed": relations_tracking.apply_relations_field(turned_on, True, rename, previous_name=column),
        "problem": relations_tracking.field_name_problem(rename, fields),
    }


def run_question(case):
    return relations_tracking.reset_question(case["names"])


def run_fresh(case):
    config = dict(case["config"])
    relations_tracking.apply_fresh_defaults(config)
    return config


RUNNERS = {"cells": run_cell, "labels": run_labels, "answers": run_answer, "fields": run_fields,
           "questions": run_question, "fresh": run_fresh, "trackers": run_tracker}


@contextlib.contextmanager
def _environment():
    before = {name: os.environ.get(name) for name in (*ENV, *UNSET)}
    os.environ.update(ENV)
    for name in UNSET:
        os.environ.pop(name, None)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@pytest.mark.parametrize(
    "kind,case",
    [
        pytest.param(kind, case, id=f"{kind}-{case.get('name') or n}")
        for kind, cases in _load().items() if kind in RUNNERS
        for n, case in enumerate(cases)
    ],
)
def test_fixture(kind, case):
    with _environment():
        assert RUNNERS[kind](case) == case["expected"]


def _written_text():
    """The tracker of ``WRITTEN``, as this side writes it."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "relations_tracker.json")
        tracker = _read(WRITTEN)
        stamp = tracker["updated_at"]
        relations_tracking.write_tracker(path, tracker)
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read().replace(_read(path)["updated_at"], stamp).replace("\r\n", "\n")


def test_written_file():
    with open(WRITTEN, encoding="utf-8") as handle:
        assert _written_text() == handle.read().rstrip("\n")


def _dump(value, depth=0):
    """JSON with whatever fits on one line kept on one."""
    line = json.dumps(value, ensure_ascii=False)
    if len(line) + depth <= 160 or not isinstance(value, (dict, list)):
        return line
    inner = " " * (depth + 1)
    if isinstance(value, list):
        parts, brackets = [_dump(v, depth + 1) for v in value], "[]"
    else:
        parts, brackets = [f"{json.dumps(k, ensure_ascii=False)}: {_dump(v, depth + 1)}" for k, v in value.items()], "{}"
    return f"{brackets[0]}\n{inner}" + f",\n{inner}".join(parts) + f"\n{' ' * depth}{brackets[1]}"


if __name__ == "__main__" and "--write" in sys.argv:
    data = _load()
    with _environment():
        for kind, runner in RUNNERS.items():
            for case in data[kind]:
                case["expected"] = runner(case)
        if os.path.exists(WRITTEN):
            written = _written_text()
            with open(WRITTEN, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(written + "\n")
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(_dump(data) + "\n")