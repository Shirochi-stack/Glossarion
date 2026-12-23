"""Where the names stand in the Relations & Gender Tracker's diagram, for both apps.

``rust/engine/crates/glossarion-core/tests/fixtures/relations_layout.json`` holds invented pictures (the box
of every name, the lines and their label sizes, the focus) and where ``relations_tracking.layout_graph``
puts everything. This file checks the Python side against it, ``relations_layout_fixture.rs`` the Rust side.

Both apps give the same picture on the same computer. The force layout, though, turns a different last digit
of sin or cos into another picture, and that digit is the system's own. The cases it changes are marked
"delicate" and checked where the fixture is written, on Windows; the others everywhere.

After an intended change of the layout:

    python tests/test_relations_layout_parity.py --write

and read the diff of the fixture before committing it.
"""

import json
import math
import os
import random
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "src"))

import pytest

import relations_tracking

FIXTURE = os.path.join(ROOT, "rust", "engine", "crates", "glossarion-core", "tests", "fixtures", "relations_layout.json")
TOLERANCE = 0.01  # pixels

LATIN = "ka lo mir sen tal vey ora nis dru hal bex quin".split()
CJK = "가 나 루 세 진 호 云 林 月 青 剣 ミ サ ト".split()
WORDS = ("friend", "older sister", "master (sworn)", "rival", "guard of the eastern gate", "가족", "師匠", "owes a debt",
         "childhood friend", "betrothed / later enemy")


def _name(rng, kind):
    if kind == "cjk":
        return "".join(rng.choice(CJK) for _ in range(rng.randint(2, 6)))
    if kind == "long":
        return " ".join("".join(rng.choice(LATIN) for _ in range(rng.randint(2, 5))).title() for _ in range(rng.randint(3, 6)))
    return "".join(rng.choice(LATIN) for _ in range(rng.randint(1, 3))).title()


def _width(text, size):
    """An invented measure: every character's own width, the wide ones wider (in 32nds of a pixel: the
    fixture then holds the number itself)."""
    return round(sum(size * (1.0 if ord(c) > 0x2E7F else 0.42 + (ord(c) % 7) / 32.0) for c in text) * 32) / 32.0


def _label(rng):
    """The size of a line's label, wrapped at 320 as the dialog wraps it; None: the line has no text."""
    if rng.random() < 0.08:
        return None
    text = " / ".join(rng.choice(WORDS) for _ in range(rng.choice((1, 1, 1, 2, 3))))
    width = _width(text, 10.67)
    lines = int(width // 320.0) + 1
    return [min(width, 320.0) + 12.0, 14.1875 * lines + 6.0]


def _picture(seed, names, shape, extra=0, kind="mixed", focus=None, loose=0):
    """``names`` related names (the last ``loose`` of them to nobody) and their lines."""
    rng = random.Random(seed)
    ids = []
    while len(ids) < names:
        name = _name(rng, rng.choice(("latin", "latin", "cjk", "long")) if kind == "mixed" else kind)
        if name not in ids:
            ids.append(name)
    linked = names - loose
    pairs = []
    for i in range(1, linked):
        if shape == "star":
            other = 0
        elif shape == "chain":
            other = i - 1
        elif shape == "hub":  # a main character and whom the others know
            other = 0 if rng.random() < 0.55 else rng.randrange(i)
        elif shape == "groups":
            other = i - i % 7 if i % 7 else max(0, i - 7)
        else:
            other = rng.randrange(max(0, i - 12), i)
        pairs.append((i, other) if rng.random() < 0.4 else (other, i))
    while extra > 0:
        a, b = rng.randrange(linked), rng.randrange(linked)
        if a != b and (a, b) not in pairs and (b, a) not in pairs:
            pairs.append((a, b))
            extra -= 1
    rng.shuffle(pairs)
    return {
        "nodes": [[name, _width(name, 13.33) + 26.0, 35.75] for name in ids],
        "edges": [[a, b, _label(rng)] for a, b in pairs],
        "focus": focus,
    }


def _cases():
    """What the fixture asks: the shapes books have, and the odd ones."""
    looped = _picture(9, 8, "web", extra=2)
    looped["edges"].insert(4, [3, 3, [60.0, 20.1875]])
    small = {"nodes": [["Mir", 60.0, 35.75], ["Tal", 58.5, 35.75], ["루나", 54.0, 35.75]],
             "edges": [[0, 1, [70.0, 20.1875]], [2, 1, None]], "focus": None}
    return [
        {"name": "nobody", "nodes": [], "edges": [], "focus": None},
        {"name": "one name", "nodes": small["nodes"][:1], "edges": [], "focus": None},
        {"name": "one name in focus", "nodes": small["nodes"][:1], "edges": [], "focus": 0},
        {"name": "two names, no line", "nodes": small["nodes"][:2], "edges": [], "focus": None},
        {"name": "twelve names, no line", **_picture(1, 12, "web", loose=12)},
        {"name": "twelve names, no line, a focus", **_picture(1, 12, "web", loose=12, focus=4)},
        {"name": "small", **small},
        {"name": "small, a focus", **small, "focus": 1},
        {"name": "a line from a name to itself", **looped},
        {"name": "a line from a name to itself, a focus", **looped, "focus": 2},
        {"name": "long names", **_picture(3, 14, "web", extra=4, kind="long")},
        {"name": "CJK names", **_picture(4, 16, "groups", extra=3, kind="cjk")},
        {"name": "star", **_picture(5, 18, "star")},
        {"name": "star, a leaf in focus", **_picture(5, 18, "star", focus=6)},
        {"name": "chain", **_picture(6, 12, "chain")},
        {"name": "names without a line", **_picture(7, 30, "hub", extra=4, loose=9)},
        {"name": "a focus without a line", **_picture(7, 30, "hub", extra=4, loose=9, focus=29)},
        {"name": "main character", **_picture(8, 40, "hub", extra=6)},
        {"name": "main character in focus", **_picture(8, 40, "hub", extra=6, focus=0)},
        {"name": "60 names", **_picture(10, 60, "hub", extra=12, loose=5)},
        {"name": "60 names, a focus", **_picture(10, 60, "hub", extra=12, loose=5, focus=17)},
        {"name": "over 120 lines", **_picture(11, 80, "groups", extra=60)},
        {"name": "over 120 lines, a focus", **_picture(11, 80, "groups", extra=60, focus=7)},
        {"name": "300 names", **_picture(12, 300, "hub", extra=40, loose=20)},
        {"name": "300 names, a focus", **_picture(12, 300, "hub", extra=40, loose=20, focus=0)},
    ]


def arranged(case):
    """The picture of ``case`` as the dialog asks for it."""
    ids = [node[0] for node in case["nodes"]]
    sizes = {name: (width, height) for name, width, height in case["nodes"]}
    graph = {"nodes": [{"id": name, "label": name} for name in ids],
             "edges": [{"a": ids[a], "b": ids[b], "size": size} for a, b, size in case["edges"]]}
    width = max(900.0, 230.0 * math.sqrt(max(1, len(ids))) * 1.6)  # the dialog's _layout_size
    height = width * 0.68
    layout = relations_tracking.layout_graph(
        graph, width, height, None if case["focus"] is None else ids[case["focus"]],
        node_size=lambda node: sizes[node["id"]], label_size=lambda edge: edge["size"])
    return {
        "positions": [list(layout[name]) for name in ids],
        "spots": [None if a == b else relations_tracking.layout_spot(layout, ids[a], ids[b]) for a, b, _size in case["edges"]],
        "capped": bool(getattr(layout, "labels_capped", False)),
    }


def _load():
    with open(FIXTURE, encoding="utf-8") as handle:
        return json.load(handle)


@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in _load()] if os.path.exists(FIXTURE) else [])
def test_fixture(case):
    if case["delicate"] and sys.platform != "win32":
        pytest.skip("another picture with another system's last digits (see above)")
    found, expected = arranged(case), case["expected"]
    assert found["capped"] == expected["capped"]
    for (x, y), (ex, ey) in zip(found["positions"], expected["positions"], strict=True):
        assert abs(x - ex) <= TOLERANCE and abs(y - ey) <= TOLERANCE
    for spot, wanted in zip(found["spots"], expected["spots"], strict=True):
        assert (spot is None) == (wanted is None) and abs((spot or 0.0) - (wanted or 0.0)) <= 1e-4


def _is_delicate(case, expected):
    """Another last digit of sin, cos and atan2 now and then moves something."""
    def moved(name, salt):
        def function(*args):
            value = getattr(math, name)(*args)
            return math.nextafter(value, (value, math.inf, -math.inf, value)[hash((args, salt)) % 4])
        return function

    names = {name: getattr(math, name) for name in dir(math) if not name.startswith("_")}
    try:
        for salt in range(8):
            relations_tracking.math = types.SimpleNamespace(**{**names, **{n: moved(n, salt) for n in ("sin", "cos", "atan2")}})
            found = arranged(case)
            before, after = (sum(e["positions"], []) + [1000.0 * (t or 0.0) for t in e["spots"]] for e in (expected, found))
            if any(abs(a - b) > TOLERANCE / 100 for a, b in zip(before, after, strict=True)):
                return True
        return False
    finally:
        relations_tracking.math = math


def _rows(items):
    return "[" + ",\n   ".join(json.dumps(item, ensure_ascii=False) for item in items) + "]"


if __name__ == "__main__" and "--write" in sys.argv:
    texts = []
    for case in _cases():
        expected = arranged(case)
        spots = json.dumps(expected["spots"])
        texts.append(
            f' {{"name": {json.dumps(case["name"], ensure_ascii=False)}, "focus": {json.dumps(case["focus"])}, '
            f'"delicate": {json.dumps(_is_delicate(case, expected))},\n'
            f'  "nodes": {_rows(case["nodes"])},\n  "edges": {_rows(case["edges"])},\n'
            f'  "expected": {{"capped": {json.dumps(expected["capped"])},\n   "positions": {_rows(expected["positions"])},\n'
            f'   "spots": {spots}}}}}')
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("[\n" + ",\n".join(texts) + "\n]\n")
