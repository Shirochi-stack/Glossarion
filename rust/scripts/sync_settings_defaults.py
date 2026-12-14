"""Rebuild rust/engine/crates/glossarion-core/src/pyside6_defaults.json from the PySide6 sources.

Glossarion Rust uses PySide6's default for every setting in the Settings screen (taxonomy.json). This
script reads those defaults from the Python code itself (settings_schema.effective_default: the value
the PySide6 desktop app uses on a fresh install, never retyped) for every key in taxonomy.json and
writes the table the Rust test `taxonomy::tests::taxonomy_defaults_match_pyside6` checks the taxonomy
against.

  - Keys PySide6 has no fixed default for (computed at runtime, or none at all) are left out.
  - FRESH_INSTALL lists computed defaults with a fixed fresh-install value (taken from the Python
    constant named in the reason).
  - RUST_DIFFERS lists the few keys whose Rust default must differ, each with its reason.

Run with Python 3.12 from the repository root:

  py -3.12 rust/scripts/sync_settings_defaults.py           write the table
  py -3.12 rust/scripts/sync_settings_defaults.py --apply   also set taxonomy.json's defaults to it
  py -3.12 rust/scripts/sync_settings_defaults.py --check   exit 1 when taxonomy.json differs
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'src')
CORE = os.path.join(ROOT, 'rust', 'engine', 'crates', 'glossarion-core', 'src')
TAXONOMY = os.path.join(CORE, 'taxonomy.json')
OUT = os.path.join(CORE, 'pyside6_defaults.json')

#: An imported module's HTTP logger makes src/http_requests; the script removes it again when it made it.
_LOG_DIR = os.path.join(SRC, 'http_requests')
_HAD_LOG_DIR = os.path.isdir(_LOG_DIR)

sys.path.insert(0, SRC)
os.chdir(SRC)

import settings_schema as ss  # noqa: E402
import settings_rules as sr  # noqa: E402
import glossary_refinement as gr  # noqa: E402

def manga_dialog_default(key):
    """The default the PySide6 manga dialog uses for ``key``: its ``config.get(key, default)`` in manga_env.py
    (read from the source, never retyped)."""
    import ast
    with open(os.path.join(SRC, 'manga_env.py'), encoding='utf-8') as handle:
        tree = ast.parse(handle.read())
    found = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'get'
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'config'
                and len(node.args) == 2 and isinstance(node.args[0], ast.Constant) and node.args[0].value == key):
            found.add(json.dumps(ast.literal_eval(node.args[1])))
    assert len(found) == 1, (key, found)
    return json.loads(found.pop())


_MANGA_DIALOG = ('the PySide6 manga dialog (manga_env.py) starts from config.get(key, this); the schema default '
                 'is the run_env MANGA_* export, which a fresh manga run never uses')

#: Keys whose fresh-install value is not the schema's effective_default: computed defaults
#: (settings_schema.COMPUTED_DEFAULTS) with a fixed fresh value, and manga dialog defaults.
FRESH_INSTALL = {
    'delay_max': (sr.DEFAULT_DELAY_MAX,
                  'settings_rules.DEFAULT_DELAY_MAX: a config without delay waits DEFAULT_DELAY-DEFAULT_DELAY_MAX'),
    **{key: (manga_dialog_default(key), _MANGA_DIALOG)
       for key in ('manga_bg_opacity', 'manga_free_text_only_bg_opacity', 'manga_full_page_context',
                   'manga_shadow_color')},
}

#: Keys whose Rust default differs from PySide6 on purpose: key -> (Rust value, reason).
RUST_DIFFERS = {
    'manga_settings.inpainting.local_method': (
        'anime_onnx',
        "PySide6's 'anime' is a Torch JIT model (needs PyTorch); Glossarion Rust runs the same model as "
        "ONNX, the choice settings_schema.UNAVAILABLE_VALUE_RULES names for builds without PyTorch"),
    'glossary_refinement_system_prompt': (
        gr.DEFAULT_GLOSSARY_REFINEMENT_SYSTEM_PROMPT.replace(
            gr.SURNAME_TRACKING_PLACEHOLDER, gr._SURNAME_TRACKING_INSTRUCTION_TEXT),
        'the Rust engine does not expand {surname_tracking_instruction} yet, so it keeps the text with the '
        'rule written out (what PySide6 sends while an enabled Surnames entry type exists)'),
}


def json_value(value):
    """A JSON form of a PySide6 default (tuples become lists, sets sorted lists)."""
    if isinstance(value, tuple):
        return [json_value(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(json_value(v) for v in value)
    if isinstance(value, list):
        return [json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f'not a JSON value: {value!r}')


def taxonomy_items(tax):
    for cat in tax['categories']:
        for sub in cat['subtabs']:
            yield from sub['settings']
    yield from tax['hidden']


def pyside6_defaults(tax):
    table = {}
    for item in taxonomy_items(tax):
        key = item['key']
        if key in FRESH_INSTALL:
            table[key] = json_value(FRESH_INSTALL[key][0])
            continue
        if not ss.has_spec(key):
            continue
        value = ss.effective_default(key)
        if value is None:
            continue
        table[key] = json_value(value)
    return dict(sorted(table.items()))


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def expected(table):
    """The taxonomy default each key must have: PySide6's, or the Rust value of RUST_DIFFERS."""
    want = dict(table)
    for key, (value, _reason) in RUST_DIFFERS.items():
        want[key] = value
    return want


def read_taxonomy():
    with open(TAXONOMY, 'rb') as handle:
        raw = handle.read().decode('utf-8')
    return raw, json.loads(raw)


def write_json(path, data, *, newline):
    text = json.dumps(data, ensure_ascii=False, indent=2) + '\n'
    with open(path, 'w', encoding='utf-8', newline=newline) as handle:
        handle.write(text)


def main(argv):
    raw, tax = read_taxonomy()
    table = pyside6_defaults(tax)
    want = expected(table)
    differing = []
    for item in taxonomy_items(tax):
        key = item['key']
        if key in want and not same(item.get('default'), want[key]):
            differing.append((key, item.get('default'), want[key]))
            if '--apply' in argv:
                item['default'] = want[key]

    if '--check' in argv:
        for key, old, new in differing:
            print(f'{key}: {old!r} -> {new!r}'[:300])
        print(f'{len(differing)} taxonomy default(s) differ from PySide6')
        return 1 if differing else 0

    data = {
        '_comment': 'Generated by rust/scripts/sync_settings_defaults.py from the PySide6 sources. Do not edit.',
        'defaults': table,
        'rust_differs': {key: {'pyside6': table.get(key), 'rust': value, 'reason': reason}
                         for key, (value, reason) in sorted(RUST_DIFFERS.items())},
        'fresh_install': {key: reason for key, (_value, reason) in sorted(FRESH_INSTALL.items())},
    }
    write_json(OUT, data, newline='\n')
    print(f'wrote {OUT} ({len(table)} defaults)')
    if '--apply' in argv and differing:
        newline = '\r\n' if '\r\n' in raw else '\n'
        write_json(TAXONOMY, tax, newline=newline)
        for key, old, new in differing:
            print(f'taxonomy {key}: {old!r} -> {new!r}'[:300])
        print(f'updated {len(differing)} taxonomy default(s)')
    elif differing:
        print(f'{len(differing)} taxonomy default(s) differ from PySide6 (run with --apply)')
    return 0


if __name__ == '__main__':
    try:
        code = main(sys.argv[1:])
    finally:
        if not _HAD_LOG_DIR and os.path.isdir(_LOG_DIR) and not os.listdir(_LOG_DIR):
            os.rmdir(_LOG_DIR)
    sys.exit(code)
