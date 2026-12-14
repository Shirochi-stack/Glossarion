"""Write the smart glossary filter's pattern data from PySide6's PatternManager.py.

The Rust port of GlossaryManager._filter_text_for_glossary (glossary_smart_filter.rs) embeds
rust/engine/crates/glossarion-translator/src/glossary_filter_patterns.json. Run this after
PatternManager.py changes:

    py -3.12 -I rust/scripts/sync_glossary_filter_patterns.py

The tables are read with ast.literal_eval; PatternManager is never imported.
"""

import ast
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src" / "PatternManager.py"
TARGET = ROOT / "rust" / "engine" / "crates" / "glossarion-translator" / "src" / "glossary_filter_patterns.json"
WANTED = ("CJK_HONORIFICS", "TITLE_PATTERNS", "CHINESE_NUMS", "GENDER_PRONOUNS", "COMMON_WORDS")


def tables(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}

    def walk(body):
        for node in body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in WANTED:
                        found[target.id] = ast.literal_eval(node.value)
            elif isinstance(node, ast.ClassDef):
                walk(node.body)

    walk(tree.body)
    missing = [name for name in WANTED if name not in found]
    if missing:
        sys.exit(f"PatternManager.py has no {', '.join(missing)}")
    return found


def main():
    t = tables(SOURCE)
    data = {
        "cjk_honorifics": {lang: list(items) for lang, items in t["CJK_HONORIFICS"].items()},
        "title_patterns": {lang: list(items) for lang, items in t["TITLE_PATTERNS"].items()},
        # `term in PM.CHINESE_NUMS` tests the dict's keys
        "chinese_nums": sorted(t["CHINESE_NUMS"]),
        "gender_pronouns": {
            lang: {"male": list(v.get("male", [])), "female": list(v.get("female", []))}
            for lang, v in t["GENDER_PRONOUNS"].items()
        },
        "common_words": sorted(t["COMMON_WORDS"]),
    }
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    TARGET.write_bytes(text.encode("utf-8"))
    print(f"wrote {TARGET.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
