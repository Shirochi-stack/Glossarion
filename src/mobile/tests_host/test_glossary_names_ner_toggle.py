"""Host tests for the owner's report (2026-11-07): Settings › QA Scanner Settings › "Check glossary names"

* did not mention NER (desktop's QA Scanner settings toggle says "Check glossary names with NER (Experimental)"
  or why NER is not used: not installed / not supported / off) - the schema's label override sat under the
  bare key while the setting is nested (qa_scanner_settings.check_glossary_names), and the tile had no
  runtime text;
* switching it on did not offer the NER model download - now "Install NER?" (Install / Not now, as PySide6
  and the Rust app ask) downloads the registry's NER model in the manga tools' Models sheet.

Real data is never touched: HOME / USERPROFILE / APPDATA / LOCALAPPDATA / GLOSSARION_LIBRARY_DIR /
OUTPUT_DIRECTORY / GLOSSARION_DATA_DIR point at pytest's tmp dir (autouse fixture), GLOSSARION_HTTP_LOG=0.

Run from src/mobile:
    python -m pytest -p no:cacheprovider -W ignore -o console_output_style=classic tests_host/test_glossary_names_ner_toggle.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

MOBILE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


needs_flet = pytest.mark.skipif(not (_has("flet") and _has("msgpack")), reason="flet / msgpack not installed")

KEY = "qa_scanner_settings.check_glossary_names"
NER_KEY = "bert_base_ner_int8"


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    for name, sub in (("HOME", "home"), ("USERPROFILE", "home"), ("APPDATA", "appdata"),
                      ("LOCALAPPDATA", "localappdata"), ("GLOSSARION_LIBRARY_DIR", "lib"),
                      ("OUTPUT_DIRECTORY", "out"), ("GLOSSARION_DATA_DIR", "data")):
        folder = tmp_path / "_iso" / sub
        folder.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(folder))
    monkeypatch.setenv("GLOSSARION_HTTP_LOG", "0")
    yield tmp_path / "_iso"


def _ctx(tmp_path, data=None):
    from glossarion_mobile.state.config_store import MobileConfigStore
    from glossarion_mobile.ui.settings.context import SettingsContext
    from glossarion_mobile.ui.settings.schema_access import SchemaAccess

    path = tmp_path / "config.json"
    path.write_text(json.dumps(data or {}), encoding="utf-8")
    schema = SchemaAccess()
    store = MobileConfigStore(path, debounce=10, defaults=schema.effective_default,
                              reader=lambda p, decrypt=True: json.loads(Path(p).read_text(encoding="utf-8")),
                              writer=lambda disk, p, backup=False: Path(p).write_text(json.dumps(disk), encoding="utf-8"))
    store.load()
    return SettingsContext(page=None, store=store, schema=schema)


class FakeModels:
    """The manga_models registry with only the NER model (its companions download with it)."""

    NER_MODEL_KEY = NER_KEY
    KIND_DETECTOR = "detector"

    def __init__(self):
        self.calls: list = []
        self.installed: set = set()
        self.spec = types.SimpleNamespace(key=NER_KEY, kind="ner", title="English named-entity model (NER)",
                                          size=108952255, selector="ner")

    def specs(self, kind=None):
        return [self.spec] if kind in (None, "ner") else []

    def get_spec(self, key):
        if key != NER_KEY:
            raise KeyError(key)
        return self.spec

    def status(self, key):
        return types.SimpleNamespace(path=f"/m/{key}", installed=key in self.installed, partial_bytes=0,
                                     downloading=None)

    def download(self, key, progress=None, cancel=None):
        self.calls.append(("download", key))
        if progress is not None:
            progress(types.SimpleNamespace(fraction=0.5, phase="download"))
        self.installed.add(key)
        return f"/m/{key}"

    def is_installed(self, key, *a, **k):
        return key in self.installed

    def disk_usage(self):
        return 0


def _fake_ner(monkeypatch, models: FakeModels, runtime: bool = True):
    fake = types.ModuleType("ner_names")
    fake.runtime_available = lambda: runtime
    fake.model_installed = lambda: runtime and models.is_installed(NER_KEY)
    monkeypatch.setitem(sys.modules, "ner_names", fake)
    monkeypatch.setitem(sys.modules, "manga_models", models)


TRANSLATION_KEY = "glossary_name_check"


def _status(tile) -> str:
    """The NER status line under a name check switch (its first badge)."""
    row = tile.badges.controls[0]
    return row.controls[1].value


def _no_packages(monkeypatch, phone=True):
    import runtime_packages

    monkeypatch.setattr(runtime_packages, "on_phone", lambda: phone)


def test_schema_labels_say_the_checks_use_ner_like_desktop():
    """2026-12-21 (owner): both switches say they use NER; there is no "Use NER" setting any more."""
    import glossary_name_check as name_check
    import settings_schema

    assert settings_schema.spec(KEY).label == name_check.QA_TOGGLE_LABEL == "Check glossary names with NER (Experimental)"
    assert settings_schema.spec(TRANSLATION_KEY).label == name_check.TRANSLATION_TOGGLE_LABEL == (
        "Glossary Name Check with NER After Translation (Experimental)")
    assert KEY in [hit.key for hit in settings_schema.search("NER")]
    assert not settings_schema.has_spec("glossary_name_check_use_ner")
    assert settings_schema.effective_default("glossary_name_check_mode") == "review"


@needs_flet
@pytest.mark.parametrize("key", [KEY, TRANSLATION_KEY])
def test_tile_shows_the_desktop_label_and_the_ner_status(tmp_path, monkeypatch, key):
    import glossary_name_check as name_check
    from glossarion_mobile.ui.settings.tiles import GlossaryNamesTile, make_tile

    models = FakeModels()
    _fake_ner(monkeypatch, models)
    ctx = _ctx(tmp_path)
    tile = make_tile(ctx.schema.spec(key), ctx)
    assert isinstance(tile, GlossaryNamesTile)
    assert tile.title_text.value == (name_check.QA_TOGGLE_LABEL if key == KEY else name_check.TRANSLATION_TOGGLE_LABEL)
    assert _status(tile) == "NER model not installed"
    models.installed.add(NER_KEY)
    tile.refresh(push=False)
    assert _status(tile) == "NER installed"
    _fake_ner(monkeypatch, models, runtime=False)
    _no_packages(monkeypatch)
    tile.refresh(push=False)
    assert _status(tile) == "NER not available in this build"


@needs_flet
def test_switching_on_offers_the_ner_download(tmp_path, monkeypatch):
    from glossarion_mobile.ui.settings.tiles import make_tile

    models = FakeModels()
    _fake_ner(monkeypatch, models)

    async def scenario():
        ctx = _ctx(tmp_path)
        tile = make_tile(ctx.schema.spec(KEY), ctx)
        ctx.extras["answers"] = ["install"]
        tile.activate()  # the switch turned on
        for _ in range(50):
            await asyncio.sleep(0.01)
            if models.calls:
                break
        await asyncio.sleep(0.05)
        assert ctx.store.get(("qa_scanner_settings", "check_glossary_names")) is True
        title, body = ctx.extras["asked"][-1]
        import glossary_name_check as name_check

        assert (title, body) == name_check.ner_install_question(name_check.NER_NO_MODEL)
        assert title == "Install NER?" and "It needs: English named-entity model (NER) (" in body
        assert models.calls == [("download", NER_KEY)]
        assert _status(tile) == "NER installed"

        # off and on again with the model there: no question
        asked = len(ctx.extras["asked"])
        tile.activate()
        tile.activate()
        await asyncio.sleep(0.05)
        assert len(ctx.extras["asked"]) == asked

        # Not now keeps the toggle on (the scan downloads the model on first use, like desktop)
        models.installed.clear()
        tile.activate()
        tile.refresh(push=False)
        ctx.extras["answers"] = ["later"]
        tile.activate()
        await asyncio.sleep(0.05)
        assert len(ctx.extras["asked"]) == asked + 1 and models.calls == [("download", NER_KEY)]
        assert ctx.store.get(("qa_scanner_settings", "check_glossary_names")) is True

    asyncio.run(scenario())


@needs_flet
def test_no_question_when_ner_cannot_run_here(tmp_path, monkeypatch):
    from glossarion_mobile.ui.settings.tiles import make_tile

    models = FakeModels()

    async def scenario():
        _fake_ner(monkeypatch, models, runtime=False)
        _no_packages(monkeypatch)
        ctx = _ctx(tmp_path)
        tile = make_tile(ctx.schema.spec(KEY), ctx)
        ctx.extras["answers"] = []
        tile.activate()
        await asyncio.sleep(0.05)
        assert not ctx.extras.get("asked") and models.calls == []
        return _status(tile)

    assert asyncio.run(scenario()) == "NER not available in this build"


def test_settings_load_drops_use_ner_and_moves_auto_fix_to_review_once(tmp_path):
    """The desktop's one-time upgrade (glossary_name_check.migrate_config) at Settings load."""
    from glossarion_mobile.state.setting_writes import apply_glossary_name_check_migration

    ctx = _ctx(tmp_path, {"glossary_name_check_mode": "auto", "glossary_name_check_use_ner": False})
    changed = apply_glossary_name_check_migration(ctx.store)
    assert sorted(changed) == ["glossary_name_check_migrations", "glossary_name_check_mode",
                               "glossary_name_check_use_ner"]
    assert ctx.store.get("glossary_name_check_mode") == "review"
    assert not ctx.store.has("glossary_name_check_use_ner")
    assert ctx.store.get("glossary_name_check_migrations") == ["mode_review_default"]
    ctx.store.set("glossary_name_check_mode", "auto")  # picked afterwards: kept
    assert apply_glossary_name_check_migration(ctx.store) == []
    assert ctx.store.get("glossary_name_check_mode") == "auto"


def test_the_check_job_takes_no_ner_switch():
    """The job always uses NER (resolve_ner has no on / off argument any more)."""
    import inspect

    import glossary_name_check as name_check
    from glossarion_mobile.job_kinds import glossary_names
    from glossarion_mobile.ui.tools import qa_glossary_names

    assert "use_ner" not in inspect.signature(name_check.resolve_ner).parameters
    assert 'params.get("ner")' not in inspect.getsource(glossary_names)
    assert '"ner":' not in inspect.getsource(qa_glossary_names.start_name_check)


@needs_flet
def test_qa_scanner_settings_open_the_check_in_existing_output(tmp_path):
    """Like the desktop QA Scanner settings: the on-demand check sits right under the name check switch."""
    import glossary_name_check as name_check
    from glossarion_mobile.ui.settings.section_page import SectionPage

    ctx = _ctx(tmp_path)
    routes = []
    ctx.navigate_route = routes.append
    page = SectionPage(None, ctx, section_id="qa.settings")
    page.get_body()
    holder = page.after_tiles[KEY]
    button = holder.content
    assert button.content == name_check.FIX_BUTTON_LABEL == "Check glossary names in existing output…"
    assert button.key == "qa-settings-glossary-names"
    button.on_click(None)
    assert routes and "glossary-names" in routes[-1]