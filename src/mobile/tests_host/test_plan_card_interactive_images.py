"""The chat Plan card's Interactive Images row: the ON / OFF button, Image keys, the compact styles chip and its
sheet (None, the presets, ＋ New style from prompt…). Everything runs the shared modules.

Run from src/mobile:
    .venv/Scripts/python -m pytest -p no:cacheprovider -W ignore tests_host/test_plan_card_interactive_images.py
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MOBILE_DIR = HERE.parent
APP_DIR = MOBILE_DIR / "app"
SRC_DIR = MOBILE_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

ft = pytest.importorskip("flet")
pytest.importorskip("interactive_images_core")

import interactive_css_presets as presets  # noqa: E402

AUTO = "interactive_images_auto_after_translation"
_SESSIONS: list = []


def in_loop(fn):
    """Run a sync test body inside a running event loop (the fake session needs one)."""
    import functools

    @functools.wraps(fn)
    def run(**kw):
        async def main():
            return fn(**kw)
        asyncio.run(main())
    return run


def _u7():
    name = "_glossarion_plan_images_u7"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_tools_u7.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _ctx(store=None, *, webview=False):
    u7 = _u7()
    _conn, session = u7._tb()._fake_session("android")
    jobs = u7.U7Jobs()
    ctx = u7._tools_ctx(session.page, store={} if store is None else store, jobs=jobs, webview_ok=lambda: webview)
    _SESSIONS.append(session)   # the page only holds a weak reference to its session
    return ctx, jobs


def _controls(store=None, **kwargs):
    from glossarion_mobile.ui.chat.plan_images import PlanImagesControls

    ctx, jobs = _ctx(store)
    navigated: list = []
    controls = PlanImagesControls(ctx, navigate=lambda route, params=None: navigated.append((route, params)), **kwargs)
    return controls, ctx, jobs, navigated


def _spans(chip) -> str:
    label = chip.label
    return "".join(s.text for s in label.spans) if label.spans else str(label.value)


@in_loop
def test_button_label_colour_and_config_write():
    from glossarion_mobile.ui.chat.plan_images import toggle_text

    controls, ctx, _jobs, _nav = _controls()
    store = ctx.store
    assert _spans(controls.toggle) == toggle_text(False) == "Interactive Images ● OFF"
    off_bg = controls.toggle.bgcolor
    assert off_bg == ft.Colors.SURFACE_CONTAINER_HIGHEST
    assert controls.toggle.on_click is not None and not isinstance(controls.toggle, ft.Switch)

    assert controls.flip() is True
    assert store[AUTO] is True
    assert _spans(controls.toggle) == "Interactive Images ● ON"
    assert controls.toggle.bgcolor == ft.Colors.PRIMARY_CONTAINER != off_bg
    dot = controls.toggle.label.spans[1]
    assert dot.text == "●" and dot.style.color == ft.Colors.PRIMARY

    assert controls.flip() is False
    assert store[AUTO] is False
    assert _spans(controls.toggle) == "Interactive Images ● OFF"
    # a stored "true" string from the config file is read like the Tools screen does
    ctx.set_cfg(AUTO, "true")
    controls.refresh(push=False)
    assert _spans(controls.toggle).endswith("ON")


@in_loop
def test_image_keys_opens_the_image_gen_edit_pool():
    controls, _ctx_, _jobs, navigated = _controls()
    controls.keys.on_click(None)
    assert navigated == [("settings.keys.pool", {"pool": "inpainter"})]


@in_loop
def test_style_chip_none_is_greyed_and_a_style_shows_its_name():
    controls, ctx, _jobs, _nav = _controls()
    assert controls.style.label.value == "🎨 None"
    assert controls.style.label.color == ft.Colors.ON_SURFACE_VARIANT and controls.style.label.opacity < 1
    ctx.set_cfg(presets.ENABLED_KEY, True)
    ctx.set_cfg(presets.PRESET_KEY, "Halgakos Rose")
    controls.refresh(push=False)
    assert controls.style.label.value == "🎨 Halgakos Rose"
    assert controls.style.label.color is None and controls.style.label.opacity == 1.0
    # interactive styles off again: the preset is kept for later, the chip says None
    ctx.set_cfg(presets.ENABLED_KEY, False)
    controls.refresh(push=False)
    assert controls.style.label.value == "🎨 None"
    assert ctx.store[presets.PRESET_KEY] == "Halgakos Rose"


@in_loop
def test_choosing_a_style_and_none_writes_the_shared_updates():
    controls, ctx, _jobs, _nav = _controls()
    assert controls.choose("Halgakos Rose") == {presets.ENABLED_KEY: True, presets.PRESET_KEY: "Halgakos Rose"}
    assert ctx.store[presets.ENABLED_KEY] is True and ctx.store[presets.PRESET_KEY] == "Halgakos Rose"
    assert controls.style.label.value == "🎨 Halgakos Rose"
    assert controls.choose("None") == {presets.ENABLED_KEY: False}
    assert ctx.store[presets.ENABLED_KEY] is False and ctx.store[presets.PRESET_KEY] == "Halgakos Rose"
    assert controls.style.label.value == "🎨 None"


@in_loop
def test_sheet_lists_none_then_halgakos_rose_first_then_new_from_prompt():
    from glossarion_mobile.ui.chat.plan_images import NEW_STYLE_LABEL, StyleSheet

    store = {presets.USER_PRESETS_KEY: {"My Own": ".glx-dialogue { color: red; }"}}
    controls, ctx, _jobs, _nav = _controls(store)
    sheet = StyleSheet(ctx, choice=controls.choice, config=ctx.config_snapshot, on_choose=controls.choose,
                       on_new=controls.new_style)
    texts = [row.title.value for row in sheet.rows]
    assert texts[0] == "None" and texts[1] == "Halgakos Rose"
    assert texts[1:-1] == presets.preset_names(ctx.config_snapshot()) and "My Own" in texts
    assert texts[-1] == NEW_STYLE_LABEL
    assert sheet.selected_text.value == "None"
    sheet.pick("Halgakos Rose")
    assert ctx.store[presets.PRESET_KEY] == "Halgakos Rose" and ctx.store[presets.ENABLED_KEY] is True
    assert sheet.selected_text.value == "Halgakos Rose"
    assert [n for n, t in sheet.tiles.items() if t.selected] == ["Halgakos Rose"]
    assert sheet.classes_text.value.startswith("Classes:")
    sheet.pick("None")
    assert ctx.store[presets.ENABLED_KEY] is False and sheet.selected_text.value == "None"
    assert [n for n, t in sheet.tiles.items() if t.selected] == ["None"]
    assert controls.style.label.value == "🎨 None"


@in_loop
def test_sheet_opens_off_phone_as_the_ordinary_sheet(monkeypatch):
    from glossarion_mobile.ui.components import drag_sheet

    monkeypatch.setattr(drag_sheet, "draggable_sheet_class", lambda page: None)
    from glossarion_mobile.ui.chat.plan_images import StyleSheet

    controls, ctx, _jobs, _nav = _controls()
    sheet = StyleSheet(ctx, choice='', config=ctx.config_snapshot, on_choose=controls.choose,
                       on_new=controls.new_style)
    body = sheet.dialog.content
    assert sheet._use_preview(ctx.page) is False and sheet.dialog.content is body   # the ordinary sheet stays
    assert sheet.preview is None            # no WebView on the host: the class line instead


@in_loop
def test_sheet_is_the_short_preview_sheet_on_the_phone_app():
    controls, ctx, _jobs, _nav = _controls()
    from glossarion_mobile.ui.chat.plan_images import StyleSheet

    sheet = StyleSheet(ctx, choice='', config=ctx.config_snapshot, on_choose=controls.choose,
                       on_new=controls.new_style)
    assert sheet._use_preview(ctx.page) is True       # the fake android page has the native extension
    assert sheet.dialog.content.header.key == "ps-preview-header"


def test_new_style_from_prompt_reuses_the_job_flow_and_selects_the_result():
    async def scenario():
        controls, ctx, jobs, _nav = _controls()
        ctx.extras["answers"] = ["Cozy rainy night"]
        job_id = await controls.new_style()
        spec = jobs.specs[-1]
        assert spec.kind == "interactive_images" and spec.params == {"css_request": "Cozy rainy night"}
        jobs.finish(job_id, result={"interactive_css": {"css": ".glx-dialogue { color: blue; }", "warnings": [],
                                                        "request": "Cozy rainy night"}})
        assert ctx.store[presets.PRESET_KEY] == "Cozy Rainy Night" and ctx.store[presets.ENABLED_KEY] is True
        assert controls.style.label.value == "🎨 Cozy Rainy Night"
        controls.dispose()

    asyncio.run(scenario())


@in_loop
def test_plan_card_places_the_row_once_per_chat_view_and_reads_the_config():
    from glossarion_mobile.ui.chat.chat_view import ChatView

    navigated: list = []
    store = {AUTO: True}
    env = types.SimpleNamespace(store=types.SimpleNamespace(snapshot=lambda: dict(store)),
                                config_set_many=lambda values: store.update(values),
                                say=lambda *a, **k: None, go=lambda *a, **k: None, spawn=lambda c: None,
                                push=lambda *a: None, page=None)
    view = types.SimpleNamespace(env=env, navigate=lambda route, params=None: navigated.append((route, params)))
    row = ChatView._plan_images_row(view)
    controls = view._plan_images
    assert row is controls.controls and _spans(controls.toggle).endswith("ON")
    store[AUTO] = False
    assert ChatView._plan_images_row(view) is row and _spans(controls.toggle).endswith("OFF")
    controls.keys.on_click(None)
    assert navigated == [("settings.keys.pool", {"pool": "inpainter"})]
    controls.flip()
    assert store[AUTO] is True


# ==========================================================================
# every direction stays in sync with the Tools screen / Settings
# ==========================================================================


def _tools_screen(ctx):
    u7 = _u7()
    from glossarion_mobile.ui.router import parse_route
    from glossarion_mobile.ui.tools import interactive_images as ix

    screen = ix.InteractiveImagesScreen(parse_route("/tools/interactive-images"), ctx)
    body = screen.get_body()
    u7._tools()._mount(ctx.page, body)
    screen.did_show()
    return screen


@in_loop
def test_card_changes_show_on_the_tools_screen_when_it_is_shown_again():
    controls, ctx, _jobs, _nav = _controls()
    screen = _tools_screen(ctx)
    try:
        auto = screen.run_switches[AUTO]
        assert auto.value is False and screen.css_enabled.value is False
        controls.flip()                                        # the card's button -> Tools "Run after each translation"
        controls.choose("Retro Terminal")                      # the card's chip -> Styles tab switch + dropdown
        assert auto.value is False                             # stale until the screen is shown again
        screen.did_show()
        assert auto.value is True and screen.css_enabled.value is True
        assert screen.style_dropdown.value == "Retro Terminal"
        controls.choose("None")
        screen.did_show()
        assert screen.css_enabled.value is False and screen.style_dropdown.value == "Retro Terminal"
    finally:
        screen.dispose()


@in_loop
def test_tools_screen_changes_show_on_the_card():
    controls, ctx, _jobs, _nav = _controls()
    screen = _tools_screen(ctx)
    try:
        screen.set_value(AUTO, True)                           # Tools switch -> the card's button
        controls.refresh(push=False)
        assert _spans(controls.toggle).endswith("ON")
        screen.select_style("Classic Book")
        ctx.set_cfg(presets.ENABLED_KEY, True)
        controls.refresh(push=False)
        assert controls.style.label.value == "🎨 Classic Book"
    finally:
        screen.dispose()


@in_loop
def test_a_style_made_on_the_card_is_in_the_tools_dropdown_and_the_reverse():
    from glossarion_mobile.ui.tools.interactive_images import save_css_preset

    controls, ctx, _jobs, _nav = _controls()
    screen = _tools_screen(ctx)
    try:
        assert save_css_preset(ctx, "Card Made", ".glx-dialogue { color: red; }") is not None     # the card's flow
        controls.choose("Card Made")
        screen.did_show()
        assert "Card Made" in [o.key for o in screen.style_dropdown.options]
        assert screen.style_dropdown.value == "Card Made"
        name = screen.duplicate_style()                        # a style made on the Tools screen
        assert name and name in presets.preset_names(ctx.config_snapshot())
        from glossarion_mobile.ui.chat.plan_images import StyleSheet
        sheet = StyleSheet(ctx, choice=controls.choice, config=ctx.config_snapshot, on_choose=controls.choose,
                           on_new=controls.new_style)
        assert name in [row.title.value for row in sheet.rows if hasattr(row.title, "value")]
    finally:
        screen.dispose()


@in_loop
def test_styles_rows_of_the_epub_options_re_read_the_config():
    from glossarion_mobile.ui.tools import interactive_images as ix

    controls, ctx, _jobs, _nav = _controls()
    rows = ix.interactive_styles_controls(ctx, key="t")
    assert isinstance(rows, list) and len(rows) == 3
    switch, dropdown = rows[0].controls[0], rows[1].controls[0]
    assert switch.value is False
    controls.choose("Retro Terminal")                          # the card changes the style
    from glossarion_mobile.ui.tools.interactive_images import save_css_preset
    save_css_preset(ctx, "Another", ".glx-dialogue { color: red; }")
    rows.refresh()
    assert switch.value is True and "Another" in [o.key for o in dropdown.options]
    assert dropdown.value == "Another"
    ctx.set_cfg(presets.ENABLED_KEY, False)
    rows.refresh()
    assert switch.value is False


@in_loop
def test_chat_view_refreshes_the_card_row_when_the_config_changes_elsewhere():
    from glossarion_mobile.ui.chat.chat_view import ChatView
    from glossarion_mobile.ui.chat.plan_images import config_keys

    assert set(config_keys()) == {AUTO, presets.ENABLED_KEY, presets.PRESET_KEY, presets.USER_PRESETS_KEY}
    store = {AUTO: False}
    pushed: list = []
    env = types.SimpleNamespace(store=types.SimpleNamespace(snapshot=lambda: dict(store)),
                                config_set_many=lambda values: store.update(values),
                                say=lambda *a, **k: None, go=lambda *a, **k: None, spawn=lambda c: None,
                                push=lambda *a: pushed.append(a), page=None)
    view = types.SimpleNamespace(env=env, navigate=lambda route, params=None: None)
    ChatView._on_plan_images_config(view)                     # no row built yet: nothing to refresh
    ChatView._plan_images_row(view)
    controls = view._plan_images
    assert _spans(controls.toggle).endswith("OFF")
    store[AUTO] = True                                         # changed on the Tools screen / in Settings
    store[presets.ENABLED_KEY] = True
    store[presets.PRESET_KEY] = "Classic Book"
    ChatView._on_plan_images_config(view)
    assert _spans(controls.toggle).endswith("ON") and controls.style.label.value == "🎨 Classic Book"
    assert pushed                                              # the live row was pushed to the page


def test_chat_view_binds_an_observer_for_those_keys():
    source = (MOBILE_DIR / "app" / "glossarion_mobile" / "ui" / "chat" / "chat_view.py").read_text(encoding="utf-8")
    assert "config_keys()" in source and "_on_plan_images_config" in source
