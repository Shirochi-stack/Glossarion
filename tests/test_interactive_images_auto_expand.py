"""Interactive Images, Auto Expand Profiles (GUI-free): a chapter picture first makes the profile and the first reference
sheet of every scene character, and of every glossary entry of a selected type that its scene prompt mentions with a
character, that has no picture yet. One piece of work per entry however many parallel pictures need it; objects use
their own prompt; the style reference text is for the art style only; multi-select helpers."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults as pd  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from test_interactive_images_characters import CONFIG, Fleet  # noqa: E402

CHAPTER = ('<html><head><title>Ch</title></head><body>\n<h1>Chapter</h1>\n'
           '<p>Mira walked to the lantern gate.</p>\n<p>Tomas waited.</p>\n</body></html>')
PLAN_LANTERN = ('{"images":[{"after_paragraph":2,"quote":"Mira walked","characters":["Mira"],'
                '"prompt":"Mira raises the Lantern at the gate"}],"classes":[]}')


def _book(tmp_path, chapters=2):
    out = tmp_path / 'book'
    out.mkdir(parents=True)
    progress = {}
    for number in range(1, chapters + 1):
        name = f'response_{number:03d}_ch{number}.html'
        (out / name).write_text(CHAPTER, encoding='utf-8')
        progress[f'k{number}'] = {'actual_num': number, 'output_file': name, 'status': 'completed'}
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': progress}), encoding='utf-8')
    (out / 'glossary.csv').write_text(
        'type,raw_name,translated_name,gender,description\n'
        'character,mira_raw,Mira,Female,a young mage\n'
        'character,tomas_raw,Tomas,Male,\n'
        'item,lantern_raw,Lantern,,a brass lantern with a blue flame\n', encoding='utf-8')
    return out


def _config(**extra):
    return dict(CONFIG, interactive_images_per_chapter='1', interactive_images_reference_auto=False,
                interactive_images_max_references=5, **extra)


class Rig:
    """The Characters fleet, with a slow reference-sheet request (so parallel pictures overlap) and optional failures."""

    def __init__(self, delay=0.25, fail_for=None, on_sheet=None, plan=PLAN_LANTERN):
        self.fleet = Fleet()
        self.delay, self.fail_for, self.on_sheet = delay, fail_for, on_sheet
        self.sheet_requests = []
        self.lock = threading.Lock()
        self.plan = plan

    def factory(self, kind, model, config, output_dir):
        client = self.fleet.factory(kind, model, config, output_dir)
        inner = client.send
        rig = self

        def send(messages, temperature=None, max_tokens=None, context=None):
            content = messages[-1]['content']
            text = content if isinstance(content, str) else content[0]['text']
            if kind == 'image' and 'reference sheet of' in text:
                with rig.lock:
                    rig.sheet_requests.append(text)
                if rig.on_sheet is not None:
                    rig.on_sheet(text)
                time.sleep(rig.delay)
                if rig.fail_for and rig.fail_for in text.split('\n')[1]:
                    raise RuntimeError('the image model is down')
            if kind == 'text' and context == runner.PLAN_CONTEXT:
                return rig.plan, 'stop'
            return inner(messages, temperature=temperature, max_tokens=max_tokens, context=context)
        client.send = send
        return client

    def sheets(self, who):
        return [t for t in self.sheet_requests if f'sheet of {who}:' in t]

    def pictures(self):
        return [r for r in self.fleet.of('image') if 'reference sheet of' not in self.fleet.text(r)]


def _run(out, config, rig, workers=2, **kwargs):
    logs = []
    batch = runner.BatchSettings(enabled=True, size=workers, send_interval='0', thread_delay='0') if workers > 1 else None
    result = runner.run_interactive_images(config, str(out), client_factory=rig.factory, log=logs.append, batch=batch,
                                           **kwargs)
    return result, logs


def _sent_index(rig, predicate):
    return [n for n, r in enumerate(rig.fleet.sent) if predicate(r)]


def _is_sheet(rig, who):
    return lambda r: r['kind'] == 'image' and f'sheet of {who}:' in rig.fleet.text(r)


def _is_picture(rig):
    return lambda r: r['kind'] == 'image' and 'reference sheet of' not in rig.fleet.text(r)


# ---------------------------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------------------------

def test_auto_expand_is_on_for_all_types_by_default_and_coerces_like_the_compliance_row():
    settings = core.settings_from_config({})
    assert settings.auto_expand is True and settings.auto_expand_mode == 'all' and settings.auto_expand_custom_types == ()
    values = core.settings_values({})
    assert values['interactive_images_auto_expand'] is True and values['interactive_images_auto_expand_mode'] == 'all'
    assert values['interactive_images_auto_expand_custom_types'] == []
    assert core.coerce_setting('interactive_images_auto_expand_mode', 'Custom ') == 'custom'
    assert core.coerce_setting('interactive_images_auto_expand_mode', 'bogus') == 'all'
    assert core.coerce_setting('interactive_images_auto_expand_custom_types', '["Items", "items", " "]') == ['items']
    assert core.coerce_setting('interactive_images_auto_expand', 'false') is False
    off = core.settings_from_config({'interactive_images_auto_expand': False, 'interactive_images_auto_expand_mode': 'custom',
                                     'interactive_images_auto_expand_custom_types': ['item']})
    assert off.auto_expand is False and off.auto_expand_mode == 'custom' and off.auto_expand_custom_types == ('item',)


def test_the_type_filter_is_the_compliance_one():
    def allows(kind, **config):
        return core.auto_expand_allows(core.settings_from_config(config), kind)
    assert allows('item') and allows('character') and allows('')                     # All
    assert allows('character', interactive_images_auto_expand_mode='characters')
    assert not allows('item', interactive_images_auto_expand_mode='characters')
    custom = dict(interactive_images_auto_expand_mode='custom', interactive_images_auto_expand_custom_types=['item'])
    assert allows('item', **custom) and not allows('character', **custom)
    assert not allows('item', interactive_images_auto_expand=False)


# ---------------------------------------------------------------------------------------------
# What a picture needs
# ---------------------------------------------------------------------------------------------

ENTRIES = [{'type': 'character', 'raw_name': 'm', 'translated_name': 'Mira', 'description': 'mage'},
           {'type': 'character', 'raw_name': 't', 'translated_name': 'Tomas'},
           {'type': 'item', 'raw_name': 'l', 'translated_name': 'Lantern', 'description': 'brass'},
           {'type': 'location', 'raw_name': 'g', 'translated_name': 'Gate'}]


def test_the_plan_adds_mentioned_entries_only_next_to_a_character_and_only_missing_ones():
    settings = core.settings_from_config({})
    refs = core.empty_references()
    attach, missing = core.auto_expand_plan(ENTRIES, refs, ['Mira'], 'Mira holds the Lantern at the gate', settings, 5)
    assert attach == ['Mira', 'Lantern', 'Gate']
    assert missing == [('Mira', False), ('Lantern', True), ('Gate', True)]
    # no character in the scene: an object alone is not expanded (nor attached)
    assert core.auto_expand_plan(ENTRIES, refs, [], 'The Lantern at the gate', settings, 5) == ([], [])
    # one with a picture already (yours or a drawn sheet) is not made again
    refs['characters'] = {'Lantern': ['r/lantern_1.png']}
    assert core.auto_expand_plan(ENTRIES, refs, ['Mira'], 'Mira holds the Lantern', settings, 5)[1] == [('Mira', False)]
    # the image model's reference limit: only what fits is made, in picture order (characters first)
    assert core.auto_expand_plan(ENTRIES, core.empty_references(), ['Mira', 'Tomas'], 'Mira, Tomas, the Lantern', settings, 2)[1] \
        == [('Mira', False), ('Tomas', False)]
    assert core.auto_expand_plan(ENTRIES, core.empty_references(), ['Mira'], 'the Lantern', settings, 0) == (['Mira'], [])
    off = core.settings_from_config({'interactive_images_auto_expand': False})
    assert core.auto_expand_plan(ENTRIES, core.empty_references(), ['Mira'], 'the Lantern', off, 5) == (['Mira'], [])


def test_the_plan_follows_the_selected_types_and_never_adds_a_character_twice():
    refs = core.empty_references()
    items = core.settings_from_config({'interactive_images_auto_expand_mode': 'custom',
                                       'interactive_images_auto_expand_custom_types': ['item']})
    attach, missing = core.auto_expand_plan(ENTRIES, refs, ['Mira'], 'Mira holds the Lantern at the gate', items, 5)
    assert attach == ['Mira', 'Lantern'] and missing == [('Lantern', True)]     # the Gate (location) is not selected
    only_characters = core.settings_from_config({'interactive_images_auto_expand_mode': 'characters'})
    assert core.auto_expand_plan(ENTRIES, refs, ['Mira'], 'Mira holds the Lantern', only_characters, 5) == (
        ['Mira'], [('Mira', False)])
    # a scene character named again in the prompt, or under another spelling of its entry, is one entry
    entries = [{'type': 'character', 'raw_name': 'm', 'translated_name': 'Mira', 'aliases': ['Mimi']}]
    settings = core.settings_from_config({})
    assert core.auto_expand_plan(entries, refs, ['Mimi', 'Mira'], 'Mira smiles', settings, 5)[0] == ['Mimi']


def test_the_entry_kind_of_a_name_decides_object_or_character():
    assert core.is_object_entry(ENTRIES, 'Lantern') and core.is_object_entry(ENTRIES, 'Gate')
    assert not core.is_object_entry(ENTRIES, 'Mira') and not core.is_object_entry(ENTRIES, 'Nobody added by hand')
    assert not core.is_object_entry([{'translated_name': 'Zed', 'type': ''}], 'Zed')


# ---------------------------------------------------------------------------------------------
# One piece of work per entry (parallel pictures, stop while waiting)
# ---------------------------------------------------------------------------------------------

def test_two_threads_asking_for_one_entry_make_it_once_and_the_second_waits_for_it():
    flights, calls, started = core.EntryFlights(), [], threading.Event()
    release = threading.Event()

    def work():
        calls.append(1)
        started.set()
        release.wait(5)
        return True

    results = []
    first = threading.Thread(target=lambda: results.append(flights.run('Mira', work)))
    first.start()
    assert started.wait(5)
    second = threading.Thread(target=lambda: results.append(flights.run('  mira ', lambda: calls.append(2) or True)))
    second.start()
    time.sleep(0.15)
    assert second.is_alive() and len(calls) == 1          # waiting, not working
    release.set()
    first.join(5)
    second.join(5)
    assert sorted(results, key=lambda r: not r[1]) == [(True, True), (True, False)] and calls == [1]
    assert flights.run('Mira', lambda: calls.append(3)) == (True, False) and calls == [1]   # kept for the run
    assert flights.started('MIRA') and not flights.started('Tomas')


def test_a_failed_entry_fails_once_and_the_waiting_thread_goes_on_without_it():
    flights, release, calls = core.EntryFlights(), threading.Event(), []

    def work():
        calls.append(1)
        release.wait(5)
        return False

    out = []
    one = threading.Thread(target=lambda: out.append(flights.run('Lantern', work)))
    one.start()
    time.sleep(0.1)
    two = threading.Thread(target=lambda: out.append(flights.run('Lantern', work)))
    two.start()
    release.set()
    one.join(5)
    two.join(5)
    assert sorted(out) == [(False, False), (False, True)] and calls == [1]
    assert flights.run('Lantern', work) == (False, False) and calls == [1]       # no retry loop


def test_stop_ends_the_wait_of_the_thread_that_waits_for_another_pictures_entry():
    flights, stop, release = core.EntryFlights(), threading.Event(), threading.Event()

    class Stopped(Exception):
        pass

    def check_stop():
        if stop.is_set():
            raise Stopped()

    owner_started = threading.Event()

    def work():
        owner_started.set()
        release.wait(5)
        return True

    owner = threading.Thread(target=lambda: flights.run('Mira', work))
    owner.start()
    assert owner_started.wait(5)
    seen = []

    def waiter():
        try:
            flights.run('Mira', work, check_stop=check_stop, poll=0.01)
            seen.append('went on')
        except Stopped:
            seen.append('stopped')

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.1)
    assert thread.is_alive()
    stop.set()
    thread.join(2)
    assert seen == ['stopped'] and not thread.is_alive()     # the owner is still working: the wait ended by itself
    release.set()
    owner.join(5)


def test_two_parallel_pictures_that_need_the_same_character_and_object_make_each_once(tmp_path):
    out = _book(tmp_path)
    rig = Rig()
    result, logs = _run(out, _config(), rig)
    assert result.completed == 2 and result.failed == 0
    # one profile of Mira (an object has none) and one sheet each, however many pictures needed them
    profiles = rig.fleet.of('text', runner.PROFILE_CONTEXT)
    assert len(profiles) == 1 and 'Describe how Mira looks' in rig.fleet.text(profiles[0])
    assert len(rig.sheets('Mira')) == 1 and len(rig.sheets('Lantern')) == 1
    assert len(rig.pictures()) == 2
    # both pictures were drawn after both sheets, with both sheets attached
    sheet_ends = max(_sent_index(rig, _is_sheet(rig, 'Mira')) + _sent_index(rig, _is_sheet(rig, 'Lantern')))
    assert min(_sent_index(rig, _is_picture(rig))) > sheet_ends
    refs = core.load_references(str(out))
    assert refs['profiles']['Mira']['source'] == 'auto' and 'Lantern' not in refs['profiles']
    assert len(refs['characters']['Mira']) == 1 and len(refs['characters']['Lantern']) == 1
    for picture in rig.pictures():
        text = rig.fleet.text(picture)
        assert 'Image 1: Mira' in text and 'Image 2: Lantern' in text
        assert len([p for p in picture['messages'][-1]['content'] if isinstance(p, dict) and p.get('type') == 'image_url']) == 2
    assert any('waited for' in line for line in logs)       # the second picture says it waited


def test_the_object_sheet_uses_the_object_prompt_and_no_profile(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig()
    _run(out, _config(), rig, workers=1)
    (lantern,) = rig.sheets('Lantern')
    assert lantern == pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT.replace(
        '{art_style}', 'Anime illustration').replace('{character_name}', 'Lantern').replace(
        '{glossary_entry}', 'Lantern: a brass lantern with a blue flame').replace('\n{reference_list}', '')
    (mira,) = rig.sheets('Mira')
    assert mira.startswith('Art style: Anime illustration\nCharacter reference sheet of Mira:')
    assert not [r for r in rig.fleet.of('text', runner.PROFILE_CONTEXT) if 'Lantern' in rig.fleet.text(r)]
    # an edited object prompt is the one used
    custom = _book(tmp_path / 'again', chapters=1)
    rig = Rig()
    _run(custom, _config(interactive_images_object_reference_prompt='ZQ object {character_name} / {glossary_entry}'),
         rig, workers=1)
    assert rig.sheets('Lantern') == []                      # (the text no longer says "sheet of")
    assert any(rig.fleet.text(r).startswith('ZQ object Lantern / Lantern: a brass lantern')
               for r in rig.fleet.of('image'))


def test_the_selected_types_decide_what_is_made(tmp_path):
    runs = {}
    for label, extra in (('characters', {'interactive_images_auto_expand_mode': 'characters'}),
                         ('items', {'interactive_images_auto_expand_mode': 'custom',
                                    'interactive_images_auto_expand_custom_types': ['item']}),
                         ('off', {'interactive_images_auto_expand': False})):
        rig = Rig(delay=0.01)
        _run(_book(tmp_path / label, chapters=1), _config(**extra), rig, workers=1)
        runs[label] = (len(rig.sheets('Mira')), len(rig.sheets('Lantern')),
                       len(rig.fleet.of('text', runner.PROFILE_CONTEXT)))
    assert runs == {'characters': (1, 0, 1), 'items': (0, 1, 0), 'off': (0, 0, 0)}


def test_a_failed_sheet_fails_once_and_the_pictures_go_on_without_it(tmp_path):
    out = _book(tmp_path)
    rig = Rig(fail_for='Mira')
    result, logs = _run(out, _config(), rig)
    assert result.completed == 2 and result.failed == 0                 # the pictures are still drawn
    assert len(rig.sheets('Mira')) == 1                                 # asked once: no retry loop
    assert len(rig.pictures()) == 2
    refs = core.load_references(str(out))
    assert not refs['characters'].get('Mira') and len(refs['characters']['Lantern']) == 1
    assert any('no reference sheet of Mira was made' in line for line in logs)
    for picture in rig.pictures():
        assert 'Image 1: Lantern' in rig.fleet.text(picture)


def test_stop_while_a_picture_waits_ends_the_run_and_leaves_no_half_built_chapter(tmp_path):
    out = _book(tmp_path)
    stop = threading.Event()
    rig = Rig(delay=0.3, on_sheet=lambda _t: stop.set())
    started = time.time()
    result, _logs = _run(out, _config(), rig, stop_event=stop)
    assert time.time() - started < 15 and result.stopped
    assert result.completed == 0 and not rig.pictures()
    chapters = json.loads((out / core.INTERACTIVE_FOLDER / 'interactive_images_progress.json').read_text(encoding='utf-8')) \
        if (out / core.INTERACTIVE_FOLDER / 'interactive_images_progress.json').is_file() else {}
    assert not [c for c in (chapters.get('chapters') or {}).values() if c.get('status') == 'completed']


def test_an_entry_with_a_picture_already_is_not_made_again(tmp_path):
    out = _book(tmp_path, chapters=1)
    refs = core.empty_references()
    core.add_reference_image(str(out), refs, None, 'Mira', data=__import__('test_interactive_images_characters')._png(),
                             ext='.png')
    core.save_references(str(out), refs)
    rig = Rig(delay=0.01)
    _run(out, _config(), rig, workers=1)
    assert rig.sheets('Mira') == [] and len(rig.sheets('Lantern')) == 1
    assert not [r for r in rig.fleet.of('text', runner.PROFILE_CONTEXT)]


# ---------------------------------------------------------------------------------------------
# The prompts
# ---------------------------------------------------------------------------------------------

def test_the_object_reference_prompt_default_is_the_owners_285_characters_and_a_profile_field():
    text = pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT
    assert len(text) == 285 and text == (
        "Art style: {art_style}\nObject reference sheet of {character_name}: the same object drawn from the front, side "
        "and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the "
        "same object with the same details.\n{glossary_entry}\n{reference_list}")
    assert core.OBJECT_REFERENCE_PLACEHOLDERS == ('art_style', 'character_name', 'glossary_entry', 'reference_list')
    assert 'object_reference' in core.InteractiveImagesProfiles.FIELDS
    assert 'interactive_images_object_reference_prompt' in core.InteractiveImagesProfiles.RUNTIME_KEYS
    assert core.builtin_profile_texts(1)['object_reference'] == text
    assert core.profile_texts_for_run({})['object_reference'] == text
    assert core.PROMPT_FIELD_PLACEHOLDERS['object_reference'] == core.OBJECT_REFERENCE_PLACEHOLDERS
    settings = core.settings_from_config({'interactive_images_object_reference_prompt': '  '})
    assert settings.object_reference_prompt == text                      # blank: the default
    values = core.prompt_placeholder_values('object_reference', {})
    assert set(values) == {'art_style', 'character_name', 'glossary_entry', 'reference_list'}


def test_an_older_stored_profile_without_the_object_prompt_gets_the_default():
    owner = type('Owner', (), {})()
    owner.config = {core.InteractiveImagesProfiles.PROFILES_KEY: {'Mine': {'planner': 'p', 'image': 'i'}},
                    core.InteractiveImagesProfiles.ACTIVE_KEY: 'Mine'}
    profiles = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    assert profiles.profile_texts('Mine')['object_reference'] == pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT


def test_the_style_reference_text_is_for_the_art_style_only_and_the_old_default_migrates():
    new = core.placeholder_default('style_reference')
    assert new == ("art style reference: use only its art style (line weight, eye style, shading and colours), not its "
                   "character: draw the character as described, like this picture's character only where the "
                   "description matches")
    old = core.OLD_STYLE_REFERENCE_TEXT
    assert old == ("art style reference: draw in exactly this picture's art style, with the same line weight, eye style, "
                   "shading and colours")
    # a stored copy of the old default is replaced, once; an edited text stays; a later typed copy of the old one stays
    config = {core.PLACEHOLDER_TEXTS_KEY: {'style_reference': old, 'gender_male': 'he'}}
    assert core.placeholder_text(config, 'style_reference') == new
    assert core.migrate_placeholder_texts(config) is True
    assert config[core.PLACEHOLDER_TEXTS_KEY] == {'style_reference': new, 'gender_male': 'he'}
    assert core.STYLE_REFERENCE_ART_ONLY_MIGRATION in config[core.PROMPT_MIGRATIONS_KEY]
    assert core.migrate_placeholder_texts(config) is False
    config[core.PLACEHOLDER_TEXTS_KEY] = {'style_reference': old}
    assert core.placeholder_text(config, 'style_reference') == old
    edited = {core.PLACEHOLDER_TEXTS_KEY: {'style_reference': 'my style text'}}
    assert core.migrate_placeholder_texts(edited) is False and core.placeholder_text(edited, 'style_reference') == 'my style text'
    # an earlier migration done does not stop this one
    earlier = {core.PROMPT_MIGRATIONS_KEY: [core.SHEETS_PRIORITY_MIGRATION, core.SHEET_ACCESSORIES_MIGRATION],
               core.PLACEHOLDER_TEXTS_KEY: {'style_reference': old}}
    assert core.migrate_placeholder_texts(earlier) is True
    assert earlier[core.PLACEHOLDER_TEXTS_KEY]['style_reference'] == new


# ---------------------------------------------------------------------------------------------
# Multi-select
# ---------------------------------------------------------------------------------------------

def test_the_selection_helpers_keep_the_card_order_and_extend_a_range():
    order = ['Ann', 'Bo', 'Cy', 'Di', 'Ed']
    assert core.selection_in_order(order, ['Di', 'bo', 'Zed', 'Di']) == ['Bo', 'Di']
    assert core.range_selection(order, 'Bo', 'Ed') == ['Bo', 'Cy', 'Di', 'Ed']
    assert core.range_selection(order, 'Di', 'Ann') == ['Ann', 'Bo', 'Cy', 'Di']
    assert core.range_selection(order, 'Zed', 'Cy') == ['Cy'] and core.range_selection(order, 'Ann', 'Zed') == []
    assert core.batch_button_text('Generate art', 1) == 'Generate art' and core.batch_button_text('Generate art', 3) == 'Generate art (3)'
    refs = core.empty_references()
    core.set_profile(refs, 'Bo', 'mine', 'edited')
    core.set_profile(refs, 'Cy', 'auto text', 'auto')
    assert core.edited_profile_names(refs, order) == ['Bo']


def test_generate_profile_and_art_for_several_names_runs_one_request_each_in_parallel(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig(delay=0.3)
    progress = []
    started = time.time()
    batch = runner.BatchSettings(enabled=True, size=3, send_interval='0', thread_delay='0')
    result = runner.build_character_references(
        _config(), str(out), ['Mira', 'Tomas', 'Lantern'], regenerate=True, steps=('art',), client_factory=rig.factory,
        log=lambda *_a: None, batch=batch, on_progress=lambda name, status: progress.append((name, status)))
    elapsed = time.time() - started
    assert result.images == 3 and result.failed == 0
    assert len(rig.sheets('Mira')) == 1 and len(rig.sheets('Tomas')) == 1 and len(rig.sheets('Lantern')) == 1
    assert elapsed < 0.3 * 3 - 0.1                          # overlapped: three sheets took less than three delays
    assert {name for name, status in progress if status == 'done'} == {'Mira', 'Tomas', 'Lantern'}
    refs = core.load_references(str(out))
    assert all(len(refs['characters'][name]) == 1 for name in ('Mira', 'Tomas', 'Lantern'))
