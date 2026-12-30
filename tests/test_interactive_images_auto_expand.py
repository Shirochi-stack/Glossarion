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


#: every glossary type is selected (the default is Characters: only the types with a gender field)
ALL = {'interactive_images_auto_expand_mode': 'all'}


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

def test_auto_expand_is_on_for_characters_by_default_and_a_stored_all_stays():
    settings = core.settings_from_config({})
    assert settings.auto_expand is True and settings.auto_expand_mode == 'characters' and settings.auto_expand_custom_types == ()
    values = core.settings_values({})
    assert values['interactive_images_auto_expand'] is True and values['interactive_images_auto_expand_mode'] == 'characters'
    assert values['interactive_images_auto_expand_custom_types'] == []
    # only a config with no stored mode gets the new default: a stored "all" is never changed
    assert core.settings_from_config({'interactive_images_auto_expand_mode': 'all'}).auto_expand_mode == 'all'
    assert core.coerce_setting('interactive_images_auto_expand_mode', 'Custom ') == 'custom'
    assert core.coerce_setting('interactive_images_auto_expand_mode', 'bogus') == 'characters'
    assert core.coerce_setting('interactive_images_auto_expand_custom_types', '["Items", "items", " "]') == ['items']
    assert core.coerce_setting('interactive_images_auto_expand', 'false') is False
    off = core.settings_from_config({'interactive_images_auto_expand': False, 'interactive_images_auto_expand_mode': 'custom',
                                     'interactive_images_auto_expand_custom_types': ['item']})
    assert off.auto_expand is False and off.auto_expand_mode == 'custom' and off.auto_expand_custom_types == ('item',)


def test_the_type_filter_characters_are_the_types_with_a_gender_field():
    def allows(kind, **config):
        return core.auto_expand_allows(core.settings_from_config(config), kind)
    # the default, Characters: character, titles and nicknames (the Glossary Manager's defaults), not terms, surnames,
    # locations or an unknown type; no type at all is a character
    for kind in ('character', 'Characters', 'titles', 'title', 'nicknames', ''):
        assert allows(kind), kind
    for kind in ('item', 'terms', 'term', 'surnames', 'locations', 'location'):
        assert not allows(kind), kind
    everything = dict(interactive_images_auto_expand_mode='all')
    assert allows('item', **everything) and allows('character', **everything) and allows('', **everything)
    custom = dict(interactive_images_auto_expand_mode='custom', interactive_images_auto_expand_custom_types=['item'])
    assert allows('item', **custom) and not allows('character', **custom)
    assert not allows('item', interactive_images_auto_expand=False, **everything)
    assert not allows('character', interactive_images_auto_expand=False)


def test_a_type_you_set_with_include_gender_field_on_is_a_character_and_one_with_it_off_is_not():
    types = {'character': {'enabled': True, 'has_gender': True}, 'terms': {'enabled': True, 'has_gender': True},
             'titles': {'enabled': True, 'has_gender': False}, 'Pets': {'enabled': True, 'has_gender': True},
             'items': {'enabled': True, 'has_gender': False}}
    settings = core.settings_from_config({'custom_entry_types': types})
    assert core.auto_expand_allows(settings, 'terms') and core.auto_expand_allows(settings, 'term')
    assert core.auto_expand_allows(settings, 'pets') and core.auto_expand_allows(settings, 'Pets')
    assert not core.auto_expand_allows(settings, 'titles') and not core.auto_expand_allows(settings, 'items')
    assert core.auto_expand_allows(settings, 'character') and core.auto_expand_allows(settings, '')
    entries = [{'type': 'pets', 'translated_name': 'Rex'}, {'type': 'titles', 'translated_name': 'Duke'},
               {'type': 'term', 'translated_name': 'Mana'}]
    assert not core.is_object_entry(entries, 'Rex', settings.entry_types)       # a pet: gender field on
    assert core.is_object_entry(entries, 'Duke', settings.entry_types)          # titles: switched off here
    assert not core.is_object_entry(entries, 'Mana', settings.entry_types)      # the legacy "term" reads as "terms"
    # the same entries under a config without custom types (the defaults)
    assert not core.is_object_entry(entries, 'Duke') and core.is_object_entry(entries, 'Mana')
    assert core.entry_types_from_config({})['titles']['has_gender'] is True
    assert core.entry_types_from_config({'custom_entry_types': {'term': {'has_gender': True}}}) == {
        'terms': {'has_gender': True}}


# ---------------------------------------------------------------------------------------------
# What a picture needs
# ---------------------------------------------------------------------------------------------

ENTRIES = [{'type': 'character', 'raw_name': 'm', 'translated_name': 'Mira', 'description': 'mage'},
           {'type': 'character', 'raw_name': 't', 'translated_name': 'Tomas'},
           {'type': 'item', 'raw_name': 'l', 'translated_name': 'Lantern', 'description': 'brass'},
           {'type': 'location', 'raw_name': 'g', 'translated_name': 'Gate'}]


def test_the_plan_adds_mentioned_entries_only_next_to_a_character_and_only_missing_ones():
    settings = core.settings_from_config(ALL)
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
    # the default, Characters: objects are not selected, so no sheet is planned for them and nothing is attached
    only_characters = core.settings_from_config({})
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


def test_an_object_that_is_not_selected_keeps_its_own_picture_in_the_plan():
    refs = core.empty_references()
    plan = lambda r: core.auto_expand_plan(ENTRIES, r, ['Mira'], 'Mira holds the Lantern', core.settings_from_config({}), 5)
    assert plan(refs) == (['Mira'], [('Mira', False)])
    refs['characters'] = {'Lantern': ['r/lantern_1.png']}           # your own image (or a drawn sheet): it is attached
    assert plan(refs) == (['Mira', 'Lantern'], [('Mira', False)])


def test_the_gallery_names_are_the_mentioned_objects_with_no_sheet_and_no_picture():
    settings = core.settings_from_config({})
    refs = core.empty_references()
    names = lambda scene, prompt, r=refs, s=settings, attach=(): core.gallery_object_names(ENTRIES, r, scene, prompt, s, attach)
    assert names(['Mira'], 'Mira holds the Lantern at the Gate') == ['Lantern', 'Gate']
    assert names([], 'the Lantern at the Gate') == []                                  # only next to a character
    assert names(['Mira'], 'Mira holds the lanterns') == []                             # a whole word
    assert names(['Mira'], 'Mira holds the lantern') == ['Lantern']                     # any case
    assert names(['Mira'], 'Mira holds the Lantern', attach=['Mira', 'Lantern']) == []  # it has a picture of its own
    refs['characters'] = {'Lantern': ['r/lantern_1.png']}
    assert names(['Mira'], 'Mira holds the Lantern') == []                              # your own image wins
    refs = core.empty_references()
    assert core.gallery_object_names(ENTRIES, refs, ['Mira'], 'Mira holds the Lantern',
                                     core.settings_from_config(ALL)) == []              # selected: it gets a sheet
    core.set_not_visible(refs, 'lantern')
    assert names(['Mira'], 'Mira holds the Lantern', r=refs) == []                      # not a visible thing
    off = core.settings_from_config({'interactive_images_auto_expand': False})
    assert names(['Mira'], 'Mira holds the Lantern', s=off) == []
    # a character is never a gallery object, selected or not
    only_items = core.settings_from_config({'interactive_images_auto_expand_mode': 'custom',
                                            'interactive_images_auto_expand_custom_types': ['item']})
    assert core.gallery_object_names(ENTRIES, core.empty_references(), ['Mira'], 'Mira and Tomas by the Gate', only_items) == ['Gate']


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
    result, logs = _run(out, _config(**ALL), rig)
    assert result.completed == 2 and result.failed == 0
    # one profile (Mira's, the object profile of the Lantern) and one sheet each, however many pictures needed them
    profiles = rig.fleet.of('text', runner.PROFILE_CONTEXT)
    assert len(profiles) == 2
    assert sorted(rig.fleet.text(p).split(',')[0] for p in profiles) == ['Describe how Lantern looks',
                                                                         'Describe how Mira looks']
    assert len(rig.sheets('Mira')) == 1 and len(rig.sheets('Lantern')) == 1
    assert len(rig.pictures()) == 2
    # both pictures were drawn after both sheets, with both sheets attached
    sheet_ends = max(_sent_index(rig, _is_sheet(rig, 'Mira')) + _sent_index(rig, _is_sheet(rig, 'Lantern')))
    assert min(_sent_index(rig, _is_picture(rig))) > sheet_ends
    refs = core.load_references(str(out))
    assert refs['profiles']['Mira']['source'] == 'auto' and refs['profiles']['Lantern']['source'] == 'auto'
    assert len(refs['characters']['Mira']) == 1 and len(refs['characters']['Lantern']) == 1
    for picture in rig.pictures():
        text = rig.fleet.text(picture)
        assert 'Image 1: Mira' in text and 'Image 2: Lantern' in text
        assert len([p for p in picture['messages'][-1]['content'] if isinstance(p, dict) and p.get('type') == 'image_url']) == 2
    assert any('waited for' in line for line in logs)       # the second picture says it waited


def test_the_object_sheet_uses_the_object_prompts_with_the_object_profile(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig()
    _run(out, _config(**ALL), rig, workers=1)
    (lantern,) = rig.sheets('Lantern')
    assert lantern == pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT.replace(
        '{art_style}', 'Anime illustration').replace('{character_name}', 'Lantern').replace(
        '{glossary_entry}', 'Lantern: a brass lantern with a blue flame').replace(
        '{character_profile}', 'A tall mage with silver hair.').replace('\n{reference_list}', '')
    (mira,) = rig.sheets('Mira')
    assert mira.startswith('Art style: Anime illustration\nCharacter reference sheet of Mira:')
    # the Lantern's profile is asked with the object profile prompt, word for word
    (asked,) = [rig.fleet.text(r) for r in rig.fleet.of('text', runner.PROFILE_CONTEXT)
                if rig.fleet.text(r).startswith('Describe how Lantern looks')]
    assert asked == pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT.replace('{character_name}', 'Lantern').replace(
        '{glossary_entry}', 'Lantern: a brass lantern with a blue flame').replace(
        '{passages}', 'Mira walked to the lantern gate.')
    # the not-visible line goes word for word, its JSON braces kept (only known {names} are filled)
    assert ('\nIf Lantern is not something that can be seen, such as a surname, title, concept, skill or term, reply '
            'instead with only {"type": "Other", "comment": ""}, the comment filled in.\n') in asked
    # an edited object prompt is the one used
    custom = _book(tmp_path / 'again', chapters=1)
    rig = Rig()
    _run(custom, _config(interactive_images_object_reference_prompt='ZQ object {character_name} / {glossary_entry}',
                         **ALL),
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
    assert runs == {'characters': (1, 0, 1), 'items': (0, 1, 1), 'off': (0, 0, 0)}


def test_a_failed_sheet_fails_once_and_the_pictures_go_on_without_it(tmp_path):
    out = _book(tmp_path)
    rig = Rig(fail_for='Mira')
    result, logs = _run(out, _config(**ALL), rig)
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
    result, _logs = _run(out, _config(**ALL), rig, stop_event=stop)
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
    _run(out, _config(**ALL), rig, workers=1)
    assert rig.sheets('Mira') == [] and len(rig.sheets('Lantern')) == 1
    # only the Lantern (an object) is asked for its profile: Mira has a picture of her own
    assert [rig.fleet.text(r).split(',')[0] for r in rig.fleet.of('text', runner.PROFILE_CONTEXT)] == [
        'Describe how Lantern looks']


# ---------------------------------------------------------------------------------------------
# The prompts
# ---------------------------------------------------------------------------------------------

#: the owner-approved object reference sheet prompt (418 characters), character for character
OBJECT_SHEET_PROMPT = (
    "Art style: {art_style}\nObject reference sheet of {character_name}: the same object drawn from the front, side "
    "and back, plus a close-up of its details, plain light background, no people, no text. Every view shows the "
    "same object with the same details. It is a thing, not a character: no face, eyes, arms or legs unless its "
    "description says it has them.\n{glossary_entry}\nAppearance: {character_profile}\n{reference_list}")
#: the owner-approved object profile prompt of 9.15.35 (675 characters), character for character
PRIOR_OBJECT_PROFILE_PROMPT = (
    "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n"
    "If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply "
    "with only the word unspecified.\n{glossary_entry}\nPassages from the novel that mention {character_name}:\n"
    "{passages}\nOtherwise reply with only this JSON object, filled in:\n"
    '{"appearance": {"shape": "", "size": "", "materials": "", "colours": "", "details": ""}, "comment": ""}\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any detail they do not give. "details" '
    'is any visible feature that identifies it at a glance; "comment" is anything else about it.')
#: the owner-approved object profile prompt of 2026-12-20 (720 characters): the not-visible reply is its own JSON
#: object, the comment filled in
UNTYPED_OBJECT_PROFILE_PROMPT = (
    "Describe how {character_name} looks, for an illustrator. It is an object, not a person.\n"
    "{glossary_entry}\nPassages from the novel that mention {character_name}:\n"
    "{passages}\nReply with only this JSON object, filled in:\n"
    '{"appearance": {"shape": "", "size": "", "materials": "", "colours": "", "details": ""}, "comment": ""}\n'
    'If {character_name} is not something that can be seen, such as a surname, title, concept, skill or term, reply '
    'instead with only {"appearance": "unspecified", "comment": ""}, the comment filled in.\n'
    'Keep to what the passages and the glossary say. Write "unspecified" for any detail they do not give. "details" '
    'is any visible feature that identifies it at a glance; "comment" is anything else about it.')
#: the owner-approved text of 2026-12-21 with the profile's "type" (726 characters): "type": "Object" in the JSON line, the
#: not-visible reply {"type": "Other", "comment": ""}
OBJECT_PROFILE_PROMPT = UNTYPED_OBJECT_PROFILE_PROMPT.replace(
    '{"appearance": {"shape"', '{"type": "Object", "appearance": {"shape"').replace(
    '{"appearance": "unspecified", "comment": ""}', '{"type": "Other", "comment": ""}')
#: the 690 character draft of that day (never shipped)
DRAFT_OBJECT_PROFILE_PROMPT = UNTYPED_OBJECT_PROFILE_PROMPT.replace(
    'reply instead with only {"appearance": "unspecified", "comment": ""}, the comment filled in.',
    'write "appearance": "unspecified" and still fill in "comment".')


def test_the_object_prompts_are_the_owners_texts_and_profile_fields():
    sheet, profile = pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT, pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT
    assert len(sheet) == 418 and sheet == OBJECT_SHEET_PROMPT
    assert len(profile) == 726 and profile == OBJECT_PROFILE_PROMPT
    assert core.UNTYPED_OBJECT_PROFILE_PROMPT == UNTYPED_OBJECT_PROFILE_PROMPT and len(UNTYPED_OBJECT_PROFILE_PROMPT) == 720
    assert core.PRIOR_OBJECT_PROFILE_PROMPT == PRIOR_OBJECT_PROFILE_PROMPT and len(PRIOR_OBJECT_PROFILE_PROMPT) == 675
    assert core.DRAFT_OBJECT_PROFILE_PROMPT == DRAFT_OBJECT_PROFILE_PROMPT and len(DRAFT_OBJECT_PROFILE_PROMPT) == 690
    # both earlier texts upgrade to it (CRLF / trailing spaces ignored); an edited one stays
    for old in (PRIOR_OBJECT_PROFILE_PROMPT, DRAFT_OBJECT_PROFILE_PROMPT, UNTYPED_OBJECT_PROFILE_PROMPT):
        assert core.upgrade_old_object_profile_prompt(old.replace('\n', '\r\n') + '  ') == profile
    assert core.upgrade_old_object_profile_prompt(DRAFT_OBJECT_PROFILE_PROMPT + '\nMine.') == \
        DRAFT_OBJECT_PROFILE_PROMPT + '\nMine.'
    assert core.OBJECT_REFERENCE_PLACEHOLDERS == ('art_style', 'character_name', 'glossary_entry', 'character_profile',
                                                  'reference_list')
    assert core.OBJECT_PROFILE_PLACEHOLDERS == ('character_name', 'glossary_entry', 'passages')
    for field in ('object_reference', 'object_profile'):
        assert field in core.InteractiveImagesProfiles.FIELDS
    assert 'interactive_images_object_reference_prompt' in core.InteractiveImagesProfiles.RUNTIME_KEYS
    assert 'interactive_images_object_profile_prompt' in core.InteractiveImagesProfiles.RUNTIME_KEYS
    assert core.builtin_profile_texts(1)['object_reference'] == sheet and core.builtin_profile_texts(1)['object_profile'] == profile
    texts = core.profile_texts_for_run({})
    assert texts['object_reference'] == sheet and texts['object_profile'] == profile
    assert core.PROMPT_FIELD_PLACEHOLDERS['object_reference'] == core.OBJECT_REFERENCE_PLACEHOLDERS
    assert core.PROMPT_FIELD_PLACEHOLDERS['object_profile'] == core.OBJECT_PROFILE_PLACEHOLDERS
    settings = core.settings_from_config({'interactive_images_object_reference_prompt': '  ',
                                          'interactive_images_object_profile_prompt': ''})
    assert settings.object_reference_prompt == sheet and settings.object_profile_prompt == profile   # blank: the default
    assert set(core.prompt_placeholder_values('object_reference', {})) == set(core.OBJECT_REFERENCE_PLACEHOLDERS)
    assert set(core.prompt_placeholder_values('object_profile', {})) == set(core.OBJECT_PROFILE_PLACEHOLDERS)
    # the request texts fill the placeholders and add nothing else
    request = core.object_profile_request_text(core.settings_from_config({}), 'Lantern', 'Lantern: brass', ['p1', 'p2'])
    assert request == profile.replace('{character_name}', 'Lantern').replace('{glossary_entry}', 'Lantern: brass').replace(
        '{passages}', 'p1\np2')
    assert core.object_profile_request_text(core.settings_from_config({}), 'Lantern', '', []).split('\n')[1] == \
        'Passages from the novel that mention Lantern:'    # no glossary text: its line is removed


def test_an_older_stored_profile_without_the_object_prompts_gets_the_defaults():
    owner = type('Owner', (), {})()
    owner.config = {core.InteractiveImagesProfiles.PROFILES_KEY: {'Mine': {'planner': 'p', 'image': 'i'}},
                    core.InteractiveImagesProfiles.ACTIVE_KEY: 'Mine'}
    profiles = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    assert profiles.profile_texts('Mine')['object_reference'] == pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT
    assert profiles.profile_texts('Mine')['object_profile'] == pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT


def test_the_first_passs_object_sheet_default_migrates_and_an_edited_text_stays():
    old = core.OLD_OBJECT_REFERENCE_PROMPT
    assert len(old) == 285 and old.endswith('the same object with the same details.\n{glossary_entry}\n{reference_list}')
    new = pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_REFERENCE_PROMPT
    # a stored runtime key
    assert core.settings_from_config({'interactive_images_object_reference_prompt': old}).object_reference_prompt == new
    edited = old + '\nNo text.'
    assert core.settings_from_config({'interactive_images_object_reference_prompt': edited}).object_reference_prompt == edited
    # a stored prompt profile (named and Default) and the active runtime keys it writes
    owner = type('Owner', (), {})()
    owner.config = {core.InteractiveImagesProfiles.PROFILES_KEY: {'Mine': {'object_reference': old},
                                                                  'Keeps': {'object_reference': edited}},
                    core.InteractiveImagesProfiles.DEFAULT_KEY: {'object_reference': old},
                    core.InteractiveImagesProfiles.ACTIVE_KEY: 'Mine'}
    profiles = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    assert profiles.profile_texts('Mine')['object_reference'] == new
    assert profiles.profile_texts('Keeps')['object_reference'] == edited
    assert profiles.profile_texts('Default')['object_reference'] == new
    assert core.upgrade_old_object_reference_prompt(new) == new and core.upgrade_old_object_reference_prompt(old) == new


def test_the_style_reference_text_reuses_no_character_and_the_old_defaults_migrate():
    new = core.placeholder_default('style_reference')
    assert new == ("art style reference: use only its art style (line weight, eye style, shading and colours). Do not "
                   "reuse any of its characters: draw the character as described")
    art_only = core.ART_ONLY_STYLE_REFERENCE_TEXT
    assert art_only == ("art style reference: use only its art style (line weight, eye style, shading and colours), not "
                        "its character: draw the character as described, like this picture's character only where the "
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
    # the second old default: replaced once, also where the first migration was done long ago
    later = {core.PROMPT_MIGRATIONS_KEY: [core.STYLE_REFERENCE_ART_ONLY_MIGRATION],
             core.PLACEHOLDER_TEXTS_KEY: {'style_reference': art_only}}
    assert core.placeholder_text(later, 'style_reference') == new
    assert core.migrate_placeholder_texts(later) is True and core.placeholder_text(later, 'style_reference') == new
    assert core.STYLE_REFERENCE_NO_REUSE_MIGRATION == 'style_reference_no_reuse' in later[core.PROMPT_MIGRATIONS_KEY]
    later[core.PLACEHOLDER_TEXTS_KEY] = {'style_reference': art_only}
    assert core.migrate_placeholder_texts(later) is False and core.placeholder_text(later, 'style_reference') == art_only
    assert [core.upgrade_style_reference_text(t) for t in (old, art_only, new, 'mine')] == [new, new, new, 'mine']


# ---------------------------------------------------------------------------------------------
# Objects: "Not a visible thing", gallery pictures, selected and not selected types
# ---------------------------------------------------------------------------------------------

def test_an_unspecified_object_reply_is_just_the_word_and_nothing_else():
    for reply in ('unspecified', 'Unspecified', ' UNSPECIFIED. ', '"unspecified"', "'unspecified'.", '“unspecified.”',
                  '"Unspecified".\n', '`unspecified`', 'unspecified。'):
        assert core.object_profile_unspecified(reply), reply
    for reply in ('', None, 'unspecified details', 'It is unspecified', 'unspecified, unspecified',
                  '{"appearance": {"shape": "unspecified", "size": "unspecified"}, "comment": ""}',
                  '{"appearance": {"shape": "unspecified"}}', 'not specified', 'unknown'):
        assert not core.object_profile_unspecified(reply), reply


def test_the_not_a_visible_thing_mark_is_stored_by_name_loaded_and_cleared(tmp_path):
    refs = core.empty_references()
    assert not core.is_not_visible(refs, 'Lantern')
    assert core.set_not_visible(refs, ' Lantern ') is True and core.set_not_visible(refs, 'lantern') is False
    assert core.is_not_visible(refs, 'LANTERN') and refs[core.NOT_VISIBLE_KEY] == ['Lantern']
    core.set_not_visible(refs, 'Gate')
    out = tmp_path / 'book'
    out.mkdir()
    core.save_references(str(out), refs)
    loaded = core.load_references(str(out))
    assert loaded[core.NOT_VISIBLE_KEY] == ['Lantern', 'Gate'] and core.is_not_visible(loaded, 'gate')
    assert core.set_not_visible(loaded, 'Lantern', False) is True and core.set_not_visible(loaded, 'Lantern', False) is False
    assert loaded[core.NOT_VISIBLE_KEY] == ['Gate']
    core.set_not_visible(loaded, 'Gate', False)
    assert core.NOT_VISIBLE_KEY not in loaded                                   # nothing marked: no key
    core.save_references(str(out), loaded)
    assert core.NOT_VISIBLE_KEY not in core.load_references(str(out))
    assert core.NOT_VISIBLE_LABEL == "Not a visible thing"
    # a card exists for a marked entry (it has no picture and no profile) so the mark can be cleared
    core.set_not_visible(loaded, 'Gate')
    rows = core.reference_card_rows(ENTRIES, {}, loaded, ['Mira'])
    assert ('Gate', '(outside the filter)') in rows
    # Remove character also clears the mark
    core.clear_reference_character(str(out), loaded, 'Gate')
    assert not core.is_not_visible(loaded, 'Gate')


def test_an_unspecified_reply_marks_the_entry_makes_no_sheet_and_is_never_asked_again(tmp_path):
    out = _book(tmp_path, chapters=2)
    rig = Rig()
    rig.fleet.profile_replies = {'Lantern': '"Unspecified".'}
    result, logs = _run(out, _config(**ALL), rig)
    assert result.completed == 2 and result.failed == 0
    refs = core.load_references(str(out))
    assert refs[core.NOT_VISIBLE_KEY] == ['Lantern']
    assert 'Lantern' not in refs['profiles'] and not refs['characters'].get('Lantern')
    assert rig.sheets('Lantern') == [] and len(rig.sheets('Mira')) == 1
    lantern_asks = [r for r in rig.fleet.of('text', runner.PROFILE_CONTEXT) if 'Describe how Lantern' in rig.fleet.text(r)]
    assert len(lantern_asks) == 1                                      # asked once, however many pictures mention it
    assert any('not a visible thing' in line for line in logs)
    for picture in rig.pictures():
        assert 'Lantern' not in rig.fleet.text(picture).split('Characters:')[-1].split('\n')[0]
        assert 'Image 2' not in rig.fleet.text(picture)                # no picture of it is attached
    # a second run does not ask again
    rig2 = Rig()
    _run(out, _config(**ALL), rig2, workers=1, keys=None)
    assert not [r for r in rig2.fleet.of('text', runner.PROFILE_CONTEXT) if 'Describe how Lantern' in rig2.fleet.text(r)]
    # Generate all missing does not ask either; a card's own Generate profile does
    again = runner.build_character_references(_config(**ALL, interactive_images_reference_mode='all'), str(out), None,
                                              client_factory=rig2.fleet.factory, log=lambda *_a: None)
    assert not [r for r in rig2.fleet.of('text', runner.PROFILE_CONTEXT) if 'Describe how Lantern' in rig2.fleet.text(r)]
    assert again.failed == 0
    rig3 = Rig()
    rig3.fleet.profile_replies = {}
    runner.build_character_references(_config(**ALL), str(out), ['Lantern'], client_factory=rig3.fleet.factory,
                                      log=lambda *_a: None, steps=('profile',))
    refs = core.load_references(str(out))
    assert refs['profiles']['Lantern']['text'] and not core.is_not_visible(refs, 'Lantern')   # a thing after all


def test_a_json_profile_with_unspecified_fields_is_still_a_thing_and_gets_its_sheet(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig(delay=0.01)
    rig.fleet.profile_replies = {'Lantern': '{"appearance": {"shape": "unspecified", "size": "unspecified", '
                                            '"materials": "brass", "colours": "unspecified", "details": "unspecified"}, '
                                            '"comment": ""}'}
    _run(out, _config(**ALL), rig, workers=1)
    refs = core.load_references(str(out))
    assert core.NOT_VISIBLE_KEY not in refs and 'Lantern' in refs['profiles']
    assert len(rig.sheets('Lantern')) == 1
    assert 'Appearance: Materials: brass' in rig.sheets('Lantern')[0]       # the object profile fills {character_profile}


def test_an_unselected_object_gets_no_profile_and_no_sheet_even_with_two_parallel_pictures(tmp_path):
    out = _book(tmp_path)
    rig = Rig()
    result, _logs = _run(out, _config(), rig)                           # Characters (the default)
    assert result.completed == 2 and result.failed == 0
    assert len(rig.sheets('Mira')) == 1 and rig.sheets('Lantern') == []
    asked = [rig.fleet.text(r).split(',')[0] for r in rig.fleet.of('text', runner.PROFILE_CONTEXT)]
    assert asked == ['Describe how Mira looks']
    refs = core.load_references(str(out))
    assert 'Lantern' not in refs['profiles'] and not refs['characters'].get('Lantern')
    assert len(rig.pictures()) == 2
    for picture in rig.pictures():
        assert 'Image 1: Mira' in rig.fleet.text(picture) and 'Lantern' not in rig.fleet.text(picture).split('\n')[-1]


def _seed_gallery(out, *records):
    """Earlier chapter pictures of the book: ``records`` = (chapter position, file, scene prompt)."""
    from test_interactive_images_characters import _png
    folder = out / core.INTERACTIVE_FOLDER
    folder.mkdir(exist_ok=True)
    chapters = {}
    for position, file, prompt in records:
        (folder / file).write_bytes(_png())
        chapters.setdefault(f'seed{position}', {'chapter': position, 'status': 'completed', 'images': []})[
            'images'].append({'file': file, 'prompt': prompt, 'status': 'completed', 'after_paragraph': 1})
    (folder / 'interactive_images_progress.json').write_text(
        json.dumps({'version': 1, 'profile': '', 'stylesheet': {}, 'chapters': chapters}), encoding='utf-8')


def test_the_gallery_picture_is_the_most_recent_one_whose_scene_prompt_names_the_object(tmp_path):
    out = _book(tmp_path)
    _seed_gallery(out, (3, 'Glossarion_ch003_1.png', 'a lantern on a table'),
                  (9, 'Glossarion_ch009_1.png', 'The Lantern burns in the cave'),
                  (9, 'Glossarion_ch009_2.png', 'Tomas in the rain'),
                  (7, 'Glossarion_ch007_1.png', 'lanterns hang in rows'),               # a different word
                  (12, 'Glossarion_ch012_1.gif', 'a lantern floats'),                 # not a still picture
                  (15, 'Glossarion_ch015_1.png', 'The lantern goes out'))
    (out / core.INTERACTIVE_FOLDER / 'Glossarion_ch015_1.png').unlink()                 # gone from the disk
    assert core.gallery_picture(str(out), 'Lantern') == 'Glossarion_ch009_1.png'
    assert core.gallery_picture(str(out), 'lantern') == 'Glossarion_ch009_1.png'
    assert core.gallery_picture(str(out), 'Lantern', exclude=['Glossarion_ch009_1.png']) == 'Glossarion_ch003_1.png'
    assert core.gallery_picture(str(out), 'Lantern', exclude=['Glossarion_ch009_1.png', 'Glossarion_ch003_1.png']) is None
    assert core.gallery_picture(str(out), 'Gate') is None and core.gallery_picture(str(out), '') is None
    assert core.gallery_picture(str(tmp_path / 'nowhere'), 'Lantern') is None


def test_a_gallery_picture_goes_after_the_characters_pictures_and_text_only_without_one(tmp_path):
    out = _book(tmp_path, chapters=1)
    _seed_gallery(out, (9, 'Glossarion_ch009_1.png', 'The Lantern burns in the cave'))
    rig = Rig(delay=0.01)
    result, logs = _run(out, _config(), rig, workers=1)
    assert result.completed == 1
    assert rig.sheets('Lantern') == [] and len(rig.sheets('Mira')) == 1       # no sheet of the object
    (picture,) = rig.pictures()
    text = rig.fleet.text(picture)
    assert 'Image 1: Mira' in text and 'Image 2: Lantern' in text               # the characters first, then the object
    images = [p for p in picture['messages'][-1]['content'] if isinstance(p, dict) and p.get('type') == 'image_url']
    assert len(images) == 2
    assert any('gallery picture Glossarion_ch009_1.png' in line for line in logs)
    refs_used = json.loads((out / core.INTERACTIVE_FOLDER / 'interactive_images_progress.json').read_text(encoding='utf-8'))
    record = [r for entry in refs_used['chapters'].values() for r in entry.get('images', []) if r.get('prompt', '').startswith('Mira')][0]
    assert 'Glossarion_ch009_1.png' in record['refs']
    # the object's glossary line is still text in the picture request
    assert 'a brass lantern with a blue flame' in text
    # no earlier picture names it: text only
    bare = _book(tmp_path / 'bare', chapters=1)
    rig = Rig(delay=0.01)
    _run(bare, _config(), rig, workers=1)
    (picture,) = rig.pictures()
    assert 'Image 2' not in rig.fleet.text(picture) and 'a brass lantern with a blue flame' in rig.fleet.text(picture)


def test_your_own_image_of_the_object_wins_over_a_gallery_picture(tmp_path):
    out = _book(tmp_path, chapters=1)
    _seed_gallery(out, (9, 'Glossarion_ch009_1.png', 'The Lantern burns in the cave'))
    refs = core.empty_references()
    core.add_reference_image(str(out), refs, None, 'Lantern',
                             data=__import__('test_interactive_images_characters')._png((10, 200, 10)), ext='.png')
    core.save_references(str(out), refs)
    own = refs['characters']['Lantern'][0]
    rig = Rig(delay=0.01)
    _run(out, _config(), rig, workers=1)
    assert rig.sheets('Lantern') == []
    (picture,) = rig.pictures()
    text = rig.fleet.text(picture)
    assert 'Image 2: Lantern' in text and 'Image 3' not in text                 # its own image, and no gallery picture
    record = [r for entry in json.loads((out / core.INTERACTIVE_FOLDER / 'interactive_images_progress.json').read_text(
        encoding='utf-8'))['chapters'].values() for r in entry.get('images', []) if r.get('prompt', '').startswith('Mira')][0]
    assert own in record['refs'] and 'Glossarion_ch009_1.png' not in record['refs']


def test_a_gallery_picture_is_not_attached_for_a_not_visible_entry_or_with_auto_expand_off(tmp_path):
    for label, setup in (('unseen', lambda refs: core.set_not_visible(refs, 'Lantern')), ('off', None)):
        out = _book(tmp_path / label, chapters=1)
        _seed_gallery(out, (9, 'Glossarion_ch009_1.png', 'The Lantern burns in the cave'))
        refs = core.empty_references()
        if setup:
            setup(refs)
        core.save_references(str(out), refs)
        rig = Rig(delay=0.01)
        _run(out, _config(**({} if setup else {'interactive_images_auto_expand': False})), rig, workers=1)
        (picture,) = rig.pictures()
        assert 'Lantern' not in rig.fleet.text(picture).split('\n')[-1], label


def test_the_object_profile_is_used_by_generate_profile_and_generate_art_on_an_object_card(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig(delay=0.01)
    result = runner.build_character_references(_config(), str(out), ['Lantern'], client_factory=rig.fleet.factory,
                                               log=lambda *_a: None)
    assert result.profiles == 1 and result.images == 1
    (asked,) = [rig.fleet.text(r) for r in rig.fleet.of('text', runner.PROFILE_CONTEXT)]
    assert asked.startswith('Describe how Lantern looks, for an illustrator. It is an object, not a person.\n')
    assert 'Gender' not in asked
    (sheet,) = [rig.fleet.text(r) for r in rig.fleet.of('image')]
    assert sheet.startswith('Art style: Anime illustration\nObject reference sheet of Lantern:')
    assert 'Appearance: A tall mage with silver hair.' in sheet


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
