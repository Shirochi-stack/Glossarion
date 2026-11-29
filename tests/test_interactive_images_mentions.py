"""Interactive Images: characters added by hand, "Skip chapters with no glossary" and Images per chapter = Auto.

A character typed with "+ Character" (a name of ``references.json`` that the glossary does not have) is a
character like the glossary's: it gets a profile and art, the planner may name it, and a chapter that mentions
it is not skipped. The skip rule and Auto both read the chapter's translated text with the passage matcher.
"""
import json
import os
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import test_interactive_images_characters as tc  # noqa: E402
from test_interactive_images_characters import CONFIG, ENTRIES, PROFILE_REPLY, Fleet  # noqa: E402

NO_IMAGES = '{"images":[],"classes":[]}'
GLOSSARY = ('type,raw_name,translated_name,gender,description\ncharacter,미라,Mira,Female,a young mage\n'
            'character,토마스,Tomas,Male,\ncharacter,하나,Hana,Female,\nlocation,성,Dun Castle,,\n')


def _chapter(n, *paragraphs):
    body = ''.join(f'<p>{p}</p>\n' for p in paragraphs)
    return f'<html><head><title>Ch {n}</title></head><body>\n<h1>Chapter {n}</h1>\n{body}</body></html>'


def make_book(tmp_path, chapters, glossary=GLOSSARY, hand=()):
    out = tmp_path / 'book'
    out.mkdir()
    progress = {}
    for n, paragraphs in enumerate(chapters, 1):
        name = f'response_{n:03d}_ch{n}.html'
        (out / name).write_text(_chapter(n, *paragraphs), encoding='utf-8')
        progress[f'k{n}'] = {'actual_num': n, 'output_file': name, 'status': 'completed'}
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': progress}), encoding='utf-8')
    if glossary:
        (out / 'glossary.csv').write_text(glossary, encoding='utf-8')
    if hand:
        refs = core.empty_references()
        core.add_reference_names(refs, hand)
        core.save_references(str(out), refs)
    return out


@pytest.fixture(autouse=True)
def plan_without_images(monkeypatch):
    monkeypatch.setattr(tc, 'PLAN', NO_IMAGES)


def _run(book, fleet, logs=None, **config):
    logs = [] if logs is None else logs
    base = dict(CONFIG, interactive_images_reference_auto=False)
    result = runner.run_interactive_images(dict(base, **config), str(book), client_factory=fleet.factory,
                                           log=logs.append)
    return result, logs


def _planner_texts(fleet):
    return [fleet.text(r) for r in fleet.of('text', runner.PLAN_CONTEXT)]


def _statuses(book):
    model = ipc.open_progress(str(book))
    entries = model.data.get('chapters') or {}
    return {key: (entry.get('status'), entry.get('error')) for key, entry in entries.items()}


# ---------------------------------------------------------------------------------------------
# Characters added by hand
# ---------------------------------------------------------------------------------------------

def test_spellings_and_mentions_work_without_a_glossary_entry():
    assert core.character_spellings([], 'Seo Yun') == ['Seo Yun', 'Seo', 'Yun']
    assert core.character_spellings(ENTRIES, 'Halgakos') == ['Halgakos']
    matcher = core.MentionMatcher([], ['Halgakos', 'Seo Yun'])
    assert matcher.mentioned('The Halgakosian army. Yun waved.') == ['Seo Yun']      # whole words only
    assert matcher.mentioned('HALGAKOS and seo yun.') == ['Halgakos', 'Seo Yun']      # case-insensitive, list order
    assert matcher.mentioned('Nothing here.') == []
    # a name in another script has no word boundaries to respect
    assert core.MentionMatcher([], ['미라']).mentioned('그때미라가 웃었다') == ['미라']


def test_hand_added_names_are_the_ones_the_glossary_has_under_no_spelling():
    refs = core.empty_references()
    core.add_reference_names(refs, ['Mira', 'Wren', 'Halgakos', 'Bo'])           # Wren is Tomas Wren's alias
    assert core.hand_added_names(refs, ENTRIES) == ['Halgakos', 'Bo']
    assert core.hand_added_names(refs, []) == ['Mira', 'Wren', 'Halgakos', 'Bo']
    assert core.hand_added_names(None, ENTRIES) == []


def test_hand_added_characters_follow_the_glossary_ones_bypass_the_filters_and_count_toward_the_cap():
    refs = core.empty_references()
    core.add_reference_names(refs, ['Halgakos', 'Bo'])                            # Bo: 2 letters, under the minimum of 3
    scope = {'interactive_images_reference_max_characters': 0}
    settings = core.settings_from_config(scope)
    assert core.selected_reference_characters(ENTRIES, settings) == ['Mira', 'Tomas Wren', 'King Orrin']
    assert core.selected_reference_characters(ENTRIES, settings, refs) == [
        'Mira', 'Tomas Wren', 'King Orrin', 'Halgakos', 'Bo']
    capped = core.settings_from_config({'interactive_images_reference_max_characters': 4})
    assert core.selected_reference_characters(ENTRIES, capped, refs) == ['Mira', 'Tomas Wren', 'King Orrin', 'Halgakos']
    only_glossary = core.settings_from_config({'interactive_images_reference_max_characters': 2})
    assert core.selected_reference_characters(ENTRIES, only_glossary, refs) == ['Mira', 'Tomas Wren']
    assert core.selected_reference_characters([], settings, refs) == ['Halgakos', 'Bo']
    # the planner's list: every glossary character, then the hand-added ones (no cap, no filter)
    assert core.character_names(ENTRIES, refs)[-2:] == ['Halgakos', 'Bo']
    assert core.character_names(ENTRIES) == core.character_names(ENTRIES, core.empty_references())
    assert core.glossary_name_map([], refs)['Halgakos'] == 'Halgakos'


def test_a_book_without_a_glossary_gets_profile_and_art_for_its_hand_added_character_and_the_planner_sees_it(tmp_path):
    book = make_book(tmp_path, [['Halgakos stood at the gate.', 'Nobody else.']], glossary='', hand=['Halgakos'])
    # the user's own picture of the character is attached to its profile request, as before
    core.add_reference_image(str(book), refs := core.load_references(str(book)), _own_png(tmp_path), 'Halgakos')
    core.save_references(str(book), refs)
    plan = ('{"images":[{"after_paragraph":1,"quote":"Halgakos stood","characters":["Halgakos"],'
            '"prompt":"A gate"}],"classes":[]}')
    tc.PLAN = plan
    fleet, logs = Fleet(), []
    result = runner.run_interactive_images(dict(CONFIG, interactive_images_skip_without_glossary=False), str(book),
                                           client_factory=fleet.factory, log=logs.append)
    assert result.completed == 1 and not result.failed
    profile = fleet.of('text', runner.PROFILE_CONTEXT)
    assert len(profile) == 1
    content = profile[0]['messages'][-1]['content']
    prompt = content if isinstance(content, str) else content[0]['text']
    assert prompt.startswith('Describe how Halgakos looks, for an illustrator.\nPassages from the novel that mention '
                             'Halgakos:\nHalgakos stood at the gate.\n')            # no empty glossary line, a passage
    assert 'Gender' not in prompt
    assert any(part['type'] == 'image_url' for part in content[1:])                  # the user's image went along
    refs = core.load_references(str(book))
    assert refs['profiles']['Halgakos']['text'] == PROFILE_REPLY
    planner = _planner_texts(fleet)
    assert len(planner) == 1 and 'Halgakos' in planner[0]                          # {character_names}
    chapter_request = fleet.of('image')[-1]
    assert 'Halgakos' in fleet.text(chapter_request)                                 # the scene names it ...
    assert len(chapter_request['messages'][-1]['content']) >= 2                      # ... and its reference is sent


def _own_png(tmp_path):
    path = tmp_path / 'own.png'
    path.write_bytes(tc._png((10, 200, 10)))
    return str(path)


def test_the_character_step_runs_without_a_glossary_only_when_a_character_was_added_by_hand(tmp_path):
    book = make_book(tmp_path, [['Halgakos stood at the gate.']], glossary='')
    fleet = Fleet()
    _run(book, fleet, interactive_images_reference_auto=True)
    assert not fleet.of('text', runner.PROFILE_CONTEXT)                            # nothing to make
    refs = core.load_references(str(book))
    core.add_reference_names(refs, ['Halgakos'])
    core.save_references(str(book), refs)
    ipc.reload_progress(ipc.open_progress(str(book)))
    fleet = Fleet()
    _run(book, fleet, interactive_images_reference_auto=True, interactive_images_per_chapter='1')
    assert len(fleet.of('text', runner.PROFILE_CONTEXT)) == 1


def test_generate_missing_makes_the_glossary_characters_first_then_the_hand_added_ones(tmp_path):
    book = make_book(tmp_path, [['Mira and Hana and Zed met.']], hand=['Zed'])
    fleet, events = Fleet(), []
    result = runner.build_character_references(dict(CONFIG), str(book), client_factory=fleet.factory, log=lambda *_a: None,
                                               on_progress=lambda name, status: events.append((name, status)))
    started = [name for name, status in events if status == 'start']
    assert started == ['Mira', 'Tomas', 'Hana', 'Zed'] and result.profiles == 4 and result.images == 4
    # the cap counts the hand-added ones too
    (tmp_path / 'again').mkdir()
    book2 = make_book(tmp_path / 'again', [['Mira and Hana and Zed met.']], hand=['Zed'])
    events.clear()
    runner.build_character_references(dict(CONFIG, interactive_images_reference_max_characters=3), str(book2),
                                      client_factory=Fleet().factory, log=lambda *_a: None,
                                      on_progress=lambda name, status: events.append((name, status)))
    assert [name for name, status in events if status == 'start'] == ['Mira', 'Tomas', 'Hana']


# ---------------------------------------------------------------------------------------------
# Skip chapters with no glossary
# ---------------------------------------------------------------------------------------------

def test_the_skip_toggle_is_a_setting_that_defaults_on():
    assert core.DEFAULTS['interactive_images_skip_without_glossary'] is True
    assert core.settings_from_config({}).skip_without_glossary is True
    assert core.settings_from_config({'interactive_images_skip_without_glossary': False}).skip_without_glossary is False
    assert core.coerce_setting('interactive_images_skip_without_glossary', 'false') is False
    assert core.settings_values({})['interactive_images_skip_without_glossary'] is True


def test_a_chapter_that_mentions_no_selected_character_is_skipped_and_asked_again_later(tmp_path):
    book = make_book(tmp_path, [['Mira walked in.'], ['It rained all day.'], ['Dun Castle loomed.']])
    fleet, events = Fleet(), []
    logs = []
    result = runner.run_interactive_images(
        dict(CONFIG, interactive_images_reference_auto=False), str(book), client_factory=fleet.factory, log=logs.append,
        on_progress=lambda key, status: events.append((key, status)))
    assert (result.completed, result.skipped, result.failed) == (1, 2, 0)           # Dun Castle is a location: not selected
    assert len(_planner_texts(fleet)) == 1
    assert ('response_002_ch2.html', 'skipped') in events and ('response_003_ch3.html', 'skipped') in events
    assert any('skipped: no glossary character in this chapter' in line for line in logs)
    states = _statuses(book)
    assert states['response_002_ch2.html'] == ('skipped', core.NO_GLOSSARY_SKIP_REASON)
    # shown as Skipped, outside the total; a later run asks again
    model = ipc.open_progress(str(book))
    stats = ipc.image_stats(model)
    assert stats['skipped'] == 2 and stats['total'] == 1
    assert ipc.pending_keys(model) == ['response_002_ch2.html', 'response_003_ch3.html']
    # widen the entry types: the location counts, its chapter is built
    fleet = Fleet()
    result, _logs = _run(book, fleet, interactive_images_reference_mode='all')
    assert (result.completed, result.skipped) == (1, 1)
    assert _statuses(book)['response_003_ch3.html'][0] == 'css_only'
    # turn the rule off: the last chapter is built too
    fleet = Fleet()
    result, _logs = _run(book, fleet, interactive_images_skip_without_glossary=False)
    assert (result.completed, result.skipped) == (1, 0) and len(_planner_texts(fleet)) == 1


def test_the_skip_toggle_off_plans_every_chapter(tmp_path):
    book = make_book(tmp_path, [['Mira walked in.'], ['It rained all day.']])
    fleet = Fleet()
    result, _logs = _run(book, fleet, interactive_images_skip_without_glossary=False)
    assert result.completed == 2 and result.skipped == 0 and len(_planner_texts(fleet)) == 2


def test_the_minimum_letters_filter_applies_to_the_skip_rule(tmp_path):
    glossary = 'type,raw_name,translated_name\ncharacter,리,Li\ncharacter,미라,Mira\n'
    book = make_book(tmp_path, [['Li smiled.'], ['Mira smiled.']], glossary=glossary)
    result, _logs = _run(book, Fleet())
    assert (result.completed, result.skipped) == (1, 1)                              # "Li" has 2 letters (minimum 3)
    book2 = make_book(tmp_path / 'b', [['Li smiled.']], glossary=glossary) if (tmp_path / 'b').mkdir() is None else None
    result, _logs = _run(book2, Fleet(), interactive_images_reference_min_chars=2)
    assert (result.completed, result.skipped) == (1, 0)


def test_a_hand_added_character_counts_for_the_skip_rule_even_without_a_glossary(tmp_path):
    book = make_book(tmp_path, [['Halgakos arrived.'], ['It rained.']], glossary='', hand=['Halgakos'])
    fleet = Fleet()
    result, logs = _run(book, fleet)
    assert (result.completed, result.skipped) == (1, 1) and len(_planner_texts(fleet)) == 1
    assert not any('no characters to match' in line for line in logs)


def test_with_no_glossary_and_no_hand_added_character_nothing_is_skipped_and_one_line_says_so(tmp_path):
    book = make_book(tmp_path, [['It rained.'], ['Still raining.']], glossary='')
    fleet = Fleet()
    result, logs = _run(book, fleet)
    assert (result.completed, result.skipped) == (2, 0) and len(_planner_texts(fleet)) == 2
    lines = [line for line in logs if 'no characters to match' in line]
    assert len(lines) == 1 and 'Skip chapters with no glossary: no characters to match, so no chapter is skipped' in lines[0]


def test_the_progress_manager_counts_a_skipped_chapter_like_any_other_skip(tmp_path):
    book = make_book(tmp_path, [['Mira walked in.'], ['It rained all day.']])
    _run(book, Fleet())
    rows = ipc.image_rows(ipc.open_progress(str(book)))
    row = next(r for r in rows if r.key == 'response_002_ch2.html')
    assert row.status == 'skipped' and row.error == core.NO_GLOSSARY_SKIP_REASON and 'Skipped' in row.display


# ---------------------------------------------------------------------------------------------
# Images per chapter = Auto
# ---------------------------------------------------------------------------------------------

def test_auto_is_a_stored_value_with_a_limit_and_the_old_values_still_load():
    assert core.normalize_per_chapter('Auto') == 'auto' and core.normalize_per_chapter(' auto ') == 'auto'
    assert core.normalize_per_chapter('4') == '4' and core.normalize_per_chapter('99') == '10'
    assert core.normalize_per_chapter('x') == '1'
    assert core.parse_auto_limit('0') == 1 and core.parse_auto_limit('99') == 10 and core.parse_auto_limit('x') == 3
    settings = core.settings_from_config({'interactive_images_per_chapter': 'auto', 'interactive_images_auto_limit': '2'})
    assert settings.per_chapter_auto and settings.auto_limit == 2 and settings.per_chapter == 2
    plain = core.settings_from_config({})
    assert not plain.per_chapter_auto and plain.per_chapter == 1 and plain.auto_limit == 3
    assert core.coerce_setting('interactive_images_per_chapter', 'Auto') == 'auto'
    assert core.coerce_setting('interactive_images_auto_limit', 50) == '10'
    fields = core.InteractiveImagesProfiles.FIELDS
    assert fields.index('auto_limit') == core.InteractiveImagesProfiles.RUNTIME_KEYS.index('interactive_images_auto_limit')
    from types import SimpleNamespace
    owner = SimpleNamespace(config={})
    profiles = core.InteractiveImagesProfiles(owner)
    assert profiles.texts['auto_limit'] == '3' and profiles.texts['per_chapter'] == '1'
    assert profiles.builtin_texts('Illustrated')['per_chapter'] == '2' and profiles.builtin_texts('Styles only')['per_chapter'] == '0'
    texts = dict(profiles.texts, per_chapter='Auto', auto_limit='7')
    profiles.stage(profiles.selected_name(), texts)
    assert profiles.save('Mine', texts) is None
    assert owner.config['interactive_images_per_chapter'] == 'auto' and owner.config['interactive_images_auto_limit'] == '7'
    assert core.profile_texts_for_run(owner.config)['per_chapter'] == 'auto'


def test_an_old_profile_without_the_limit_loads_with_the_default():
    from types import SimpleNamespace
    owner = SimpleNamespace(config={core.InteractiveImagesProfiles.PROFILES_KEY: {
        'Mine': {'planner': 'p', 'image_system': '', 'image': 'i', 'css': 'c', 'per_chapter': 'auto'}}})
    profiles = core.InteractiveImagesProfiles(owner)
    assert profiles.profile_texts('Mine')['per_chapter'] == 'auto' and profiles.profile_texts('Mine')['auto_limit'] == '3'


def test_auto_asks_for_one_image_per_mentioned_character_up_to_the_limit(tmp_path):
    book = make_book(tmp_path, [['Mira and Tomas walked.', 'Hana came too.'], ['Mira alone.'], ['Mira, Tomas, Hana: one.']])
    fleet, logs = Fleet(), []
    result, logs = _run(book, fleet, interactive_images_per_chapter='auto', interactive_images_auto_limit='2')
    assert result.completed == 3
    planner = _planner_texts(fleet)
    assert [('up to 2 moments' in text, 'up to 1 moments' in text) for text in planner] == [
        (True, False), (False, True), (True, False)]                                  # 3 names -> limit 2; 1 name -> 1
    assert any('auto: 2 image(s) (Mira, Tomas)' in line for line in logs)
    assert any('auto: 1 image(s) (Mira)' in line for line in logs)


def test_auto_with_no_character_in_the_chapter_asks_for_none_and_keeps_the_styles(tmp_path):
    book = make_book(tmp_path, [['Mira walked.'], ['It rained.']])
    fleet = Fleet()
    result, logs = _run(book, fleet, interactive_images_per_chapter='auto', interactive_images_skip_without_glossary=False,
                        interactive_css_enabled=True)
    planner = _planner_texts(fleet)
    assert result.completed == 2 and len(planner) == 2 and 'up to 0 moments' in planner[1]   # styles only: classes still asked
    assert any('auto: 0 image(s) (no character mentioned)' in line for line in logs)
    # without styles there is nothing to ask: no request, skipped (and asked again next time)
    book2 = make_book(tmp_path / 'c', [['It rained.']]) if (tmp_path / 'c').mkdir() is None else None
    fleet = Fleet()
    result, _logs = _run(book2, fleet, interactive_images_per_chapter='auto', interactive_images_skip_without_glossary=False)
    assert result.skipped == 1 and not fleet.sent
    assert _statuses(book2)['response_001_ch1.html'] == ('skipped', core.NO_AUTO_IMAGE_SKIP_REASON)
    assert ipc.pending_keys(ipc.open_progress(str(book2))) == ['response_001_ch1.html']


def test_auto_counts_hand_added_characters_and_the_skip_rule_still_applies_first(tmp_path):
    book = make_book(tmp_path, [['Halgakos and Seo Yun spoke.'], ['It rained.']], glossary='', hand=['Halgakos', 'Seo Yun'])
    fleet = Fleet()
    result, logs = _run(book, fleet, interactive_images_per_chapter='auto')
    assert (result.completed, result.skipped) == (1, 1)                              # chapter 2: skipped by the rule
    assert 'up to 2 moments' in _planner_texts(fleet)[0]
    assert any('auto: 2 image(s) (Halgakos, Seo Yun)' in line for line in logs)


def test_auto_needs_an_image_model_like_any_other_image_count(tmp_path):
    book = make_book(tmp_path, [['Mira walked.']])
    fleet = Fleet()
    result = runner.run_interactive_images({'model': 'deepseek-chat', 'interactive_images_per_chapter': 'auto'}, str(book),
                                           client_factory=fleet.factory, log=lambda *_a: None)
    assert result.no_image_model and not fleet.sent
