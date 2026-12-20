"""Interactive Images Generate profile reads the Description tracker: with it on, the entry's earlier descriptions go
into ``{glossary_entry}`` of the character and object profile prompts as an extra ``previous_descriptions`` column of
the entry line (data, no added sentence); the card and art texts are unchanged."""

import interactive_images_core as core
import interactive_images_runner as runner
import description_tracking as dt

from test_interactive_images_auto_expand import ALL, Rig, _book, _config


def _seed(out, raw, *texts, current="x"):
    path = dt.tracker_path_for_glossary(str(out / 'glossary.csv'))
    tracker = dt.empty_tracker()
    for text in texts:
        dt.record_previous(tracker, {'raw_name': raw, 'type': 'character', 'description': current}, text,
                           source='dedup')
    with dt.tracker_guard(path):
        dt.write_tracker(path, tracker)
    return path


def test_no_placeholder_text_is_added():
    # the earlier descriptions are a column of the entry line, not a built-in sentence
    names = [item['name'] for item in core.placeholder_text_defs()]
    assert 'previous_descriptions_line' not in names
    assert 'previous_descriptions_line' not in core.PLACEHOLDER_TEXT_TOKENS
    assert core.PREVIOUS_DESCRIPTIONS_FIELD == dt.FIELD


def test_entries_get_previous_descriptions_only_with_the_tracker_on(tmp_path):
    out = _book(tmp_path, chapters=1)
    _seed(out, 'mira_raw', 'a child', 'a young mage')   # the current text is never "previous"
    off = core.load_glossary_entries(str(out), path=str(out / 'glossary.csv'), config={})
    assert all(core.PREVIOUS_DESCRIPTIONS_KEY not in e for e in off)
    on = core.load_glossary_entries(str(out), path=str(out / 'glossary.csv'),
                                    config={'glossary_description_tracker': True})
    mira = next(e for e in on if e['raw_name'] == 'mira_raw')
    assert mira[core.PREVIOUS_DESCRIPTIONS_KEY] == ['a child']


def test_max_previous_descriptions_limits_what_generate_profile_gets(tmp_path, monkeypatch):
    monkeypatch.delenv(dt.ENV_MAX, raising=False)
    out = _book(tmp_path, chapters=1)
    path = _seed(out, 'mira_raw', 'one', 'two', 'three', 'four', 'five')

    def previous(**extra):
        entries = core.load_glossary_entries(str(out), path=str(out / 'glossary.csv'),
                                             config={'glossary_description_tracker': True, **extra})
        return next(e for e in entries if e['raw_name'] == 'mira_raw').get(core.PREVIOUS_DESCRIPTIONS_KEY)

    # the newest N, still oldest first; unset = 3
    assert previous() == ['three', 'four', 'five']
    assert previous(glossary_description_tracker_max=3) == ['three', 'four', 'five']
    assert previous(glossary_description_tracker_max=-1) == ['one', 'two', 'three', 'four', 'five']
    assert previous(glossary_description_tracker_max=0) is None
    assert previous(glossary_description_tracker_max=9) == ['one', 'two', 'three', 'four', 'five']
    # the tracker file still keeps all five
    assert dt.previous_descriptions(dt.load_tracker(path), 'mira_raw', 'x') == ['one', 'two', 'three', 'four', 'five']
    # and the profile text carries just those
    entries = core.load_glossary_entries(str(out), path=str(out / 'glossary.csv'),
                                         config={'glossary_description_tracker': True})
    mira = next(e for e in entries if e['raw_name'] == 'mira_raw')
    text = core.profile_entry_text(entries, mira['translated_name'], core.settings_from_config({}))
    assert text.endswith('| previous_descriptions: three | four | five')


def test_profile_entry_text_adds_the_column_and_the_card_text_stays():
    settings = core.settings_from_config({})
    entries = [{'type': 'character', 'raw_name': 'm', 'translated_name': 'Mira', 'description': 'a young mage',
                core.PREVIOUS_DESCRIPTIONS_KEY: ['a child', 'an orphan']}]
    assert core.character_entry_text(entries, 'Mira', settings) == 'Mira: a young mage'
    assert core.profile_entry_text(entries, 'Mira', settings) == (
        'Mira: a young mage | previous_descriptions: a child | an orphan')
    # a folded-in name's row carries its own column; no description = just the column
    lead = {'type': 'character', 'raw_name': 'm', 'translated_name': 'Mira', 'description': '',
            core.PREVIOUS_DESCRIPTIONS_KEY: ['a child'],
            core.SAME_CHARACTER_ENTRIES: [{'raw_name': 'mm', 'translated_name': 'Mimi', 'description': 'a nickname',
                                           core.PREVIOUS_DESCRIPTIONS_KEY: ['a pet name', 'a nickname']}]}
    assert core.profile_entry_text([lead], 'Mira', settings) == (
        'Mira: previous_descriptions: a child\nMimi: a nickname | previous_descriptions: a pet name')
    plain = [dict(entries[0])]
    plain[0].pop(core.PREVIOUS_DESCRIPTIONS_KEY)
    assert core.profile_entry_text(plain, 'Mira', settings) == 'Mira: a young mage'


def test_character_and_object_profile_requests_carry_the_earlier_descriptions(tmp_path):
    out = _book(tmp_path, chapters=1)
    path = _seed(out, 'mira_raw', 'a child')
    tracker = dt.load_tracker(path)
    dt.record_previous(tracker, {'raw_name': 'lantern_raw', 'type': 'item', 'description': 'x'}, 'an oil lamp',
                       source='merge')
    with dt.tracker_guard(path):
        dt.write_tracker(path, tracker)
    rig = Rig(delay=0.01)
    config = _config(glossary_description_tracker=True, **ALL)
    runner.build_character_references(config, str(out), ['Mira', 'Lantern'], client_factory=rig.fleet.factory,
                                      log=lambda *_a: None, steps=('profile',))
    asks = [rig.fleet.text(r) for r in rig.fleet.of('text', runner.PROFILE_CONTEXT)]
    mira = next(t for t in asks if 'Describe how Mira' in t or 'Mira' in t.split('\n')[0])
    lantern = next(t for t in asks if 'Describe how Lantern' in t)
    assert '| previous_descriptions: a child' in mira
    assert 'previous_descriptions: an oil lamp' in lantern
    # tracker off: nothing extra
    rig2 = Rig(delay=0.01)
    runner.build_character_references(_config(**ALL), str(out), ['Mira'], client_factory=rig2.fleet.factory,
                                      log=lambda *_a: None, steps=('profile',), regenerate=True)
    assert all('previous_descriptions' not in rig2.fleet.text(r)
               for r in rig2.fleet.of('text', runner.PROFILE_CONTEXT))
