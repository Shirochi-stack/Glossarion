"""Interactive Images: the profile's own "type" (Character / Object / Other, separate from the glossary type column).

Owner 2026-12-21: "add a type field ... between Character, Object, and Other. other being anything that can't be
drawn ... all gender enabled entries are characters by default already, but other entry types would require the AI
model to decide between object and other. update the migration code accordingly". Also the passage finder and the
sheet plan fixes of the same day (Lee Se-a: her black hair was never sent; three outfits with unspecified clothes
became copies of the lab coat sheet).
"""

import json

import interactive_images_core as core

from test_interactive_images_auto_expand import ALL, Rig, _book, _config, _run


def test_the_object_reply_says_object_or_other():
    other = '```json\n{"type": "other", "comment": "  A  family name."}\n```'
    assert core.parse_object_type_reply(other) == ('Other', 'A family name.')
    thing = '{"type": "Object", "appearance": {"shape": "a key"}, "comment": "x"}'
    assert core.parse_object_type_reply(thing) == ('Object', '')
    # "Character" for a type without the gender field still draws: an object sheet
    assert core.parse_object_type_reply('{"type": "Character", "appearance": {}}')[0] == 'Object'
    assert core.parse_object_type_reply(' Other. ') == ('Other', '')
    assert core.parse_object_type_reply('"type": "Other", "comment": "A skill."') == ('Other', 'A skill.')
    # the replies of the earlier prompts (no type) are still read
    assert core.parse_object_type_reply('unspecified') == ('Other', '')
    assert core.parse_object_type_reply('{"appearance": "unspecified", "comment": "A clan."}') == ('Other', 'A clan.')
    assert core.parse_object_type_reply('{"appearance": {"shape": "round"}, "comment": ""}')[0] == 'Object'
    assert core.object_profile_unspecified(other) and not core.object_profile_unspecified(thing)
    assert (core.coerce_profile_type('OBJECT.'), core.coerce_profile_type('thing')) == ('Object', '')


def test_the_type_is_the_first_key_of_a_stored_profile():
    typed = core.with_profile_type('{"appearance": {"hair": "black"}, "type": "x", "comment": ""}', 'character')
    assert typed.startswith('{\n  "type": "Character",\n  "appearance"')
    assert core.profile_json_type(typed) == 'Character'
    assert core.with_profile_type('A tall woman.', 'Object') == 'A tall woman.'
    # the image prompts never get the type
    assert 'Character' not in core.profile_prompt_text(typed) and core.profile_prompt_text(typed) == 'Hair: black'


ENTRIES = [{'type': 'character', 'raw_name': 'm', 'translated_name': 'Mira', 'description': 'mage'},
           {'type': 'item', 'raw_name': 'k', 'translated_name': 'Silver Key', 'description': 'a key'},
           {'type': 'locations', 'raw_name': 'o', 'translated_name': 'Old Mill', 'description': 'a mill'}]


def test_old_profiles_migrate_to_their_type():
    refs = core.empty_references()
    core.set_profile(refs, 'Mira', '{"appearance": {"hair": "red"}, "comment": ""}')
    core.set_profile(refs, 'Silver Key', '{"appearance": {"shape": "long"}, "comment": ""}')
    core.set_profile(refs, 'Old Mill', '{"appearance": {"shape": "unspecified"}, "comment": ""}')
    core.set_not_visible(refs, 'Old Mill', True)
    core.set_profile(refs, 'Lantern', 'My own words.', 'edited')
    assert core.migrate_profile_types(refs, ENTRIES) is True
    assert core.profile_json_type(core.profile_text(refs, 'Mira')) == 'Character'      # gender type: Character
    assert core.profile_json_type(core.profile_text(refs, 'Silver Key')) == 'Object'    # an object profile: Object
    assert core.profile_json_type(core.profile_text(refs, 'Old Mill')) == 'Other'       # marked not visible: Other
    assert core.profile_text(refs, 'Lantern') == 'My own words.'                        # prose stays
    assert core.migrate_profile_types(refs, ENTRIES) is False                           # done once
    assert core.profile_type(refs, ENTRIES, 'Mira') == 'Character'
    assert core.profile_type(refs, ENTRIES, 'Silver Key') == 'Object'
    assert core.profile_type(refs, ENTRIES, 'Old Mill') == 'Other'
    assert core.profile_type(refs, ENTRIES, 'Hand-added') == 'Character'
    assert core.profile_type_label(refs, ENTRIES, 'Old Mill') == core.NOT_VISIBLE_LABEL
    # an old not-visible mark with no profile is Other; Ask again clears it and the object is undecided again
    refs2 = core.empty_references()
    core.set_not_visible(refs2, 'Silver Key', True, 'A clan name')
    assert core.profile_type(refs2, ENTRIES, 'Silver Key') == 'Other'
    core.set_not_visible(refs2, 'Silver Key', False)
    assert core.profile_type(refs2, ENTRIES, 'Silver Key') == ''


def test_a_character_is_typed_without_asking_and_an_object_reply_decides(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig(delay=0.01)
    rig.fleet.profile_replies = {
        'Mira': '{"appearance": {"hair": "red"}, "comment": ""}',
        'Lantern': '{"type": "Object", "appearance": {"shape": "a brass lantern"}, "comment": ""}'}
    result, _logs = _run(out, _config(**ALL), rig)
    assert result.failed == 0
    refs = core.load_references(str(out))
    assert json.loads(core.profile_text(refs, 'Mira'))['type'] == 'Character'
    assert json.loads(core.profile_text(refs, 'Lantern'))['type'] == 'Object'
    assert not core.is_not_visible(refs, 'Lantern') and len(rig.sheets('Lantern')) == 1
    # the character profile request is the user's prompt as it is: no type is asked for in code
    asked = [rig.fleet.text(r) for r in rig.fleet.of('text') if rig.fleet.text(r).startswith('Describe how Mira')]
    assert asked and not any('"type"' in text for text in asked)


def test_an_other_reply_is_not_a_visible_thing(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig(delay=0.01)
    rig.fleet.profile_replies = {'Lantern': '{"type": "Other", "comment": "The name of a clan."}'}
    result, logs = _run(out, _config(**ALL), rig)
    assert result.failed == 0
    refs = core.load_references(str(out))
    assert core.is_not_visible(refs, 'Lantern') and core.profile_text(refs, 'Lantern') == ''
    assert core.not_visible_comment(refs, 'Lantern') == 'The name of a clan.'
    assert rig.sheets('Lantern') == []
    assert any('Lantern is not a visible thing' in line for line in logs)


def test_an_outfit_with_no_clothes_is_the_usual_one():
    text = json.dumps({'appearance': {'hair': 'black'}, 'outfits': [
        {'name': 'Work', 'clothes': 'A lab coat and a necktie.', 'shoes': '', 'accessories': [], 'when': 'at work'},
        {'name': 'Field', 'clothes': 'unspecified', 'shoes': 'unspecified', 'accessories': ['Gas mask'],
         'when': 'in combat'},
        {'name': 'Test', 'clothes': 'unspecified', 'shoes': '', 'accessories': [], 'when': 'in a test'}],
        'accessories': [{'item': 'Gas mask', 'worn_on': 'face', 'when': ''}], 'comment': ''})
    plan = core.sheet_plan(text)
    assert [s['label'] for s in plan] == ['Work', 'Field + Gas mask']
    assert plan[1]['outfit_text'] == 'A lab coat and a necktie.' and plan[1]['parent'] == plan[0]['id']
    settings = core.settings_from_config({})
    assert core.sheet_outfit_text(settings, plan[1]) == 'A lab coat and a necktie, wearing Gas mask.'


def test_passages_prefer_body_traits_and_skip_the_narrators_things():
    paras = ['<p>Mira.</p>'] + [f'<p>Mira narrowed her eyes and made a sour face, number {i}.</p>' for i in range(6)]
    paras += ['<p>I threw on my invisibility cloak while Mira waited.</p>',
              '<p>Mira wore a faint smile and got under my skin.</p>',
              '<p>A young woman with black hair stood there. Her tag said Mira.</p>']
    html = '<html><body>' + ''.join(paras) + '</body></html>'
    picked = core.find_passages([html], {'Mira': ['Mira']}, 3)['Mira']
    assert len(picked) == 3
    assert any('black hair' in p for p in picked), picked
    assert not any('cloak' in p or 'faint smile' in p for p in picked), picked
    assert core.appearance_words('She wore a faint smile.') == set()
    assert core.others_appearance_words('I threw on my long cloak.') == set()
    assert core.appearance_words('I threw on my long cloak.') == {'cloak'}
