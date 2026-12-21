"""Interactive Images characters: the profile and the reference art of each glossary character (GUI-free).

The selection filter (the Emergency Glossary Compliance entry types + a minimum letter count + a cap), the
profile store in ``references.json`` (old files still load), the requests (every word comes from a template, a
placeholder text or the book), and the runner phase: profiles, then pictures, then the chapter requests that
carry the glossary line, the profile and the references.
"""
import json
import os
import sys
import threading
from io import BytesIO
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import gender_tracking as gt  # noqa: E402
import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults  # noqa: E402


def _png(color=(200, 20, 20)):
    from PIL import Image
    buffer = BytesIO()
    Image.new('RGB', (8, 8), color).save(buffer, format='PNG')
    return buffer.getvalue()


# ---------------------------------------------------------------------------------------------
# The defaults the owner approved (lengths are the ones the owner counted)
# ---------------------------------------------------------------------------------------------

def test_the_draft_prompts_and_placeholder_texts_have_the_owners_lengths():
    # the JSON reply with the usual and other outfits and the {narrator} line (was 564: one clothing detail; 345: one paragraph)
    # the outfits / accessories lists of the outfit reference sheets (was 782 with usual_outfit / other_outfits)
    # + "(only outfits whose clothes the passages describe)" (owner-approved 2026-12-21; was 1232)
    assert len(prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT) == 1283
    assert len(core.ANY_OUTFITS_PROFILE_PROMPT) == 1232
    assert prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT == core.ANY_OUTFITS_PROFILE_PROMPT.replace(
        'List every outfit they are known to wear in "outfits",',
        'List every outfit they are known to wear in "outfits" (only outfits whose clothes the passages describe),')
    # a saved copy of the 1232 text (CRLF too) gets the new default; an edited one stays
    old = core.ANY_OUTFITS_PROFILE_PROMPT
    assert core.upgrade_old_profile_prompt(old.replace('\n', '\r\n')) == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert core.upgrade_old_profile_prompt(old + '\nMine.') == old + '\nMine.'
    assert core.settings_from_config({'interactive_images_profile_prompt': old}).profile_prompt == \
        prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert core.placeholder_default('narrator_line') == '{name} tells the story: "I" and "my" in the passages are {name}.'
    assert core.placeholder_default('style_reference') == "art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture's character only where the description matches"
    assert len(prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT) == 749   # 722 + the "This sheet" line (27)
    assert prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT.endswith(
        'Appearance: {character_profile}\nThis sheet: {sheet_outfit}\n{reference_list}')
    assert 'reference_list' in core.REFERENCE_PLACEHOLDERS
    assert len(prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT) == 268      # + the simple-pose line (148)
    assert len(prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT) == 854    # 832 + the {priority_characters} line (22)
    assert core.placeholder_default('gender_line') == 'Gender: {gender}' and len(core.placeholder_default('gender_line')) == 16
    assert core.placeholder_default('character_profile_line') == '{name}: {profile}'
    assert len(core.placeholder_default('character_profile_line')) == 17
    assert core.placeholder_default('glossary_entry_line') == '{name}: {description}'
    assert prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT.startswith('Art style: {art_style}\nCharacter reference sheet of')


def test_the_prior_default_image_prompt_becomes_the_new_one_but_an_edited_one_stays():
    prior = 'Art style: {art_style}\n{scene_prompt}\nCharacters: {characters}\n{reference_list}'
    assert core.PRIOR_DEFAULT_IMAGE_PROMPT == prior
    new = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_IMAGE_PROMPT
    assert core.settings_from_config({'interactive_images_image_prompt': prior}).image_prompt == new
    edited = prior + '\nNo text.'
    assert core.settings_from_config({'interactive_images_image_prompt': edited}).image_prompt == edited


def test_the_new_settings_have_defaults_and_are_clamped():
    settings = core.settings_from_config({})
    assert (settings.reference_mode, settings.reference_custom_types, settings.reference_min_chars) == ('characters', (), 3)
    assert (settings.reference_max_characters, settings.reference_auto, settings.profile_max_passages) == (12, True, 12)
    assert core.coerce_setting('interactive_images_reference_mode', 'bogus') == 'characters'
    assert core.coerce_setting('interactive_images_reference_min_chars', 99) == 10
    assert core.coerce_setting('interactive_images_reference_max_characters', -4) == 0
    assert core.coerce_setting('interactive_images_profile_max_passages', 0) == 1
    assert core.coerce_setting('interactive_images_reference_custom_types', '["Terms", "terms", " "]') == ['terms']
    assert core.coerce_setting('interactive_images_reference_custom_types', 'items, locations') == ['items', 'locations']
    values = core.settings_values({})
    assert values['interactive_images_reference_auto'] is True and values['interactive_images_reference_max_characters'] == 12


def test_the_two_new_prompts_are_profile_fields_with_the_defaults_for_old_profiles():
    from types import SimpleNamespace
    owner = SimpleNamespace(config={core.InteractiveImagesProfiles.PROFILES_KEY: {
        'Mine': {'planner': 'p', 'image_system': '', 'image': 'my image {scene_prompt}', 'css': 'c', 'per_chapter': '1'}}})
    profiles = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    texts = profiles.profile_texts('Mine')
    assert texts['profile'] == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert texts['reference'] == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    for name in ('Default', 'Illustrated', 'Styles only'):
        assert profiles.profile_texts(name)['profile'] == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
        assert profiles.profile_texts(name)['reference'] == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    profiles.select('Mine')
    assert profiles.save('Mine', dict(profiles.texts, profile='zq {character_name}', reference='zr {character_name}')) is None
    assert owner.config['interactive_images_profile_prompt'] == 'zq {character_name}'
    settings = core.settings_from_config(owner.config)
    assert (settings.profile_prompt, settings.reference_prompt) == ('zq {character_name}', 'zr {character_name}')
    # a client that does not know the fields saves them blank: the default is used, never an empty request
    blank = core.settings_from_config({'interactive_images_profile_prompt': '  ', 'interactive_images_reference_prompt': ''})
    assert blank.profile_prompt == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert blank.reference_prompt == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    assert core.profile_texts_for_run({})['profile'] == prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT


# ---------------------------------------------------------------------------------------------
# references.json: profiles are stored next to the images, old files load
# ---------------------------------------------------------------------------------------------

def test_an_old_references_file_loads_and_unknown_or_bad_entries_are_dropped(tmp_path):
    out = tmp_path / 'book'
    (out / core.INTERACTIVE_FOLDER).mkdir(parents=True)
    path = core.references_path(str(out))
    Path(path).write_text(json.dumps({'version': 1, 'characters': {'Mira': ['references/mira_1.png']},
                                      'style': ['references/style_1.png']}), encoding='utf-8')
    refs = core.load_references(str(out))
    assert refs == {'version': 1, 'characters': {'Mira': ['references/mira_1.png']}, 'style': ['references/style_1.png'],
                    'profiles': {}, 'generated': []}
    Path(path).write_text(json.dumps({
        'characters': {'Mira': []}, 'future': {'x': 1},
        'profiles': {'Mira': {'text': 'Tall.', 'source': 'edited', 'updated': '2026-11-29T10:00:00', 'more': 1},
                     'Tomas': 'a plain string', 'Hana': {'source': 'auto'}, 'Bad': 5, 'Odd': {'text': 'x', 'source': 'robot'}},
        'generated': ['references/a.png', 3]}), encoding='utf-8')
    refs = core.load_references(str(out))
    assert refs['profiles'] == {'Mira': {'text': 'Tall.', 'source': 'edited', 'updated': '2026-11-29T10:00:00'},
                                'Tomas': {'text': 'a plain string', 'source': 'auto', 'updated': ''},
                                'Odd': {'text': 'x', 'source': 'auto', 'updated': ''}}
    assert refs['generated'] == ['references/a.png'] and 'future' not in refs
    Path(path).write_text('[1, 2]', encoding='utf-8')
    assert core.load_references(str(out)) == core.empty_references()


def test_profile_store_round_trip_case_insensitive_and_removed_with_the_character(tmp_path):
    out = tmp_path / 'book'
    out.mkdir()
    refs = core.empty_references()
    assert core.get_profile(refs, 'Mira') is None and core.profile_text(refs, 'Mira') == ''
    core.set_profile(refs, 'Mira', '  Tall, silver hair.  ', 'auto', now='2026-11-29T10:00:00')
    assert core.get_profile(refs, 'mira') == {'text': 'Tall, silver hair.', 'source': 'auto', 'updated': '2026-11-29T10:00:00'}
    core.set_profile(refs, 'MIRA', 'Mine.', 'edited')                     # the same character: no second entry
    assert list(refs['profiles']) == ['Mira'] and core.get_profile(refs, 'Mira')['source'] == 'edited'
    core.set_profile(refs, 'Tomas', 'Short.', 'robot')
    assert core.get_profile(refs, 'Tomas')['source'] == 'auto'
    core.save_references(str(out), refs)
    assert core.load_references(str(out))['profiles']['Mira']['text'] == 'Mine.'
    core.add_generated_image(str(out), refs, 'Mira', _png(), 'png')
    core.add_reference_image(str(out), refs, None, 'Mira', data=_png((0, 0, 200)), ext='.png')
    user, drawn = core.character_images(refs, 'Mira')
    assert len(user) == 1 and len(drawn) == 1 and drawn[0] in refs['generated']
    assert core.remove_generated_images(str(out), refs, 'Mira') == 1
    assert refs['generated'] == [] and core.character_images(refs, 'Mira') == (user, [])   # the user's image stays
    core.clear_reference_character(str(out), refs, 'Mira')
    assert 'Mira' not in refs['characters'] and 'Mira' not in refs['profiles']
    assert core.set_profile(refs, 'Tomas', '   ') is None and 'Tomas' not in refs['profiles']


# ---------------------------------------------------------------------------------------------
# Which characters
# ---------------------------------------------------------------------------------------------

ENTRIES = [
    {'type': 'character', 'raw_name': '미라', 'translated_name': 'Mira', 'gender': 'Female', 'description': 'a young mage'},
    {'type': 'character', 'raw_name': '리', 'translated_name': 'Li', 'gender': ''},
    {'type': 'characters', 'raw_name': 'x', 'translated_name': 'Mira', 'gender': ''},           # the same name again
    {'type': 'character', 'raw_name': '토마스', 'translated_name': 'Tomas Wren', 'gender': 'Male', 'aliases': ['Wren']},
    {'type': 'terms', 'raw_name': '검', 'translated_name': 'Sunblade'},
    {'type': 'location', 'raw_name': '성', 'translated_name': 'Castle Dun'},
    {'type': '', 'raw_name': '왕', 'translated_name': 'King Orrin'},                              # no type: a character
    {'type': 'character', 'raw_name': '21', 'translated_name': '2-1'},                           # no letters
]


def _scope(**extra):
    return core.settings_from_config({'interactive_images_reference_max_characters': 0, **extra})


def test_selection_uses_the_compliance_entry_types_minimum_letters_and_the_cap():
    assert core.selected_reference_characters(ENTRIES, _scope()) == ['Mira', 'Tomas Wren', 'King Orrin']
    assert core.selected_reference_characters(ENTRIES, _scope(interactive_images_reference_min_chars=0)) == [
        'Mira', 'Li', 'Tomas Wren', 'King Orrin', '2-1']
    assert core.selected_reference_characters(ENTRIES, _scope(interactive_images_reference_min_chars=5)) == [
        'Tomas Wren', 'King Orrin']
    assert core.selected_reference_characters(ENTRIES, _scope(interactive_images_reference_mode='all')) == [
        'Mira', 'Tomas Wren', 'Sunblade', 'Castle Dun', 'King Orrin']
    custom = _scope(interactive_images_reference_mode='custom', interactive_images_reference_custom_types=['Terms', 'location'])
    assert core.selected_reference_characters(ENTRIES, custom) == ['Sunblade', 'Castle Dun']      # "Terms" = "terms" = "term"
    capped = core.settings_from_config({'interactive_images_reference_max_characters': 2})
    assert core.selected_reference_characters(ENTRIES, capped) == ['Mira', 'Tomas Wren']
    assert core.selected_reference_characters([], capped) == []
    assert core.entry_types_of(ENTRIES) == ['character', 'characters', 'location', 'terms']
    assert core.entry_letters('Mira-2 Å') == 5


def test_a_characters_entry_line_spellings_and_passages():
    settings = core.settings_from_config({})
    assert core.character_entry_text(ENTRIES, 'Mira', settings) == 'Mira: a young mage'
    assert core.character_entry_text(ENTRIES, 'Tomas Wren', settings) == 'Tomas Wren'          # no description: the name
    assert core.character_entry_text(ENTRIES, 'Nobody', settings) == ''
    assert core.character_entry_text(ENTRIES, 'mira', settings) == 'Mira: a young mage'.replace('Mira', 'mira', 1)
    empty = core.settings_from_config({core.PLACEHOLDER_TEXTS_KEY: {'glossary_entry_line': ''}})
    assert core.character_entry_text(ENTRIES, 'Mira', empty) == ''
    assert core.character_spellings(ENTRIES, 'Mira') == ['Mira']
    assert core.character_spellings(ENTRIES, 'Tomas Wren') == ['Tomas Wren', 'Wren', 'Tomas']    # alias, then unique parts
    shared = ENTRIES + [{'type': 'character', 'raw_name': 'y', 'translated_name': 'Tomas Vale'}]
    assert core.character_spellings(shared, 'Tomas Wren') == ['Tomas Wren', 'Wren']              # "Tomas" is not unique

    chapters = ['<html><body><p>Mira walked in.</p><p>Nothing here.</p><p>Wren, tall and lean, waved.</p></body></html>',
                '<html><body><p>The Mirage shimmered.</p><p>MIRA smiled.</p><p>Mira, again.</p></body></html>']
    spellings = {'Mira': core.character_spellings(ENTRIES, 'Mira'), 'Tomas Wren': core.character_spellings(ENTRIES, 'Tomas Wren')}
    found = core.find_passages(iter(chapters), spellings, 2)
    assert found['Mira'] == ['Mira walked in.', 'MIRA smiled.']                                 # whole words, in reading order
    assert found['Tomas Wren'] == ['Wren, tall and lean, waved.']
    read = []

    def lazy():
        for html in chapters:
            read.append(html)
            yield html

    core.find_passages(lazy(), {'Mira': ['Mira']}, 1)
    assert len(read) == 2                                    # every mention in the book is weighed, not the first ones
    budget = core.find_passages(iter(chapters), {'Mira': ['Mira']}, 5, count_tokens=lambda t: len(t.split()), budget=4)
    assert budget['Mira'] == ['Mira walked in.']                                                 # 3 + 2 words > 4: stops
    roomy = core.find_passages(iter(chapters), {'Mira': ['Mira']}, 5, count_tokens=lambda t: len(t.split()), budget=5)
    assert roomy['Mira'] == ['Mira walked in.', 'MIRA smiled.']


# ---------------------------------------------------------------------------------------------
# What a request says: the filled template and nothing else
# ---------------------------------------------------------------------------------------------

def test_the_profile_request_is_the_filled_template_and_drops_the_lines_that_are_empty():
    settings = core.settings_from_config({})
    text = core.profile_request_text(settings, 'Mira', 'Mira: a young mage', 'Gender: female',
                                     ['Mira walked in.', 'Mira smiled.'])
    assert text == ("Describe how Mira looks, for an illustrator.\nMira: a young mage\nGender: female\n"
                    "Passages from the novel that mention Mira:\nMira walked in.\nMira smiled.\n") + PROFILE_TAIL
    bare = core.profile_request_text(settings, 'Mira', '', '', [])
    assert bare.split('\n')[:3] == ['Describe how Mira looks, for an illustrator.',
                                    'Passages from the novel that mention Mira:', '']      # no glossary line, no gender line
    assert 'Gender' not in bare


FACE_SKIRT_LINE = ("Face visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.")


def test_the_reference_request_is_the_filled_template_and_drops_the_lines_that_are_empty():
    settings = core.settings_from_config({})
    text = core.reference_request_text(settings, 'Mira', 'Mira: a young mage', 'Tall, silver hair.')
    assert text == ("Art style: Anime illustration\nCharacter reference sheet of Mira: the same "
                    "character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\nArms relaxed at the sides, legs straight, simple hands with five fingers each.\nFace visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.\nMira: a young mage\n"
                    "Appearance: Tall, silver hair.")
    assert core.reference_request_text(settings, 'Mira', '', '') == (
        "Art style: Anime illustration\nCharacter reference sheet of Mira: the same "
        "character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain "
        "light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\n"
        "Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n" + FACE_SKIRT_LINE)
    cleared = core.settings_from_config({'interactive_images_art_style': ''})
    assert core.reference_request_text(cleared, 'Mira', '', 'Tall.').startswith('Character reference sheet of Mira')


def test_the_previous_reference_prompt_becomes_the_new_one_but_an_edited_one_stays():
    new = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    # the draft before {reference_list} (and before the simple-pose line)
    previous = core.POSE_DEFAULT_REFERENCE_PROMPT.replace('\n{reference_list}', '').replace(
        'Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n', '')
    assert len(previous) == 188
    # the one before the turnaround sheet and the face-visible / skirt line
    assert core.upgrade_old_reference_prompt(core.POSE_DEFAULT_REFERENCE_PROMPT) == new
    assert core.settings_from_config({'interactive_images_reference_prompt': previous}).reference_prompt == new
    edited = previous + '\nNo text.'
    # (an edited prompt only gets the one-time "This sheet: {sheet_outfit}" line: no {reference_list}, so at the end)
    assert core.settings_from_config({'interactive_images_reference_prompt': edited}).reference_prompt == (
        edited + '\nThis sheet: {sheet_outfit}')
    migrated = {core.PROMPT_MIGRATIONS_KEY: [core.SHEETS_PRIORITY_MIGRATION]}
    assert core.settings_from_config(dict(migrated, interactive_images_reference_prompt=edited)).reference_prompt == edited
    assert core.settings_from_config({'interactive_images_reference_prompt': new}).reference_prompt == new
    # a stored profile set (the Characters / prompt profiles) is upgraded the same way
    assert core.upgrade_old_reference_prompt(previous) == new and core.upgrade_old_reference_prompt(edited) == edited


def test_the_reference_list_expands_like_a_chapter_request_and_is_removed_when_empty():
    settings = core.settings_from_config({})
    picked = [(None, 'references/style_1.png'), ('Hana', 'references/hana_1.png')]
    text = core.reference_request_text(settings, 'Mira', 'Mira: a young mage', 'Tall.', picked)
    assert text == ("Art style: Anime illustration\nCharacter reference sheet of Mira: the same "
                    "character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\nArms relaxed at the sides, legs straight, simple hands with five fingers each.\nFace visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.\nMira: a young mage\n"
                    "Appearance: Tall.\nImage 1: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture's character only where the description matches\nImage 2: Hana")
    assert core.reference_request_text(settings, 'Mira', 'Mira: a young mage', 'Tall.') == core.reference_request_text(
        settings, 'Mira', 'Mira: a young mage', 'Tall.', []) and not text.endswith('\n')


def test_own_art_references_are_the_style_images_then_other_characters_user_images_never_drawn_ones():
    refs = {'characters': {'Mira': ['r/mira_1.png', 'r/mira_d.png'], 'Hana': ['r/hana_1.png', 'r/hana_2.png'],
                           'Tomas': ['r/tomas_d.png'], 'Eli': ['r/eli_1.png']},
            'style': ['r/style_1.png'], 'generated': ['r/mira_d.png', 'r/tomas_d.png']}
    assert core.own_art_references(refs, 'Mira', 10) == [
        (None, 'r/style_1.png'), ('Hana', 'r/hana_1.png'), ('Eli', 'r/eli_1.png'), ('Hana', 'r/hana_2.png')]
    assert core.own_art_references(refs, 'mira', 3) == [(None, 'r/style_1.png'), ('Hana', 'r/hana_1.png'),
                                                         ('Eli', 'r/eli_1.png')]
    assert core.own_art_references(refs, 'Mira', 0) == []
    assert core.own_art_references({'characters': {'Tomas': ['r/t_d.png']}, 'generated': ['r/t_d.png']}, 'Mira', 5) == []
    assert core.has_own_art(refs) and not core.has_own_art({'characters': {'Tomas': ['r/t_d.png']}, 'generated': ['r/t_d.png']})
    assert core.characters_with_own_art(refs, ['Mira', 'Tomas', 'Hana']) == ['Mira', 'Hana']
    assert core.own_art_note(refs, ['Mira', 'Tomas', 'Hana', 'Zed', 'Q']) == '2 of 5 have your art — they are not drawn'
    assert core.own_art_note(refs, ['Tomas']) == ''


def test_the_gender_line_is_sent_only_for_a_confident_gender_and_is_editable():
    settings = core.settings_from_config({})
    assert core.gender_line_text('female', settings) == 'Gender: female'
    assert core.gender_line_text('male', settings) == 'Gender: male'
    assert core.gender_line_text('', settings) == ''
    assert core.gender_line_text('female', core.settings_from_config({'interactive_images_include_gender': False})) == ''
    config = {}
    core.set_placeholder_text(config, 'gender_line', 'zqsex {gender}')
    core.set_placeholder_text(config, 'gender_female', 'zqf')
    assert core.gender_line_text('female', core.settings_from_config(config)) == 'zqsex zqf'
    core.set_placeholder_text(config, 'gender_line', '')
    assert core.gender_line_text('female', core.settings_from_config(config)) == ''


def test_the_profile_lines_of_the_image_prompt_come_from_the_editable_line_text():
    settings = core.settings_from_config({})
    refs = core.empty_references()
    core.set_profile(refs, 'Mira', 'Tall, silver hair.', 'auto')
    core.set_profile(refs, 'Tomas', 'Broad shoulders.', 'edited')
    assert core.character_profiles_text(refs, ['Mira', 'Hana', 'Tomas', 'Mira'], settings) == (
        'Mira: Tall, silver hair.\nTomas: Broad shoulders.')                      # in scene order, once each, no profile: no line
    assert core.character_profiles_text(refs, ['tomas'], settings) == 'tomas: Broad shoulders.'   # found whatever the case
    assert core.character_profiles_text(refs, ['Hana'], settings) == ''
    assert core.character_profiles_text(refs, [], settings) == ''
    config = {}
    core.set_placeholder_text(config, 'character_profile_line', 'zq{name}={profile}')
    assert core.character_profiles_text(refs, ['Mira'], core.settings_from_config(config)) == 'zqMira=Tall, silver hair.'
    core.set_placeholder_text(config, 'character_profile_line', '')
    assert core.character_profiles_text(refs, ['Mira'], core.settings_from_config(config)) == ''
    # the default image prompt removes the lines whose placeholder is empty
    values = {'scene_prompt': 'A gate', 'characters': 'Mira', 'art_style': 'Ink', 'glossary_entries': '',
              'character_profiles': '', 'reference_list': ''}
    pose = ('Simple, natural poses: standing or sitting, legs straight, hands relaxed with five fingers each and little '
            'detail, or out of frame. No hand-holding.\n')
    assert core.fill_placeholders(settings.image_prompt, values, core.LINE_DROP_PLACEHOLDERS) == (
        'Art style: Ink\nA gate\n' + pose + 'Characters: Mira\n')
    values.update(glossary_entries='Mira: a young mage', character_profiles='Mira: Tall.', reference_list='Image 1: Mira')
    assert core.fill_placeholders(settings.image_prompt, values, core.LINE_DROP_PLACEHOLDERS) == (
        'Art style: Ink\nA gate\n' + pose + 'Characters: Mira\nMira: a young mage\nMira: Tall.\nImage 1: Mira')


# ---------------------------------------------------------------------------------------------
# The runner phase
# ---------------------------------------------------------------------------------------------

CH1 = ('<html><head><title>Ch 1</title></head><body>\n<h1>Chapter 1</h1>\n'
       '<p>Mira walked to the lantern gate.</p>\n<p>"Hello," said Tomas.</p>\n</body></html>')
PLAN = ('{"images":[{"after_paragraph":2,"quote":"Mira walked","characters":["Mira","Tomas"],'
        '"prompt":"A lantern gate at dusk"}],"classes":[]}')
PROFILE_REPLY = 'A tall mage with silver hair.'
#: the default profile prompt's last lines (the JSON reply it asks for)
PROFILE_TAIL = ("Reply with only this JSON object, filled in:\n"
            '{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "other": ""}, "outfits": [{"name": "", "clothes": "", "shoes": "", "accessories": [""], "when": ""}], "accessories": [{"item": "", "worn_on": "", "when": ""}], "comment": ""}\n'
            'Keep to what the passages and the glossary say. Write "unspecified" for any appearance detail they do not give. List every outfit they are known to wear in "outfits" (only outfits whose clothes the passages describe), the one they wear most often first: "clothes" and "shoes" describe it in full (an outfit that differs only in its shoes is an entry of its own), "accessories" names the accessories they wear with it, "when" says when they wear it. List each accessory once in "accessories" (masks, goggles, glasses, headbands, hats, earrings, jewellery, gloves, bags), with "worn_on" the body part (head, face, ears, neck, wrist, hand). A full-face mask or helmet is an accessory unless they always wear it. "other" is any other visible feature that identifies them at a glance; "comment" is anything else about the character.')


def _tracker_entry(*occurrences):
    return {'occurrences': [{'gender': g, 'chapter_num': n, 'chapter_file': f'ch{n}.xhtml'} for g, n in occurrences]}


class Fleet:
    """Recording clients: a text client answers the planner and the profile requests, the image client a PNG."""

    def __init__(self, fail_profile_for=None, stop_after_first_profile=None, profile_replies=None):
        self.sent = []
        self.profile_replies = dict(profile_replies or {})   # {name: reply} (others get PROFILE_REPLY)
        self.fail_profile_for = fail_profile_for
        self.stop_after_first_profile = stop_after_first_profile
        self.lock = threading.Lock()

    def factory(self, kind, model, config, output_dir):
        fleet = self

        class Client:
            def __init__(self):
                self.tls = threading.local()
                self._forced_image_output_aspect_ratio = 'unset'

            def _get_thread_local_client(self):
                return self.tls

            def send(self, messages, temperature=None, max_tokens=None, context=None):
                with fleet.lock:
                    fleet.sent.append({'kind': kind, 'context': context, 'messages': messages,
                                       'ratio': self._forced_image_output_aspect_ratio})
                if kind == 'image':
                    self.tls._last_generated_image_bytes = _png()
                    return '', 'stop'
                if context == runner.PROFILE_CONTEXT:
                    text = messages[-1]['content']
                    if fleet.fail_profile_for and fleet.fail_profile_for in text:
                        raise RuntimeError('the model is down')
                    if fleet.stop_after_first_profile is not None:
                        fleet.stop_after_first_profile.set()
                    asked = text if isinstance(text, str) else text[0]['text']
                    for name, reply in fleet.profile_replies.items():
                        if asked.startswith(f"Describe how {name} looks"):
                            return reply, 'stop'
                    return PROFILE_REPLY, 'stop'
                return PLAN, 'stop'

        return Client()

    def of(self, kind, context=None):
        return [r for r in self.sent if r['kind'] == kind and (context is None or r['context'] == context)]

    @staticmethod
    def text(request):
        content = request['messages'][-1]['content']
        return content if isinstance(content, str) else content[0]['text']


@pytest.fixture
def book(tmp_path):
    out = tmp_path / 'book'
    out.mkdir()
    (out / 'response_001_ch1.html').write_text(CH1, encoding='utf-8')
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': {
        'a': {'actual_num': 1, 'output_file': 'response_001_ch1.html', 'status': 'completed'}}}), encoding='utf-8')
    (out / 'glossary.csv').write_text(
        'type,raw_name,translated_name,gender,description\ncharacter,미라,Mira,Female,a young mage\n'
        'character,토마스,Tomas,Male,\ncharacter,하나,Hana,Female,\n', encoding='utf-8')
    tracker = {'entries': {
        '미라': _tracker_entry(('female', 1)),
        '토마스': _tracker_entry(('male', 1), ('female', 2)),      # a conflict: no gender for Tomas
        '하나': _tracker_entry(('male', 1)),                       # disagrees with the glossary: none
    }}
    Path(gt.tracker_path_for_glossary(str(out / 'glossary.csv'))).write_text(json.dumps(tracker), encoding='utf-8')
    return out


#: (no Art style reference picture: these tests count the user's own images; tests/test_interactive_images_style_reference.py
#: covers the built-in one, which is on by default)
CONFIG = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview',
          'interactive_images_style_reference': 'none'}


def _build(book, fleet, config=None, **kwargs):
    logs = kwargs.pop('log_to', [])
    return runner.build_character_references(dict(config or CONFIG), str(book), client_factory=fleet.factory,
                                             log=logs.append, **kwargs)


def test_profiles_are_written_from_the_chapters_then_the_pictures_are_drawn_from_them(book):
    fleet, events = Fleet(), []
    result = _build(book, fleet, on_progress=lambda name, status: events.append((name, status)))
    assert (result.profiles, result.images, result.failed, result.skipped) == (3, 3, 0, 0)
    # one character at a time: its profile (the text model), then its picture (the image model, from that profile)
    assert [r['kind'] for r in fleet.sent] == ['text', 'image'] * 3
    profile_requests = {name: fleet.text(r) for name, r in zip(('Mira', 'Tomas', 'Hana'), fleet.of('text', runner.PROFILE_CONTEXT))}
    tail = PROFILE_TAIL
    # Mira: glossary line with the description, a confident gender, the paragraph that names her
    assert profile_requests['Mira'] == (
        "Describe how Mira looks, for an illustrator.\nMira: a young mage\nGender: female\n"
        "Passages from the novel that mention Mira:\nMira walked to the lantern gate.\n" + tail)
    # Tomas: no description (just the name), a gender conflict (no gender line)
    assert profile_requests['Tomas'] == ("Describe how Tomas looks, for an illustrator.\nTomas\n"
                                         "Passages from the novel that mention Tomas:\n\"Hello,\" said Tomas.\n" + tail)
    assert 'Gender' not in profile_requests['Hana'] and 'Hana walked' not in profile_requests['Hana']
    refs = core.load_references(str(book))
    assert refs['profiles']['Mira']['text'] == PROFILE_REPLY and refs['profiles']['Mira']['source'] == 'auto'
    assert all(len(refs['characters'][name]) == 1 for name in ('Mira', 'Tomas', 'Hana'))
    assert sorted(refs['generated']) == sorted(p for paths in refs['characters'].values() for p in paths)
    for rel in refs['generated']:
        assert (book / core.INTERACTIVE_FOLDER / rel).is_file()
    art = {name: fleet.text(r) for name, r in zip(('Mira', 'Tomas', 'Hana'), fleet.of('image'))}
    assert art['Mira'] == ("Art style: Anime illustration\nCharacter reference sheet of Mira: "
                           "the same character drawn full body from the front, side and back, plus a close-up of the face, neutral pose, plain light background, no text. Every view shows the same character with the same details: the close-up adds nothing the other views do not show.\nArms relaxed at the sides, legs straight, simple hands with five fingers each.\nFace visible: no full-face mask or helmet unless the profile says they always wear one. A woman or girl wears a short skirt rather than trousers, jeans or a long skirt, with bare legs (no socks, stockings or tights), unless the profile says otherwise.\nMira: a young mage\n"
                           "Appearance: " + PROFILE_REPLY)
    assert all(r['ratio'] == runner.REFERENCE_ASPECT == '3:2' for r in fleet.of('image'))   # the turnaround sheet
    assert all(r['context'] == runner.IMAGE_CONTEXT for r in fleet.of('image'))
    assert ('Mira', 'done') in events and ('Hana', 'start') in events
    # nothing is missing now: a second call makes no request
    fleet.sent.clear()
    again = _build(book, fleet)
    assert (again.profiles, again.images, again.skipped) == (0, 0, 3) and not fleet.sent


def test_a_character_with_images_of_its_own_gets_no_picture_and_an_edited_profile_stays(book):
    refs = core.empty_references()
    core.add_reference_image(str(book), refs, None, 'Tomas', data=_png((0, 0, 200)), ext='.png')
    core.set_profile(refs, 'Hana', 'My own Hana.', 'edited')
    core.save_references(str(book), refs)
    fleet = Fleet()
    result = _build(book, fleet)
    assert (result.profiles, result.images) == (2, 2)                  # Tomas: profile only; Hana: picture only
    refs = core.load_references(str(book))
    assert len(refs['characters']['Tomas']) == 1 and refs['generated'] and refs['characters']['Tomas'][0] not in refs['generated']
    assert refs['profiles']['Hana'] == {'text': 'My own Hana.', 'source': 'edited', 'updated': refs['profiles']['Hana']['updated']}
    assert refs['profiles']['Tomas']['text'] == PROFILE_REPLY
    assert not [r for r in fleet.of('text', runner.PROFILE_CONTEXT) if 'Hana' in fleet.text(r)]      # no request for her profile
    hana_art = [fleet.text(r) for r in fleet.of('image') if 'Hana' in fleet.text(r)]
    assert hana_art and hana_art[0].endswith('Appearance: My own Hana.\nImage 1: Tomas')   # the picture uses her edited text


def test_regenerate_replaces_an_edited_profile_and_only_the_pictures_glossarion_drew(book):
    refs = core.empty_references()
    core.add_reference_image(str(book), refs, None, 'Hana', data=_png((0, 0, 200)), ext='.png')
    core.set_profile(refs, 'Hana', 'My own Hana.', 'edited')
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet, names=['Hana'], steps=('art',))                   # the user's image: nothing is drawn
    assert not fleet.sent
    first = _build(book, fleet, names=['Hana'], steps=('art',), regenerate=True)
    assert first.images == 1
    refs = core.load_references(str(book))
    own, drawn = core.character_images(refs, 'Hana')
    assert len(own) == 1 and len(drawn) == 1
    old_file = drawn[0]
    second = _build(book, fleet, names=['Hana'], regenerate=True)         # both steps, again
    assert (second.profiles, second.images) == (1, 1)
    refs = core.load_references(str(book))
    own, drawn = core.character_images(refs, 'Hana')
    assert len(own) == 1 and len(drawn) == 1                                 # the drawn one was replaced, not added to
    assert refs['profiles']['Hana']['text'] == PROFILE_REPLY and refs['profiles']['Hana']['source'] == 'auto'
    assert not (book / core.INTERACTIVE_FOLDER / old_file).exists() or drawn[0] == old_file


def _profile_content(fleet):
    return [r['messages'][-1]['content'] for r in fleet.of('text', runner.PROFILE_CONTEXT)]


def test_the_profile_request_carries_the_users_images_after_the_filled_prompt_and_nothing_else(book):
    refs = core.empty_references()
    for color in ((0, 0, 200), (0, 200, 0)):
        core.add_reference_image(str(book), refs, None, 'Mira', data=_png(color), ext='.png')
    core.save_references(str(book), refs)
    fleet = Fleet()
    plain = Fleet()
    _build(book, plain, names=['Hana'], steps=('profile',))
    _build(book, fleet, names=['Mira'], steps=('profile',))
    (content,) = _profile_content(fleet)
    assert isinstance(content, list) and [p['type'] for p in content] == ['text', 'image_url', 'image_url']
    # the text is exactly the filled editable template: the same one a text-only request would send
    expected = core.profile_request_text(core.settings_from_config(CONFIG), 'Mira', 'Mira: a young mage',
                                         'Gender: female', ["Mira walked to the lantern gate."])
    assert content[0]['text'] == expected
    assert all(p['image_url']['url'].startswith('data:image/png;base64,') for p in content[1:])
    # a character without images of its own: a plain string
    assert _profile_content(plain) == [plain.text(plain.of('text', runner.PROFILE_CONTEXT)[0])]
    assert isinstance(_profile_content(plain)[0], str)


def _art_content(fleet):
    return [r['messages'][-1]['content'] for r in fleet.of('image')]


def test_the_reference_art_request_attaches_the_users_style_and_other_characters_art_only(book):
    refs = core.empty_references()
    core.add_reference_image(str(book), refs, None, None, data=_png((1, 1, 1)), ext='.png')
    core.add_reference_image(str(book), refs, None, 'Mira', data=_png((2, 2, 2)), ext='.png')
    core.add_reference_image(str(book), refs, None, 'Tomas', data=_png((3, 3, 3)), ext='.png')
    core.add_generated_image(str(book), refs, 'Tomas', _png((9, 9, 9)), 'png')        # drawn: never attached
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet, names=['Mira', 'Hana'], steps=('art',))                      # Mira has art of her own: skipped
    (hana,) = _art_content(fleet)
    # the request: the filled template (its {reference_list} lines) + the style image, Mira's and Tomas' own (not the drawn one)
    assert [p['type'] for p in hana] == ['text', 'image_url', 'image_url', 'image_url']
    expected = core.reference_request_text(core.settings_from_config(CONFIG), 'Hana', 'Hana', '', [
        (None, 'x'), ('Mira', 'x'), ('Tomas', 'x')])
    assert hana[0]['text'] == expected
    assert expected.endswith('Image 1: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture\'s character only where the description matches\nImage 2: Mira\nImage 3: Tomas')
    assert all(p['image_url']['url'].startswith('data:image/png;base64,') for p in hana[1:])
    import base64
    sent = [base64.b64decode(p['image_url']['url'].split(',', 1)[1]) for p in hana[1:]]
    assert _png((9, 9, 9)) not in sent and sent == [_png((1, 1, 1)), _png((2, 2, 2)), _png((3, 3, 3))]


def test_the_reference_art_images_stop_at_the_reference_limit_and_none_means_the_old_request(book):
    refs = core.empty_references()
    for k in range(3):
        core.add_reference_image(str(book), refs, None, None, data=_png((k, 5, 5)), ext='.png')
    core.add_reference_image(str(book), refs, None, 'Mira', data=_png((7, 7, 7)), ext='.png')
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet, config=dict(CONFIG, interactive_images_max_references=2), names=['Hana'], steps=('art',))
    (content,) = _art_content(fleet)
    assert len(content) == 3 and content[0]['text'].endswith('Image 1: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture\'s character only where the description matches\nImage 2: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture\'s character only where the description matches')
    # no user images at all: one text part, no reference lines (the request the old default sent)
    plain_book = book.parent / 'plain'
    plain_book.mkdir()
    for name in ('glossary.csv', 'response_001_ch1.html', 'translation_progress.json'):
        (plain_book / name).write_bytes((book / name).read_bytes())
    plain = Fleet()
    _build(plain_book, plain, names=['Hana'], steps=('art',))
    (content,) = _art_content(plain)
    assert [p['type'] for p in content] == ['text'] and 'Image' not in content[0]['text']
    assert content[0]['text'] == core.reference_request_text(core.settings_from_config(CONFIG), 'Hana', 'Hana', '')


def test_the_profile_images_stop_at_the_reference_limit(book):
    refs = core.empty_references()
    for k in range(4):
        core.add_reference_image(str(book), refs, None, 'Mira', data=_png((k, 0, 0)), ext='.png')
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet, config=dict(CONFIG, interactive_images_max_references=2), names=['Mira'], steps=('profile',))
    (content,) = _profile_content(fleet)
    assert len(content) == 3


def test_a_text_model_that_rejects_the_pictures_gets_the_same_prompt_without_them(book):
    refs = core.empty_references()
    core.add_reference_image(str(book), refs, None, 'Mira', data=_png(), ext='.png')
    core.save_references(str(book), refs)
    fleet, logs = Fleet(), []
    real = fleet.factory

    def factory(kind, model, config, output_dir):
        client = real(kind, model, config, output_dir)
        send = client.send

        def guarded(messages, **kwargs):
            if isinstance(messages[-1]['content'], list):
                fleet.sent.append({'kind': kind, 'context': kwargs.get('context'), 'messages': messages,
                                   'ratio': None, 'rejected': True})
                raise RuntimeError('this model does not accept images')
            return send(messages, **kwargs)

        client.send = guarded
        return client

    fleet.factory = factory
    result = runner.build_character_references(dict(CONFIG), str(book), names=['Mira'], steps=('profile',),
                                               client_factory=factory, log=logs.append)
    assert result.profiles == 1 and result.failed == 0
    contents = _profile_content(fleet)
    assert isinstance(contents[0], list) and isinstance(contents[1], str)
    assert contents[1] == contents[0][0]['text']
    assert any('did not take the pictures of Mira' in line for line in logs)
    assert core.load_references(str(book))['profiles']['Mira']['text'] == PROFILE_REPLY


def test_one_character_failing_is_logged_and_the_others_go_on(book):
    fleet, logs = Fleet(fail_profile_for='Tomas'), []
    result = _build(book, fleet, log_to=logs)
    assert result.failed == 1 and result.profiles == 2 and result.images == 3     # Tomas still gets a picture (no profile)
    assert any('profile of Tomas failed: the model is down' in line for line in logs)
    refs = core.load_references(str(book))
    assert 'Tomas' not in refs['profiles'] and {'Mira', 'Hana'} <= set(refs['profiles'])
    tomas_art = [fleet.text(r) for r in fleet.of('image') if 'Tomas' in fleet.text(r)][0]
    assert 'Appearance' not in tomas_art                                     # the empty profile line is removed


def test_stop_ends_the_step_after_the_current_request(book):
    stop = threading.Event()
    fleet = Fleet(stop_after_first_profile=stop)
    result = _build(book, fleet, stop_event=stop)
    assert result.stopped and result.profiles == 1 and not fleet.of('image')
    assert core.load_references(str(book))['profiles'].keys() == {'Mira'}


def test_no_image_model_still_writes_the_profiles(book):
    fleet = Fleet()
    result = _build(book, fleet, config={'model': 'deepseek-chat'})
    assert result.profiles == 3 and result.images == 0 and 'no image-capable model' in result.no_image_model
    assert not fleet.of('image')


def test_every_word_of_the_character_requests_is_a_template_a_placeholder_text_or_the_book(book):
    config = dict(CONFIG,
                  interactive_images_profile_prompt='zqprofile {character_name} | {glossary_entry} | {gender} | {passages}',
                  interactive_images_reference_prompt='zqart {art_style} | {character_name} | {glossary_entry} | {character_profile}',
                  interactive_images_art_style='zqstyle', interactive_images_reference_max_characters=1)
    config[core.PLACEHOLDER_TEXTS_KEY] = {'gender_line': 'zqgender {gender}', 'gender_female': 'zqf',
                                          'glossary_entry_line': 'zqentry {name} {description}'}
    fleet = Fleet()
    _build(book, fleet, config=config)
    profile = fleet.text(fleet.of('text', runner.PROFILE_CONTEXT)[0])
    assert profile == 'zqprofile Mira | zqentry Mira a young mage | zqgender zqf | Mira walked to the lantern gate.'
    assert len(fleet.of('text')) == 1 and len(fleet.of('image')) == 1                 # the cap: one character
    art = fleet.text(fleet.of('image')[0])
    assert art == f'zqart zqstyle | Mira | zqentry Mira a young mage | {PROFILE_REPLY}'


def test_a_run_makes_the_missing_characters_first_and_its_pictures_use_the_references_the_entry_and_the_profile(book):
    fleet = Fleet()
    config = dict(CONFIG, interactive_images_reference_max_characters=2)         # Mira and Tomas
    result = runner.run_interactive_images(config, str(book), client_factory=fleet.factory, log=lambda *_a: None)
    assert result.completed == 1
    contexts = [r['context'] for r in fleet.sent]
    # the character step (2 profiles, 2 pictures) comes before the planner, and the chapter picture is last
    assert contexts[:4].count(runner.PROFILE_CONTEXT) == 2 and contexts.index(runner.PLAN_CONTEXT) == 4
    assert contexts[-1] == runner.IMAGE_CONTEXT and len(fleet.of('image')) == 3
    chapter_request = fleet.of('image')[-1]
    text = fleet.text(chapter_request)
    assert text == ("Art style: Anime illustration\nA lantern gate at dusk\nSimple, natural poses: standing or sitting, legs straight, hands relaxed with five fingers each and little detail, or out of frame. No hand-holding.\n"
                    "Characters: Mira (female), Tomas\nMira: a young mage\nTomas\n"
                    f"Mira: {PROFILE_REPLY}\nTomas: {PROFILE_REPLY}\nImage 1: Mira\nImage 2: Tomas")
    parts = chapter_request['messages'][-1]['content']
    assert [part['type'] for part in parts] == ['text', 'image_url', 'image_url']          # both references are attached
    # the next run finds everything made: no character request
    fleet.sent.clear()
    runner.run_interactive_images(config, str(book), ['response_001_ch1.html'], client_factory=fleet.factory, log=lambda *_a: None)
    assert not fleet.of('text', runner.PROFILE_CONTEXT)


def test_the_run_leaves_the_characters_alone_when_auto_is_off_or_the_book_is_styles_only(book):
    for extra in ({'interactive_images_reference_auto': False, 'interactive_images_auto_expand': False}, {'interactive_images_per_chapter': '0'}):
        fleet = Fleet()
        runner.run_interactive_images(dict(CONFIG, **extra), str(book), client_factory=fleet.factory, log=lambda *_a: None)
        assert not fleet.of('text', runner.PROFILE_CONTEXT) and not core.load_references(str(book))['profiles']
        ipc.reload_progress(ipc.open_progress(str(book)))


def test_a_stop_during_the_character_step_stops_the_run_without_planning(book):
    stop = threading.Event()
    fleet = Fleet(stop_after_first_profile=stop)
    result = runner.run_interactive_images(CONFIG, str(book), client_factory=fleet.factory, log=lambda *_a: None,
                                           stop_event=stop)
    assert result.stopped and not fleet.of('text', runner.PLAN_CONTEXT) and not fleet.of('image')


# ---------------------------------------------------------------------------------------------
# JSON profiles: unspecified appearance, the text the image prompts get, no picture for no looks
# ---------------------------------------------------------------------------------------------

LOOKS_REPLY = ('```json\n{"appearance": {"age": "young adult", "hair": "black, tied up neatly", "eyes": "unspecified", '
               '"face": "pale", "build": "Unspecified.", "clothing": ["gray hoodie", "short shorts"], '
               '"accessories": "a mask on top of her head", "other": ""}, "comment": "A sorcerer of the Seoul Branch"}\n```')
NO_LOOKS_REPLY = ('{"appearance": {"age": "adult", "hair": "unspecified", "eyes": "unspecified", "face": "unspecified", '
                  '"build": "unspecified", "clothing": "unspecified", "accessories": "unspecified", '
                  '"other": "unspecified"}, "comment": "An impostor of Dr. Geum."}')


def test_a_json_profile_is_stored_indented_and_sent_to_the_image_prompts_without_unspecified_details():
    stored = core.normalize_profile_reply(LOOKS_REPLY)
    assert stored.startswith('{\n  "appearance": {\n    "age": "young adult",') and '```' not in stored
    assert core.profile_prompt_text(stored) == (
        "Age: young adult; Hair: black, tied up neatly; Face: pale; Clothing: gray hoodie, short shorts; "
        "Accessories: a mask on top of her head")   # the comment is not sent
    assert not core.appearance_unspecified(stored)
    # a prose profile (an old one, an edited one, a custom prompt's) is used as it is and never counts as no looks
    assert core.normalize_profile_reply('  A tall mage.  ') == 'A tall mage.'
    assert core.profile_prompt_text('A tall mage.') == 'A tall mage.'
    assert not core.appearance_unspecified('Their hair and eyes are unspecified.')
    assert core.parse_profile_json('{"appearance": [1]}') is None and core.parse_profile_json('{broken') is None


def test_a_profile_with_only_an_age_gives_no_appearance():
    assert core.appearance_unspecified(NO_LOOKS_REPLY)
    assert core.profile_prompt_text(NO_LOOKS_REPLY) == 'Age: adult'
    assert core.profile_state_text({'text': NO_LOOKS_REPLY, 'source': 'auto'}) == \
        'profile: written from the chapters · no appearance given'
    assert core.profile_state_text({'text': LOOKS_REPLY, 'source': 'edited'}) == 'profile: edited by you'
    assert core.profile_state_text(None) == 'no profile'


def test_generate_all_missing_draws_no_picture_of_a_character_with_no_appearance(book):
    fleet, events = Fleet(profile_replies={'Tomas': NO_LOOKS_REPLY, 'Mira': LOOKS_REPLY}), []
    logs = []
    # (one reference sheet per character: Mira's mask would give her a second one)
    result = _build(book, fleet, dict(CONFIG, interactive_images_reference_sheets=1),
                    on_progress=lambda name, status: events.append((name, status)), log_to=logs)
    assert (result.profiles, result.images, result.skipped, result.failed) == (3, 2, 1, 0)
    refs = core.load_references(str(book))
    assert 'Tomas' not in refs['characters'] and len(refs['characters']['Mira']) == 1
    assert core.appearance_unspecified(refs['profiles']['Tomas']['text'])
    assert any('no reference image of Tomas' in line for line in logs)
    art = {fleet.text(r).split('Character reference sheet of ')[1].split(':')[0]: fleet.text(r) for r in fleet.of('image')}
    assert set(art) == {'Mira', 'Hana'}
    assert 'Appearance: Age: young adult; Hair: black, tied up neatly;' in art['Mira'] and 'unspecified' not in art['Mira']
    # the next Generate all missing asks for nothing: Tomas keeps his profile and still gets no picture
    fleet.sent.clear()
    one_sheet = dict(CONFIG, interactive_images_reference_sheets=1)
    again = _build(book, fleet, one_sheet)
    assert fleet.sent == [] and (again.images, again.skipped) == (0, 3)
    # the card's own art button names him: it draws one anyway
    named = _build(book, fleet, one_sheet, names=['Tomas'], steps=('art',))
    assert named.images == 1 and len(core.load_references(str(book))['characters']['Tomas']) == 1


def test_titles_are_not_name_parts_and_a_name_part_matches_its_capitals():
    entries = [{'type': 'character', 'translated_name': 'Section Chief Kang Do-yun'},
               {'type': 'character', 'translated_name': 'Fake Dr. Geum'}]
    assert core.character_spellings(entries, 'Section Chief Kang Do-yun') == ['Section Chief Kang Do-yun', 'Kang']
    assert core.character_spellings(entries, 'Fake Dr. Geum') == ['Fake Dr. Geum', 'Geum']
    pattern = core.character_pattern(entries, 'Section Chief Kang Do-yun')
    assert pattern.search('Kang nodded.') and pattern.search('SECTION CHIEF KANG DO-YUN')
    assert not pattern.search('a cesarean section') and not pattern.search('the kang stove')


def test_passages_are_the_first_mention_then_the_ones_that_describe_looks():
    chapter = ('<html><body><p>Mira arrived.</p><p>Mira sat down.</p><p>Mira laughed.</p>'
               '<p>Mira turned. </p><p>Her silver hair was tied up; she wore a grey cloak.</p>'
               '<p>Mira, tall and pale, waved.</p><p>Tomas wore a hat.</p></body></html>')
    found = core.find_passages(iter([chapter]), {'Mira': ['Mira'], 'Tomas': ['Tomas']}, 3)
    # the first mention, then the two that describe her (the next paragraph comes along), in reading order
    assert found['Mira'] == ['Mira arrived.',
                             'Mira turned. Her silver hair was tied up; she wore a grey cloak.',
                             'Mira, tall and pale, waved.']
    # a book with no appearance words (another language) gets the first mentions, as before
    plain = core.find_passages(iter(['<p>Mira a.</p><p>Mira b.</p><p>Mira c.</p>']), {'Mira': ['Mira']}, 2)
    assert plain['Mira'] == ['Mira a.', 'Mira b.']


def test_with_the_setting_off_a_character_with_no_appearance_still_gets_a_picture(book):
    fleet = Fleet(profile_replies={'Tomas': NO_LOOKS_REPLY})
    config = dict(CONFIG, interactive_images_skip_unspecified_art=False)
    result = _build(book, fleet, config)
    assert (result.images, result.skipped) == (3, 0)
    assert core.settings_from_config({}).skip_unspecified_art is True
    assert core.settings_from_config({'interactive_images_skip_unspecified_art': 'false'}).skip_unspecified_art is False


# ---------------------------------------------------------------------------------------------
# Names a glossary description gives, the first-person narrator, the usual and other outfits
# ---------------------------------------------------------------------------------------------

def test_a_name_written_in_the_glossary_description_is_a_spelling():
    desc = ("The Chief Researcher of the Director's Office and later Director of Facility 82 (also addressed as "
            "Director Geum), whose body transformed")
    assert core.description_aliases(desc) == ['Director Geum']
    assert core.description_aliases('A cat nicknamed Popo or Fluffy, who sleeps all day.') == ['Popo', 'Fluffy']
    assert core.description_aliases('Also known as Dr. Lee. She runs the lab.') == ['Dr. Lee']
    # lower-case words and long phrases are not names
    assert core.description_aliases('also called the boss by everyone') == []
    assert core.description_aliases('known as a very long name that goes on forever') == []
    entries = [{'type': 'character', 'translated_name': 'Dr. Geum', 'description': desc},
               {'type': 'character', 'translated_name': 'Geum Ba-ri'}]
    assert core.character_spellings(entries, 'Dr. Geum') == ['Dr. Geum', 'Director Geum']
    assert core.character_pattern(entries, 'Dr. Geum').search('it looked similar to Director Geum.')


def test_the_narrators_first_person_looks_are_its_passages():
    chapter = ('<html><body><p>Dr. Geum signed the form.</p><p>I nodded and walked away.</p>'
               '<p>I shrugged my shoulders and my eyes widened.</p>'
               '<p>I threw on my lab coat and got up from my seat.</p>'
               '<p>"My hair is a mess," Kang said.</p>'
               '<p>I checked my face in the mirror. A pretty brown-haired girl stared back.</p>'
               '<p>Kang wore a gray suit.</p></body></html>')
    spellings = {'Dr. Geum': ['Dr. Geum'], 'Kang': ['Kang']}
    found = core.find_passages(iter([chapter]), spellings, 5, narrator='dr. geum')
    assert found['Dr. Geum'] == ['Dr. Geum signed the form.', 'I threw on my lab coat and got up from my seat.',
                                 'I checked my face in the mirror. A pretty brown-haired girl stared back.']
    # a gesture ("I shrugged my shoulders") says nothing about looks
    assert not core.narrator_looks('I shrugged my shoulders and my eyes widened.')
    assert not core.narrator_looks('The geologist who had come to my office was wearing work clothes.')
    assert found['Kang'] == ['"My hair is a mess," Kang said.', 'Kang wore a gray suit.']
    # without a narrator only the named paragraph is hers
    assert core.find_passages(iter([chapter]), spellings, 5)['Dr. Geum'] == ['Dr. Geum signed the form.']
    # quoted speech is not narration
    assert not core.narrator_looks('"I wore my best coat," she said.')
    assert core.narrator_looks('I pulled my lab coat tighter around myself.')


def test_the_narrator_is_kept_in_references_and_only_one_at_a_time(tmp_path):
    refs = core.empty_references()
    core.set_narrator(refs, '  Mira ')
    core.set_narrator(refs, 'Tomas')
    assert core.narrator_name(refs) == 'Tomas' and core.is_narrator(refs, 'tomas') and not core.is_narrator(refs, 'Mira')
    core.save_references(str(tmp_path), refs)
    assert core.narrator_name(core.load_references(str(tmp_path))) == 'Tomas'
    core.set_narrator(refs, None)
    assert core.narrator_name(refs) is None and core.NARRATOR_KEY not in refs


def test_the_narrators_profile_request_says_who_i_is_and_reads_the_first_person_passages(book):
    (book / 'response_001_ch1.html').write_text(
        '<html><body><p>Mira opened the door.</p><p>I adjusted my silver cloak.</p>'
        '<p>Tomas waited outside.</p></body></html>', encoding='utf-8')
    refs = core.load_references(str(book))
    core.set_narrator(refs, 'Mira')
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet, steps=('profile',))
    asked = {fleet.text(r).split(' looks')[0][len('Describe how '):]: fleet.text(r)
             for r in fleet.of('text', runner.PROFILE_CONTEXT)}
    assert 'Mira tells the story: "I" and "my" in the passages are Mira.\n' in asked['Mira']
    assert 'I adjusted my silver cloak.' in asked['Mira']
    assert 'tells the story' not in asked['Tomas'] and 'silver cloak' not in asked['Tomas']


def test_only_the_usual_outfit_is_drawn_and_the_first_json_prompt_is_upgraded():
    profile = ('{"appearance": {"age": "20s", "hair": "brown", "usual_outfit": "white lab coat", '
               '"other_outfits": "a suit at meetings; MOPP gear in the field"}, "comment": ""}')
    assert core.profile_prompt_text(profile) == 'Age: 20s; Hair: brown; Usual outfit: white lab coat'
    assert core.appearance_unspecified('{"appearance": {"age": "20s", "other_outfits": "a suit"}, "comment": ""}')
    new = prompt_defaults.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert core.settings_from_config(
        {'interactive_images_profile_prompt': core.JSON_V1_DEFAULT_PROFILE_PROMPT}).profile_prompt == new
    # the default before the outfit reference sheets, then its JSON and rules lines upgraded
    pre_sheets = core.JSON_V1_DEFAULT_PROFILE_PROMPT.replace('{gender}\n', '{gender}\n{narrator}\n').replace(
        '"clothing": ""', '"usual_outfit": "", "other_outfits": ""').replace(
        'give. "other"', 'give. "usual_outfit" is what they wear most often; "other_outfits" lists the others and '
        'when they wear them. A full-face mask or helmet goes in "other_outfits" unless they always wear it. "other"')
    assert pre_sheets != new and core.upgrade_profile_outfit_lines(pre_sheets) == new
    assert core.settings_from_config(
        {'interactive_images_profile_prompt': core.OUTFITS_DEFAULT_PROFILE_PROMPT}).profile_prompt == new
    edited = core.JSON_V1_DEFAULT_PROFILE_PROMPT + '\nBe brief.'
    assert core.settings_from_config({'interactive_images_profile_prompt': edited}).profile_prompt == edited


def test_the_old_default_art_style_becomes_the_new_one_but_an_edited_one_stays():
    # "clean line art, cel shading" contradicted an attached art-style picture
    old = core.OLD_DEFAULT_ART_STYLE
    assert core.settings_from_config({'interactive_images_art_style': old}).art_style == 'Anime illustration'
    assert core.settings_from_config({'interactive_images_art_style': old + ', soft'}).art_style == old + ', soft'
    assert core.upgrade_old_art_style('Watercolor') == 'Watercolor'
