"""Interactive Images: character priority, the profile box that saves itself, and outfit reference sheets.

Priority (0-5 per character, references.json): the planner's character list and Auto's cut follow it, and
``{priority_characters}`` names the characters above 0 (its line is removed when none is). Each character gets one
reference sheet per outfit / accessory variant (:func:`core.sheet_plan`): the first from the art-style reference,
the others from the sheet they vary, in parallel when batch mode is on; chapter pictures attach up to "Sheets sent
per character" of them. The saved prompts get the new lines once (the one-time migration).
"""
import base64
import json
import os
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults as pd  # noqa: E402
from test_interactive_images_characters import CONFIG, PLAN, Fleet, _png, book  # noqa: E402,F401


# ---------------------------------------------------------------------------------------------
# The owner-approved texts
# ---------------------------------------------------------------------------------------------

def test_the_owner_approved_texts():
    assert core.placeholder_default('priority_characters') == (
        'Show these characters in more of the pictures, most important first: {names}.')
    assert len(core.placeholder_default('priority_characters')) == 77
    assert core.PLACEHOLDER_TEXT_TOKENS['priority_characters'] == ('names',)
    assert core.placeholder_default('sheet_outfit_bare') == (
        '{outfit}, with only the accessories this character wears in the attached pictures: '
        'no other mask, goggles, glasses, headband, hat or jewellery.')
    assert len(core.placeholder_default('sheet_outfit_bare')) == 143   # owner-approved 2026-12-21 (was 153)
    assert core.placeholder_default('sheet_outfit_with') == '{outfit}, wearing {accessories}.'
    assert core.PLACEHOLDER_TEXT_TOKENS['sheet_outfit_with'] == ('outfit', 'accessories')
    assert '{character_names}\n{priority_characters}\nStyle classes' in pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    assert 'Appearance: {character_profile}\nThis sheet: {sheet_outfit}\n{reference_list}' in \
        pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    assert pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT == (
        "Art style: the attached first reference sheet of {character_name}\n"
        "Another reference sheet of {character_name}: the same character as the attached sheet, with the same face, "
        "hair, eyes, build and proportions, drawn the same way: full body from the front, side and back, plus a "
        "close-up of the face, neutral pose, plain light background, no text.\n"
        "Arms relaxed at the sides, legs straight, simple hands with five fingers each.\n"
        "Change only what this sheet wears, even where the attached sheet wears something else: {sheet_outfit}\n"
        "{reference_list}")
    # owner-approved 2026-12-21 (was 490); a saved copy of the 490 text (CRLF too) gets it, an edited one stays
    assert len(pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT) == 542
    old = core.PRIOR_REFERENCE_VARIANT_PROMPT
    assert len(old) == 490 and pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT == old.replace(
        "wears: {sheet_outfit}", "wears, even where the attached sheet wears something else: {sheet_outfit}")
    assert core.upgrade_old_reference_variant_prompt(old.replace("\n", "\r\n")) == \
        pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
    assert core.upgrade_old_reference_variant_prompt(old + "\nMine.") == old + "\nMine."
    assert core.settings_from_config({"interactive_images_reference_variant_prompt": old}).reference_variant_prompt \
        == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
    lines = pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT.split('\n')
    assert ('{"appearance": {"age": "", "hair": "", "eyes": "", "face": "", "build": "", "other": ""}, "outfits": '
            '[{"name": "", "clothes": "", "shoes": "", "accessories": [""], "when": ""}], "accessories": [{"item": "", '
            '"worn_on": "", "when": ""}], "comment": ""}') in lines
    assert any(line.startswith('Keep to what the passages and the glossary say. Write "unspecified"')
               and line.endswith('"comment" is anything else about the character.') for line in lines)
    # the new settings, the new prompt field
    settings = core.settings_from_config({})
    assert (settings.reference_sheets, settings.reference_sheets_sent) == (4, 2)
    assert core.coerce_setting('interactive_images_reference_sheets', 40) == 12
    assert core.coerce_setting('interactive_images_reference_sheets_sent', 0) == 1
    assert core.coerce_setting('interactive_images_reference_sheets', 'x') == 4
    assert settings.reference_variant_prompt == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
    assert 'reference_variant' in core.InteractiveImagesProfiles.FIELDS
    assert core.profile_texts_for_run({})['reference_variant'] == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
    assert core.PROMPT_FIELD_PLACEHOLDERS['reference_variant'] == core.REFERENCE_VARIANT_PLACEHOLDERS
    assert 'sheet_outfit' in core.REFERENCE_PLACEHOLDERS and 'priority_characters' in core.PLANNER_PLACEHOLDERS


# ---------------------------------------------------------------------------------------------
# (1) Priority
# ---------------------------------------------------------------------------------------------

def test_priority_is_stored_per_book_and_orders_the_names(tmp_path):
    refs = core.empty_references()
    assert core.by_priority(['Mira', 'Tomas', 'Hana'], refs) == ['Mira', 'Tomas', 'Hana']
    core.set_character_priority(refs, 'Tomas', 3)
    core.set_character_priority(refs, 'hana', 3)          # one level keeps the glossary order
    core.set_character_priority(refs, 'Mira', 9)          # clamped to 5
    core.set_character_priority(refs, 'Mira', 0)          # 0 removes it
    assert refs[core.PRIORITY_KEY] == {'Tomas': 3, 'hana': 3}
    assert core.by_priority(['Mira', 'Tomas', 'Hana'], refs) == ['Tomas', 'Hana', 'Mira']
    core.set_character_priority(refs, 'Hana', 5)
    assert core.by_priority(['Mira', 'Tomas', 'Hana'], refs) == ['Hana', 'Tomas', 'Mira']
    assert core.priority_names(['Mira', 'Tomas', 'Hana'], refs) == ['Hana', 'Tomas']
    core.save_references(str(tmp_path), refs)
    loaded = core.load_references(str(tmp_path))
    assert loaded[core.PRIORITY_KEY] == {'Tomas': 3, 'Hana': 5} and core.character_priority(loaded, 'hana') == 5
    # a bad stored value is dropped; removing the character removes its priority
    path = Path(core.references_path(str(tmp_path)))
    data = json.loads(path.read_text(encoding='utf-8'))
    data[core.PRIORITY_KEY]['Bad'] = 'high'
    path.write_text(json.dumps(data), encoding='utf-8')
    loaded = core.load_references(str(tmp_path))
    assert 'Bad' not in loaded[core.PRIORITY_KEY]
    core.clear_reference_character(str(tmp_path), loaded, 'Tomas')
    assert core.character_priority(loaded, 'Tomas') == 0


def test_priority_characters_expands_or_removes_its_line():
    settings = core.settings_from_config({})
    refs = core.empty_references()
    blocks = [core.Block(1, 'p', 'Hello there.', 0, 0, 0, 0)]
    names = ['Mira', 'Tomas', 'Hana']
    assert core.priority_characters_text(settings, names, refs) == ''
    (plain, _c, _s), = runner.build_planner_prompts(settings, blocks, 'Ch', names, [])
    assert '{priority_characters}' not in plain and 'more of the pictures' not in plain
    # without priorities the request is exactly the one sent before the line existed
    before = pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT.replace('{priority_characters}\n', '')
    assert plain == core.fill_placeholders(before, {
        'images_per_chapter': 1, 'character_names': '\n'.join(names), 'image_subjects': '', 'css_classes': '',
        'chapter_title': 'Ch', 'paragraphs': '[1] Hello there.'}, core.LINE_DROP_PLACEHOLDERS)
    core.set_character_priority(refs, 'Hana', 2)
    core.set_character_priority(refs, 'Tomas', 4)
    text = core.priority_characters_text(settings, names, refs)
    assert text == 'Show these characters in more of the pictures, most important first: Tomas, Hana.'
    (prompt, _c, _s), = runner.build_planner_prompts(settings, blocks, 'Ch', names, [], priority=text)
    assert 'Mira\nTomas\nHana\n' + text + '\nStyle classes' in prompt
    # an emptied placeholder text removes the line too
    empty = core.settings_from_config({core.PLACEHOLDER_TEXTS_KEY: {'priority_characters': ''}})
    assert core.priority_characters_text(empty, names, refs) == ''


def test_a_run_lists_priority_first_names_them_and_auto_keeps_them_when_it_cuts(book):
    refs = core.load_references(str(book))
    core.set_character_priority(refs, 'Tomas', 2)
    core.save_references(str(book), refs)
    fleet, logs = Fleet(), []
    config = dict(CONFIG, interactive_images_reference_auto=False, interactive_images_auto_expand=False, interactive_images_per_chapter='auto',
                  interactive_images_auto_limit='1')
    runner.run_interactive_images(config, str(book), client_factory=fleet.factory, log=logs.append)
    (plan_request,) = fleet.of('text', runner.PLAN_CONTEXT)
    prompt = fleet.text(plan_request)
    # Tomas first (priority), then the glossary order; the gender text stays as before
    assert 'Characters in this book:\nTomas\nMira (female)\nHana\n' in prompt
    assert ('\nShow these characters in more of the pictures, most important first: Tomas.\n' in prompt)
    # the chapter mentions Mira and Tomas; Auto's limit 1 keeps Tomas
    assert any(line.endswith('auto: 1 image(s) (Tomas)') for line in logs), logs


# ---------------------------------------------------------------------------------------------
# (3) The sheet plan
# ---------------------------------------------------------------------------------------------

OUTFITS_PROFILE = json.dumps({
    "appearance": {"age": "17", "hair": "silver", "eyes": "green", "face": "unspecified", "build": "slim",
                   "other": ""},
    "outfits": [
        {"name": "school uniform", "clothes": "navy blazer, pleated skirt", "shoes": "loafers",
         "accessories": ["red headband", "gold earrings", "silver earrings"], "when": "at school"},
        {"name": "battle gear", "clothes": "black bodysuit", "shoes": "combat boots", "accessories": ["gas mask"],
         "when": "in a fight"},
        {"name": "gym day", "clothes": "navy blazer, pleated skirt", "shoes": "white sneakers", "accessories": [],
         "when": "PE"},
    ],
    "accessories": [{"item": "red headband", "worn_on": "head", "when": ""},
                    {"item": "gold earrings", "worn_on": "ears", "when": ""},
                    {"item": "silver earrings", "worn_on": "ears", "when": "at parties"},
                    {"item": "gas mask", "worn_on": "face", "when": "in a fight"}],
    "comment": "unspecified"}, indent=2)

UNIFORM = 'navy blazer, pleated skirt, loafers'
#: what the sheet_outfit_bare text adds after an outfit (the owner-approved default of 2026-12-21)
BARE = (', with only the accessories this character wears in the attached pictures: no other mask, goggles, '
        'glasses, headband, hat or jewellery.')


def _plan_rows(sheets):
    labels = {sheet['id']: sheet['label'] for sheet in sheets}
    return [(sheet['label'], sheet['outfit_text'], sheet['accessories'], labels.get(sheet['parent']))
            for sheet in sheets]


def test_one_outfit_without_accessories_is_one_sheet():
    profile = json.dumps({"appearance": {"hair": "brown"}, "outfits": [
        {"name": "", "clothes": "white lab coat", "shoes": "unspecified", "accessories": [""], "when": ""}],
        "accessories": [{"item": "", "worn_on": "", "when": ""}], "comment": ""})
    (sheet,) = core.sheet_plan(profile, 12)
    assert (sheet['outfit_text'], sheet['accessories'], sheet['parent']) == ('white lab coat', [], None)
    settings = core.settings_from_config({})
    assert core.sheet_outfit_text(settings, sheet) == 'white lab coat' + BARE
    # a prose profile: one sheet with no outfit, and its "This sheet" line is removed (the request sent before)
    (prose,) = core.sheet_plan('A tall mage with silver hair.')
    assert core.sheet_outfit_text(settings, prose) == ''
    request = core.reference_request_text(settings, 'Mira', 'Mira', 'A tall mage with silver hair.')
    assert 'This sheet' not in request and request.endswith('Appearance: A tall mage with silver hair.')


def test_the_sheet_plan_of_outfits_shoes_and_clashing_accessories():
    sheets = core.sheet_plan(OUTFITS_PROFILE, 12)
    assert _plan_rows(sheets) == [
        # 1. the usual outfit, no accessories: from the art-style reference
        ('school uniform', UNIFORM, [], None),
        # 2. the usual outfit with its accessories that do not clash (gold and silver earrings are both on the ears)
        ('school uniform + red headband, gold earrings', UNIFORM, ['red headband', 'gold earrings'], 'school uniform'),
        # 3. the other outfit, no accessories
        ('battle gear', 'black bodysuit, combat boots', [], 'school uniform'),
        # 4. the outfit that differs only in its shoes: from that outfit's sheet
        ('gym day', 'navy blazer, pleated skirt, white sneakers', [], 'school uniform'),
        # 5. the other choice of the clashing earrings, then the other outfit with its accessories
        ('school uniform + red headband, silver earrings', UNIFORM, ['red headband', 'silver earrings'],
         'school uniform'),
        ('battle gear + gas mask', 'black bodysuit, combat boots', ['gas mask'], 'battle gear'),
    ]
    assert len({sheet['id'] for sheet in sheets}) == 6
    # the setting cuts the list (the parents come first) and the default is 4
    assert [s['label'] for s in core.sheet_plan(OUTFITS_PROFILE, 4)] == [r[0] for r in _plan_rows(sheets)[:4]]
    assert len(core.sheet_plan(OUTFITS_PROFILE, 1)) == 1
    settings = core.settings_from_config({})
    assert core.sheet_outfit_text(settings, sheets[1]) == (
        'navy blazer, pleated skirt, loafers, wearing red headband and gold earrings.')
    assert core.sheet_outfit_text(settings, sheets[5]) == 'black bodysuit, combat boots, wearing gas mask.'
    # the image prompts get the appearance and the usual outfit; a sheet's request leaves the outfits to its line
    assert core.profile_prompt_text(OUTFITS_PROFILE) == (
        'Age: 17; Hair: silver; Eyes: green; Build: slim; Outfits: navy blazer, pleated skirt, loafers; '
        'Accessories: red headband, gold earrings, silver earrings')
    assert core.profile_prompt_text(OUTFITS_PROFILE, outfits=False) == 'Age: 17; Hair: silver; Eyes: green; Build: slim'
    first = core.reference_request_text(settings, 'Mira', 'Mira: a young mage', OUTFITS_PROFILE, (), sheets[0])
    assert first.startswith('Art style: Anime illustration\nCharacter reference sheet of Mira')
    assert first.endswith('Appearance: Age: 17; Hair: silver; Eyes: green; Build: slim\nThis sheet: navy blazer, '
                          'pleated skirt, loafers' + BARE)
    other = core.reference_request_text(settings, 'Mira', 'Mira: a young mage', OUTFITS_PROFILE,
                                        [('Mira (school uniform)', 'x')], sheets[1])
    assert other == (pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
                     .replace('{character_name}', 'Mira')
                     .replace('{sheet_outfit}', 'navy blazer, pleated skirt, loafers, wearing red headband and gold '
                                                'earrings.')
                     .replace('{reference_list}', 'Image 1: Mira (school uniform)'))
    # the outfits shape still says "no appearance" when everything is unspecified
    nothing = json.dumps({"appearance": {"age": "30", "hair": "unspecified"}, "outfits": [
        {"name": "", "clothes": "unspecified", "shoes": "unspecified", "accessories": [""], "when": ""}],
        "accessories": [{"item": "unspecified", "worn_on": "", "when": ""}], "comment": ""})
    assert core.appearance_unspecified(nothing) and not core.appearance_unspecified(OUTFITS_PROFILE)
    assert len(core.sheet_plan(nothing, 12)) == 1


def test_an_old_shape_profile_still_works():
    old = json.dumps({"appearance": {"age": "20s", "hair": "brown", "usual_outfit": "white lab coat",
                                     "other_outfits": "a suit at meetings", "accessories": "round glasses",
                                     "other": ""}, "comment": ""})
    assert core.profile_outfits(old) == {
        'outfits': [{'name': '', 'clothes': 'white lab coat', 'shoes': '', 'accessories': ['round glasses'],
                     'when': ''}],
        'accessories': [{'item': 'round glasses', 'worn_on': '', 'when': ''}]}
    assert _plan_rows(core.sheet_plan(old, 4)) == [
        ('white lab coat', 'white lab coat', [], None),
        ('white lab coat + round glasses', 'white lab coat', ['round glasses'], 'white lab coat')]
    # the chapter pictures read it as before; a sheet's request leaves its outfit keys to {sheet_outfit}
    assert core.profile_prompt_text(old) == ('Age: 20s; Hair: brown; Usual outfit: white lab coat; '
                                             'Accessories: round glasses')
    assert core.profile_prompt_text(old, outfits=False) == 'Age: 20s; Hair: brown'
    assert not core.appearance_unspecified(old)
    assert core.appearance_unspecified('{"appearance": {"age": "20s", "other_outfits": "a suit"}, "comment": ""}')


# ---------------------------------------------------------------------------------------------
# Migrations (once, through the profile store)
# ---------------------------------------------------------------------------------------------

OLD_PLANNER = pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT.replace('{priority_characters}\n', '')
OLD_REFERENCE = pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT.replace('This sheet: {sheet_outfit}\n', '')
OLD_PROFILE = core.OUTFITS_DEFAULT_PROFILE_PROMPT.replace(
    'them. "other"', 'them. A full-face mask or helmet goes in "other_outfits" unless they always wear it. "other"')


def test_the_prompt_migrations_insert_the_new_lines_once():
    assert OLD_PROFILE != pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert core.migrate_planner_prompt(OLD_PLANNER) == pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    assert core.migrate_planner_prompt(pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT) == \
        pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT                                  # idempotent
    assert core.migrate_planner_prompt('Plan it.\nReply with JSON only.\n{paragraphs}') == (
        'Plan it.\n{priority_characters}\nReply with JSON only.\n{paragraphs}')        # no character list: above
    assert core.migrate_planner_prompt('Plan it.') == 'Plan it.\n{priority_characters}'
    assert core.migrate_planner_prompt('A\r\n{character_names}\r\nB') == 'A\r\n{character_names}\r\n{priority_characters}\r\nB'
    assert core.migrate_reference_prompt(OLD_REFERENCE) == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    assert core.migrate_reference_prompt('Draw {character_name}.') == 'Draw {character_name}.\nThis sheet: {sheet_outfit}'
    assert core.migrate_reference_prompt(pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT) == \
        pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    # the profile prompt: the old JSON / rules lines become the new ones, in an edited prompt too
    assert core.upgrade_old_profile_prompt(OLD_PROFILE) == pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    edited = 'Be brief.\n' + OLD_PROFILE
    assert core.upgrade_old_profile_prompt(edited) == 'Be brief.\n' + pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert core.upgrade_old_profile_prompt('My own prompt.') == 'My own prompt.'
    # the runner's settings (a config never opened in a settings window): migrated in memory until marked done
    settings = core.settings_from_config({'interactive_images_planner_prompt': OLD_PLANNER,
                                          'interactive_images_reference_prompt': OLD_REFERENCE,
                                          'interactive_images_profile_prompt': OLD_PROFILE})
    assert settings.planner_prompt == pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    assert settings.reference_prompt == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    assert settings.profile_prompt == pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    done = {core.PROMPT_MIGRATIONS_KEY: [core.SHEETS_PRIORITY_MIGRATION],
            'interactive_images_planner_prompt': OLD_PLANNER}
    assert core.settings_from_config(done).planner_prompt == OLD_PLANNER


def test_the_saved_profiles_are_migrated_once_and_a_removed_line_stays_removed():
    owner = SimpleNamespace(config={
        core.InteractiveImagesProfiles.PROFILES_KEY: {
            'Mine': {'planner': OLD_PLANNER, 'image_system': '', 'image': 'img {scene_prompt}', 'css': 'c',
                     'per_chapter': '1', 'reference': OLD_REFERENCE, 'profile': OLD_PROFILE}},
        core.InteractiveImagesProfiles.DEFAULT_KEY: {'planner': OLD_PLANNER, 'reference': OLD_REFERENCE},
        core.InteractiveImagesProfiles.ACTIVE_KEY: 'Mine'})
    profiles = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    mine = profiles.profile_texts('Mine')
    assert mine['planner'] == pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    assert mine['reference'] == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_PROMPT
    assert mine['profile'] == pd.DEFAULT_INTERACTIVE_IMAGES_PROFILE_PROMPT
    assert mine['reference_variant'] == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
    assert profiles.profile_texts('Default')['planner'] == pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    config = owner.config
    assert config[core.PROMPT_MIGRATIONS_KEY] == [core.SHEETS_PRIORITY_MIGRATION, core.SHEET_ACCESSORIES_MIGRATION,
                                                   core.SHEET_ATTACHED_PICTURES_MIGRATION,
                                                   core.STYLE_REFERENCE_ART_ONLY_MIGRATION,
                                                   core.STYLE_REFERENCE_NO_REUSE_MIGRATION,
                                                   core.EXPAND_STYLE_NO_CENTER_MIGRATION]
    assert config['interactive_images_planner_prompt'] == pd.DEFAULT_INTERACTIVE_IMAGES_PLANNER_PROMPT
    assert config['interactive_images_reference_variant_prompt'] == pd.DEFAULT_INTERACTIVE_IMAGES_REFERENCE_VARIANT_PROMPT
    # the user takes the line out again: the next start leaves it out
    assert profiles.save('Mine', dict(profiles.texts, planner=OLD_PLANNER)) is None
    again = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    assert again.profile_texts('Mine')['planner'] == OLD_PLANNER
    assert core.settings_from_config(owner.config).planner_prompt == OLD_PLANNER


# ---------------------------------------------------------------------------------------------
# The runner: the sheets of a character, the chapter pictures
# ---------------------------------------------------------------------------------------------

class SheetFleet(Fleet):
    """Each image request answers a picture of its own colour (red = 1, 2, 3 ...) and is held a moment, so
    parallel requests overlap; the most in flight at once is counted."""

    def __init__(self, hold=0.0):
        super().__init__()
        self.hold = hold
        self.count = 0
        self.active = 0
        self.most = 0

    def factory(self, kind, model, config, output_dir):
        client = super().factory(kind, model, config, output_dir)
        if kind != 'image':
            return client
        fleet = self
        send = client.send

        def image_send(messages, temperature=None, max_tokens=None, context=None):
            with fleet.lock:
                fleet.count += 1
                colour = fleet.count
                fleet.active += 1
                fleet.most = max(fleet.most, fleet.active)
            try:
                time.sleep(fleet.hold)
                result = send(messages, temperature, max_tokens, context)
                client.tls._last_generated_image_bytes = _png((colour, 0, 0))
                return result
            finally:
                with fleet.lock:
                    fleet.active -= 1

        client.send = image_send
        return client


def _colour_of(part):
    from PIL import Image
    data = base64.b64decode(part['image_url']['url'].split(',', 1)[1])
    return Image.open(BytesIO(data)).convert('RGB').getpixel((0, 0))


def _book_with_outfits(book):
    refs = core.load_references(str(book))
    core.add_reference_image(str(book), refs, None, None, data=_png((7, 7, 7)), ext='.png')   # the art-style image
    core.set_profile(refs, 'Mira', OUTFITS_PROFILE, 'edited')
    core.save_references(str(book), refs)


@pytest.mark.parametrize('parallel', [False, True])
def test_sheet_one_gets_the_style_reference_and_the_others_only_their_parent_sheet(book, parallel):
    _book_with_outfits(book)
    fleet = SheetFleet(hold=0.15)
    batch = runner.BatchSettings(enabled=True, size=4, send_interval='0') if parallel else None
    result = runner.build_character_references(dict(CONFIG), str(book), ['Mira'], steps=('art',),
                                               client_factory=fleet.factory, log=lambda *_a: None, batch=batch)
    assert (result.images, result.failed) == (4, 0)                       # the default: 4 sheets
    requests = fleet.of('image')
    first = requests[0]['messages'][-1]['content']
    assert first[0]['text'].startswith('Art style: Anime illustration\nCharacter reference sheet of Mira')
    assert [_colour_of(part) for part in first[1:]] == [(7, 7, 7)]            # the art-style image, nothing else
    labels = []
    for request in requests[1:]:
        content = request['messages'][-1]['content']
        text = content[0]['text']
        assert text.startswith('Art style: the attached first reference sheet of Mira\nAnother reference sheet')
        assert text.endswith('\nImage 1: Mira (school uniform)')             # all three are drawn from sheet 1
        assert [_colour_of(part) for part in content[1:]] == [(1, 0, 0)]     # sheet 1's picture only
        labels.append(text.split('Change only what this sheet wears, even where the attached sheet wears something else: ')[1].split('\n')[0])
    assert sorted(labels) == sorted([
        'navy blazer, pleated skirt, loafers, wearing red headband and gold earrings.',
        'black bodysuit, combat boots' + BARE,
        'navy blazer, pleated skirt, white sneakers' + BARE])
    # in parallel with batch mode (sheet 1 first, then the three together); one at a time without
    assert fleet.most == (3 if parallel else 1)
    refs = core.load_references(str(book))
    _own, drawn = core.character_images(refs, 'Mira')
    plan = core.sheet_plan(OUTFITS_PROFILE, 4)
    assert [core.sheet_info(refs, rel)['id'] for rel in drawn] == [sheet['id'] for sheet in plan]
    assert [core.sheet_info(refs, rel)['order'] for rel in drawn] == [0, 1, 2, 3]
    # nothing is missing now; with a fifth sheet allowed Add additional art makes the only new request, from sheet 1
    fleet.sent.clear()
    again = runner.build_additional_art(dict(CONFIG, interactive_images_reference_sheets=5), str(book),
                                        ['Mira'], client_factory=fleet.factory, log=lambda *_a: None)
    (fifth,) = fleet.of('image')
    assert again.images == 1 and 'silver earrings' in fleet.text(fifth)
    # Regenerate art redraws every planned sheet and replaces the drawn ones (same ids, new files)
    fleet.sent.clear()
    runner.build_character_references(dict(CONFIG), str(book), ['Mira'], steps=('art',), regenerate=True,
                                      client_factory=fleet.factory, log=lambda *_a: None)
    refs = core.load_references(str(book))
    _own, drawn = core.character_images(refs, 'Mira')
    assert len(fleet.of('image')) == 4 and len(drawn) == 4      # the fifth (no longer planned) went too
    assert [core.sheet_info(refs, rel)['id'] for rel in drawn] == [sheet['id'] for sheet in plan]


def test_a_legacy_drawn_picture_counts_as_the_first_sheet(book):
    refs = core.load_references(str(book))
    core.set_profile(refs, 'Mira', OUTFITS_PROFILE, 'edited')
    core.add_generated_image(str(book), refs, 'Mira', _png((50, 0, 0)), 'png')     # drawn before there were sheets
    core.save_references(str(book), refs)
    fleet = SheetFleet()
    runner.build_additional_art(dict(CONFIG, interactive_images_reference_sheets=2), str(book), ['Mira'],
                                client_factory=fleet.factory, log=lambda *_a: None)
    (request,) = fleet.of('image')                                    # only sheet 2, drawn from the old picture
    assert [_colour_of(part) for part in request['messages'][-1]['content'][1:]] == [(50, 0, 0)]


def test_chapter_pictures_attach_up_to_n_sheets_per_character_in_order(book):
    refs = core.load_references(str(book))
    core.set_profile(refs, 'Mira', OUTFITS_PROFILE, 'edited')
    core.set_profile(refs, 'Tomas', 'A tall man.', 'edited')
    sheets = core.sheet_plan(OUTFITS_PROFILE, 4)
    for order in (2, 0, 3, 1):   # filed out of order: the plan order counts
        rel = core.add_generated_image(str(book), refs, 'Mira', _png((10 + order, 0, 0)), 'png')
        core.record_sheet(refs, rel, sheets[order], order)
    core.add_generated_image(str(book), refs, 'Tomas', _png((99, 0, 0)), 'png')
    core.save_references(str(book), refs)
    config = dict(CONFIG, interactive_images_reference_auto=False, interactive_images_auto_expand=False)
    for sent, colours, lines in (
            (2, [(10, 0, 0), (99, 0, 0), (11, 0, 0)],
             'Image 1: Mira (school uniform)\nImage 2: Tomas\nImage 3: Mira (school uniform + red headband, gold earrings)'),
            (1, [(10, 0, 0), (99, 0, 0)], 'Image 1: Mira (school uniform)\nImage 2: Tomas')):
        fleet = Fleet()
        runner.run_interactive_images(dict(config, interactive_images_reference_sheets_sent=sent), str(book),
                                      ['response_001_ch1.html'], client_factory=fleet.factory, log=lambda *_a: None)
        (picture,) = fleet.of('image')
        content = picture['messages'][-1]['content']
        assert fleet.text(picture).endswith(lines)
        assert [_colour_of(part) for part in content[1:]] == colours
    # the image model's reference limit still wins
    picked = core.select_references(core.load_references(str(book)), ['Mira', 'Tomas'], 2, 4)
    assert [name for name, _rel in picked] == ['Mira (school uniform)', 'Tomas']


# ---------------------------------------------------------------------------------------------
# (2) The card: the profile saves itself, undo, the ⋯ menu, the priority slider (desktop)
# ---------------------------------------------------------------------------------------------

def _app():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qt_cleanup(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent

    import qt_widget_helpers

    monkeypatch.setattr(qt_widget_helpers, 'saved_beep', lambda: None)
    app = _app()
    before = list(app.topLevelWidgets())
    yield
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _editor(book):
    import interactive_images_gui as ixg

    _app()
    owner = SimpleNamespace(config=dict(CONFIG), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    owner._resolve_book_glossary = lambda output_dir, source_path=None: str(Path(output_dir) / 'glossary.csv')
    return ixg.ReferencesEditor(owner, output_dir=str(book))


def _type(box, text):
    from PySide6.QtGui import QTextCursor
    cursor = box.textCursor()
    cursor.movePosition(QTextCursor.End)
    box.setTextCursor(cursor)
    box.insertPlainText(text)


def test_the_profile_box_saves_itself_after_a_pause_and_keeps_its_undo(book, qt_cleanup):
    import interactive_images_gui as ixg

    editor = _editor(book)
    core.set_profile(editor.refs, 'Mira', 'Tall.', 'auto')
    editor.save()
    editor._render()
    mira = editor._cards['Mira']
    mira.set_expanded(True)
    box = mira.profile
    assert mira.autosave_timer.interval() == ixg.PROFILE_AUTOSAVE_MS == 800 and mira.autosave_timer.isSingleShot()
    _type(box, ' Silver hair.')
    assert mira.autosave_timer.isActive() and mira.state.text() == 'profile: unsaved changes'
    assert core.load_references(str(book))['profiles']['Mira']['text'] == 'Tall.'    # not yet: the pause comes first
    editor._render()                                                  # a refresh while typing keeps the box
    assert box.toPlainText() == 'Tall. Silver hair.' and box.document().isUndoAvailable()
    _type(box, ' Green coat.')                                        # more typing restarts the wait
    assert mira.autosave_timer.remainingTime() > 700
    mira.autosave_timer.timeout.emit()                                # the pause
    assert not mira.autosave_timer.isActive()
    stored = core.load_references(str(book))['profiles']['Mira']
    assert stored['text'] == 'Tall. Silver hair. Green coat.' and stored['source'] == 'edited'
    assert mira.state.text() == 'profile: edited by you' and 'Mira' not in editor._drafts
    # the save did not reset the box: Ctrl+Z still undoes the typing, Ctrl+Y redoes it
    assert box.document().isUndoAvailable()
    box.undo()
    assert box.toPlainText() == 'Tall.' and mira.autosave_timer.isActive()        # Qt merges adjacent typing
    box.redo()
    assert box.toPlainText() == 'Tall. Silver hair. Green coat.' and 'Mira' not in editor._drafts
    assert not mira.autosave_timer.isActive()                        # back to the saved text: nothing to save
    # folding the card saves what is pending at once; so does closing (hiding) the window
    _type(box, ' Boots.')
    mira.set_expanded(False)
    assert core.load_references(str(book))['profiles']['Mira']['text'].endswith('Boots.')
    mira.set_expanded(True)
    editor.show()
    _type(box, ' Hat.')
    editor.hide()
    assert core.load_references(str(book))['profiles']['Mira']['text'].endswith('Boots. Hat.')
    # a profile written elsewhere (a generation) replaces the box when nothing is being typed
    core.set_profile(editor.refs, 'Mira', 'Short.', 'auto')
    editor._render()
    assert box.toPlainText() == 'Short.'


def test_delete_is_one_button_and_the_priority_slider_saves(book, qt_cleanup, monkeypatch):
    import interactive_images_gui as ixg

    editor = _editor(book)
    mira = editor._cards['Mira']
    assert mira.priority_slider.minimum() == 0 and mira.priority_slider.maximum() == 5
    assert mira.priority_slider.value() == 0
    mira.priority_slider.setValue(4)
    assert core.character_priority(core.load_references(str(book)), 'Mira') == 4
    assert mira.priority_value.text() == '4'
    editor._render()
    assert editor._cards['Mira'].priority_slider.value() == 4
    mira.set_expanded(True)
    assert mira.delete_btn.text() == '🗑 Delete' and mira.delete_btn.menu() is None
    core.set_profile(editor.refs, 'Mira', 'Tall.', 'auto')
    editor.save()
    _type(mira.profile, ' typing')                                    # pending: removed with the rest
    asked = []
    monkeypatch.setattr(ixg, '_ask', lambda parent, title, text: asked.append(text) or True)
    mira.delete_btn.click()
    refs = core.load_references(str(book))
    assert asked and 'Mira' not in refs['profiles'] and core.character_priority(refs, 'Mira') == 0
    assert not mira.autosave_timer.isActive()
