"""Interactive Images: the character pictures' tools (owner requests 2026-12-18).

Rename a picture, reorder a card's pictures (the order Sheets sent per character uses), delete one sheet, regenerate
one sheet (from its parent, or from another sheet chosen as its new parent without ever making a cycle), the per
character art versions (the replaced files kept under references/history/, every version), the gallery's Reference
sheets, and the one-time migration of the sheet_outfit_bare placeholder text.
"""
import os
import sys
from io import BytesIO
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
from test_interactive_images_characters import CONFIG, _png, book  # noqa: E402,F401
from test_interactive_images_priority_outfits import OUTFITS_PROFILE, SheetFleet, _colour_of  # noqa: E402

QUIET = {'log': lambda *_a: None}
NOW = '2026-12-18T21:15:00'


def _file_colour(book, rel):
    from PIL import Image
    data = (Path(core.interactive_dir(str(book))) / rel).read_bytes()
    return Image.open(BytesIO(data)).convert('RGB').getpixel((0, 0))


def _drawn_book(book, own=False):
    """Mira with the outfits profile and her 4 planned sheets drawn (one picture each), optionally an own image."""
    refs = core.load_references(str(book))
    core.set_profile(refs, 'Mira', OUTFITS_PROFILE, 'edited')
    plan = core.sheet_plan(OUTFITS_PROFILE, 4)
    rels = []
    for index, sheet in enumerate(plan):
        rel = core.add_generated_image(str(book), refs, 'Mira', _png((10 * (index + 1), 0, 0)), 'png')
        core.record_sheet(refs, rel, sheet, index)
        rels.append(rel)
    if own:
        rels.insert(0, core.add_reference_image(str(book), refs, None, 'Mira', data=_png((0, 0, 99)), ext='.png'))
    core.save_references(str(book), refs)
    return refs, plan, rels


# ---------------------------------------------------------------------------------------------
# Order and names
# ---------------------------------------------------------------------------------------------

def test_the_card_order_is_yours_then_the_sheets_until_you_reorder_and_sheets_sent_takes_the_first(book):
    refs, plan, rels = _drawn_book(book, own=True)
    own, sheets = rels[0], rels[1:]
    assert [rel for rel, _drawn in core.character_pictures(refs, 'Mira')] == rels
    assert core.character_images(refs, 'Mira') == ([own], sheets)
    # Move right / left, then a dragged order
    assert not core.can_move_picture(refs, 'Mira', own, -1) and core.can_move_picture(refs, 'Mira', own, 1)
    assert core.move_picture(refs, 'Mira', sheets[2], -1)
    assert core.character_images(refs, 'Mira')[1] == [sheets[0], sheets[2], sheets[1], sheets[3]]
    assert core.set_picture_order(refs, 'mira', [sheets[3], own])          # the rest keep their order after them
    order = [rel for rel, _drawn in core.character_pictures(refs, 'Mira')]
    assert order == [sheets[3], own, sheets[0], sheets[2], sheets[1]]
    assert not core.set_picture_order(refs, 'Mira', order)                  # nothing changed
    # Sheets sent per character: the first drawn ones in that order; your image goes where you put it
    picked = core.select_references(refs, ['Mira'], 10, sheets_sent=2)
    assert [rel for _name, rel in picked] == [sheets[3], own, sheets[0]]
    assert picked[0][0] == f"Mira ({plan[3]['label']})" and picked[1][0] == 'Mira'
    # the parents and the sheet entries are untouched by the order
    assert core.sheet_parents(refs, 'Mira') == {s['id']: s['parent'] for s in core.sheet_plan(OUTFITS_PROFILE)}
    # kept in references.json
    core.save_references(str(book), refs)
    assert [rel for rel, _d in core.character_pictures(core.load_references(str(book)), 'Mira')] == order


def test_a_name_replaces_the_label_everywhere_and_an_empty_name_brings_it_back(book):
    refs, plan, rels = _drawn_book(book, own=True)
    own, first = rels[0], rels[1]
    assert core.picture_label(refs, first) == 'school uniform'
    assert core.picture_display_label(refs, own) == 'your image'
    assert core.rename_picture(refs, first, '  Mira   at  school ') == 'Mira at school'
    assert core.rename_picture(refs, own, 'Fan art') == 'Fan art'
    assert core.picture_caption(refs, 'Mira', first) == 'Mira (Mira at school)'
    assert core.picture_title(refs, 'Mira', first, 2, 5) == 'Mira — Mira at school (2 / 5)'
    picked = dict((rel, name) for name, rel in core.select_references(refs, ['Mira'], 10))
    assert picked[first] == 'Mira (Mira at school)' and picked[own] == 'Mira (Fan art)'
    line = core.reference_list_text(core.select_references(refs, ['Mira'], 2), 'Image {n}: {name}')
    assert line == 'Image 1: Mira (Fan art)\nImage 2: Mira (Mira at school)'
    core.save_references(str(book), refs)
    assert core.picture_name(core.load_references(str(book)), first) == 'Mira at school'
    assert core.rename_picture(refs, first, '   ') == 'school uniform'
    assert core.picture_name(refs, first) == ''


# ---------------------------------------------------------------------------------------------
# Parents: Regenerate sheet from… never makes a cycle and never moves the first sheet
# ---------------------------------------------------------------------------------------------

def test_the_parent_choices_leave_out_the_first_sheet_and_cycles(book):
    refs, plan, rels = _drawn_book(book, own=True)
    own, first, headband, battle, gym = rels
    assert core.is_first_sheet(refs, 'Mira', first) and not core.is_first_sheet(refs, 'Mira', battle)
    assert core.sheet_parent_choices(refs, 'Mira', first) == []            # drawn from the art style
    assert core.sheet_parent_choices(refs, 'Mira', own) == []              # your own image has no parent
    assert [rel for rel, _l in core.sheet_parent_choices(refs, 'Mira', battle)] == [first, headband, gym]
    assert core.sheet_parent_picture(refs, 'Mira', battle) == first
    assert core.set_sheet_parent(refs, 'Mira', battle, headband) == plan[1]['id']
    assert core.sheet_parent_picture(refs, 'Mira', battle) == headband
    assert refs[core.SHEET_PARENTS_KEY]['Mira'] == {plan[2]['id']: plan[1]['id']}
    assert core.sheet_info(refs, battle)['parent'] == plan[1]['id']
    # headband can no longer be drawn from battle (battle is drawn from headband): a cycle is never offered
    assert battle not in [rel for rel, _l in core.sheet_parent_choices(refs, 'Mira', headband)]
    with pytest.raises(ValueError):
        core.set_sheet_parent(refs, 'Mira', headband, battle)
    with pytest.raises(ValueError):
        core.set_sheet_parent(refs, 'Mira', first, gym)
    core.save_references(str(book), refs)
    assert core.sheet_parents(core.load_references(str(book)), 'Mira')[plan[2]['id']] == plan[1]['id']


# ---------------------------------------------------------------------------------------------
# Delete, undo / redo and the history folder
# ---------------------------------------------------------------------------------------------

def test_delete_keeps_the_file_for_undo_and_the_sheet_counts_as_missing(book):
    refs, plan, rels = _drawn_book(book)
    folder = Path(core.interactive_dir(str(book)))
    gone = rels[2]
    assert core.delete_picture(str(book), refs, 'Mira', gone, now=NOW)
    assert gone not in core.character_images(refs, 'Mira')[1] and not (folder / gone).exists()
    kept = Path(core.history_dir(str(book), 'Mira')) / os.path.basename(gone)
    assert kept.is_file()
    assert [s['id'] for s in core.additional_sheets(refs, 'Mira', 4)] == [plan[2]['id']]
    assert core.can_undo_art(refs, 'Mira') and not core.can_redo_art(refs, 'Mira')
    assert core.art_undo_tooltip(refs, 'Mira', today=None).startswith('Undo Delete sheet: restore the 4 sheets from ')
    # a new picture never takes a name kept in the history
    new = core.add_generated_image(str(book), refs, 'Mira', _png(), 'png')
    assert os.path.basename(new) != os.path.basename(gone)
    core.retire_picture(str(book), refs, new)
    # undo: the file and its sheet entry are back
    assert core.undo_art(str(book), refs, 'Mira') == core.ART_STEP_DELETE
    assert gone in core.character_images(refs, 'Mira')[1] and (folder / gone).is_file() and not kept.exists()
    assert core.sheet_info(refs, gone)['id'] == plan[2]['id'] and core.additional_sheets(refs, 'Mira', 4) == []
    assert core.can_redo_art(refs, 'Mira') and core.art_redo_tooltip(refs, 'Mira').startswith('Redo Delete sheet')
    assert core.redo_art(str(book), refs, 'Mira') == core.ART_STEP_DELETE
    assert gone not in core.character_images(refs, 'Mira')[1] and kept.is_file()


def test_rename_and_reorder_edit_the_version_and_a_new_change_after_going_back_keeps_the_later_ones(book):
    # owner 2026-12-21: versions instead of undo / redo; a rename or a reorder is no new version, and a change made
    # on an earlier version is added at the end (the later versions stay)
    refs, plan, rels = _drawn_book(book)
    first, headband, battle, gym = rels
    core.art_change(str(book), refs, 'Mira', core.ART_STEP_RENAME,
                    lambda: core.rename_picture(refs, gym, 'PE'), now=NOW)
    core.art_change(str(book), refs, 'Mira', core.ART_STEP_REORDER,
                    lambda: core.move_picture(refs, 'Mira', gym, -3), now=NOW)
    assert core.art_version_position(refs, 'Mira') == (0, 1) and core.picture_name(refs, gym) == 'PE'
    core.art_change(str(book), refs, 'Mira', core.ART_STEP_SHEET,
                    lambda: core.set_sheet_parent(refs, 'Mira', battle, headband), now=NOW)
    assert core.art_version_position(refs, 'Mira') == (1, 2)
    assert not core.push_art_step(str(book), refs, 'Mira', 'nothing', core.art_state(refs, 'Mira'))   # no change
    assert core.previous_art_version(str(book), refs, 'Mira')
    assert core.sheet_parent_picture(refs, 'Mira', battle) == first
    assert core.character_images(refs, 'Mira')[1][0] == gym and core.picture_name(refs, gym) == 'PE'
    assert not core.previous_art_version(str(book), refs, 'Mira')               # the first version
    # a change on v1 of 2: v1, v2 stay, the new one is v3 and current
    core.delete_picture(str(book), refs, 'Mira', headband, now=NOW)
    assert core.art_version_position(refs, 'Mira') == (2, 3) and not core.can_redo_art(refs, 'Mira')
    labels = [v['label'] for v in core.art_versions(refs, 'Mira')]
    assert labels == ['First art', core.ART_STEP_SHEET, core.ART_STEP_DELETE]
    assert core.switch_art_version(str(book), refs, 'Mira', 1)
    assert core.sheet_parent_picture(refs, 'Mira', battle) == headband and headband in refs['characters']['Mira']
    core.save_references(str(book), refs)
    loaded = core.load_references(str(book))
    assert loaded[core.ART_HISTORY_KEY] == refs[core.ART_HISTORY_KEY]


def test_every_version_and_its_files_are_kept(book):
    refs, plan, rels = _drawn_book(book)
    history = Path(core.history_dir(str(book), 'Mira'))
    retired = []
    for step in range(12):
        rel = core.character_images(refs, 'Mira')[1][-1]
        new = core.add_generated_image(str(book), refs, 'Mira', _png((step, 1, 1)), 'png')
        before = core.art_state(refs, 'Mira')
        before['pictures'].remove(new)
        before['generated'].remove(new)
        core.retire_picture(str(book), refs, rel)
        core.push_art_step(str(book), refs, 'Mira', core.ART_STEP_SHEET, before)
        retired.append(os.path.basename(rel))
    assert core.ART_HISTORY_LIMIT is None and core.art_version_position(refs, 'Mira') == (12, 13)
    assert sorted(os.listdir(history)) == sorted(retired)                     # none deleted


def test_the_tooltips_name_the_change_and_what_it_restores():
    import datetime
    refs = core.empty_references()
    refs['characters']['Mira'] = ['references/mira_9.png']
    refs['generated'] = ['references/mira_9.png']
    assert core.art_undo_tooltip(refs, 'Mira') == "Nothing to undo"
    assert core.art_redo_tooltip(refs, 'Mira') == "Nothing to redo"
    state = {'pictures': ['a', 'b', 'c', 'd'], 'generated': ['a', 'b', 'c', 'd'], 'sheets': {}, 'names': {},
             'order': [], 'parents': {}}
    refs[core.ART_HISTORY_KEY] = {'Mira': {'undo': [{'label': 'Regenerate art', 'time': NOW, 'state': state}],
                                           'redo': [{'label': 'Add own image', 'time': NOW,
                                                     'state': dict(state, generated=['a'])}]}}
    today = datetime.date(2026, 12, 18)
    assert core.art_undo_tooltip(refs, 'Mira', today) == "Undo Regenerate art: restore the 4 sheets from 21:15"
    assert core.art_redo_tooltip(refs, 'Mira', today) == "Redo Add own image: restore the 4 pictures from 21:15"
    assert core.art_undo_tooltip(refs, 'Mira', datetime.date(2026, 12, 19)) == (
        "Undo Regenerate art: restore the 4 sheets from 2026-12-18 21:15")
    refs[core.ART_HISTORY_KEY]['Mira']['undo'][0]['state'] = dict(state, pictures=[], generated=[])
    assert core.art_undo_tooltip(refs, 'Mira', today) == "Undo Regenerate art: back to no pictures, as at 21:15"
    assert core.picture_delete_confirmation([('Mira', 'school uniform')]) == (
        'Delete Mira\'s picture "school uniform"?\n◀ Previous version on Mira\'s card brings it back.')
    assert core.picture_delete_confirmation([('Mira', 'a'), ('Tomas', 'b')]).startswith('Delete 2 character pictures?')


def test_removing_a_character_removes_its_history(book):
    refs, _plan, rels = _drawn_book(book)
    core.delete_picture(str(book), refs, 'Mira', rels[1])
    core.move_picture(refs, 'Mira', rels[2], 1)
    core.clear_reference_character(str(book), refs, 'Mira')
    for key in (core.ART_HISTORY_KEY, core.PICTURE_ORDER_KEY, core.SHEET_PARENTS_KEY):
        assert 'Mira' not in (refs.get(key) or {})
    assert not os.path.isdir(core.history_dir(str(book), 'Mira'))


# ---------------------------------------------------------------------------------------------
# The gallery's Reference sheets
# ---------------------------------------------------------------------------------------------

def test_the_gallery_lists_the_characters_pictures_under_reference_sheets_only(book):
    refs, _plan, rels = _drawn_book(book, own=True)
    core.rename_picture(refs, rels[1], 'Mira at school')
    core.save_references(str(book), refs)
    sheets = ipc.gallery_reference_sheets(str(book))
    assert [item.file for item in sheets] == rels
    assert sheets[1].caption == 'Mira (Mira at school)' and sheets[0].caption == 'Mira (your image)'
    assert all(item.is_sheet and item.character == 'Mira' and item.key == ipc.GALLERY_SHEETS_KEY for item in sheets)
    chapter = ipc.GalleryImage('c|x.png', 'c.html', 1, 'One', 1, 'x.png', 'x', ['Mira'])
    items = [chapter] + sheets
    assert ipc.gallery_filter(items) == [chapter]                                     # All chapters
    assert ipc.gallery_filter(items, '', ipc.GALLERY_SHEETS_KEY) == sheets
    assert ipc.gallery_filter(items, 'tomas', ipc.GALLERY_SHEETS_KEY) == []
    assert ipc.gallery_filter(items, 'MIRA', ipc.GALLERY_SHEETS_KEY) == sheets
    assert ipc.gallery_chapters(items) == [('c.html', 'Ch. 1 One')]
    assert ipc.GALLERY_SHEET_NO_CHAPTER == "A reference sheet has no chapter"
    assert ipc.GALLERY_SHEET_NO_FIX == "Use Regenerate sheet on the card for reference sheets"


# ---------------------------------------------------------------------------------------------
# The sheet_outfit_bare migration (owner-approved text)
# ---------------------------------------------------------------------------------------------

NEW_BARE = ('{outfit}, with only the accessories this character wears in the attached pictures: no other '
            'mask, goggles, glasses, headband, hat or jewellery.')


def test_the_new_bare_outfit_text_and_the_one_time_migration():
    assert core.placeholder_default('sheet_outfit_bare') == NEW_BARE
    assert core.OLD_SHEET_OUTFIT_BARE_TEXT == (
        '{outfit}, with no accessories: no mask, goggles, glasses, headband, hat or jewellery.')
    old = {core.PLACEHOLDER_TEXTS_KEY: {'sheet_outfit_bare': core.OLD_SHEET_OUTFIT_BARE_TEXT, 'gender_male': 'man'}}
    # before the migration ran, the old default reads as the new one
    assert core.placeholder_text(old, 'sheet_outfit_bare') == NEW_BARE
    assert core.migrate_placeholder_texts(old)
    assert old[core.PLACEHOLDER_TEXTS_KEY] == {'sheet_outfit_bare': NEW_BARE, 'gender_male': 'man'}
    assert core.SHEET_ACCESSORIES_MIGRATION in old[core.PROMPT_MIGRATIONS_KEY]
    assert core.SHEET_ATTACHED_PICTURES_MIGRATION in old[core.PROMPT_MIGRATIONS_KEY]
    assert not core.migrate_placeholder_texts(old)                                     # once
    # an edited text stays; a copy of the old text typed after the migration stays too
    edited = {core.PLACEHOLDER_TEXTS_KEY: {'sheet_outfit_bare': '{outfit}, bare.'}}
    assert not core.migrate_placeholder_texts(edited)
    assert edited[core.PLACEHOLDER_TEXTS_KEY]['sheet_outfit_bare'] == '{outfit}, bare.'
    old[core.PLACEHOLDER_TEXTS_KEY]['sheet_outfit_bare'] = core.OLD_SHEET_OUTFIT_BARE_TEXT
    assert not core.migrate_placeholder_texts(old)
    assert core.placeholder_text(old, 'sheet_outfit_bare') == core.OLD_SHEET_OUTFIT_BARE_TEXT
    # the 2026-12-18 default ("in the attached art-style pictures", 153 characters) gets the new one too
    assert len(core.ART_STYLE_SHEET_OUTFIT_BARE_TEXT) == 153 and len(NEW_BARE) == 143
    assert core.ART_STYLE_SHEET_OUTFIT_BARE_TEXT == NEW_BARE.replace("attached pictures", "attached art-style pictures")
    mid = {core.PLACEHOLDER_TEXTS_KEY: {'sheet_outfit_bare': core.ART_STYLE_SHEET_OUTFIT_BARE_TEXT},
           core.PROMPT_MIGRATIONS_KEY: [core.SHEET_ACCESSORIES_MIGRATION]}
    assert core.placeholder_text(mid, 'sheet_outfit_bare') == NEW_BARE
    assert core.migrate_placeholder_texts(mid) and mid[core.PLACEHOLDER_TEXTS_KEY]['sheet_outfit_bare'] == NEW_BARE
    assert core.upgrade_sheet_outfit_bare(core.ART_STYLE_SHEET_OUTFIT_BARE_TEXT) == NEW_BARE
    # opening the prompt profiles runs it
    from types import SimpleNamespace
    owner = SimpleNamespace(config={core.PLACEHOLDER_TEXTS_KEY: {'sheet_outfit_bare': core.OLD_SHEET_OUTFIT_BARE_TEXT}})
    core.InteractiveImagesProfiles(owner, persist=lambda: True)
    assert owner.config[core.PLACEHOLDER_TEXTS_KEY]['sheet_outfit_bare'] == NEW_BARE


# ---------------------------------------------------------------------------------------------
# The runner: Regenerate sheet (from…) and the art undo step of every drawing
# ---------------------------------------------------------------------------------------------

def test_regenerate_sheet_redraws_only_that_sheet_from_its_parent_keeping_name_and_place(book):
    refs, plan, rels = _drawn_book(book, own=True)
    own, first, headband, battle, gym = rels
    core.rename_picture(refs, battle, 'Fight')
    core.set_picture_order(refs, 'Mira', [battle, own, first, headband, gym])
    core.save_references(str(book), refs)
    fleet = SheetFleet()
    result = runner.regenerate_sheet(dict(CONFIG), str(book), 'Mira', battle, client_factory=fleet.factory, **QUIET)
    assert result.images == 1 and result.failed == 0
    (request,) = fleet.of('image')
    content = request['messages'][-1]['content']
    assert content[0]['text'].endswith('\nImage 1: Mira (school uniform)')         # drawn from its parent only
    assert [_colour_of(part) for part in content[1:]] == [_file_colour(book, first)]
    refs = core.load_references(str(book))
    order = [rel for rel, _d in core.character_pictures(refs, 'Mira')]
    new = order[0]
    assert new != battle and order[1:] == [own, first, headband, gym]              # its place
    assert core.picture_name(refs, new) == 'Fight' and core.sheet_info(refs, new)['id'] == plan[2]['id']
    assert _file_colour(book, new) == (1, 0, 0)
    assert core.art_undo_tooltip(refs, 'Mira').startswith('Undo Regenerate sheet: restore the 5 pictures from ')
    # undo puts the old picture back where it was
    assert core.undo_art(str(book), refs, 'Mira') == core.ART_STEP_SHEET
    assert [rel for rel, _d in core.character_pictures(refs, 'Mira')] == [battle, own, first, headband, gym]
    assert _file_colour(book, battle) == (30, 0, 0)


def test_regenerate_the_first_sheet_draws_it_from_the_art_style(book):
    refs, plan, rels = _drawn_book(book)
    core.add_reference_image(str(book), refs, None, None, data=_png((7, 7, 7)), ext='.png')   # an art-style image
    core.save_references(str(book), refs)
    fleet = SheetFleet()
    runner.regenerate_sheet(dict(CONFIG), str(book), 'Mira', rels[0], client_factory=fleet.factory, **QUIET)
    (request,) = fleet.of('image')
    content = request['messages'][-1]['content']
    assert content[0]['text'].startswith('Art style: Anime illustration\nCharacter reference sheet of Mira')
    assert [_colour_of(part) for part in content[1:]] == [(7, 7, 7)]


def test_regenerate_sheet_from_another_sheet_keeps_that_parent(book):
    refs, plan, rels = _drawn_book(book)
    first, headband, battle, gym = rels
    fleet = SheetFleet()
    runner.regenerate_sheet(dict(CONFIG), str(book), 'Mira', battle, headband, client_factory=fleet.factory, **QUIET)
    (request,) = fleet.of('image')
    content = request['messages'][-1]['content']
    assert content[0]['text'].endswith('\nImage 1: Mira (school uniform + red headband, gold earrings)')
    assert [_colour_of(part) for part in content[1:]] == [_file_colour(book, headband)]
    refs = core.load_references(str(book))
    assert refs[core.SHEET_PARENTS_KEY]['Mira'] == {plan[2]['id']: plan[1]['id']}
    new = core.character_images(refs, 'Mira')[1][2]
    assert core.sheet_parent_picture(refs, 'Mira', new) == headband
    assert core.art_undo_tooltip(refs, 'Mira').startswith(
        'Undo Regenerate sheet from school uniform + red headband, gold earrings: restore the 4 sheets')
    # Add additional art of a deleted battle sheet draws it from the chosen parent too
    core.delete_picture(str(book), refs, 'Mira', new)
    core.save_references(str(book), refs)
    fleet = SheetFleet()
    runner.build_additional_art(dict(CONFIG), str(book), ['Mira'], client_factory=fleet.factory, **QUIET)
    (request,) = fleet.of('image')
    assert [_colour_of(part) for part in request['messages'][-1]['content'][1:]] == [_file_colour(book, headband)]
    # one undo brings the parent choice back with the old picture
    refs = core.load_references(str(book))
    core.undo_art(str(book), refs, 'Mira')        # the additional art
    core.undo_art(str(book), refs, 'Mira')        # the delete
    core.undo_art(str(book), refs, 'Mira')        # the regenerate from
    assert core.character_images(refs, 'Mira')[1] == [first, headband, battle, gym]
    assert core.SHEET_PARENTS_KEY not in refs and core.sheet_parent_picture(refs, 'Mira', battle) == first


def test_regenerate_art_is_one_undo_step_that_brings_the_old_sheets_back(book):
    refs, _plan, rels = _drawn_book(book)
    folder = Path(core.interactive_dir(str(book)))
    fleet = SheetFleet()
    runner.build_character_references(dict(CONFIG), str(book), ['Mira'], steps=('art',), regenerate=True,
                                      client_factory=fleet.factory, **QUIET)
    refs = core.load_references(str(book))
    drawn = core.character_images(refs, 'Mira')[1]
    assert len(drawn) == 4 and not set(drawn) & set(rels)
    assert all(not (folder / rel).exists() for rel in rels)
    assert len(refs[core.ART_HISTORY_KEY]['Mira']['undo']) == 1
    assert core.undo_art(str(book), refs, 'Mira') == core.ART_STEP_REGENERATE
    assert core.character_images(refs, 'Mira')[1] == rels and all((folder / rel).is_file() for rel in rels)
    assert core.redo_art(str(book), refs, 'Mira') == core.ART_STEP_REGENERATE
    assert core.character_images(refs, 'Mira')[1] == drawn
