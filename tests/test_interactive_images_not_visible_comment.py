"""Interactive Images: an object profile reply whose "appearance" is "unspecified" marks the entry "Not a visible
thing" and keeps its "comment" (owner 2026-12-20: "I still want the comment field in addition to unspecified being
outputted"); the previous default prompt migrates, an edited one stays.
"""

import json

import interactive_images_core as core
import interactive_images_runner as runner
import prompt_defaults as pd

from test_interactive_images_auto_expand import ALL, PRIOR_OBJECT_PROFILE_PROMPT, Rig, _book, _config, _run


def test_parse_not_visible_reply_shapes():
    assert core.parse_not_visible_reply('unspecified') == (True, '')
    assert core.parse_not_visible_reply('"Unspecified".') == (True, '')
    assert core.parse_not_visible_reply('{"appearance": "unspecified", "comment": "A family name."}') == (
        True, 'A family name.')
    fenced = '```json\n{"appearance": "Unspecified.", "comment": "  The  sect\'s   title "}\n```'
    assert core.parse_not_visible_reply(fenced) == (True, "The sect's title")
    assert core.parse_not_visible_reply('{"appearance": "unspecified"}') == (True, '')
    assert core.parse_not_visible_reply('{"appearance": "unspecified", "comment": 5}') == (True, '')
    for reply in ('{"appearance": {"shape": "unspecified"}, "comment": "x"}', 'It is a lamp', '', None,
                  '{"appearance": "a brass lamp", "comment": ""}', 'unspecified details'):
        assert core.parse_not_visible_reply(reply) == (False, ''), reply
    assert core.object_profile_unspecified('{"appearance": "unspecified", "comment": "c"}')
    # the prompt's own words without the braces
    assert core.parse_not_visible_reply('"appearance": "unspecified", "comment": "A clan \\"surname\\"."') == (
        True, 'A clan "surname".')
    assert core.parse_not_visible_reply('"appearance": "Unspecified."') == (True, '')
    assert core.parse_not_visible_reply('"appearance": "a brass lamp", "comment": "x"') == (False, '')


def test_the_comment_is_stored_loaded_and_cleared_with_the_mark(tmp_path):
    refs = core.empty_references()
    assert core.set_not_visible(refs, 'Lantern', True, 'A family name') is True
    assert refs[core.NOT_VISIBLE_COMMENTS_KEY] == {'Lantern': 'A family name'}
    assert core.NOT_VISIBLE_COMMENTS_KEY == 'not_visible_comments'
    assert core.not_visible_comment(refs, 'lantern') == 'A family name'
    # asked again with a new comment: the comment changes, the mark stays
    assert core.set_not_visible(refs, 'Lantern', True, 'A surname') is True
    assert core.not_visible_comment(refs, 'Lantern') == 'A surname'
    core.set_not_visible(refs, 'Gate')   # no comment: none stored
    out = tmp_path / 'book'
    out.mkdir()
    core.save_references(str(out), refs)
    loaded = core.load_references(str(out))
    assert loaded[core.NOT_VISIBLE_COMMENTS_KEY] == {'Lantern': 'A surname'}
    assert core.not_visible_comment(loaded, 'Gate') == ''
    # a comment without its mark is dropped on load
    data = json.loads((out / 'interactive' / 'references.json').read_text(encoding='utf-8')) \
        if (out / 'interactive' / 'references.json').exists() else None
    if data is not None:
        data[core.NOT_VISIBLE_COMMENTS_KEY]['Ghost'] = 'stray'
        (out / 'interactive' / 'references.json').write_text(json.dumps(data), encoding='utf-8')
        assert 'Ghost' not in core.load_references(str(out))[core.NOT_VISIBLE_COMMENTS_KEY]
    # Ask again clears both
    assert core.set_not_visible(loaded, 'Lantern', False) is True
    assert core.NOT_VISIBLE_COMMENTS_KEY not in loaded and not core.is_not_visible(loaded, 'Lantern')


def test_the_runner_keeps_the_comment_and_logs_it(tmp_path):
    out = _book(tmp_path, chapters=1)
    rig = Rig(delay=0.01)
    rig.fleet.profile_replies = {'Lantern': '{"appearance": "unspecified", "comment": "The name of a clan."}'}
    result, logs = _run(out, _config(**ALL), rig)
    assert result.failed == 0
    refs = core.load_references(str(out))
    assert core.is_not_visible(refs, 'Lantern')
    assert core.not_visible_comment(refs, 'Lantern') == 'The name of a clan.'
    assert any('Lantern is not a visible thing' in line and '(The name of a clan.)' in line for line in logs)
    assert rig.sheets('Lantern') == []


def test_the_previous_default_migrates_and_an_edited_text_stays():
    new = pd.DEFAULT_INTERACTIVE_IMAGES_OBJECT_PROFILE_PROMPT
    key = 'interactive_images_object_profile_prompt'
    assert core.settings_from_config({key: PRIOR_OBJECT_PROFILE_PROMPT}).object_profile_prompt == new
    assert core.settings_from_config({key: PRIOR_OBJECT_PROFILE_PROMPT.replace('\n', '\r\n')}).object_profile_prompt == new
    edited = PRIOR_OBJECT_PROFILE_PROMPT + '\nShort answers.'
    assert core.settings_from_config({key: edited}).object_profile_prompt == edited
    owner = type('Owner', (), {})()
    owner.config = {core.InteractiveImagesProfiles.PROFILES_KEY: {'Mine': {'object_profile': PRIOR_OBJECT_PROFILE_PROMPT},
                                                                  'Keeps': {'object_profile': edited}},
                    core.InteractiveImagesProfiles.DEFAULT_KEY: {'object_profile': PRIOR_OBJECT_PROFILE_PROMPT},
                    core.InteractiveImagesProfiles.ACTIVE_KEY: 'Mine'}
    profiles = core.InteractiveImagesProfiles(owner, persist=lambda: True)
    assert profiles.profile_texts('Mine')['object_profile'] == new
    assert profiles.profile_texts('Keeps')['object_profile'] == edited
    assert profiles.profile_texts('Default')['object_profile'] == new
    assert core.upgrade_old_object_profile_prompt(new) == new


def test_runner_uses_the_parser():
    # the runner reads the reply through parse_object_type_reply (which still reads the "appearance": "unspecified"
    # replies of the earlier prompts through parse_not_visible_reply; the bare-word wrapper stays for old callers)
    import inspect
    source = inspect.getsource(runner._build_references)
    assert 'parse_object_type_reply' in source and 'object_profile_unspecified' not in source
