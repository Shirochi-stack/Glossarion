"""Gemini: the system prompt as a native system_instruction (Gemma < 4 and image output keep the old text), and the
thinking levels each model accepts (Google's documented table, family rules for models not in it)."""
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import gemini_policy as gp  # noqa: E402


# ---- native system instruction -----------------------------------------------------------------------------------

@pytest.mark.parametrize('model', ['gemini-3-flash-preview', 'models/gemini-4-argon', 'gemini-2.5-pro', 'gemma-4-27b-it',
                                   'vertex/gemini-3.1-pro-preview@001'])
def test_gemini_and_gemma_4_take_a_native_system_instruction(model):
    assert gp.supports_native_system_instruction(model)


@pytest.mark.parametrize('model', ['gemma-3-27b-it', 'gemma-2-9b', 'gemini-3-pro-image-preview', 'gemini-2.0-flash-image'])
def test_gemma_before_4_and_image_models_keep_the_text(model):
    assert not gp.supports_native_system_instruction(model)


def test_image_output_keeps_the_text():
    assert not gp.supports_native_system_instruction('gemini-3-flash-preview', image_output=True)


def test_split_system_messages_takes_every_system_and_developer_message():
    messages = [{'role': 'system', 'content': 'You translate.'},
                {'role': 'developer', 'content': [{'type': 'text', 'text': 'Keep names.'}]},
                {'role': 'user', 'content': 'Hello'},
                {'role': 'assistant', 'content': 'Hi'}]
    system, rest = gp.split_system_messages(messages)
    assert system == 'You translate.\n\nKeep names.'
    assert rest == messages[2:]


def test_split_system_messages_leaves_the_messages_when_nothing_else_would_be_sent():
    only_system = [{'role': 'system', 'content': 'You translate.'}]
    assert gp.split_system_messages(only_system) == ('', only_system)
    no_system = [{'role': 'user', 'content': 'Hello'}]
    assert gp.split_system_messages(no_system) == ('', no_system)
    blank = [{'role': 'system', 'content': '  '}, {'role': 'user', 'content': 'Hello'}]
    assert gp.split_system_messages(blank) == ('', blank)


# ---- thinking levels -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize('model,levels', list(gp.GEMINI_THINKING_LEVEL_SUPPORT.items()))
def test_every_documented_model_gets_its_documented_levels(model, levels):
    assert gp.gemini_supported_thinking_levels(model) == levels
    for level in levels:
        assert gp.gemini_thinking_level(model, level) == level


@pytest.mark.parametrize('model,level,sent', [
    ('gemini-3-pro-preview', 'medium', 'high'),          # low / high only
    ('gemini-3-pro-preview', 'minimal', 'low'),
    ('gemini-3-pro-preview', 'xhigh', 'high'),
    ('gemini-4-argon', 'xhigh', 'high'),
    ('gemini-4-argon', 'minimal', 'low'),
    ('gemini-4-neon', 'xhigh', 'xhigh'),
    ('gemini-3.8-flash', 'minimal', 'low'),
    ('gemini-3.1-flash-lite-image', 'low', 'minimal'),   # minimal / high only
    ('gemini-3.1-flash-lite-image', 'medium', 'high'),
    ('gemini-3-flash-preview', 'nonsense', 'high'),
])
def test_an_unsupported_level_becomes_the_nearest_supported_one(model, level, sent):
    assert gp.gemini_thinking_level(model, level) == sent


@pytest.mark.parametrize('model,levels', [
    ('gemini-3-pro-preview-11-2025', ('low', 'high')),                  # extends a listed id
    ('models/gemini-3.1-pro-preview', ('low', 'medium', 'high')),
    ('gemini-4-hydrogen-latest', ('low', 'medium', 'high', 'xhigh')),
    ('gemini-3.6-flash:thinking', ('minimal', 'low', 'medium', 'high')),
    ('gemini-4-boron', ('low', 'medium', 'high')),                      # not listed: Gemini 4 rule
    ('gemini-3.9-flash', ('low', 'medium', 'high')),                    # not listed: 3.8+ flash rule
    ('gemini-robotics-er-3', ('minimal', 'low', 'medium', 'high')),
])
def test_ids_not_in_the_table_use_the_closest_listed_id_or_the_family_rules(model, levels):
    assert gp.gemini_supported_thinking_levels(model) == levels


def test_models_without_levels_are_left_alone():
    assert gp.gemini_supported_thinking_levels('gemini-2.5-flash') == ()
    assert gp.gemini_thinking_level('gemini-2.5-flash', 'medium') == 'medium'
    assert gp.uses_gemini_thinking_level('gemini-robotics-er-2-preview')
    assert gp._gemini_version('gemini-3.1-pro@001') == (3, 1)
