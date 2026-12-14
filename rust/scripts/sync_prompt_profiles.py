"""Rebuild rust/engine/crates/glossarion-core/src/builtin_prompt_profiles.json from the PySide6 sources.

Glossarion Rust ships PySide6's built-in prompt texts word for word. This script reads them from the Python
code itself (never retyped) and writes the JSON the Rust engine embeds with include_str!:

  - the 20 built-in translation prompt profiles, their order, the protected names and the default active
    profile (prompt_profiles.profile_state_from_config on an empty config);
  - the glossary prompt defaults: Balanced/Full (extract_glossary_from_epub.DEFAULT_GLOSSARY_PROMPT) and
    Minimal (DEFAULT_AUTO_GLOSSARY_PROMPT), plus the built-in "On-device" profile (glossary_document);
  - how the glossary prompt builders fill each placeholder with default settings
    (extract_glossary_from_epub.placeholder_preview), and the default prompts built with them, so the Rust
    filler can be checked against PySide6's own builders;
  - what the Rust prompt builders need to fill the placeholders from the settings (placeholder_spec: the
    built-in texts of the editable placeholders, their conditions, the Relations Tracker instruction parts),
    and, for the engine's tests only, glossary_prompt_vectors.json: the prompts PySide6's builders make
    for several settings combinations;
  - the multipass refinement system prompt defaults (refinement_prompts.py);
  - the split marker instruction (prompt_defaults.SPLIT_MARKER_INSTRUCTION) and the metadata batch prompt
    default (metadata_defaults.ensure_metadata_prompt_defaults).

Run with Python 3.12 from the repository root:  py -3.12 rust/scripts/sync_prompt_profiles.py
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, 'src')
OUT = os.path.join(ROOT, 'rust', 'engine', 'crates', 'glossarion-core', 'src', 'builtin_prompt_profiles.json')
#: Test data only (the engine's tests read it; the binary does not embed it).
VECTORS_OUT = os.path.join(ROOT, 'rust', 'engine', 'crates', 'glossarion-core', 'src', 'glossary_prompt_vectors.json')

# The glossary placeholder previews read GLOSSARY_* environment values: use the defaults only.
for _name in list(os.environ):
    if _name.startswith('GLOSSARY_') or _name in ('OUTPUT_LANGUAGE', 'SYSTEM_PROMPT'):
        del os.environ[_name]

#: An imported module's HTTP logger makes src/http_requests; the script removes it again when it made it.
_LOG_DIR = os.path.join(SRC, 'http_requests')
_HAD_LOG_DIR = os.path.isdir(_LOG_DIR)

sys.path.insert(0, SRC)
os.chdir(SRC)

import prompt_profiles as pp  # noqa: E402
import refinement_prompts as rp  # noqa: E402
import extract_glossary_from_epub as egf  # noqa: E402
import glossary_document as gd  # noqa: E402
import prompt_defaults as pd  # noqa: E402
import metadata_defaults as md  # noqa: E402

#: The language placeholder stays a placeholder in the built prompts below (the Rust engine fills it).
LANGUAGE_TOKEN = '{language}'

REFINEMENT_KEYS = {
    'refinement_system_prompt': 'DEFAULT_REFINEMENT_SYSTEM_PROMPT',
    'refinement_full_with_raw_system_prompt': 'DEFAULT_REFINEMENT_FULL_WITH_RAW_SYSTEM_PROMPT',
    'refinement_failed_system_prompt': 'DEFAULT_REFINEMENT_FAILED_SYSTEM_PROMPT',
    'refinement_partial_system_prompt': 'DEFAULT_REFINEMENT_PARTIAL_SYSTEM_PROMPT',
    'refinement_partial_b_system_prompt': 'DEFAULT_REFINEMENT_PARTIAL_B_SYSTEM_PROMPT',
    'refinement_partial_b2_system_prompt': 'DEFAULT_REFINEMENT_PARTIAL_B2_SYSTEM_PROMPT',
}

GLOSSARY_MODES = {'balanced_full': 'balanced', 'minimal': 'minimal'}


def translation_profiles():
    holder = pp._holder_class()({})
    defaults = pp._built_in_defaults(holder)
    state = pp.profile_state_from_config({})
    order = list(state.prompt_profiles.keys())
    active = state.profile_var.get() if hasattr(state.profile_var, 'get') else state.profile_var
    return {
        'order': order,
        'active': active,
        'protected': sorted(holder._get_protected_prompt_profiles()),
        'profiles': {name: defaults[name] for name in order},
    }


def glossary_placeholders(bucket, prompt):
    """How the PySide6 builder fills each placeholder of ``bucket`` with default settings."""
    mode = GLOSSARY_MODES[bucket]
    table = []
    for name in egf.known_placeholder_names(mode, tokens=False):
        if name == 'language':
            continue  # filled by the engine with the target language
        info = egf.placeholder_preview(name, mode=mode, prompt=prompt, language=LANGUAGE_TOKEN)
        table.append({
            'name': name,
            'active': bool(info['active']),
            'per_request': bool(info.get('per_request')),
            # an inactive inline placeholder is emptied; an inactive line placeholder loses its line
            'inline': (name in egf.PLACEHOLDERS_EMPTIED_WHEN_INACTIVE
                       or (mode, name) in egf._ALWAYS_EMPTIED_NOTES),
            'text': '' if info.get('per_request') else info['text'],
        })
    return table


def glossary_built(bucket, prompt):
    """The default prompt as PySide6's builder sends it with default settings ({language} kept)."""
    mode = GLOSSARY_MODES[bucket]
    token = egf._PROMPT_SETTINGS.set({'GLOSSARY_TARGET_LANGUAGE': LANGUAGE_TOKEN})
    try:
        return egf._preview_build(mode, prompt)
    finally:
        egf._PROMPT_SETTINGS.reset(token)


def glossary():
    out = {
        'default_profile': gd.GLOSSARY_PROMPT_DEFAULT_PROFILE,
        'builtin_profiles': [gd.GLOSSARY_PROMPT_ON_DEVICE_PROFILE],
        'buckets': {},
    }
    defaults = {
        'balanced_full': egf.DEFAULT_GLOSSARY_PROMPT,
        'minimal': egf.DEFAULT_AUTO_GLOSSARY_PROMPT,
    }
    out['placeholder_spec'] = placeholder_spec()
    for bucket, text in defaults.items():
        out['buckets'][bucket] = {
            'profiles': {
                gd.GLOSSARY_PROMPT_DEFAULT_PROFILE: text,
                gd.GLOSSARY_PROMPT_ON_DEVICE_PROFILE: gd.ON_DEVICE_GLOSSARY_PROMPTS[bucket],
            },
            'placeholders': glossary_placeholders(bucket, text),
            'default_built': glossary_built(bucket, text),
        }
    return out


def placeholder_spec():
    """What the Rust glossary prompt builders need besides the code itself: the built-in texts of the
    editable placeholders (glossary_placeholder_texts overrides them), their built-in and locked conditions,
    which ones sit inside a sentence, the Relations Tracker instruction parts and the Minimal {entries} list."""
    import relations_tracking as rt
    import GlossaryManager as gm
    return {
        'texts': {name: default() for name, default, _parts in egf._EDITABLE_PLACEHOLDERS},
        'conditions': {name: list(conds) for name, conds in egf.DEFAULT_PLACEHOLDER_CONDITIONS.items()},
        'locked_conditions': {name: list(conds) for name, conds in egf.LOCKED_PLACEHOLDER_CONDITIONS.items()},
        'description_line': [p[1:-1] for p in egf._DESCRIPTION_LINE_PLACEHOLDERS],
        'description_inline': [p[1:-1] for p in egf._DESCRIPTION_INLINE_PLACEHOLDERS],
        'no_description_line': [p[1:-1] for p in egf._NO_DESCRIPTION_LINE_PLACEHOLDERS],
        'default_entry_types': [[name, bool(cfg.get('enabled', True)), bool(cfg.get('has_gender', False))]
                                for name, cfg in egf.DEFAULT_CUSTOM_ENTRY_TYPES.items()],
        'minimal_entry_types': list(gm._MINIMAL_ENTRY_TYPES),
        'minimal_default_columns': list(gm._MINIMAL_DEFAULT_COLUMNS),
        'relations': {
            'default_field': rt.DEFAULT_FIELD_NAME,
            'reserved_fields': list(rt.RESERVED_FIELD_NAMES),
            'declare': rt._DECLARE_TEMPLATE,
            'column_rule': rt._COLUMN_RULE,
            'column_rule_position': rt._COLUMN_RULE_POSITION,
            'base_columns': list(rt._BASE_COLUMNS),
            'example_rows': [dict(row) for row in rt._EXAMPLE_ROWS],
        },
    }


#: Settings combinations the Rust builders are checked against (config keys; the values PySide6's
#: run_env exports for them). Each is built for both buckets with the default prompt and the test prompts.
_VECTOR_SETTINGS = {
    'fresh': {
        'glossary_target_language': 'English',
        'custom_glossary_fields': ['description'],
        'custom_entry_types': {'character': {'enabled': True, 'has_gender': True},
                               'term': {'enabled': True, 'has_gender': False},
                               'surnames': {'enabled': False, 'has_gender': False},
                               'titles': {'enabled': True, 'has_gender': True},
                               'locations': {'enabled': True, 'has_gender': False},
                               'nicknames': {'enabled': True, 'has_gender': True}},
        'include_description': True,
    },
    'no_description': {
        'glossary_target_language': 'Spanish',
        'custom_glossary_fields': [],
        'custom_entry_types': {},
        'include_description': False,
        'include_gender_context': True,
    },
    'custom_columns_and_relations': {
        'glossary_target_language': 'German',
        'custom_glossary_fields': ['description', 'power'],
        # PySide6 keeps its default types first and the user's own after them (the Rust settings store
        # sorts object keys and rebuilds that order; see glossary_prompt::entry_types_from_value).
        'custom_entry_types': {'character': {'enabled': True, 'has_gender': True},
                               'term': {'enabled': True, 'has_gender': False},
                               'surnames': {'enabled': True, 'has_gender': False},
                               'titles': {'enabled': False, 'has_gender': True},
                               'skills': {'enabled': True, 'has_gender': False}},
        'include_description': True,
        'include_gender_context': True,
        'glossary_enable_relations_tracker': True,
        'glossary_minimal_include_relations': True,
        'glossary_relations_field_name': 'bonds',
        'glossary_min_frequency': 3,
        'glossary_max_names': 40,
        'glossary_max_titles': 20,
    },
    'placeholder_overrides': {
        'glossary_target_language': 'French',
        'custom_glossary_fields': ['power'],
        'custom_entry_types': {'character': {'enabled': True, 'has_gender': True},
                               'term': {'enabled': True, 'has_gender': False},
                               'nicknames': {'enabled': True, 'has_gender': True}},
        'include_description': False,
        'glossary_enable_relations_tracker': True,
        'glossary_minimal_include_relations': False,
        'glossary_placeholder_texts': {
            'gender_instruction': 'Gender only for {gender_types}.',
            'example': '',
            'subject_tracking_instruction': 'Track the subjects.',
            'relations_instruction': 'Put relations in `{field}` ({language}); {column_rule} {example_row_1}',
            '@conditions': {'subject_tracking_instruction': [], 'description_example': ['!description'],
                            'name_split_example': ['entry_type:nicknames']},
        },
    },
    'no_gender_types': {
        'glossary_target_language': 'English',
        'custom_glossary_fields': ['Description', 'rank'],
        'custom_entry_types': {'term': {'enabled': True, 'has_gender': False},
                               'locations': {'enabled': True, 'has_gender': False}},
        'include_description': True,
        'glossary_enable_relations_tracker': True,
        'glossary_minimal_include_relations': True,
    },
}

#: Prompts besides the bucket defaults: a JSON-style {fields} prompt (no CSV/comma/separator wording), a
#: {fields1} prompt with doubled braces and a trailing "Text:", and the Minimal "Columns in this exact order"
#: layout without {fields}.
_VECTOR_PROMPTS = {
    'json_fields': ('Extract names in {language}.\n\n{fields}\n\n{gender_instruction}\n- Extract All {entries}\n'
                    '- {relations_instruction}\n{example}\n{description_example}\nText:\n{chapter_text}'),
    'fields1': ('Return CSV rows.\n{fields1}\n- {{entries}}\n{description_mandatory}\n'
                'The translated name{description_in_language} column is in {language}.\n'
                '- REJECT "But"{description_excluded_note}\n- {name_split_example}\n'
                '- {description_name_split_example}\n- {subject_tracking_instruction}\n{{chapter_text}}\nText:'),
    'columns_line': ('You must strictly return ONLY CSV format with columns separated by commas.\n'
                     'Columns in this exact order: type,raw_name,translated_name,gender,description\n'
                     '- {relations_instruction}\n- Up to {max_names} names, {max_titles} titles, '
                     'seen {min_frequency} times; {marker} windows.\n{entries}'),
}

_ENV_FOR_CONFIG = {
    'glossary_target_language': 'GLOSSARY_TARGET_LANGUAGE',
    'custom_glossary_fields': 'GLOSSARY_CUSTOM_FIELDS',
    'custom_entry_types': 'GLOSSARY_CUSTOM_ENTRY_TYPES',
    'include_description': 'GLOSSARY_INCLUDE_DESCRIPTION',
    'include_gender_context': 'GLOSSARY_INCLUDE_GENDER_CONTEXT',
    'glossary_enable_relations_tracker': 'GLOSSARY_ENABLE_RELATIONS_TRACKER',
    'glossary_minimal_include_relations': 'GLOSSARY_MINIMAL_INCLUDE_RELATIONS',
    'glossary_relations_field_name': 'GLOSSARY_RELATIONS_FIELD',
    'glossary_placeholder_texts': 'GLOSSARY_PLACEHOLDER_TEXTS',
    'glossary_min_frequency': 'GLOSSARY_MIN_FREQUENCY',
    'glossary_max_names': 'GLOSSARY_MAX_NAMES',
    'glossary_max_titles': 'GLOSSARY_MAX_TITLES',
}


def prompt_vectors():
    """PySide6's built prompts for _VECTOR_SETTINGS x prompts x buckets (glossary_prompt_vectors.json)."""
    out = []
    for label, config in _VECTOR_SETTINGS.items():
        env = {_ENV_FOR_CONFIG[key]: value for key, value in config.items()}
        prompts = {'default': None, **_VECTOR_PROMPTS}
        for bucket, mode in GLOSSARY_MODES.items():
            for prompt_name, prompt in prompts.items():
                if prompt is None:
                    prompt = egf.DEFAULT_AUTO_GLOSSARY_PROMPT if mode == 'minimal' else egf.DEFAULT_GLOSSARY_PROMPT
                token = egf._PROMPT_SETTINGS.set(dict(env))
                try:
                    built = egf._preview_build(mode, prompt)
                finally:
                    egf._PROMPT_SETTINGS.reset(token)
                out.append({'settings': label, 'bucket': bucket, 'prompt': prompt_name, 'template': prompt,
                            'built': built})
    return {
        '_comment': 'Generated by rust/scripts/sync_prompt_profiles.py from the PySide6 prompt builders. Do not edit.',
        'settings': _VECTOR_SETTINGS,
        'vectors': out,
    }


def metadata_request_texts():
    """The literal texts MetadataTranslator._translate_fields_together adds to the batch request: the note
    appended to the system prompt when a field is a list, and the user message header."""
    import ast
    path = os.path.join(SRC, 'metadata_batch_translator.py')
    with open(path, encoding='utf-8') as handle:
        tree = ast.parse(handle.read())
    func = next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == '_translate_fields_together')
    array_note = user_header = None
    for node in ast.walk(func):
        if (isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
                and node.target.id == 'prompt_template' and isinstance(node.value, ast.Constant)):
            array_note = node.value.value
        if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'user_prompt'
                                                for t in node.targets)
                and isinstance(node.value, ast.BinOp) and isinstance(node.value.left, ast.Constant)):
            user_header = node.value.left.value
    assert isinstance(array_note, str) and isinstance(user_header, str), (array_note, user_header)
    return {'array_note': array_note, 'user_header': user_header}


def main():
    metadata = {}
    md.ensure_metadata_prompt_defaults(metadata)
    data = {
        '_comment': 'Generated by rust/scripts/sync_prompt_profiles.py from the PySide6 sources. Do not edit.',
        'translation': translation_profiles(),
        'glossary': glossary(),
        'refinement': {key: getattr(rp, const) for key, const in REFINEMENT_KEYS.items()},
        'split_marker_instruction': pd.SPLIT_MARKER_INSTRUCTION,
        'metadata_batch_prompt': metadata['metadata_batch_prompt'],
        'metadata_batch_request': metadata_request_texts(),
    }
    text = json.dumps(data, ensure_ascii=False, indent=1) + '\n'
    with open(OUT, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
    print(f"wrote {OUT} ({len(text)} chars, {len(data['translation']['order'])} translation profiles)")
    vectors = prompt_vectors()
    text = json.dumps(vectors, ensure_ascii=False, indent=1) + '\n'
    with open(VECTORS_OUT, 'w', encoding='utf-8', newline='\n') as handle:
        handle.write(text)
    print(f"wrote {VECTORS_OUT} ({len(vectors['vectors'])} built prompts)")


if __name__ == '__main__':
    main()
    if not _HAD_LOG_DIR and os.path.isdir(_LOG_DIR) and not os.listdir(_LOG_DIR):
        os.rmdir(_LOG_DIR)
