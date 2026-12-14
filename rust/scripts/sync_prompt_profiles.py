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


if __name__ == '__main__':
    main()
    if not _HAD_LOG_DIR and os.path.isdir(_LOG_DIR) and not os.listdir(_LOG_DIR):
        os.rmdir(_LOG_DIR)
