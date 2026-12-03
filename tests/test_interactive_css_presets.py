"""Interactive styles: the 23 built-in presets (Halgakos Rose, 12 general + 10 fantasy / leveling-system ones) are scoped under
.glx-, CSS-only and degrade without animation; scope_css rewrites and cleans; user presets; the preview document
(GUI-free)."""
import re
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import interactive_css_presets as presets  # noqa: E402

EXPECTED = ('Halgakos Rose', 'Classic Book', 'Dark Fantasy', 'Cyberpunk Neon', 'LitRPG Status Window', 'Romance Pastel', 'Wuxia Ink',
            'Gothic Horror', 'Sci-Fi HUD', 'Minimal Modern', 'Royal Court', 'Cozy Slice-of-Life', 'Retro Terminal',
            'Arcane Runes', "Dragon's Hoard", 'Elven Grove', "Necromancer's Grimoire", 'Celestial Starfall',
            'Level Up Burst', 'Quest Log', 'Dungeon System', 'Skill Tree Glow', 'Guild Card')
FANTASY_AND_LEVELING = EXPECTED[13:]  # Halgakos Rose first, then the 12 general ones
ANIMATED = ('Halgakos Rose',) + FANTASY_AND_LEVELING


def _selectors(css):
    """Every selector of the stylesheet (keyframe frame selectors and @property rules excluded)."""
    text = re.sub(r'/\*.*?\*/', '', css, flags=re.S)
    out = []
    for prelude, body in presets._parse_blocks(text):
        if prelude.startswith(('@keyframes', '@property')):
            continue
        if prelude.startswith(('@media', '@supports')):
            out.extend(_selectors(body))
            continue
        out.extend(s.strip() for s in presets._split_top(prelude, ','))
    return out


def test_compact_dropdown_choice_is_none_until_a_style_is_picked():
    assert presets.style_choice({}) == ''
    assert presets.style_choice({presets.PRESET_KEY: 'Halgakos Rose'}) == ''          # styles off: None
    on = {presets.ENABLED_KEY: True, presets.PRESET_KEY: 'Halgakos Rose'}
    assert presets.style_choice(on) == 'Halgakos Rose'
    assert presets.style_choice_updates('Halgakos Rose') == {presets.ENABLED_KEY: True,
                                                            presets.PRESET_KEY: 'Halgakos Rose'}
    assert presets.style_choice_updates(presets.NO_STYLE) == {presets.ENABLED_KEY: False}
    assert presets.style_choice_updates('') == {presets.ENABLED_KEY: False}


def test_builtin_presets():
    assert presets.BUILTIN_PRESET_NAMES == EXPECTED
    assert set(presets.BUILTIN_PRESETS) == set(EXPECTED)
    assert len(FANTASY_AND_LEVELING) == 10


@pytest.mark.parametrize("name", ANIMATED)
def test_new_presets_animate_with_defined_keyframes_only_when_motion_is_allowed(name):
    css = presets.BUILTIN_PRESETS[name]
    media = css.split('@media (prefers-reduced-motion: no-preference)', 1)[1]
    assert 'animation' in media                                  # every new preset moves, somewhere
    defined = set(re.findall(r'@keyframes\s+([\w-]+)', css))
    used = set()
    for value in re.findall(r'animation(?:-name)?\s*:\s*([^;]+);', css):
        used.update(re.findall(r'glx-[\w-]+', value))
    assert used and used <= defined, used - defined
    assert 'url(' not in css and '@import' not in css


@pytest.mark.parametrize("name", EXPECTED)
def test_builtin_preset_is_scoped_and_css_only(name):
    css = presets.BUILTIN_PRESETS[name]
    assert presets.css_problems(css) == []                       # scope_css has nothing to change
    scoped, warnings = presets.scope_css(css)
    assert warnings == [] and presets.scope_css(scoped) == (scoped, [])
    for selector in _selectors(css):
        assert selector.startswith('.glx-'), selector
    for keyframes in re.findall(r'@keyframes\s+([\w-]+)', css):
        assert keyframes.startswith('glx-'), keyframes
    lowered = css.lower()
    for banned in ('url(http', '@import', 'javascript:', 'expression(', '<script'):
        assert banned not in lowered
    # animations only inside the reduced-motion query; the static look is complete without them
    outside = re.sub(r'@media \(prefers-reduced-motion: no-preference\) \{.*\}\s*$', '', css, flags=re.S)
    assert 'animation' not in outside
    assert '@media (prefers-reduced-motion: no-preference)' in css
    for cls in ('glx-status-window', 'glx-system-message', 'glx-dialogue', 'glx-figure', 'glx-illustration',
                'glx-reveal'):
        assert cls in presets.defined_classes(css)
    assert '.glx-status-window tr:hover td' in css and 'nth-child(even)' in css
    assert 'glx-book' not in presets.assignable_classes(css) and 'glx-dialogue' in presets.assignable_classes(css)


def test_scope_css_rewrites_unscoped_rules_and_strips_unsafe_parts():
    css, warnings = presets.scope_css(
        '@import url(evil.css); body { color: red; background: url(http://x/y.png); } '
        'p, .glx-a > b { color: blue } html body h1 { x: y } div { behavior: url(x.htc); width: expression(1) } '
        'a { color: javascript:alert(1) } @keyframes spin { from { opacity: 0 } to { opacity: 1 } } '
        '.x { animation: spin 1s } @font-face { font-family: z; src: url(z.ttf) } '
        '@media (max-width: 600px) { p { margin: 0 } }')
    assert '@import' not in css and 'http' not in css and 'expression' not in css and 'behavior' not in css
    assert 'javascript' not in css and '@font-face' not in css
    assert '.glx-book {\n  color: red;\n}' in css
    assert '.glx-book p, .glx-a > b {' in css
    assert '.glx-book h1 {' in css
    assert '@keyframes glx-spin' in css and 'animation: glx-spin 1s' in css
    assert '@media (max-width: 600px) {\n  .glx-book p {' in css
    assert presets.css_problems(css) == []
    assert any('glx-spin' in w for w in warnings) and any('@import' in w for w in warnings)


def test_extract_css_block():
    assert presets.extract_css_block("Sure!\n```css\n.glx-a { x: y }\n```\nmore") == ".glx-a { x: y }"
    assert presets.extract_css_block("```\n.glx-b {}\n```") == ".glx-b {}"
    assert presets.extract_css_block(".glx-c {}") == ".glx-c {}"


def test_user_presets_are_stored_scoped_and_listed_after_builtins():
    config = {}
    name, warnings = presets.save_user_preset(config, 'Pirate', 'p { color: brown }')
    assert name == 'Pirate' and warnings
    assert presets.user_presets(config)['Pirate'].startswith('.glx-book p {')
    assert presets.preset_names(config) == list(EXPECTED) + ['Pirate']
    assert presets.unique_preset_name(config, 'Pirate') == 'Pirate 2'
    with pytest.raises(ValueError):
        presets.save_user_preset(config, 'Classic Book', '.glx-a {}')
    config[presets.PRESET_KEY] = 'Pirate'
    assert presets.active_preset_name(config) == 'Pirate'
    assert presets.delete_user_preset(config, 'Pirate')
    assert presets.active_preset_name(config) == presets.DEFAULT_PRESET


def test_book_stylesheet_is_its_own_file(tmp_path):
    path, warnings = presets.write_book_stylesheet(str(tmp_path), presets.BUILTIN_PRESETS['Sci-Fi HUD'])
    assert path == str(tmp_path / 'Interactive_Images' / 'glossarion_interactive.css') and warnings == []
    assert presets.read_book_stylesheet(str(tmp_path)).startswith('/*') is False  # comments are not kept
    assert '.glx-status-window' in presets.read_book_stylesheet(str(tmp_path))
    assert presets.remove_book_stylesheet(str(tmp_path)) and not Path(path).exists()


def test_preview_document_has_every_sample_part_and_no_script():
    html = presets.preview_document(presets.BUILTIN_PRESETS['LitRPG Status Window'])
    assert '<script' not in html.lower()
    for part in ('<h1>', '<h2>', 'class="glx-dialogue"', 'class="glx-status-window"', '<ul>', '<blockquote>',
                 'class="glx-reveal"', '<details><summary>', 'class="glx-scene-break"', 'class="glx-letter"',
                 'class="glx-figure"', 'data:image/svg+xml;base64,', 'class="glx-system-message"',
                 'class="glx-system-message glx-glow"'):   # the level-up line
        assert part in html, part
    assert html.count('<tr>') == 7  # header + 6 rows


def test_preset_names_for_new_and_duplicate():
    config = {}
    assert presets.preset_name_for_request(config, "  cozy   rainy night in the city ") == "Cozy Rainy Night In"
    assert presets.preset_name_for_request(config, "") == "My Style"
    assert presets.duplicate_name(config, "Classic Book") == "Classic Book copy"
    presets.save_user_preset(config, "Classic Book copy", ".glx-book p { color: red; }")
    assert presets.duplicate_name(config, "Classic Book") == "Classic Book copy 2"

# ---- paged readers (Calibre, Apple Books...): the page takes the style's colors, nothing splits across pages ----

@pytest.mark.parametrize('name', EXPECTED)
def test_the_written_stylesheet_paints_the_whole_page_in_the_styles_colors(tmp_path, name):
    css = presets.BUILTIN_PRESETS[name]
    path, warnings = presets.write_book_stylesheet(str(tmp_path), css)
    written = Path(path).read_text(encoding='utf-8')
    book = re.search(r'(?m)^\.glx-book \{\n(.*?)\n\}', presets.scope_css(css)[0], re.S).group(1)
    background = re.search(r'background-color: ([^;]+);', book).group(1)
    color = re.search(r'(?<!-)color: ([^;]+);', book).group(1)
    assert not warnings
    scoped = presets.scope_css(css)[0]
    assert written == scoped + presets.page_rule(scoped) + presets.dark_reader_rules(scoped)
    assert f"html, body {{\n  background-color: {background};\n  color: {color};\n}}\n" in written
    # outside .glx- classes: only the page rule and the dark-theme copies Glossarion makes
    outside = [s for s in _selectors(written) if not s.startswith('.glx-')]
    assert outside[:2] == ['html', 'body']
    assert all(s.startswith(presets.DARK_READER_ROOT) for s in outside[2:])


def test_page_rule_takes_the_last_glx_book_colors_and_ignores_images_and_other_rules():
    css = (".glx-book { background-color: #111; color: #eee; }\n"
           ".glx-dialogue { background-color: #fff; color: #000; }\n"
           ".glx-book { background: #222 url(petal.png); }\n"
           ".glx-book, .glx-figure { background: rgb(1, 2, 3) !important; }\n")
    assert presets.page_rule(css) == "html, body {\n  background-color: rgb(1, 2, 3);\n  color: #eee;\n}\n"
    assert presets.page_rule(".glx-dialogue { color: red; }") == ''
    assert presets.page_rule('') == ''


def test_page_colors_are_the_last_glx_book_background_and_text_color_or_none():
    css = ".glx-book { background-color: #102030; color: #eee; }\n.glx-book { background: #405060; }"
    assert presets.page_colours(css) == ('#405060', '#eee')
    assert presets.page_colours(".glx-book { background-image: linear-gradient(#000, #111); }") == (None, None)
    assert presets.page_colours('') == (None, None)
    assert presets.page_colours(presets.scope_css(presets.BUILTIN_PRESETS['Halgakos Rose'])[0]) == ('#1f1418', '#f6e7ea')


def test_stylesheet_text_is_the_scoped_style_plus_the_reader_rules_a_book_file_holds(tmp_path):
    css = presets.BUILTIN_PRESETS['Classic Book']
    text, warnings = presets.stylesheet_text(css)
    scoped = presets.scope_css(css)[0]
    assert not warnings and text == scoped + presets.reader_rules(scoped)
    path, _ = presets.write_book_stylesheet(str(tmp_path), css)
    with open(path, encoding='utf-8') as handle:
        assert handle.read() == text


def test_a_user_style_written_to_a_book_also_gets_its_page_rule(tmp_path):
    path, warnings = presets.write_book_stylesheet(str(tmp_path), "body { background: #102030; color: #f0f0f0; }")
    written = Path(path).read_text(encoding='utf-8')
    assert warnings == ["Scoped 'body' as '.glx-book'"]
    assert "html, body {\n  background-color: #102030;\n  color: #f0f0f0;\n}\n" in written
    assert "html:root body .glx-book {\n  color: #f0f0f0 !important;\n" in written


# ---- reader dark themes (Lithium): every color the style sets survives the theme's own !important colors ----

def test_dark_reader_rules_copy_every_color_with_important_and_a_text_fill():
    css = presets.scope_css(".glx-book { color: #eee; background-color: #111; line-height: 2; }\n"
                            ".glx-dialogue { color: #222; background-color: #fde; background-image: linear-gradient(#fff, #fcd); }\n"
                            ".glx-status-window { background-color: #333; background-size: 200% 100%; }\n"
                            ".glx-figure { margin: 1em; }\n"
                            "@media (prefers-reduced-motion: no-preference) { .glx-sfx { color: red; } }\n")[0]
    rules = presets.dark_reader_rules(css)
    assert rules == (
        "html:root body {\n  background-color: #111 !important;\n  background-image: linear-gradient(#111, #111) !important;\n"
        "  color: #eee !important;\n  -webkit-text-fill-color: #eee;\n}\n"
        "html:root body .glx-book {\n  color: #eee !important;\n  -webkit-text-fill-color: #eee;\n"
        "  background-color: #111 !important;\n  background-image: linear-gradient(#111, #111) !important;\n}\n"
        # the dialogue bubble keeps its dark text and its own gradient
        "html:root body .glx-dialogue {\n  color: #222 !important;\n  -webkit-text-fill-color: #222;\n"
        "  background-color: #fde !important;\n  background-image: linear-gradient(#fff, #fcd) !important;\n}\n"
        # a background with its own size / position gets no one-color layer (it would move with them)
        "html:root body .glx-status-window {\n  background-color: #333 !important;\n}\n"
        "html:root body a {\n  -webkit-text-fill-color: currentColor;\n}\n")
    assert presets.dark_reader_rules(".glx-figure { margin: 1em; }") == ''


@pytest.mark.parametrize('name', EXPECTED)
def test_every_preset_color_has_a_dark_theme_copy_in_the_same_order(name):
    scoped = presets.scope_css(presets.BUILTIN_PRESETS[name])[0]
    copies = presets.dark_reader_rules(scoped)
    colored = []
    for prelude, body in presets._parse_blocks(scoped):
        if body is None or prelude.startswith('@'):
            continue
        props = {d.split(':', 1)[0].strip() for d in presets._split_top(body, ';') if ':' in d}
        if props & {'color', 'background-color', 'background-image'}:
            colored.append(', '.join(f"{presets.DARK_READER_ROOT} {s.strip()}" for s in presets._split_top(prelude, ',')))
    copied = [prelude for prelude, body in presets._parse_blocks(copies) if body is not None][1:-1]   # page, links
    assert copied == colored
    for prelude, body in presets._parse_blocks(copies):
        for decl in presets._split_top(body, ';'):
            prop = decl.split(':', 1)[0].strip()
            if prop in ('color', 'background-color', 'background-image'):
                assert decl.strip().endswith('!important'), (name, prelude, decl)
        if 'color: ' in body and ' color:' in ' ' + body:
            assert '-webkit-text-fill-color' in body or 'currentColor' in body


@pytest.mark.parametrize('name', EXPECTED)
def test_boxes_stay_on_one_page_and_pictures_fit_a_page(name):
    css = re.sub(r'/\*.*?\*/', '', presets.BUILTIN_PRESETS[name], flags=re.S)   # "Dragon's" would open a quote
    rules = {prelude: body for prelude, body in presets._parse_blocks(css) if body is not None}
    for selector in ('.glx-status-window', '.glx-system-message', '.glx-dialogue', '.glx-letter', '.glx-book details',
                     '.glx-figure'):
        assert 'break-inside: avoid' in rules[selector], (name, selector)
    assert 'break-after: avoid' in rules['.glx-book h1, .glx-book h2, .glx-book h3']
    illustration = rules['.glx-illustration']
    assert 'max-height: 92vh' in illustration and 'width: auto' in illustration and 'max-width: 100%' in illustration


def test_halgakos_rose_sound_effects_tremble_endlessly_and_subtly():
    css = presets.BUILTIN_PRESETS['Halgakos Rose']
    frames = re.search(r'@keyframes glx-sfx-shake \{(.*?)\n\}', css, re.S).group(1)
    assert 'scale' not in frames                                        # the line keeps its size
    moves = [abs(float(v)) for v in re.findall(r'(-?[\d.]+)px', frames)]
    tilts = [abs(float(v)) for v in re.findall(r'rotate\((-?[\d.]+)deg\)', frames)]
    assert moves and max(moves) <= 1 and tilts and max(tilts) <= 0.5
    # never a rest: every step between keyframes moves, and the steps are spread over the whole cycle
    stops = [float(v) for v in re.findall(r'([\d.]+)%', frames)]
    assert max(b - a for a, b in zip(stops, stops[1:])) <= 12.5
    transforms = re.findall(r'transform: ([^;]+);', frames)
    assert all(a != b for a, b in zip(transforms, transforms[1:]))
    assert re.search(r'animation: glx-sfx-shake [\d.]+s linear infinite', css) and 'glx-sfx-pop' not in css


# ---- glx-reveal writes a paragraph out one line at a time ----------------------------------------------------------

def test_scope_css_keeps_the_styles_own_custom_properties_only():
    css = ("@property --glx-line { syntax: '<number>'; inherits: false; initial-value: 0; }\n"
           "@property --theme { syntax: '<color>'; inherits: true; initial-value: red; }\n")
    scoped, warnings = presets.scope_css(css)
    assert scoped == "@property --glx-line {\n  syntax: '<number>';\n  inherits: false;\n  initial-value: 0;\n}\n"
    assert warnings == ["Removed '@property' block"]


@pytest.mark.parametrize('name', EXPECTED)
def test_every_preset_reveals_line_by_line_with_the_one_sweep_wipe_as_fallback(name):
    scoped, warnings = presets.scope_css(presets.BUILTIN_PRESETS[name])
    assert not warnings
    assert '@property --glx-line' in scoped and '@property --glx-wipe' in scoped
    per, lines = presets.LINE_REVEAL_SECONDS_PER_LINE, presets.LINE_REVEAL_MAX_LINES
    # the line counter steps once per line while the wipe sweeps once per line: the two stay in step
    assert (f"animation: glx-lines {per * lines:g}s steps({lines}, end) 1 both, "
            f"glx-line-wipe {per}s linear {lines} both") in scoped
    assert scoped.index('animation: glx-reveal 2.4s') < scoped.index('@supports (mask-size: 1lh)')   # fallback first
    support = scoped[scoped.index('@supports (mask-size: 1lh)'):]
    assert support.index('@media (prefers-reduced-motion: no-preference)') < support.index('.glx-reveal')
    for prop in ('mask-image', 'mask-size', 'mask-position', 'mask-repeat'):
        assert f"-webkit-{prop}:" in support and f"\n      {prop}:" in support


@pytest.mark.parametrize('name,top', [('Sci-Fi HUD', '0.45em'), ('Dungeon System', 'calc(0.45em + 1px)')])
def test_presets_that_type_out_system_messages_print_them_line_by_line_below_the_padding(name, top):
    scoped = presets.scope_css(presets.BUILTIN_PRESETS[name])[0]
    support = scoped[scoped.index('@supports (mask-size: 1lh)'):]
    assert '.glx-reveal, .glx-system-message {' in support
    assert f".glx-system-message {{\n      --glx-reveal-top: {top};\n    }}" in support
    assert 'calc(var(--glx-reveal-top, 0px) + var(--glx-line) * 1lh)' in support
