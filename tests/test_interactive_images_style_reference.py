"""Interactive Images, the Art style reference setting: one picture (None, Halgakos (human), Halgakos (full
features), Lilith, or the user's own) attached as the art style to every character reference-sheet request. A
book's own art-style images take its place; it counts against the image model's reference limit. The built-in
pictures ship in every desktop spec and in the Flet bundle's data files."""
import ast
import base64
import os
import re
import sys
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
from test_interactive_images_characters import CONFIG, Fleet, _png, book  # noqa: E402,F401

BUILTIN_FILES = ('halgakos_human.jpg', 'halgakos_features.jpg', 'lilith.jpg')


def _art_parts(fleet):
    return [r['messages'][-1]['content'] for r in fleet.of('image')]


def _sent_images(content):
    """The data URLs of the attached pictures."""
    return [p['image_url']['url'] for p in content if p['type'] == 'image_url']


def _url(path):
    """The data URL the runner sends for a picture file (re-encoded as PNG, like every reference image)."""
    import interactive_images_runner as runner

    return runner._data_url(path)


def _png_url(data):
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def _build(book, fleet, **config):
    import interactive_images_runner as runner

    logs = []
    merged = dict(CONFIG)
    merged.pop(core.STYLE_REFERENCE_KEY)          # the shared test CONFIG turns it off; these tests choose
    merged.update(config)
    # (regenerate: a second call in one test draws Hana again instead of skipping her)
    result = runner.build_character_references(merged, str(book), names=['Hana'], steps=('art',), regenerate=True,
                                               client_factory=fleet.factory, log=logs.append)
    return result, logs


# ---- the setting ----------------------------------------------------------------------------------------

def test_the_choices_their_labels_and_the_default():
    assert core.STYLE_REFERENCE_OPTIONS == (
        ('none', 'None'), ('halgakos_human', 'Halgakos (human)'), ('halgakos_features', 'Halgakos (full features)'),
        ('lilith', 'Lilith'), ('book', "Book's own image"), ('generated', 'Generated image'),
        ('custom', 'Your own image'), ('expanded', 'Expanded reference'))
    # the owner's choice: Halgakos (human) unless changed
    assert core.DEFAULTS[core.STYLE_REFERENCE_KEY] == core.STYLE_REFERENCE_DEFAULT == 'halgakos_human'
    assert core.DEFAULTS[core.STYLE_REFERENCE_PATH_KEY] == ''
    settings = core.settings_from_config({})
    assert (settings.style_reference, settings.style_reference_path) == ('halgakos_human', '')
    values = core.settings_values({core.STYLE_REFERENCE_KEY: 'Lilith', core.STYLE_REFERENCE_PATH_KEY: ' x.png '})
    assert values[core.STYLE_REFERENCE_KEY] == 'lilith' and values[core.STYLE_REFERENCE_PATH_KEY] == 'x.png'
    assert core.coerce_setting(core.STYLE_REFERENCE_KEY, 'nonsense') == 'halgakos_human'
    assert core.coerce_setting(core.STYLE_REFERENCE_KEY, 'none') == 'none'
    assert core.style_reference_label('custom') == 'Your own image'


def test_the_built_in_pictures_exist_and_are_reasonably_small_jpegs():
    from PIL import Image

    for value, _label, filename in core.STYLE_REFERENCE_BUILTINS:
        path = core.builtin_style_reference_path(value)
        assert os.path.normcase(path) == os.path.normcase(str(SRC / 'art_style_refs' / filename))
        assert core.is_reference_image(path)
        with Image.open(path) as image:
            assert image.format == 'JPEG' and 1200 <= image.width <= 1600
        assert os.path.getsize(path) < 400_000
    assert sorted(f for _v, _l, f in core.STYLE_REFERENCE_BUILTINS) == sorted(BUILTIN_FILES)
    assert core.builtin_style_reference_path('none') is None and core.builtin_style_reference_path('custom') is None


def test_the_file_to_attach_none_built_in_own_and_a_missing_own_file(tmp_path):
    assert core.style_reference_file({}) == core.builtin_style_reference_path('halgakos_human')
    assert core.style_reference_file({core.STYLE_REFERENCE_KEY: 'none'}) is None
    assert core.style_reference_file({core.STYLE_REFERENCE_KEY: 'lilith'}).endswith('lilith.jpg')
    own = tmp_path / 'mine.png'
    own.write_bytes(_png((4, 4, 4)))
    config = {core.STYLE_REFERENCE_KEY: 'custom', core.STYLE_REFERENCE_PATH_KEY: str(own)}
    assert core.style_reference_file(config) == str(own)
    assert core.style_reference_file(core.settings_from_config(config)) == str(own)
    # a moved own image, no file chosen, or a file that is no picture: nothing is attached (never an error)
    assert core.style_reference_file(dict(config, **{core.STYLE_REFERENCE_PATH_KEY: str(tmp_path / 'gone.png')})) is None
    assert core.style_reference_file({core.STYLE_REFERENCE_KEY: 'custom'}) is None
    bad = tmp_path / 'bad.png'
    bad.write_text('not a picture', encoding='utf-8')
    assert core.style_reference_file(dict(config, **{core.STYLE_REFERENCE_PATH_KEY: str(bad)})) is None


def test_books_own_image_is_the_books_cover_unless_another_picture_was_picked(tmp_path):
    folder = tmp_path / 'book'
    (folder / 'images').mkdir(parents=True)
    (folder / 'images' / 'ch1_img_1.webp').write_bytes(b'x')
    (folder / 'images' / 'cover_img_1.png').write_bytes(_png((5, 5, 5)))
    (folder / 'images' / 'ch2_img.png').write_bytes(_png((6, 6, 6)))
    (folder / 'images' / 'Glossarion_ch001_1.png').write_bytes(_png((7, 7, 7)))   # never one of the book's own
    (folder / 'images' / 'notes.txt').write_text('x', encoding='utf-8')
    images = core.book_images(str(folder))
    assert [os.path.basename(p) for p in images] == ['cover_img_1.png', 'ch1_img_1.webp', 'ch2_img.png']
    config = {core.STYLE_REFERENCE_KEY: 'book'}
    assert core.style_reference_file(config) is None                     # no book: nothing
    assert core.style_reference_file(config, str(folder)) == images[0]    # the cover by default
    refs = core.load_references(str(folder))
    core.set_book_style_image(str(folder), refs, images[2])
    core.save_references(str(folder), refs)
    assert core.load_references(str(folder))[core.STYLE_BOOK_KEY] == 'images/ch2_img.png'
    assert core.style_reference_file(config, str(folder)) == images[2]
    assert core.style_reference_file(core.settings_from_config(config), str(folder), refs) == images[2]
    (folder / 'images' / 'ch2_img.png').unlink()                          # the picked one is gone: the cover again
    assert core.style_reference_file(config, str(folder)) == images[0]
    assert core.book_images(str(tmp_path / 'empty')) == [] and core.book_style_image(None) is None


def test_book_images_come_from_the_source_epub_when_the_folder_has_none(tmp_path, monkeypatch):
    import zipfile

    import interactive_images_progress_core as ipc

    folder = tmp_path / 'book'
    folder.mkdir()
    epub = tmp_path / 'book.epub'
    with zipfile.ZipFile(epub, 'w') as zf:
        zf.writestr('OEBPS/Images/cover.jpg', _png((1, 1, 1)))
        zf.writestr('OEBPS/Images/art.png', _png((2, 2, 2)))
        zf.writestr('OEBPS/Text/art.png', _png((3, 3, 3)))                 # same name: kept apart
        zf.writestr('OEBPS/Images/Interactive_Images/Glossarion_ch001_1.png', b'x')
        zf.writestr('OEBPS/Text/ch1.xhtml', '<html/>')
    monkeypatch.setattr(ipc, 'book_source_epub', lambda output_dir: str(epub))
    names = [os.path.basename(p) for p in core.book_images(str(folder))]
    assert names == ['cover.jpg', 'art.png', 'art_2.png']
    cache = folder / core.INTERACTIVE_FOLDER / core.BOOK_IMAGES_CACHE
    assert sorted(os.listdir(cache)) == sorted(names)
    monkeypatch.setattr(ipc, 'book_source_epub', lambda output_dir: '')   # copied once: read from the copies
    assert [os.path.basename(p) for p in core.book_images(str(folder))] == names


def test_books_own_image_is_attached_to_the_art_request(book):
    (book / 'images').mkdir()
    cover = book / 'images' / 'cover.png'
    cover.write_bytes(_png((40, 50, 60)))
    fleet = Fleet()
    _build(book, fleet, **{core.STYLE_REFERENCE_KEY: 'book'})
    (content,) = _art_parts(fleet)
    assert _url(str(cover)) in _sent_images(content)


def test_books_own_image_is_attached_when_the_book_folder_is_relative(book, monkeypatch):
    # the desktop app opens a book by a path relative to its working folder: the cover was joined onto the
    # Interactive_Images folder a second time, missed, and the request went out with the text only
    (book / 'images').mkdir()
    cover = book / 'images' / 'cover.png'
    cover.write_bytes(_png((40, 50, 60)))
    monkeypatch.chdir(book.parent)
    fleet = Fleet()
    _result, logs = _build(os.path.basename(str(book)), fleet, **{core.STYLE_REFERENCE_KEY: 'book'})
    (content,) = _art_parts(fleet)
    assert _sent_images(content) == [_url(str(cover))]
    assert not any('is missing' in line for line in logs)


def test_storing_the_own_image_copies_it_and_replaces_the_previous_copy(tmp_path):
    first = tmp_path / 'a.png'
    first.write_bytes(_png((1, 2, 3)))
    folder = tmp_path / 'data' / core.STYLE_REFERENCE_FOLDER
    stored = core.store_style_reference_image(str(first), str(folder))
    assert stored == str(folder / 'art_style_reference.png') and Path(stored).read_bytes() == first.read_bytes()
    second = tmp_path / 'b.JPG'
    second.write_bytes(b'jpeg bytes')
    stored2 = core.store_style_reference_image(str(second), str(folder))
    assert stored2 == str(folder / 'art_style_reference.jpg') and sorted(os.listdir(folder)) == ['art_style_reference.jpg']
    assert core.store_style_reference_image(None, str(folder), data=b'png', ext='png').endswith('art_style_reference.png')


# ---- how it combines with the book's own art-style images -------------------------------------------------

def test_the_picture_fills_in_when_the_book_has_no_style_images_and_counts_against_the_limit():
    preset = '/abs/halgakos_human.jpg'
    refs = {'style': [], 'characters': {'Mira': ['r/m.png'], 'Hana': []}, 'generated': []}
    assert core.own_art_references(refs, 'Hana', 5, preset) == [(None, preset), ('Mira', 'r/m.png')]
    assert core.own_art_references(refs, 'Hana', 1, preset) == [(None, preset)]
    assert core.own_art_references(refs, 'Hana', 0, preset) == []
    assert core.own_art_references(refs, 'Hana', 5, None) == [('Mira', 'r/m.png')]
    # the book's own art-style images win: the setting's picture is not added next to them
    refs['style'] = ['r/style_1.png']
    assert core.own_art_references(refs, 'Hana', 5, preset) == [(None, 'r/style_1.png'), ('Mira', 'r/m.png')]
    # the chapter pictures' references are not touched by the setting
    assert core.select_references(dict(refs, style=[]), ['Mira'], 5) == [('Mira', 'r/m.png')]
    # it is listed by the editable reference line with the editable style_reference text (no fixed word)
    settings = core.settings_from_config({})
    assert core.reference_list_text([(None, preset)], settings.reference_line,
                                    core.placeholder_text(settings, 'style_reference')) == 'Image 1: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture\'s character only where the description matches'


# ---- the reference-sheet request (mocked clients: no paid request) -----------------------------------------

def test_by_default_the_reference_sheet_request_attaches_halgakos_human(book):
    fleet = Fleet()
    result, logs = _build(book, fleet)
    assert result.images == 1
    (content,) = _art_parts(fleet)
    assert [p['type'] for p in content] == ['text', 'image_url']
    builtin = _url(core.builtin_style_reference_path('halgakos_human'))
    assert _sent_images(content) == [builtin]
    assert content[0]['text'].endswith('Image 1: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture\'s character only where the description matches')
    assert content[1]['image_url']['url'] == _url(core.builtin_style_reference_path('halgakos_human'))
    assert any('art style reference Halgakos (human)' in line for line in logs)
    # the text is the owner's filled template: the same as with any other art-style image
    expected = core.reference_request_text(core.settings_from_config(CONFIG), 'Hana', 'Hana', '', [(None, 'x')])
    assert content[0]['text'] == expected


@pytest.mark.parametrize('value', ['halgakos_features', 'lilith'])
def test_each_built_in_choice_sends_its_own_picture(book, value):
    fleet = Fleet()
    _build(book, fleet, **{core.STYLE_REFERENCE_KEY: value})
    (content,) = _art_parts(fleet)
    assert _sent_images(content) == [_url(core.builtin_style_reference_path(value))]


def test_none_sends_the_request_without_a_picture(book):
    fleet = Fleet()
    _build(book, fleet, **{core.STYLE_REFERENCE_KEY: 'none'})
    (content,) = _art_parts(fleet)
    assert isinstance(content, list) and [p['type'] for p in content] == ['text'] and 'Image' not in content[0]['text']


def test_the_own_image_is_sent_and_a_missing_one_is_skipped(book, tmp_path):
    own = tmp_path / 'own_style.png'
    own.write_bytes(_png((42, 42, 42)))
    fleet = Fleet()
    _build(book, fleet, **{core.STYLE_REFERENCE_KEY: 'custom', core.STYLE_REFERENCE_PATH_KEY: str(own)})
    (content,) = _art_parts(fleet)
    assert _sent_images(content) == [_png_url(own.read_bytes())]
    gone = Fleet()
    result, _logs = _build(book, gone, **{core.STYLE_REFERENCE_KEY: 'custom',
                                          core.STYLE_REFERENCE_PATH_KEY: str(tmp_path / 'moved.png')})
    assert result.images == 1 and result.failed == 0
    assert [p['type'] for p in _art_parts(gone)[0]] == ['text']


def test_the_books_own_style_images_take_the_pictures_place(book):
    refs = core.empty_references()
    core.add_reference_image(str(book), refs, None, None, data=_png((1, 1, 1)), ext='.png')
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet)
    (content,) = _art_parts(fleet)
    assert _sent_images(content) == [_png_url(_png((1, 1, 1)))]


def test_the_picture_counts_against_the_models_reference_limit(book):
    refs = core.empty_references()
    core.add_reference_image(str(book), refs, None, 'Mira', data=_png((2, 2, 2)), ext='.png')
    core.add_reference_image(str(book), refs, None, 'Tomas', data=_png((3, 3, 3)), ext='.png')
    core.save_references(str(book), refs)
    fleet = Fleet()
    _build(book, fleet, interactive_images_max_references=2)
    (content,) = _art_parts(fleet)
    builtin = _url(core.builtin_style_reference_path('halgakos_human'))
    assert _sent_images(content) == [builtin, _png_url(_png((2, 2, 2)))]
    assert content[0]['text'].endswith('Image 1: art style reference: use only its art style (line weight, eye style, shading and colours), not its character: draw the character as described, like this picture\'s character only where the description matches\nImage 2: Mira')
    zero = Fleet()
    _build(book, zero, interactive_images_max_references=0)
    assert [p['type'] for p in _art_parts(zero)[0]] == ['text']


# ---- shipping: every desktop spec with Interactive Images, the Flet bundle and git ------------------------

def _spec_datas(text):
    found = set()
    for m in re.finditer(r"^datas\.append\(\(os\.path\.join\('art_style_refs', '([^']+)'\), 'art_style_refs'\)\)",
                         text, re.M):
        found.add(m.group(1))
    return found


def test_every_spec_that_ships_interactive_images_ships_the_pictures():
    specs = sorted(SRC.glob('*.spec'))
    assert len(specs) >= 14
    for spec in specs:
        text = spec.read_text(encoding='utf-8', errors='replace')
        tree = ast.parse(text)
        modules = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(getattr(t, 'id', '') == 'app_modules' for t in node.targets):
                modules = set(ast.literal_eval(node.value))
        if 'interactive_images_core' not in modules:
            continue
        assert _spec_datas(text) == set(BUILTIN_FILES), spec.name


def test_the_flet_bundle_and_git_keep_the_pictures():
    try:
        import tomllib
    except ImportError:  # Python 3.10
        tomllib = pytest.importorskip('tomli')
    manifest = tomllib.loads((SRC / 'mobile' / 'backend_manifest.toml').read_text(encoding='utf-8'))
    patterns = manifest['data']['files']
    matched = {p.name for pattern in patterns for p in SRC.glob(pattern)}
    assert set(BUILTIN_FILES) <= matched
    gitignore = (SRC.parent / '.gitignore').read_text(encoding='utf-8')
    assert '!src/art_style_refs/' in gitignore and '!src/art_style_refs/*.jpg' in gitignore
