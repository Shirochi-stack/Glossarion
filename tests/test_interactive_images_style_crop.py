"""Interactive Images: ✂ Crop… of the Art style reference picture (the stored box, the file that is sent)."""
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import interactive_images_core as core  # noqa: E402


def _own(tmp_path):
    path = tmp_path / 'style.png'
    image = Image.new('RGB', (100, 50), (255, 0, 0))
    image.paste((0, 0, 255), (50, 0, 100, 50))
    image.save(path)
    return str(path), {core.STYLE_REFERENCE_KEY: core.STYLE_REFERENCE_CUSTOM, core.STYLE_REFERENCE_PATH_KEY: str(path)}


def test_the_crop_is_sent_and_the_picture_is_not_changed(tmp_path):
    path, config = _own(tmp_path)
    before = Path(path).read_bytes()
    assert core.style_reference_file(config) == path
    config[core.STYLE_REFERENCE_CROPS_KEY] = core.with_style_reference_crop({}, path, (0.5, 0, 1, 1))
    for source in (config, core.settings_from_config(config)):   # as the run reads it
        sent = core.style_reference_file(source)
        assert sent != path
        with Image.open(sent) as image:
            assert image.size == (50, 50) and image.convert('RGB').getpixel((0, 0)) == (0, 0, 255)
    assert Path(path).read_bytes() == before
    # the whole picture = no crop
    assert core.with_style_reference_crop(config[core.STYLE_REFERENCE_CROPS_KEY], path, (0, 0, 1, 1)) == {}


def test_a_replaced_picture_or_a_broken_setting_has_no_crop(tmp_path):
    path, config = _own(tmp_path)
    crops = core.with_style_reference_crop({}, path, (0.5, 0, 1, 1))
    Image.new('RGB', (300, 300), (1, 2, 3)).save(path)
    assert core.style_reference_file(dict(config, **{core.STYLE_REFERENCE_CROPS_KEY: crops})) == path
    for bad in (None, [], {'x': 1}, {core.style_reference_crop_key(path): {'box': ['a'], 'bytes': 1}}):
        assert core.style_reference_file(dict(config, **{core.STYLE_REFERENCE_CROPS_KEY: bad})) == path


def test_a_built_in_picture_keeps_its_crop_whatever_folder_the_app_unpacks_to():
    path = core.builtin_style_reference_path('halgakos_human')
    assert core.style_reference_crop_key(path) == 'builtin:' + Path(path).name


def test_expand_draws_one_new_picture_from_the_cropped_reference_and_it_can_be_selected(tmp_path):
    import base64
    from io import BytesIO

    import interactive_images_runner as runner
    from test_interactive_images_fix import Painter, _picture

    path, config = _own(tmp_path)
    config.update({'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview'})
    config[core.STYLE_REFERENCE_CROPS_KEY] = core.with_style_reference_crop({}, path, (0.5, 0, 1, 1))
    book = tmp_path / 'book'
    book.mkdir()
    painter = Painter(reply=_picture())
    results = [runner.expand_style_reference(config, str(book), client_factory=painter.factory, log=lambda _m: None)
               for _ in range(2)]
    assert [r.ok for r in results] == [True, True]
    assert [r.file for r in results] == ['art_style_expanded_1.png', 'art_style_expanded_2.png']   # none replaced
    sent = painter.sent[0]
    text, image = sent['messages'][-1]['content']
    assert text['text'] == core.placeholder_default('expand_style_reference') and sent['ratio'] == '16:9'
    with Image.open(BytesIO(base64.b64decode(image['image_url']['url'].split(',', 1)[1]))) as picture:
        assert picture.size == (50, 50)   # the crop
    assert 'expanded' not in dict(core.style_reference_options(config))
    core.set_expanded_style_reference(config, results[1].path)
    assert 'expanded' in dict(core.style_reference_options(config))
    assert core.style_reference_file(config) == core.style_reference_file(core.settings_from_config(config)) == results[1].path
    failed = runner.expand_style_reference(dict(config, interactive_images_style_reference='none'), str(book),
                                           client_factory=painter.factory, log=lambda _m: None)
    assert failed.error and len(painter.sent) == 2
