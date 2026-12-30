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
