"""Interactive Images, GIF mode (Media: Images / GIFs / Mixed): the selection of GIF chapters (two skip ranges, GIF wins
in Mixed), the shared core and runner (video model, kept clips in videos/, GIF written where the image goes, reference
images still from the image model), the shared video settings and resolution list, the editable GIF prompt, the
progress views' Image / GIF labels and counts, and the desktop dialog."""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
SRC = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("GLOSSARION_HTTP_LOG", "0")

import interactive_images_core as core  # noqa: E402
import interactive_images_media as iim  # noqa: E402
import interactive_images_progress_core as ipc  # noqa: E402
import interactive_images_runner as runner  # noqa: E402
import prompt_defaults as pd  # noqa: E402

cv2 = pytest.importorskip("cv2", reason="GIF conversion needs OpenCV")

CHAPTER = ('<html><head><title>Ch {n}</title></head><body>\n<h1>Chapter {n}</h1>\n'
           '<p>Mira walked to the lantern gate in chapter {n}.</p>\n<p>The gate was open.</p>\n</body></html>')
PLAN = ('{"images": [{"after_paragraph": 1, "quote": "Mira walked", "characters": [], "prompt": "a lantern gate"}],'
        ' "classes": []}')
CONFIG = {'model': 'gpt-test', 'interactive_images_image_model': 'gemini-3-pro-image-preview',
          'interactive_images_video_model': 'seedance-video', 'interactive_images_reference_auto': False,
          'interactive_images_skip_without_glossary': False}
PNG = None


def _png():
    from io import BytesIO
    from PIL import Image
    buffer = BytesIO()
    Image.new('RGB', (32, 32), (200, 30, 30)).save(buffer, format='PNG')
    return buffer.getvalue()


def _make_mp4(path, frames=12, size=(64, 48)):
    import numpy as np
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 12.0, size)
    for i in range(frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 20) % 255
        frame[:, : (i * 5) % size[0] + 1, 1] = 200
        writer.write(frame)
    writer.release()
    return str(path)


def _book(tmp_path, count=10, name='Lantern'):
    out = tmp_path / name
    out.mkdir()
    entries = {}
    for n in range(1, count + 1):
        file = f'response_{n:03d}_ch{n}.html'
        (out / file).write_text(CHAPTER.format(n=n), encoding='utf-8')
        entries[str(n)] = {'actual_num': n, 'output_file': file, 'status': 'completed'}
    (out / 'translation_progress.json').write_text(json.dumps({'chapters': entries}), encoding='utf-8')
    return out


def _key(n):
    return f'response_{n:03d}_ch{n}.html'


class _Client:
    """A fake of every request kind: text answers the plan, image returns PNG bytes, video returns a marker for a
    real small mp4 saved the way the API client saves a download (outside the book)."""

    def __init__(self, kind, log, scratch):
        self.kind, self.log, self.scratch = kind, log, scratch
        self.tls = SimpleNamespace()

    def _get_thread_local_client(self):
        return self.tls

    def send(self, messages, temperature=None, max_tokens=None, context=None):
        self.log.append((self.kind, messages, context))
        if self.kind == 'text':
            return PLAN, 'stop'
        if self.kind == 'image':
            self.tls._last_generated_image_bytes = _png()
            return '[GENERATED_IMAGE:none]', 'stop'
        path = _make_mp4(Path(self.scratch) / f'generated_media_{len(self.log)}.mp4')
        return f'[GENERATED_VIDEO:{path}]', 'stop'


def _factory(log, scratch):
    return lambda kind, model, config, output_dir: _Client(kind, log, scratch)


def _run(out, config, log, scratch, **kwargs):
    logs = []
    result = runner.run_interactive_images(dict(config), str(out), client_factory=_factory(log, scratch),
                                           log=logs.append, **kwargs)
    return result, logs


def _kinds(log):
    return [entry[0] for entry in log]


def _chapter_numbers(log, kind):
    """The chapters whose scene went to a request of ``kind`` (the scene prompt names its chapter)."""
    return [entry for entry in log if entry[0] == kind]


# ---- the Media setting and the two skip ranges ---------------------------------------------------------------

def test_media_defaults_to_images_and_normalizes():
    assert core.DEFAULTS['interactive_images_media'] == 'images'
    assert core.settings_from_config({}).media == 'images'
    assert core.normalize_media('GIFs (experimental, expensive)') == 'gifs'
    assert core.normalize_media('Mixed (experimental, expensive)') == 'mixed'
    assert core.normalize_media('nonsense') == 'images' and core.normalize_media(None) == 'images'
    assert [value for value, _label in core.MEDIA_OPTIONS] == ['images', 'gifs', 'mixed']
    assert all('experimental' in label for value, label in core.MEDIA_OPTIONS if value != 'images')


def test_the_gif_range_reuses_the_parser_with_its_own_keys_and_seed(tmp_path):
    key = core.GIF_SKIP_RANGE_KEY
    assert key == 'interactive_images_gif_skip_range' and core.GIF_SKIP_RANGE_MAX_KEY == key + '_max'
    assert core.DEFAULTS[key] == '' and core.DEFAULTS[key + '_max'] == ''
    assert core.skip_range_values('10', key) == {key: 10, key + '_max': ''}
    assert core.skip_range_values('8-12', key) == {key: 8, key + '_max': 12}
    assert core.skip_range_values('', key) == {key: '', key + '_max': ''}
    assert core.skip_range_values('x', key) is None
    assert core.skip_range_text({key: 8, key + '_max': 12}, key) == '8-12'
    assert core.skip_range({key: 4}, key) == (4, 4) and core.skip_range({}, key) == (1, 1)
    assert core.skip_range_is_set({key: 4}, key) and not core.skip_range_is_set({}, key)
    assert not core.skip_range_is_set({key: ''}, key)
    book = tmp_path / 'My Book'
    # the image seed is what books were already planned with; the GIF seed differs
    assert core.skip_range_seed(str(book)) == int.from_bytes(
        hashlib.sha256(b"skip-range:My Book").digest()[:8], 'big')
    assert core.skip_range_seed(str(book), 'gif') != core.skip_range_seed(str(book))
    keys = [f'c{n}' for n in range(80)]
    image = core.skip_range_picks(keys, 3, 7, core.skip_range_seed(str(book)))
    gif = core.skip_range_picks(keys, 3, 7, core.skip_range_seed(str(book), 'gif'))
    assert image != gif   # not in lockstep


def _plan(media, image=(1, 1), gif=(1, 1), gif_set=False, count=12, folder='Book'):
    keys = [f'c{n}' for n in range(1, count + 1)]
    return keys, core.plan_media(keys, media, image, gif, gif_set, folder)


def test_images_mode_is_the_image_range_only():
    keys, plan = _plan('images', image=(3, 3), gif=(2, 2), gif_set=True)
    assert [k for k in keys if plan[k] == 'image'] == ['c1', 'c4', 'c7', 'c10']
    assert 'gif' not in plan.values() and plan['c2'] == ''
    keys, plan = _plan('images')
    assert set(plan.values()) == {'image'}   # both blank: images everywhere (today)


def test_gifs_mode_the_gif_range_decides():
    keys, plan = _plan('gifs', gif=(1, 1))
    assert set(plan.values()) == {'gif'}      # blank = every chapter
    keys, plan = _plan('gifs', image=(2, 2), gif=(4, 4), gif_set=True)
    assert [k for k in keys if plan[k] == 'gif'] == ['c1', 'c5', 'c9']
    assert 'image' not in plan.values()       # the image range does not apply


def test_mixed_gif_every_tenth_chapter_instead_of_an_image():
    keys, plan = _plan('mixed', image=(1, 1), gif=(10, 10), gif_set=True, count=25)
    assert [k for k in keys if plan[k] == 'gif'] == ['c1', 'c11', 'c21']
    assert all(plan[k] == 'image' for k in keys if plan[k] != 'gif')   # images everywhere else
    # a blank GIF range in Mixed is NO GIFs (not every chapter)
    keys, plan = _plan('mixed', image=(1, 1), gif=(1, 1), gif_set=False)
    assert set(plan.values()) == {'image'}
    # the GIF wins where both ranges pick the same chapter; chapters in neither stay left out
    keys, plan = _plan('mixed', image=(2, 2), gif=(4, 4), gif_set=True, count=12)
    assert plan['c1'] == 'gif' and plan['c5'] == 'gif' and plan['c9'] == 'gif'
    assert plan['c3'] == 'image' and plan['c7'] == 'image' and plan['c11'] == 'image'
    assert plan['c2'] == '' and plan['c4'] == '' and plan['c6'] == ''


# ---- shared video settings, resolutions, the prompt ----------------------------------------------------------------

def test_video_settings_are_the_video_output_modes_keys():
    assert core.VIDEO_DURATION_KEY == 'nanogpt_video_duration' and core.VIDEO_RESOLUTION_KEY == 'nanogpt_video_resolution'
    s = core.settings_from_config({})
    assert (s.video_duration, s.video_resolution) == ('5', '480p')             # never set: a GIF is 5 s
    s = core.settings_from_config({'nanogpt_video_duration': '10', 'nanogpt_video_resolution': '1080p'})
    assert (s.video_duration, s.video_resolution) == ('10', '1080p')           # the Video mode's own keys
    assert core.coerce_setting('nanogpt_video_resolution', '4K') == '2160p'
    assert core.coerce_setting('nanogpt_video_duration', '10s') == '10'
    assert core.coerce_setting('nanogpt_video_resolution', '600p') in iim.VIDEO_RESOLUTIONS


def test_resolution_list_is_the_common_set_in_the_shared_schema():
    assert iim.VIDEO_RESOLUTIONS == ('240p', '360p', '480p', '540p', '720p', '1080p', '1440p', '2160p')
    assert '5' in iim.VIDEO_DURATIONS
    import settings_schema
    spec = settings_schema.spec('nanogpt_video_resolution')
    assert tuple(spec.choices) == iim.VIDEO_RESOLUTIONS
    assert spec.default == '720p'                                              # the Video mode keeps its default
    assert settings_schema.spec('nanogpt_video_duration').default == '60'
    assert settings_schema.spec('interactive_images_media').default == 'images'


def test_route_that_cannot_do_a_resolution_clamps_with_a_log_line():
    lines = []
    assert iim.clamp_to_supported('2160p', ('360p', '720p', '1080p'), lines.append, 'NanoGPT video') == '1080p'
    assert iim.clamp_to_supported('240p', ('360p', '720p'), lines.append) == '360p'
    assert iim.clamp_to_supported('720p', ('360p', '720p'), lines.append) == '720p'
    assert len(lines) == 2 and 'cannot make 2160p' in lines[0]
    from unified_api_client import UnifiedClient
    assert UnifiedClient._clamp_nanogpt_video_resolution('720p') == '720p'
    assert UnifiedClient._clamp_nanogpt_video_resolution('2160p') == '1080p'
    assert UnifiedClient._clamp_nanogpt_video_resolution('240p') == '360p'
    assert UnifiedClient._clamp_nanogpt_video_resolution('540p') == '480p'


def test_default_gif_prompt_is_short_and_follows_the_owners_direction():
    text = pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT
    assert len(text) < 400
    for needle in ('action and scenery only', 'voiceover', 'camera', 'fourth-wall'):
        assert needle in text
    import re
    used = set(re.findall(r'\{(\w+)\}', text))
    assert used <= set(core.GIF_PLACEHOLDERS)
    assert core.builtin_profile_texts(1)['gif'] == text


def test_gif_prompt_is_a_profile_field_saved_per_profile():
    fields, keys = core.InteractiveImagesProfiles.FIELDS, core.InteractiveImagesProfiles.RUNTIME_KEYS
    assert len(fields) == len(keys)
    assert keys[fields.index('gif')] == 'interactive_images_gif_prompt'
    owner = SimpleNamespace(config={})
    profiles = core.InteractiveImagesProfiles(owner)
    texts = dict(profiles.texts)
    texts['gif'] = 'Slow pan over {scene_prompt}'
    assert profiles.save('Motion', texts) in (None, ())
    assert owner.config['interactive_images_gif_prompt'] == 'Slow pan over {scene_prompt}'
    assert core.settings_from_config(owner.config).gif_prompt == 'Slow pan over {scene_prompt}'
    assert core.profile_texts_for_run(owner.config)['gif'] == 'Slow pan over {scene_prompt}'
    # an older stored profile without the field gets the default; a blank prompt reads as the default
    old = {'planner': 'p', 'image_system': '', 'image': 'i', 'css': 'c', 'per_chapter': '1'}
    cleaned = core.InteractiveImagesProfiles(SimpleNamespace(config={}))._clean_set(old, core.builtin_profile_texts(1))
    assert cleaned['gif'] == pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT
    assert core.settings_from_config({'interactive_images_gif_prompt': '  '}).gif_prompt == \
        pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT
    assert 'duration' in core.prompt_placeholder_values('gif', {})


# ---- the converter -----------------------------------------------------------------------------------------------

def test_video_to_gif_writes_a_looping_animated_gif(tmp_path):
    from PIL import Image
    video = _make_mp4(tmp_path / 'clip.mp4', frames=24)
    gif = tmp_path / 'clip.gif'
    info = iim.video_to_gif(video, str(gif), '240p')
    assert gif.is_file() and info['frames'] > 1 and info['bytes'] == gif.stat().st_size
    with Image.open(gif) as image:
        assert image.format == 'GIF' and getattr(image, 'n_frames', 1) == info['frames']
        assert image.info.get('loop') == 0
    assert iim.gif_profile('240p')[0] >= iim.gif_profile('2160p')[0]
    assert iim.gif_profile('2160p')[1] <= 640


def test_video_to_gif_without_opencv_says_so_and_keeps_the_video(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'cv2', None)
    with pytest.raises(iim.GifConversionUnavailable):
        iim.video_to_gif(str(tmp_path / 'x.mp4'), str(tmp_path / 'x.gif'))


# ---- the runner ---------------------------------------------------------------------------------------------------

def test_gif_mode_makes_a_video_clip_keeps_it_and_embeds_the_gif(tmp_path):
    out = _book(tmp_path, 2)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    config = dict(CONFIG, interactive_images_media='gifs', nanogpt_video_duration='5',
                  nanogpt_video_resolution='240p')
    log = []
    result, logs = _run(out, config, log, scratch)
    assert result.failed == 0 and result.completed == 2 and result.gifs == 2, logs
    folder = out / 'Interactive_Images'
    assert (folder / 'Glossarion_ch001_1.gif').is_file() and (folder / 'Glossarion_ch002_1.gif').is_file()
    assert not list(folder.glob('*.png'))                                  # no still image was drawn
    assert sorted(p.name for p in (folder / 'videos').iterdir()) == ['Glossarion_ch001_1.mp4',
                                                                       'Glossarion_ch002_1.mp4']
    assert list(scratch.iterdir()) == []                                   # the client's own copy was moved
    assert 'image' not in _kinds(log) and _kinds(log).count('video') == 2
    request = next(entry for entry in log if entry[0] == 'video')
    assert request[2] == runner.VIDEO_CONTEXT
    text = request[1][-1]['content'][0]['text']
    assert text.startswith('Animate this scene as a 5-second clip.') and 'a lantern gate' in text
    html = (out / _key(1)).read_text(encoding='utf-8')
    assert 'Interactive_Images/Glossarion_ch001_1.gif' in html
    assert '<video' not in html and '.mp4' not in html
    progress = json.loads((folder / 'interactive_images_progress.json').read_text(encoding='utf-8'))
    record = progress['chapters'][_key(1)]['images'][0]
    assert record['media'] == 'gif' and record['video'] == 'videos/Glossarion_ch001_1.mp4'
    assert record['file'] == 'Glossarion_ch001_1.gif' and record['status'] == 'completed'


def test_gif_mode_sends_the_reference_image_made_by_the_image_model(tmp_path):
    out = _book(tmp_path, 1)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    refs = core.load_references(str(out))
    core.add_generated_image(str(out), refs, 'Mira', _png(), 'png')
    core.save_references(str(out), refs)
    plan = ('{"images": [{"after_paragraph": 1, "quote": "Mira walked", "characters": ["Mira"], '
            '"prompt": "Mira at the gate"}], "classes": []}')
    config = dict(CONFIG, interactive_images_media='gifs', interactive_images_max_references=5)
    log = []

    class _Planner(_Client):
        def send(self, messages, **kwargs):
            if self.kind == 'text':
                self.log.append((self.kind, messages, kwargs.get('context')))
                return plan, 'stop'
            return super().send(messages, **kwargs)

    runner.run_interactive_images(dict(config), str(out), client_factory=lambda kind, m, c, o: _Planner(kind, log, scratch),
                                  log=lambda _m: None)
    video = next(entry for entry in log if entry[0] == 'video')
    parts = video[1][-1]['content']
    assert [p['type'] for p in parts] == ['text', 'image_url']              # one reference, the route takes one
    assert parts[1]['image_url']['url'].startswith('data:image/png;base64,')


def test_images_mode_is_unchanged_and_never_makes_a_video_client(tmp_path):
    out = _book(tmp_path, 2)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    made = []

    def factory(kind, model, config, output_dir):
        made.append(kind)
        return _Client(kind, log, scratch)

    log = []
    result = runner.run_interactive_images(dict(CONFIG), str(out), client_factory=factory, log=lambda _m: None)
    assert result.completed == 2 and result.gifs == 0 and result.images == 2
    assert 'video' not in made and not (out / 'Interactive_Images' / 'videos').exists()
    assert (out / 'Interactive_Images' / 'Glossarion_ch001_1.png').is_file()
    progress = json.loads((out / 'Interactive_Images' / 'interactive_images_progress.json').read_text(encoding='utf-8'))
    assert 'media' not in progress['chapters'][_key(1)]['images'][0]


def test_gif_mode_without_a_video_model_stops_with_a_clear_error(tmp_path):
    out = _book(tmp_path, 1)
    config = dict(CONFIG, interactive_images_media='gifs', interactive_images_video_model='')
    log = []
    result, logs = _run(out, config, log, tmp_path)
    assert result.errors == ['no video model'] and not log
    assert any('needs a video model' in line for line in logs)
    # the main model counts when it is a video model by name
    config['model'] = 'seedance-video'
    assert core.resolve_video_model(config, core.settings_from_config(config)) == 'seedance-video'


def test_gif_skip_range_decides_the_gif_chapters_and_the_views_agree(tmp_path):
    out = _book(tmp_path, 7)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    config = dict(CONFIG, interactive_images_media='gifs', interactive_images_gif_skip_range=3,
                  nanogpt_video_resolution='240p')
    log = []
    result, logs = _run(out, config, log, scratch)
    assert result.failed == 0
    folder = out / 'Interactive_Images'
    assert sorted(p.name for p in folder.glob('*.gif')) == ['Glossarion_ch001_1.gif', 'Glossarion_ch004_1.gif',
                                                            'Glossarion_ch007_1.gif']
    assert any('skip range GIF 3' in line for line in logs)
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(config))
    rows = ipc.image_rows(model)
    assert [row.media for row in rows] == ['gif', '', '', 'gif', '', '', 'gif']
    assert [row.status for row in rows] == ['completed', 'skipped', 'skipped', 'completed', 'skipped', 'skipped',
                                            'completed']
    assert 'Skip Range (Skipped)' in rows[1].display
    stats = ipc.image_stats(model, rows)
    assert (stats['gifs'], stats['images'], stats['still_images']) == (3, 3, 0)
    assert stats['gif_chapters'] == 3 and stats['image_chapters'] == 0


def test_mixed_mode_a_gif_every_third_chapter_instead_of_the_image(tmp_path):
    out = _book(tmp_path, 7)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    config = dict(CONFIG, interactive_images_media='mixed', interactive_images_gif_skip_range=3,
                  nanogpt_video_resolution='240p')
    log = []
    result, logs = _run(out, config, log, scratch)
    assert result.failed == 0 and result.completed == 7
    folder = out / 'Interactive_Images'
    assert sorted(p.name for p in folder.glob('*.gif')) == ['Glossarion_ch001_1.gif', 'Glossarion_ch004_1.gif',
                                                            'Glossarion_ch007_1.gif']
    assert sorted(p.name for p in folder.glob('*.png')) == [f'Glossarion_ch00{n}_1.png' for n in (2, 3, 5, 6)]
    assert _kinds(log).count('video') == 3 and _kinds(log).count('image') == 4
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(config))
    rows = ipc.image_rows(model)
    assert [row.media for row in rows] == ['gif', 'image', 'image', 'gif', 'image', 'image', 'gif']
    stats = ipc.image_stats(model, rows)
    assert (stats['gifs'], stats['still_images'], stats['images']) == (3, 4, 7)
    assert all('🎞' in rows[i].display for i in (0, 3, 6)) and all('🖼' in rows[i].display for i in (1, 2))
    # both ranges blank in Mixed: images everywhere, no GIFs
    config2 = dict(CONFIG, interactive_images_media='mixed')
    rules = ipc.glossary_skip_rules(config2)
    assert rules['gif_range_set'] is False
    model2 = ipc.open_progress(str(_book(tmp_path, 4, name='Other')), rules)
    assert {row.media for row in ipc.image_rows(model2)} == {'image'}


def test_a_chapter_switching_from_a_gif_to_an_image_drops_its_clip(tmp_path):
    out = _book(tmp_path, 1)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    gif_config = dict(CONFIG, interactive_images_media='gifs', nanogpt_video_resolution='240p')
    _run(out, gif_config, [], scratch)
    folder = out / 'Interactive_Images'
    assert (folder / 'videos' / 'Glossarion_ch001_1.mp4').is_file()
    _run(out, dict(CONFIG), [], scratch, keys=[_key(1)])
    assert (folder / 'Glossarion_ch001_1.png').is_file() and not (folder / 'Glossarion_ch001_1.gif').exists()
    assert not list((folder / 'videos').glob('*'))


def test_deleting_a_chapters_images_deletes_its_videos_too(tmp_path):
    out = _book(tmp_path, 1)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    config = dict(CONFIG, interactive_images_media='gifs', nanogpt_video_resolution='240p')
    _run(out, config, [], scratch)
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(config))
    rows = ipc.image_rows(model)
    assert len(ipc.videos_for_rows(str(out), rows)) == 1
    gallery = ipc.gallery_images(model)
    assert gallery[0].media == 'gif' and gallery[0].video.endswith('Glossarion_ch001_1.mp4')
    ipc.delete_entries(str(out), [_key(1)])
    folder = out / 'Interactive_Images'
    assert not (folder / 'Glossarion_ch001_1.gif').exists() and not list((folder / 'videos').glob('*'))


def test_fix_image_refuses_a_gif(tmp_path):
    out = _book(tmp_path, 1)
    folder = out / 'Interactive_Images'
    folder.mkdir()
    (folder / 'Glossarion_ch001_1.gif').write_bytes(b'GIF89a')
    result = runner.fix_image(dict(CONFIG), str(out), 'Glossarion_ch001_1.gif', 'make it brighter',
                              log=lambda _m: None)
    assert 'cannot be fixed' in result.error


# ---- EPUB: only the GIFs are embedded ----------------------------------------------------------------------------

def test_epub_lists_the_gifs_and_never_the_videos_folder(tmp_path):
    import epub_converter
    out = _book(tmp_path, 1)
    folder = out / 'Interactive_Images'
    (folder / 'videos').mkdir(parents=True)
    (folder / 'Glossarion_ch001_1.gif').write_bytes(b'GIF89a')
    (folder / 'videos' / 'Glossarion_ch001_1.mp4').write_bytes(b'\x00\x00\x00\x18ftypmp42')
    (out / _key(1)).write_text('<html><body><img src="Interactive_Images/Glossarion_ch001_1.gif"/></body></html>',
                               encoding='utf-8')
    compiler = object.__new__(epub_converter.EPUBCompiler)
    compiler.output_dir = str(out)
    compiler.log = lambda _m: None
    assert compiler._interactive_image_files() == ['Glossarion_ch001_1.gif']
    assert core.is_interactive_image_src('Interactive_Images/Glossarion_ch001_1.gif')
    assert core.GENERATED_IMAGE_RE.match('Glossarion_ch001_1.gif')


# ---- the client's own video settings (no process-wide environment) ----------------------------------------------

def test_the_video_client_carries_its_own_duration_and_resolution(monkeypatch):
    import unified_api_client

    class Fake:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setattr(unified_api_client, 'UnifiedClient', Fake)
    config = dict(CONFIG, nanogpt_video_duration='5', nanogpt_video_resolution='540p')
    client = runner._default_client_factory('video', 'nan/seedance-video', config, '.')
    assert client._force_video_output_mode is True
    assert client._forced_video_duration == '5s' and client._forced_video_resolution == '540p'
    assert not getattr(client, '_force_image_output_mode', False)
    image = runner._default_client_factory('image', 'gemini-3-pro-image-preview', config, '.')
    assert not getattr(image, '_force_video_output_mode', False) and image._force_image_output_mode is True
    monkeypatch.undo()
    # the real client reads them before the process environment and never asks for a still
    real = object.__new__(unified_api_client.UnifiedClient)
    real._force_video_output_mode = True
    assert real._video_output_mode_enabled() is True and real._image_output_mode_enabled() is False
    assert runner.video_aspect('3:4') == '9:16' and runner.video_aspect('16:9') == '16:9'
    assert runner.video_aspect('auto') == '' and runner.video_aspect('4:3') == '1:1'


# ---- the desktop settings dialog, the shared settings, the progress panel ---------------------------------------

def _qt():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


@pytest.fixture
def delete_widgets():
    """Close and delete every window a test built (Linux CI crashes at exit otherwise)."""
    app = _qt()
    from PySide6.QtCore import QCoreApplication, QEvent
    before = list(app.topLevelWidgets())
    yield app
    for widget in app.topLevelWidgets():
        if any(widget is known for known in before):
            continue
        widget.hide()
        widget.deleteLater()
    for _ in range(3):
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _owner(config=None):
    owner = SimpleNamespace(config=dict(config or {}), logs=[])
    owner.save_config = lambda show_message=False: True
    owner.append_log = owner.logs.append
    return owner


def test_dialog_media_dropdown_ranges_and_video_settings(tmp_path, delete_widgets, monkeypatch):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QMessageBox

    owner = _owner()
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    combo = dialog.media_combo
    assert [combo.itemText(i) for i in range(combo.count())] == [label for _v, label in core.MEDIA_OPTIONS]
    assert combo.currentText() == 'Images'
    assert 'experimental' in combo.itemText(1) and 'expensive' in combo.itemText(2)
    # Images: the image range only; GIFs: the GIF range only; Mixed: both
    visible = lambda widget: not widget.isHidden()   # noqa: E731 (the dialog itself is not shown)
    assert visible(dialog.image_range_widget) and not visible(dialog.gif_range_widget)
    assert not visible(dialog.video_widget)
    combo.setCurrentText(core.MEDIA_OPTIONS[1][1])
    assert not visible(dialog.image_range_widget) and visible(dialog.gif_range_widget) and visible(dialog.video_widget)
    combo.setCurrentText(core.MEDIA_OPTIONS[2][1])
    assert visible(dialog.image_range_widget) and visible(dialog.gif_range_widget)
    from PySide6.QtWidgets import QLabel
    assert dialog.image_range_widget.findChildren(QLabel)[0].text() == 'Image skip range:'
    assert dialog.gif_range_widget.findChildren(QLabel)[0].text() == 'GIF skip range:'
    # the GIF range field
    edit = dialog.gif_skip_range_edit
    edit.setText('12 - 8')
    edit.editingFinished.emit()
    assert edit.text() == '12'
    edit.setText('8 – 12')
    edit.editingFinished.emit()
    assert edit.text() == '8-12'
    dialog.video_model_combo.setEditText('seedance-video')
    dialog.apply_settings()
    config = owner.config
    assert config['interactive_images_media'] == 'mixed' and config['interactive_images_video_model'] == 'seedance-video'
    assert config[core.GIF_SKIP_RANGE_KEY] == 8 and config[core.GIF_SKIP_RANGE_MAX_KEY] == 12
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda *a, **k: errors.append(a[1:]))
    edit.setText('2.5')
    dialog._save_all()
    assert errors == [("Invalid Input", "Please enter a valid number for GIF skip range")]
    assert config[core.GIF_SKIP_RANGE_KEY] == 8                               # nothing saved
    # the key pool redirect next to the video model, and the GIF prompt tab
    assert dialog.video_keys_btn is not None and 'Video Keys' in dialog.video_keys_btn.text()
    assert 'gif' in dialog.editors and dialog.editors['gif'].toPlainText() == pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT
    assert dialog.editor_texts()['gif'] == pd.DEFAULT_INTERACTIVE_IMAGES_GIF_PROMPT
    # an existing setting shows in a new dialog
    second = ixg.InteractiveImagesDialog(_owner({'interactive_images_media': 'gifs',
                                                 'interactive_images_gif_skip_range': 5}), None,
                                         output_dir=str(tmp_path))
    assert second.media_combo.currentText().startswith('GIFs') and second.gif_skip_range_edit.text() == '5'


def test_video_duration_and_resolution_are_shared_with_other_settings(tmp_path, delete_widgets):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QComboBox

    owner = _owner()
    # Other Settings' two combos (as other_settings builds them), stored on the owner
    owner.video_duration_combo = QComboBox()
    owner.video_duration_combo.addItems(['5', '10', '15', '20', '30', '60'])
    owner.video_resolution_combo = QComboBox()
    owner.video_resolution_combo.addItems(list(iim.VIDEO_RESOLUTIONS))
    owner.nanogpt_video_duration_var = '60'                                    # the Video mode's own default
    owner.nanogpt_video_resolution_var = '720p'
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    owner._interactive_images_dialog = dialog
    # nobody chose anything: the dialog shows the GIF default and Other Settings keeps the Video mode's own values
    assert dialog.video_duration_combo.currentText() == '5' and dialog.video_resolution_combo.currentText() == '480p'
    assert owner.video_duration_combo.currentText() == '5'   # (the test's combo was never synced: untouched)
    assert (owner.nanogpt_video_duration_var, owner.nanogpt_video_resolution_var) == ('60', '720p')
    assert [dialog.video_resolution_combo.itemText(i) for i in range(dialog.video_resolution_combo.count())] == \
        list(iim.VIDEO_RESOLUTIONS)
    # Interactive Images -> Other Settings
    dialog.video_duration_combo.setCurrentText('10')
    dialog.video_resolution_combo.setCurrentText('1080p')
    assert owner.nanogpt_video_duration_var == '10' and owner.nanogpt_video_resolution_var == '1080p'
    assert owner.config['nanogpt_video_duration'] == '10' and owner.config['nanogpt_video_resolution'] == '1080p'
    assert owner.video_duration_combo.currentText() == '10' and owner.video_resolution_combo.currentText() == '1080p'
    # Other Settings -> Interactive Images (the handlers set the owner variable, then sync)
    owner.nanogpt_video_duration_var = '15'
    owner.nanogpt_video_resolution_var = '2160p'
    ixg.sync_video_widgets(owner)
    assert dialog.video_duration_combo.currentText() == '15' and dialog.video_resolution_combo.currentText() == '2160p'
    assert core.settings_from_config(owner.config).video_resolution in iim.VIDEO_RESOLUTIONS
    owner._interactive_images_dialog = None


def test_other_settings_resolution_combo_lists_the_shared_set():
    source = (SRC / 'other_settings.py').read_text(encoding='utf-8')
    assert '["240p", "360p", "480p", "540p", "720p", "1080p", "1440p", "2160p"]' in source
    assert 'self.video_duration_combo = duration_combo' in source and 'self.video_resolution_combo = vid_res_combo' in source


def test_media_dropdown_is_not_on_the_quick_controls_or_the_progress_manager(tmp_path, delete_widgets):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QComboBox, QLabel, QWidget

    folder = _book(tmp_path, 3)
    owner = _owner()
    window = QWidget()
    window._pm_set_tab_count = lambda name, text=None: None
    panel = ixg.ImagesFilePanel(owner, window, str(folder))
    for root in (panel, panel.quick_controls):
        assert not hasattr(root, 'media_combo')
        assert not any('GIFs' in combo.itemText(i) for combo in root.findChildren(QComboBox)
                       for i in range(combo.count()))
        assert not any(label.text().startswith('Media') for label in root.findChildren(QLabel))
        assert not any(c.currentText() in iim.VIDEO_RESOLUTIONS for c in root.findChildren(QComboBox))
    panel.deleteLater()
    window.deleteLater()


def test_progress_panel_labels_images_and_gifs_and_counts_each(tmp_path, delete_widgets):
    import interactive_images_gui as ixg
    from PySide6.QtWidgets import QWidget

    folder = _book(tmp_path, 6)
    owner = _owner({'interactive_images_media': 'mixed', 'interactive_images_gif_skip_range': 3})
    window = QWidget()
    window._pm_set_tab_count = lambda name, text=None: None
    panel = ixg.ImagesFilePanel(owner, window, str(folder))
    panel.refresh(force=True)
    assert [row.media for row in panel._rows] == ['gif', 'image', 'image', 'gif', 'image', 'image']
    assert '🎞' in panel.list.item(0).text() and '🖼' in panel.list.item(1).text()
    assert panel.list.item(0).toolTip().startswith('GIF')
    assert 'GIFs: 0' in panel.total_label.text() and 'Images: 0' in panel.total_label.text()
    # a book that holds built records: the counts are told apart
    entries = {_key(1): {'chapter': 1, 'status': 'completed', 'images': [
                   {'file': 'Glossarion_ch001_1.gif', 'status': 'completed', 'media': 'gif'}]},
               _key(2): {'chapter': 2, 'status': 'completed', 'images': [
                   {'file': 'Glossarion_ch002_1.png', 'status': 'completed'},
                   {'file': 'Glossarion_ch002_2.png', 'status': 'completed'}]}}
    model = panel.model
    model.data = {'chapters': entries}
    stats = ipc.image_stats(model, ipc.image_rows(model))
    assert (stats['gifs'], stats['still_images'], stats['images']) == (1, 2, 3)
    # the setting changes while the panel is open: the rows follow
    owner.config['interactive_images_media'] = 'images'
    panel.refresh()
    assert {row.media for row in panel._rows} == {'image'}
    panel.deleteLater()
    window.deleteLater()


# ---- review fixes: the shared defaults, the Images-mode save, Mixed without a video model, the clip kept ---------

def test_unchosen_video_mode_defaults_do_not_become_the_gif_length():
    # a desktop settings save writes the Video mode's own 60 s / 720p into the config whether or not anyone chose it
    saved = {'nanogpt_video_duration': '60', 'nanogpt_video_resolution': '720p'}
    s = core.settings_from_config(saved)
    assert (s.video_duration, s.video_resolution) == ('5', '480p')
    # the same values picked on purpose (either screen marks the key) count
    chosen = dict(saved)
    core.mark_video_chosen(chosen, core.VIDEO_DURATION_KEY)
    s = core.settings_from_config(chosen)
    assert (s.video_duration, s.video_resolution) == ('60', '480p')            # only the marked key
    core.mark_video_chosen(chosen, core.VIDEO_RESOLUTION_KEY)
    assert core.settings_from_config(chosen).video_resolution == '720p'
    # any other value is a choice
    assert core.settings_from_config({'nanogpt_video_duration': '10'}).video_duration == '10'


def test_dialog_shows_and_runner_reads_the_same_clip_settings_on_a_real_owner(tmp_path, delete_widgets):
    import interactive_images_gui as ixg
    owner = _owner({'nanogpt_video_duration': '60', 'nanogpt_video_resolution': '720p'})
    owner.nanogpt_video_duration_var = '60'
    owner.nanogpt_video_resolution_var = '720p'
    dialog = ixg.InteractiveImagesDialog(owner, None, output_dir=str(tmp_path))
    shown = (dialog.video_duration_combo.currentText(), dialog.video_resolution_combo.currentText())
    read = core.settings_from_config(owner.config)
    assert shown == ('5', '480p') == (read.video_duration, read.video_resolution)
    # saving in Images mode never writes the Video output mode's values
    dialog.media_combo.setCurrentText('Images')
    dialog.apply_settings()
    assert owner.config['nanogpt_video_duration'] == '60' and owner.config['nanogpt_video_resolution'] == '720p'
    assert (owner.nanogpt_video_duration_var, owner.nanogpt_video_resolution_var) == ('60', '720p')
    assert core.VIDEO_CHOSEN_KEY not in owner.config
    # picking 60 s on purpose in the dialog is a choice: the runner reads 60
    dialog.video_duration_combo.setCurrentText('10')
    dialog.video_duration_combo.setCurrentText('60')
    assert core.settings_from_config(owner.config).video_duration == '60'
    assert core.settings_from_config(owner.config).video_resolution == '480p'


def test_other_settings_change_is_a_choice_for_gif_mode():
    pytest.importorskip("PySide6")
    # in its own process: importing other_settings leaves Qt state that changes later widget tests
    import subprocess
    code = (
        "import interactive_images_core as core, other_settings\n"
        "from types import SimpleNamespace\n"
        "owner = SimpleNamespace(config={'nanogpt_video_duration': '60', 'nanogpt_video_resolution': '720p'})\n"
        "other_settings._sync_interactive_images_video(owner, 'nanogpt_video_resolution')\n"
        "s = core.settings_from_config(owner.config)\n"
        "print(s.video_duration, s.video_resolution)\n")
    env = dict(os.environ, PYTHONPATH=str(SRC), QT_QPA_PLATFORM='offscreen', GLOSSARION_HTTP_LOG='0')
    done = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, timeout=120)
    assert done.stdout.split()[-2:] == ['5', '720p'], done.stdout + done.stderr


def test_mixed_with_a_blank_gif_range_needs_no_video_model(tmp_path):
    out = _book(tmp_path, 2)
    config = dict(CONFIG, interactive_images_media='mixed', interactive_images_video_model='', model='gpt-test')
    log = []
    result, logs = _run(out, config, log, tmp_path)
    assert not result.errors and 'video' not in _kinds(log) and 'image' in _kinds(log)
    assert not any('needs a video model' in line for line in logs)
    # a GIF range that picks a chapter does need it
    out2 = _book(tmp_path, 2, name='Lantern2')
    result, logs = _run(out2, dict(config, interactive_images_gif_skip_range=1), [], tmp_path)
    assert result.errors == ['no video model']


def test_a_clip_whose_gif_conversion_failed_is_still_exportable_and_logged(tmp_path, monkeypatch):
    out = _book(tmp_path, 1)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()

    def broken(*args, **kwargs):
        raise RuntimeError('unreadable clip')

    monkeypatch.setattr(iim, 'video_to_gif', broken)
    config = dict(CONFIG, interactive_images_media='gifs', nanogpt_video_resolution='240p')
    result, logs = _run(out, config, [], scratch)
    assert (out / 'Interactive_Images' / 'videos' / 'Glossarion_ch001_1.mp4').is_file()
    assert any('clip is kept as' in line and 'unreadable clip' in line for line in logs)
    assert any('Glossarion_ch001_1.mp4' in line and 'was kept' in line for line in logs)   # where the clip is
    # a chapter that has another completed GIF lists the clip of the failed one too (a record with a video)
    entry = {'chapter': 1, 'status': 'completed', 'images': [
        {'file': '', 'status': 'failed', 'media': 'gif', 'video': 'videos/Glossarion_ch001_1.mp4'}]}
    import dataclasses
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(config))
    row = dataclasses.replace(ipc.image_rows(model)[0], entry=entry)
    assert len(ipc.open_targets(str(out), row)['videos']) == 1


def test_gif_mode_without_opencv_refuses_before_any_paid_request(tmp_path, monkeypatch):
    out = _book(tmp_path, 1)
    monkeypatch.setattr(iim, 'gif_conversion_available', lambda: False)
    config = dict(CONFIG, interactive_images_media='gifs')
    log = []
    result, logs = _run(out, config, log, tmp_path)
    assert result.errors == ['no gif conversion'] and not log
    assert any('needs OpenCV' in line for line in logs)
    # the dropdown says so too (both apps read core.media_options)
    labels = dict(core.media_options())
    assert labels['images'] == 'Images' and 'needs OpenCV' in labels['gifs'] and 'needs OpenCV' in labels['mixed']
    assert core.normalize_media(labels['gifs']) == 'gifs' and core.normalize_media(labels['mixed']) == 'mixed'


def test_failed_chapter_keeps_its_clip_listed_and_a_retry_converts_it_without_a_new_request(tmp_path, monkeypatch):
    out = _book(tmp_path, 1)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    real = iim.video_to_gif

    def broken(*args, **kwargs):
        raise RuntimeError('unreadable clip')

    monkeypatch.setattr(iim, 'video_to_gif', broken)
    config = dict(CONFIG, interactive_images_media='gifs', nanogpt_video_resolution='240p')
    log = []
    result, logs = _run(out, config, log, scratch)
    assert result.failed == 1 and _kinds(log).count('video') == 1
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(config))
    row = ipc.image_rows(model)[0]
    assert row.status == 'failed'
    assert [os.path.basename(p) for p in ipc.videos_for_rows(str(out), [row])] == ['Glossarion_ch001_1.mp4']
    # the retry converts the kept clip: no second paid video request
    monkeypatch.setattr(iim, 'video_to_gif', real)
    log.clear()
    result, logs = _run(out, config, log, scratch, keys=[_key(1)])
    assert result.completed == 1 and _kinds(log).count('video') == 0, logs
    assert any('reusing the kept clip' in line for line in logs)
    assert (out / 'Interactive_Images' / 'Glossarion_ch001_1.gif').is_file()
    assert (out / 'Interactive_Images' / 'videos' / 'Glossarion_ch001_1.mp4').is_file()


def test_text_check_rejection_keeps_the_paid_clips(tmp_path, monkeypatch):
    out = _book(tmp_path, 1)
    scratch = tmp_path / 'scratch'
    scratch.mkdir()
    real = core.check_text_unchanged

    def final_check_fails(original, latest):   # the check after the GIFs are placed
        return (False, 'test') if '.gif' in str(latest) else real(original, latest)

    monkeypatch.setattr(core, 'check_text_unchanged', final_check_fails)
    config = dict(CONFIG, interactive_images_media='gifs', nanogpt_video_resolution='240p')
    result, logs = _run(out, config, [], scratch)
    assert result.rejected == 1, logs
    assert (out / 'Interactive_Images' / 'videos' / 'Glossarion_ch001_1.mp4').is_file()
    model = ipc.open_progress(str(out), ipc.glossary_skip_rules(config))
    assert len(ipc.videos_for_rows(str(out), ipc.image_rows(model))) == 1


def test_nanogpt_gif_client_sends_the_reference_image_and_logs_its_clamp(monkeypatch):
    import unified_api_client as uac

    sent = {}

    class Stop(Exception):
        pass

    def post(url, json=None, **kwargs):
        sent.update(json)
        raise Stop()

    import requests
    monkeypatch.setattr(requests, 'post', post)
    client = object.__new__(uac.UnifiedClient)
    monkeypatch.setattr(uac.UnifiedClient, '_is_stop_requested', lambda self: False)
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'a gate'},
                                             {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}}]}]
    notes = []
    client._force_video_output_mode = True
    client._forced_video_duration, client._forced_video_resolution = '5s', '2160p'
    client._video_log = notes.append
    with pytest.raises(Exception):
        client._send_nanogpt_video(messages, 'nan/seedance-video', 'http://x', 'k', 'r')
    assert sent['imageDataUrl'] == 'data:image/png;base64,AAAA' and sent['resolution'] == '1080p'
    assert any('using 1080p' in note for note in notes) and any('image-to-video' in note for note in notes)
    # the Video output mode sends no image, and its resolution from the shared list is clamped too
    sent.clear()
    plain = object.__new__(uac.UnifiedClient)
    monkeypatch.setenv('NANOGPT_VIDEO_RESOLUTION', '2160p')
    with pytest.raises(Exception):
        plain._send_nanogpt_video(messages, 'nan/seedance-video', 'http://x', 'k', 'r')
    assert 'imageDataUrl' not in sent and sent['resolution'] == '1080p'
    sent.clear()
    monkeypatch.setenv('NANOGPT_VIDEO_RESOLUTION', '720p')
    with pytest.raises(Exception):
        plain._send_nanogpt_video(messages, 'nan/seedance-video', 'http://x', 'k', 'r')
    assert sent['resolution'] == '720p'


def test_nanogpt_gif_client_shrinks_a_large_reference_image(monkeypatch):
    import unified_api_client as uac

    sent = {}

    def post(url, json=None, **kwargs):
        sent.update(json)
        raise RuntimeError('stop')

    import requests
    monkeypatch.setattr(requests, 'post', post)
    monkeypatch.setattr(uac.UnifiedClient, '_is_stop_requested', lambda self: False)
    monkeypatch.setattr(uac.UnifiedClient, '_shrink_nanogpt_image_data_url',
                        lambda self, url, force_webp=False: 'data:image/webp;base64,SMALL')
    client = object.__new__(uac.UnifiedClient)
    client._force_video_output_mode = True
    client._forced_video_duration, client._forced_video_resolution = '5s', '480p'
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': 'a gate'},
                                             {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,BIG'}}]}]
    with pytest.raises(Exception):
        client._send_nanogpt_video(messages, 'nan/seedance-video', 'http://x', 'k', 'r')
    assert sent['imageDataUrl'] == 'data:image/webp;base64,SMALL'
