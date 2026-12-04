"""Interactive Images, GIF mode: the video clip -> animated GIF step and the resolution / duration tables.

GUI-free and shared (desktop, headless, mobile). A GIF mode request asks a video model for a short clip; the clip
is kept (``Interactive_Images/videos/``) and converted here to the GIF the book embeds, because an EPUB can show
a GIF in every reader. Frames come from OpenCV (``cv2``, already bundled; imported lazily because the Lite builds
leave it out) and the GIF is written with Pillow; there is no ffmpeg and no subprocess.
"""

import os
import re

#: The shared resolution choices of the Video output mode and of Interactive Images (``nanogpt_video_resolution``).
VIDEO_RESOLUTIONS = ('240p', '360p', '480p', '540p', '720p', '1080p', '1440p', '2160p')
#: The label 4K stands for in the dropdowns (the stored value stays 2160p).
RESOLUTION_LABELS = {'2160p': '2160p (4K)'}
#: Clip lengths the dropdowns offer, in seconds (the stored value is the number as text).
VIDEO_DURATIONS = ('5', '10', '15', '20', '30', '60')
GIF_DEFAULT_DURATION = '5'
GIF_DEFAULT_RESOLUTION = '480p'

#: resolution height -> (frames per second, widest GIF in pixels). A GIF grows with fps x pixels x seconds, so the
#: bigger the clip the fewer frames and the narrower the picture; the cap keeps a book's GIFs a sane size.
_GIF_PROFILES = {240: (10, 320), 360: (10, 400), 480: (10, 480), 540: (9, 520), 720: (8, 560), 1080: (8, 640),
                 1440: (6, 640), 2160: (6, 640)}
#: a GIF over this many bytes is redone with fewer frames / pixels (down to MIN_WIDTH)
GIF_TARGET_BYTES = 8 * 1024 * 1024
MIN_WIDTH = 160
VIDEO_EXTENSIONS = ('.mp4', '.webm', '.mov', '.mkv', '.m4v', '.avi')


class GifConversionUnavailable(RuntimeError):
    """The build has no video decoder (OpenCV is left out of the Lite builds): the clip is kept, no GIF is made."""


def resolution_height(value, default=480):
    """The height in pixels a resolution choice means (``'720p'`` -> 720, ``'4K'`` -> 2160); ``default`` when it
    is no resolution."""
    text = str(value or '').strip().lower()
    if text in ('4k', 'uhd'):
        return 2160
    if text in ('2k', 'qhd'):
        return 1440
    digits = re.sub(r'\D', '', text)
    return int(digits) if digits else int(default)


def coerce_resolution(value, default=GIF_DEFAULT_RESOLUTION):
    """``value`` as one of :data:`VIDEO_RESOLUTIONS` (the nearest one when it is another height)."""
    text = str(value or '').strip().lower()
    if text in VIDEO_RESOLUTIONS:
        return text
    height = resolution_height(text, resolution_height(default))
    return min(VIDEO_RESOLUTIONS, key=lambda item: (abs(int(item[:-1]) - height), int(item[:-1])))


def coerce_duration(value, default=GIF_DEFAULT_DURATION):
    """The clip length as the whole seconds text of :data:`VIDEO_DURATIONS` ('5', '10s', 5.0 ...); ``default``
    for anything else."""
    digits = re.sub(r'[^0-9.]', '', str(value if value is not None else '')).split('.')[0]
    return digits if digits and int(digits) > 0 else str(default)


def gif_profile(resolution):
    """``(fps, max_width)`` of the GIF for a clip resolution."""
    height = resolution_height(resolution)
    key = min(_GIF_PROFILES, key=lambda item: abs(item - height))
    return _GIF_PROFILES[key]


def clamp_to_supported(resolution, supported, log=None, route=''):
    """``resolution`` itself when ``supported`` lists it, else the nearest supported one with a log line (a route
    that cannot do a height falls back; it never fails the request)."""
    supported = tuple(supported or ())
    if not supported or resolution in supported:
        return resolution
    height = resolution_height(resolution)
    nearest = min(supported, key=lambda item: (abs(resolution_height(item) - height), resolution_height(item)))
    if log is not None:
        log(f"ℹ️ {route or 'the video route'} cannot make {resolution}; using {nearest}")
    return nearest


#: the message a GIF run stops with before any paid request when the build cannot convert clips
NO_GIF_CONVERSION_MESSAGE = "GIF mode needs OpenCV; this build has none (the Lite builds leave it out)"


def gif_conversion_available():
    """True when OpenCV imports (the clip -> GIF step can run). Checked before a GIF run sends any paid video
    request: without it every clip would be paid for and no GIF made."""
    try:
        import cv2  # noqa: F401
    except Exception:   # ImportError, or a broken native library
        return False
    return True


def is_video_file(path):
    return os.path.splitext(str(path or ''))[1].lower() in VIDEO_EXTENSIONS


def _read_frames(video_path, fps, max_width, max_frames):
    try:
        import cv2
    except Exception as exc:   # ImportError, or a broken native library
        raise GifConversionUnavailable(f"GIF conversion is not available in this build ({exc}); the video is kept") from exc
    from PIL import Image

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("the video could not be opened")
        source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0) or 24.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1.0, source_fps / float(fps))
        frames, index, next_pick = [], 0, 0.0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index + 1e-9 >= next_pick:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = Image.fromarray(frame)
                if image.width > max_width:
                    height = max(2, int(round(image.height * max_width / float(image.width))))
                    image = image.resize((int(max_width), height), Image.LANCZOS)
                frames.append(image)
                next_pick += step
                if max_frames and len(frames) >= max_frames:
                    break
            index += 1
        if not frames:
            raise RuntimeError(f"no frames could be read from the video ({total} reported)")
        return frames, source_fps / step if step else float(fps)
    finally:
        capture.release()


def _write_gif(frames, gif_path, fps):
    duration = max(20, int(round(1000.0 / max(1.0, fps))))
    tmp = gif_path + '.tmp'
    first, rest = frames[0], frames[1:]
    first.convert('P', palette=0, colors=256).save(tmp, format='GIF', save_all=True, loop=0, duration=duration,
                                                   optimize=True, disposal=2,
                                                   append_images=[frame.convert('P', palette=0, colors=256)
                                                                  for frame in rest])
    os.replace(tmp, gif_path)
    return os.path.getsize(gif_path)


def video_to_gif(video_path, gif_path, resolution=GIF_DEFAULT_RESOLUTION, *, fps=None, max_width=None,
                 max_frames=None, max_bytes=GIF_TARGET_BYTES, log=None):
    """Convert the clip at ``video_path`` to the animated GIF ``gif_path`` (looping). The frame rate and width come
    from ``resolution`` (:func:`gif_profile`) unless given; a GIF over ``max_bytes`` is redone smaller (fewer frames,
    then fewer pixels) so a book stays a sane size. Returns ``{'path', 'frames', 'fps', 'width', 'bytes'}``.

    Raises :class:`GifConversionUnavailable` when the build has no OpenCV, ``RuntimeError`` for a clip that cannot
    be read."""
    profile_fps, profile_width = gif_profile(resolution)
    fps = float(fps or profile_fps)
    width = int(max_width or profile_width)
    attempt = 0
    while True:
        frames, real_fps = _read_frames(video_path, fps, width, max_frames)
        size = _write_gif(frames, gif_path, real_fps)
        info = {'path': gif_path, 'frames': len(frames), 'fps': round(real_fps, 2), 'width': frames[0].width,
                'bytes': size}
        if size <= max_bytes or (width <= MIN_WIDTH and fps <= 4) or attempt >= 6:
            if size > max_bytes and log is not None:
                log(f"⚠️ the GIF is {size // 1024} KB, over the {max_bytes // 1024} KB target, and cannot shrink more")
            return info
        attempt += 1
        if attempt % 2:
            fps = max(4.0, fps * 0.75)
        else:
            width = max(MIN_WIDTH, int(width * 0.8))
        if log is not None:
            log(f"ℹ️ the GIF is {size // 1024} KB; trying {fps:.0f} fps at {width}px wide")
