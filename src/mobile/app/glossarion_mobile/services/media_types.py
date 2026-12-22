"""The video and audio inputs (``video_media.VIDEO_EXTENSIONS`` / ``AUDIO_EXTENSIONS``) for code that is loaded before
the shared modules (``tests_host/test_video_inputs.py`` keeps the two alike)."""

from __future__ import annotations

__all__ = ["AUDIO_EXTENSIONS", "MEDIA_EXTENSIONS", "VIDEO_EXTENSIONS"]

VIDEO_EXTENSIONS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg", ".wmv", ".flv",
                    ".ogv", ".3gp")
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".mka", ".wma")
MEDIA_EXTENSIONS = VIDEO_EXTENSIONS + AUDIO_EXTENSIONS