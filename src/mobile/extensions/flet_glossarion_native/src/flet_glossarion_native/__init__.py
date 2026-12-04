from flet_glossarion_native.documents import (
    DEFAULT_MODE_CHAIN,
    DocumentError,
    DocumentScope,
)
from flet_glossarion_native.draggable_sheet import DraggableSheet, native_widgets_available
from flet_glossarion_native.native import DESKTOP_METHODS, DESKTOP_PLATFORMS, EXTENSION_VERSION, GlossarionNative, desktop_build
from flet_glossarion_native.tap_away import TapAway
from flet_glossarion_native.navigation_drawer import NavigationDrawer
from flet_glossarion_native.web_pages import NATIVE_MAX_PAGES, WEB_PAGES_VERSION, WebPageError
from flet_glossarion_native.types import (
    CHANNEL_JOBS_ACTION,
    CHANNEL_JOBS_DONE,
    CHANNEL_JOBS_PROGRESS,
    DEFAULT_NOTIFICATION_CHANNELS,
    JOB_SERVICE_NOTIFICATION_ID,
    BackgroundTaskEvent,
    BackgroundTaskEventType,
    DocumentEvent,
    DocumentEventType,
    ForegroundEvent,
    ForegroundEventType,
    NotificationAction,
    NotificationButton,
    NotificationChannel,
    NotificationEvent,
    NotificationImportance,
    ShareEvent,
    SharedItem,
    SharedItemKind,
    WebPageEvent,
    WebPageEventType,
)

__version__ = EXTENSION_VERSION

__all__ = [
    "DESKTOP_METHODS",
    "DESKTOP_PLATFORMS",
    "desktop_build",
    "BackgroundTaskEvent",
    "BackgroundTaskEventType",
    "CHANNEL_JOBS_ACTION",
    "CHANNEL_JOBS_DONE",
    "CHANNEL_JOBS_PROGRESS",
    "DEFAULT_MODE_CHAIN",
    "DEFAULT_NOTIFICATION_CHANNELS",
    "DocumentError",
    "DocumentEvent",
    "DocumentEventType",
    "DocumentScope",
    "DraggableSheet",
    "EXTENSION_VERSION",
    "ForegroundEvent",
    "ForegroundEventType",
    "GlossarionNative",
    "JOB_SERVICE_NOTIFICATION_ID",
    "NATIVE_MAX_PAGES",
    "NavigationDrawer",
    "NotificationAction",
    "NotificationButton",
    "NotificationChannel",
    "NotificationEvent",
    "NotificationImportance",
    "ShareEvent",
    "SharedItem",
    "TapAway",
    "SharedItemKind",
    "WEB_PAGES_VERSION",
    "WebPageError",
    "WebPageEvent",
    "WebPageEventType",
    "native_widgets_available",
]
