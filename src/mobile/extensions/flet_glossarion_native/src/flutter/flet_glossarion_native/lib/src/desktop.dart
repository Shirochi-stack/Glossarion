/// Flet Mini (Windows, macOS, Linux): the plugin's Dart registration (pubspec `dartPluginClass`).
///
/// The GlossarionNative service runs on the desktop too, for notifications only
/// (desktop_notifications.dart: flutter_local_notifications_windows / _linux register themselves;
/// macOS adds GlossarionNativeMacPlugin.swift). The extension's widgets are plain Flutter.
class GlossarionNativeDesktop {
  static void registerWith() {}
}
