/// Flet Mini (Windows, macOS, Linux): the plugin's Dart-only registration (pubspec `dartPluginClass`).
///
/// There is no native side on the desktop: the app never creates the GlossarionNative service there
/// (services/native.py gives desktop clients NativeStub), and the extension's widgets are plain Flutter.
class GlossarionNativeDesktop {
  static void registerWith() {}
}
