import 'package:flet/flet.dart';
import 'package:flutter/widgets.dart';

import 'windows_webview.dart';

class Extension extends FletExtension {
  @override
  Widget? createWidget(Key? key, Control control) {
    switch (control.type) {
      case "GlossarionWindowsWebView":
        return GlossarionWindowsWebViewControl(key: key, control: control);
      default:
        return null;
    }
  }
}
