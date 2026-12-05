import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flet/flet.dart';
import 'package:flutter/material.dart';
import 'package:webview_windows/webview_windows.dart';

/// "GlossarionWindowsWebView": a web page in Flet Mini's Windows build, drawn by
/// Microsoft Edge WebView2 (the webview_windows plugin). flet-webview 1.0.3 draws
/// nothing on Windows, so the app uses this control there with flet-webview's
/// names (python: flet_glossarion_webview_windows.WindowsWebView):
///
/// * `url` (loaded once WebView2 is ready), `prevent_links` (URL prefixes the
///   page never navigates to: link clicks are cancelled, `window.open` is always
///   denied, and any other navigation to such a URL (script, form post) is
///   undone as soon as WebView2 reports it, by going back to the last allowed
///   page: webview_windows does not expose NavigationStarting), `bgcolor`
///   (re-applied when it changes), `user_data_folder` (WebView2's profile for
///   the whole app, set once before the first WebView starts);
/// * events `page_started` / `page_ended` / `url_change` (data: the URL),
///   `web_resource_error` (data: the error), `console_message` ({message,
///   severity_level}: every console.* call of the page, sent through WebView2's
///   postMessage by a script added to every document);
/// * methods `load_request`, `run_javascript`, `reload`, `get_current_url`,
///   `get_title`, `load_html`.
///
/// Without the WebView2 Runtime the control shows why and fires
/// `web_resource_error`; the app then keeps its native views.
class GlossarionWindowsWebViewControl extends StatefulWidget {
  final Control control;

  GlossarionWindowsWebViewControl({Key? key, required this.control})
      : super(key: key ?? ValueKey("control_${control.id}"));

  @override
  State<GlossarionWindowsWebViewControl> createState() =>
      _GlossarionWindowsWebViewControlState();
}

String _bridgeScript(List<String> preventLinks) {
  final prefixes = jsonEncode(preventLinks);
  return '''
(function () {
  if (window.__glossarionBridge) return;
  window.__glossarionBridge = true;
  var prevent = $prefixes;
  function send(level, args) {
    try {
      var parts = [];
      for (var i = 0; i < args.length; i++) {
        var a = args[i];
        if (typeof a === 'string') { parts.push(a); continue; }
        try { parts.push(JSON.stringify(a)); } catch (e) { parts.push(String(a)); }
      }
      window.chrome.webview.postMessage({glossarionConsole: true, level: level, message: parts.join(' ')});
    } catch (e) {}
  }
  ['log', 'debug', 'info', 'warn', 'error'].forEach(function (level) {
    var original = console[level];
    console[level] = function () {
      send(level === 'warn' ? 'warning' : level, arguments);
      if (original) { try { original.apply(console, arguments); } catch (e) {} }
    };
  });
  window.addEventListener('error', function (e) { send('error', [e.message || 'error']); });
  document.addEventListener('click', function (e) {
    var node = e.target;
    while (node && node.tagName !== 'A') { node = node.parentElement; }
    if (!node || !node.href) return;
    for (var i = 0; i < prevent.length; i++) {
      if (node.href.indexOf(prevent[i]) === 0) { e.preventDefault(); return; }
    }
  }, true);
})();
''';
}

/// WebView2's environment (user data folder) is per process and can be set only
/// before the first controller starts: the first WebView's folder wins.
Future<void>? _environment;

Future<void> _ensureEnvironment(String? userDataFolder) {
  return _environment ??= () async {
    if (userDataFolder == null || userDataFolder.isEmpty) return;
    try {
      await Directory(userDataFolder).create(recursive: true);
      await WebviewController.initializeEnvironment(
          userDataPath: userDataFolder);
    } catch (e) {
      debugPrint("WebView2 user data folder not applied: $e");
    }
  }();
}

bool _prevented(String url, List<String> prefixes) {
  for (final prefix in prefixes) {
    if (prefix.isNotEmpty && url.startsWith(prefix)) return true;
  }
  return false;
}

class _GlossarionWindowsWebViewControlState
    extends State<GlossarionWindowsWebViewControl> {
  final WebviewController _controller = WebviewController();
  final Completer<bool> _ready = Completer<bool>();
  final List<StreamSubscription<dynamic>> _subscriptions = [];
  String? _error;
  String _url = "";
  String _title = "";
  // The last URL the page may be on: the one Python asked for, or a later
  // navigation that matched no prevent_links prefix.
  String _allowed = "";
  // What Python itself asked to load: never undone even when a prefix matches.
  String _requested = "";
  Color? _appliedBgcolor;
  // load_html: the page it shows (about:blank or a data: URL) is allowed once.
  bool _allowNext = false;

  @override
  void initState() {
    super.initState();
    widget.control.addInvokeMethodListener(_invokeMethod);
    _initialize();
  }

  List<String> _preventLinks() {
    final links = widget.control.get<List>("prevent_links");
    if (links == null) return <String>[];
    return links.whereType<String>().toList();
  }

  void _fail(String message) {
    if (!_ready.isCompleted) _ready.complete(false);
    widget.control.triggerEvent("web_resource_error", message);
    if (mounted) setState(() => _error = message);
  }

  Future<void> _initialize() async {
    try {
      final version = await WebviewController.getWebViewVersion();
      if (version == null) {
        _fail("The Microsoft Edge WebView2 Runtime is not installed.");
        return;
      }
      await _ensureEnvironment(widget.control.getString("user_data_folder"));
      await _controller.initialize();
      _subscriptions.add(_controller.url.listen((String url) {
        final asked = url == _requested || _allowNext;
        _allowNext = false;
        if (!asked && _prevented(url, _preventLinks())) {
          _undoNavigation(url);
          return;
        }
        _url = url;
        _allowed = url;
        widget.control.triggerEvent("url_change", url);
      }));
      _subscriptions.add(_controller.title.listen((String title) {
        _title = title;
      }));
      _subscriptions.add(_controller.loadingState.listen((LoadingState state) {
        if (state == LoadingState.loading) {
          widget.control.triggerEvent("page_started", _url);
        } else if (state == LoadingState.navigationCompleted) {
          widget.control.triggerEvent("page_ended", _url);
        }
      }));
      _subscriptions.add(_controller.onLoadError.listen((WebErrorStatus status) {
        widget.control.triggerEvent("web_resource_error", status.toString());
      }));
      _subscriptions.add(_controller.webMessage.listen((dynamic message) {
        dynamic data = message;
        if (data is String) {
          try {
            data = jsonDecode(data);
          } catch (_) {}
        }
        if (data is Map && data["glossarionConsole"] == true) {
          widget.control.triggerEvent("console_message", {
            "message": "${data["message"] ?? ""}",
            "severity_level": "${data["level"] ?? "log"}",
          });
        }
      }));
      await _controller.setPopupWindowPolicy(WebviewPopupWindowPolicy.deny);
      await _controller
          .addScriptToExecuteOnDocumentCreated(_bridgeScript(_preventLinks()));
      if (!mounted) return;
      final bgcolor = widget.control.getColor("bgcolor", context);
      if (bgcolor != null) {
        _appliedBgcolor = bgcolor;
        await _controller.setBackgroundColor(bgcolor);
      }
      final url = widget.control.getString("url");
      if (url != null && url.isNotEmpty) {
        await _load(url);
      }
      if (!_ready.isCompleted) _ready.complete(true);
      if (mounted) setState(() {});
    } catch (e) {
      _fail("WebView2 could not start: $e");
    }
  }

  Future<void> _load(String url) async {
    _url = url;
    _requested = url;
    _allowed = url;
    await _controller.loadUrl(url);
  }

  /// A navigation to a prevented URL that no click handler caught (a script
  /// setting location, a form post): stop it and return to the allowed page.
  Future<void> _undoNavigation(String url) async {
    widget.control.triggerEvent(
        "web_resource_error", "navigation blocked: $url");
    try {
      await _controller.stop();
      if (_allowed.isNotEmpty) {
        await _controller.loadUrl(_allowed);
      } else {
        await _controller.goBack();
      }
    } catch (_) {}
  }

  /// Property changes after the first build (Flet rebuilds this widget for the
  /// same control): the background colour follows the app's theme.
  void _applyBgcolor(BuildContext context) {
    if (!_ready.isCompleted || !_controller.value.isInitialized) return;
    final bgcolor = widget.control.getColor("bgcolor", context);
    if (bgcolor == null || bgcolor == _appliedBgcolor) return;
    _appliedBgcolor = bgcolor;
    _controller.setBackgroundColor(bgcolor).catchError((_) {});
  }

  @override
  void didUpdateWidget(covariant GlossarionWindowsWebViewControl oldWidget) {
    super.didUpdateWidget(oldWidget);
    _applyBgcolor(context);
  }

  Future<dynamic> _invokeMethod(String name, dynamic args) async {
    final ok = await _ready.future.timeout(const Duration(seconds: 30),
        onTimeout: () => false);
    if (!ok) {
      throw Exception(_error ?? "WebView2 is not ready");
    }
    switch (name) {
      case "load_request":
        final url = args["url"];
        if (url is String && url.isNotEmpty) {
          await _load(url);
        }
        return null;
      case "run_javascript":
        final script = args["value"];
        if (script is String) {
          await _controller.executeScript(script);
        }
        return null;
      case "reload":
        await _controller.reload();
        return null;
      case "get_current_url":
        return _url;
      case "get_title":
        return _title;
      case "load_html":
        final html = args["value"];
        if (html is String) {
          _allowNext = true;
          await _controller.loadStringContent(html);
        }
        return null;
      default:
        throw Exception("Unknown GlossarionWindowsWebView method: $name");
    }
  }

  @override
  void dispose() {
    widget.control.removeInvokeMethodListener(_invokeMethod);
    for (final subscription in _subscriptions) {
      subscription.cancel();
    }
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    Widget view;
    if (_error != null) {
      view = ErrorControl(_error!);
    } else if (!_ready.isCompleted || !_controller.value.isInitialized) {
      view = Container(color: widget.control.getColor("bgcolor", context));
    } else {
      _applyBgcolor(context);
      view = Webview(_controller);
    }
    return LayoutControl(control: widget.control, child: view);
  }
}
