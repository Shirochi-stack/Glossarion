import 'dart:async';
import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_local_notifications_linux/flutter_local_notifications_linux.dart';
// The custom hints (the progress 'value' hint) are not exported by the package's library file in 8.x.
// ignore: implementation_imports
import 'package:flutter_local_notifications_linux/src/model/hint.dart';
import 'package:flutter_local_notifications_platform_interface/flutter_local_notifications_platform_interface.dart'
    show NotificationResponse, NotificationResponseType;
import 'package:flutter_local_notifications_windows/flutter_local_notifications_windows.dart';

/// Flet Mini (the desktop builds): the notification half of the GlossarionNative contract.
///
/// The Python methods and events are the phones' (`init_notifications`, `show_notification`,
/// `cancel_notification`, `get_launch_notification`, `on_notification`, and the job service as one
/// ongoing progress notification whose buttons and taps arrive as `on_foreground` events), so the app
/// posts every notification through one code path on every platform:
///
/// * Windows: toasts through flutter_local_notifications_windows (registered under
///   [kWindowsAppUserModelId], so the toast shows the app's name and icon). A progress notification
///   updates in place through data bindings (no new pop-up per step). An unpackaged app cannot take a
///   shown toast back (`ToastNotificationHistory.Remove` needs package identity), so a cancelled or
///   stopped one is set to its final state instead.
/// * Linux: freedesktop notifications over D-Bus through flutter_local_notifications_linux (the same
///   id replaces the shown one; the `value` hint carries the percentage for servers that draw it).
/// * macOS: UserNotifications in GlossarionNativeMacPlugin.swift over the shared method channel, like
///   the iOS code (permission request, actions, the same identifier replaces).
class DesktopNotifications {
  DesktopNotifications({
    required this.channel,
    required this.onNotification,
    required this.onForeground,
  });

  /// The plugin's method channel (macOS only; Windows and Linux need no native code of their own).
  final MethodChannel channel;

  /// `on_notification` payload (NotificationEvent fields).
  final void Function(Map<String, dynamic> event) onNotification;

  /// `on_foreground` payload (ForegroundEvent fields) for the job notification.
  final void Function(Map<String, dynamic> event) onForeground;

  /// Must match JOB_SERVICE_NOTIFICATION_ID in the Python package.
  static const int jobId = 41100;

  /// The Windows AppUserModelID the toasts are posted under (HKCU\Software\Classes\AppUserModelId).
  static const String kWindowsAppUserModelId = 'Glossarion.FletMini';

  /// The COM activator class flutter_local_notifications_windows registers for toast clicks.
  static const String kWindowsActivatorGuid = 'e1b3c0a4-5f2d-4c8e-9a71-3d6b8f2c4a90';

  static const String _kProgressBar = 'gl';

  /// Job notification updates closer together than this are merged (the last one is posted when
  /// the interval is over). Windows updates bindings in place, Linux re-sends over D-Bus, macOS
  /// re-adds the request, which Notification Center handles worst.
  static Duration get _jobInterval {
    switch (defaultTargetPlatform) {
      case TargetPlatform.windows:
        return const Duration(seconds: 1);
      case TargetPlatform.macOS:
        return const Duration(seconds: 10);
      default:
        return const Duration(seconds: 2);
    }
  }

  bool get _isWindows => !kIsWeb && defaultTargetPlatform == TargetPlatform.windows;
  bool get _isLinux => !kIsWeb && defaultTargetPlatform == TargetPlatform.linux;
  bool get _isMacOS => !kIsWeb && defaultTargetPlatform == TargetPlatform.macOS;

  FlutterLocalNotificationsWindows? _windows;
  LinuxFlutterLocalNotificationsPlugin? _linux;
  bool _initialized = false;
  bool _enabled = false;
  String? _lastError;
  Map<String, dynamic>? _launchNotification;

  /// Windows: ids shown as an updatable progress toast (their bindings can change in place).
  final Set<int> _windowsLive = <int>{};

  bool _jobRunning = false;
  String _jobTitle = 'Glossarion';
  String _jobText = '';
  List<Map<String, String>> _jobButtons = <Map<String, String>>[];
  List<int>? _jobProgress;
  DateTime _jobPostedAt = DateTime.fromMillisecondsSinceEpoch(0);
  Timer? _jobTimer;

  bool get jobRunning => _jobRunning;

  Map<String, dynamic>? get launchNotification => _launchNotification;

  // ---------------------------------------------------------------- startup

  /// macOS: the launch notification and taps that came before Dart listened (the plugin keeps
  /// them like the iOS code does).
  Future<void> attach() async {
    if (!_isMacOS) return;
    try {
      final dynamic result = await channel.invokeMethod<dynamic>('attach');
      if (result is Map) {
        final dynamic launch = result['launch_notification'];
        if (launch is Map) {
          _launchNotification = _stringMap(launch);
        }
        final dynamic notifications = result['notifications'];
        if (notifications is List) {
          for (final dynamic n in notifications) {
            if (n is Map) handlePlatformNotification(_stringMap(n));
          }
        }
      }
    } catch (e) {
      _note('attach: $e');
    }
  }

  void dispose() {
    _jobTimer?.cancel();
    _jobTimer = null;
  }

  /// A tap or an action from any desktop platform: the job notification's become `foreground`
  /// events like the Android service's buttons, the others `notification` events.
  void handlePlatformNotification(Map<String, dynamic> event) {
    final dynamic rawId = event['notification_id'];
    final int? id = rawId is num ? rawId.toInt() : int.tryParse('${rawId ?? ''}');
    if (id == jobId) {
      final String? action = event['action_id']?.toString();
      onForeground(action == null || action.isEmpty
          ? <String, dynamic>{'type': 'tap'}
          : <String, dynamic>{'type': 'button', 'button_id': action});
      return;
    }
    onNotification(<String, dynamic>{
      'notification_id': id,
      'action_id': event['action_id'],
      'payload': event['payload'],
      'launched_app': event['launched_app'] == true,
    });
  }

  // ----------------------------------------------------------- notifications

  Future<bool> init(dynamic args) async {
    final Map<dynamic, dynamic> a = args is Map ? args : const <dynamic, dynamic>{};
    final String appName = (a['app_name'] ?? 'Glossarion').toString();
    final String rawIcon = (a['icon_path'] ?? '').toString().trim();
    final String? iconPath = rawIcon.isEmpty ? null : rawIcon;
    try {
      if (_isMacOS) {
        _enabled = (await channel.invokeMethod<dynamic>('init_notifications', _normalize(a))) == true;
        _initialized = true;
        return _enabled;
      }
      if (_isWindows) {
        if (!_initialized) {
          final FlutterLocalNotificationsWindows plugin = FlutterLocalNotificationsWindows();
          _enabled = await plugin.initialize(
            settings: WindowsInitializationSettings(
              appName: appName,
              appUserModelId: kWindowsAppUserModelId,
              guid: kWindowsActivatorGuid,
              iconPath: iconPath,
            ),
            onDidReceiveNotificationResponse: _onWindowsResponse,
          );
          _windows = plugin;
          _initialized = true;
        }
        return _enabled;
      }
      if (_isLinux) {
        if (!_initialized) {
          final LinuxFlutterLocalNotificationsPlugin plugin = LinuxFlutterLocalNotificationsPlugin();
          _enabled = (await plugin.initialize(
                settings: LinuxInitializationSettings(
                  defaultActionName: 'Open',
                  defaultIcon: iconPath == null ? null : FilePathLinuxIcon(iconPath),
                ),
                onDidReceiveNotificationResponse: _onLinuxResponse,
              )) ==
              true;
          _linux = plugin;
          _initialized = true;
        }
        return _enabled;
      }
    } catch (e) {
      _note('init_notifications: $e');
      _initialized = true;
      _enabled = false;
    }
    return false;
  }

  Future<bool> show(dynamic args) async {
    if (args is! Map) return false;
    final Map<String, dynamic> a = _stringMap(args);
    final int? id = _int(a['id']);
    if (id == null) return false;
    try {
      if (_isMacOS) {
        return (await channel.invokeMethod<dynamic>('show_notification', _normalize(a))) == true;
      }
      if (!_enabled) return false;
      final String title = (a['title'] ?? '').toString();
      final String body = (a['body'] ?? '').toString();
      final String? payload = a['payload']?.toString();
      final List<int>? progress = _progress(a['progress']);
      final bool indeterminate = a['indeterminate'] == true;
      final bool silent = a['silent'] == true;
      final List<Map<String, String>> actions = _actions(a['actions'], idKey: 'id', labelKey: 'title');
      if (_isWindows) {
        return await _showWindows(
          id: id,
          title: title,
          body: body,
          payload: payload,
          progress: progress,
          indeterminate: indeterminate,
          silent: silent,
          actions: actions,
        );
      }
      if (_isLinux) {
        await _showLinux(
          id: id,
          title: title,
          body: body,
          payload: payload,
          progress: progress,
          ongoing: a['ongoing'] == true || progress != null || indeterminate,
          silent: silent,
          actions: actions,
        );
        return true;
      }
    } catch (e) {
      _note('show_notification: $e');
    }
    return false;
  }

  Future<void> cancel(dynamic args) async {
    final int? id = args is Map ? _int(args['id']) : null;
    if (id == null) return;
    try {
      if (_isMacOS) {
        await channel.invokeMethod<dynamic>('cancel_notification', <String, dynamic>{'id': id});
      } else if (_isWindows && _windows != null) {
        await _windows!.cancel(id: id);
        if (_windowsLive.remove(id)) {
          // Shown toasts stay in an unpackaged app's Action Center: end the bar instead.
          await _windows!.updateBindings(id: id, bindings: _windowsFinalBindings());
        }
      } else if (_isLinux && _linux != null) {
        await _linux!.cancel(id: id);
      }
    } catch (e) {
      _note('cancel_notification: $e');
    }
  }

  // ------------------------------------------------------------ job service

  /// The Android foreground service's notification, on the desktop: an ongoing progress
  /// notification with the service's buttons (Stop / Open). Nothing has to keep the process alive.
  Future<bool> startJob(dynamic args) async {
    final Map<dynamic, dynamic> a = args is Map ? args : const <dynamic, dynamic>{};
    _jobTitle = (a['title'] ?? 'Glossarion').toString();
    _jobText = (a['text'] ?? '').toString();
    _jobButtons = _actions(a['buttons'], idKey: 'id', labelKey: 'text');
    _jobProgress = _progress(a['progress']);
    final bool wasRunning = _jobRunning;
    _jobRunning = true;
    if (wasRunning) {
      return _postJob(update: true);
    }
    return _postJob(update: false);
  }

  Future<bool> updateJob(dynamic args) async {
    if (!_jobRunning) return false;
    final Map<dynamic, dynamic> a = args is Map ? args : const <dynamic, dynamic>{};
    if (a['title'] != null) _jobTitle = a['title'].toString();
    if (a['text'] != null) _jobText = a['text'].toString();
    final List<int>? progress = _progress(a['progress']);
    if (progress != null) _jobProgress = progress;
    final Duration wait = _jobInterval - DateTime.now().difference(_jobPostedAt);
    if (wait > Duration.zero) {
      _jobTimer ??= Timer(wait, () {
        _jobTimer = null;
        if (_jobRunning) unawaited(_postJob(update: true));
      });
      return true;
    }
    return _postJob(update: true);
  }

  Future<bool> stopJob() async {
    _jobTimer?.cancel();
    _jobTimer = null;
    if (!_jobRunning) return true;
    _jobRunning = false;
    _jobProgress = null;
    try {
      if (_isMacOS) {
        await channel.invokeMethod<dynamic>('cancel_notification', <String, dynamic>{'id': jobId});
      } else if (_isWindows && _windows != null) {
        await _windows!.cancel(id: jobId);
        await _windows!.updateBindings(id: jobId, bindings: _windowsFinalBindings());
      } else if (_isLinux && _linux != null) {
        await _linux!.cancel(id: jobId);
      }
    } catch (e) {
      _note('stop_job_service: $e');
    }
    onForeground(<String, dynamic>{'type': 'destroyed', 'is_timeout': false});
    return true;
  }

  Future<bool> _postJob({required bool update}) async {
    _jobPostedAt = DateTime.now();
    final List<int>? progress = _jobProgress;
    try {
      if (_isMacOS) {
        final Map<String, dynamic> note = <String, dynamic>{
          'id': jobId,
          'title': _jobTitle,
          'body': _jobText,
          'channel_id': 'jobs.progress',
          'ongoing': true,
          'silent': true,
          'indeterminate': progress == null,
          'actions': <Map<String, String>>[
            for (final Map<String, String> b in _jobButtons) <String, String>{'id': b['id']!, 'title': b['label']!},
          ],
          if (progress != null) 'progress': progress,
        };
        return (await channel.invokeMethod<dynamic>('show_notification', note)) == true;
      }
      if (!_enabled) return false;
      if (_isWindows) {
        if (update && _windowsLive.contains(jobId)) {
          final NotificationUpdateResult result = await _windows!.updateBindings(
            id: jobId,
            bindings: _windowsBindings(_jobTitle, _jobText, progress, progress == null),
          );
          // The user closed it: a job runs on without its toast (Android re-posts; a desktop
          // notification that comes back after being closed is a nuisance).
          return result == NotificationUpdateResult.success || result == NotificationUpdateResult.notFound;
        }
        return await _showWindows(
          id: jobId,
          title: _jobTitle,
          body: _jobText,
          payload: null,
          progress: progress,
          indeterminate: progress == null,
          silent: true,
          actions: _jobButtons,
        );
      }
      if (_isLinux) {
        await _showLinux(
          id: jobId,
          title: _jobTitle,
          body: _jobText,
          payload: null,
          progress: progress,
          ongoing: true,
          silent: true,
          actions: _jobButtons,
        );
        return true;
      }
    } catch (e) {
      _note(update ? 'update_job_service: $e' : 'start_job_service: $e');
    }
    return false;
  }

  // ---------------------------------------------------------------- Windows

  Future<bool> _showWindows({
    required int id,
    required String title,
    required String body,
    required String? payload,
    required List<int>? progress,
    required bool indeterminate,
    required bool silent,
    required List<Map<String, String>> actions,
  }) async {
    final FlutterLocalNotificationsWindows? plugin = _windows;
    if (plugin == null) return false;
    final bool live = progress != null || indeterminate;
    final Map<String, String> bindings = _windowsBindings(title, body, progress, indeterminate);
    if (live && _windowsLive.contains(id) && id != jobId) {
      final NotificationUpdateResult result = await plugin.updateBindings(id: id, bindings: bindings);
      if (result == NotificationUpdateResult.success) return true;
    }
    await plugin.show(
      id: id,
      title: '{gl_title}',
      body: '{gl_body}',
      payload: jsonEncode(<String, dynamic>{'id': id, 'p': payload}),
      notificationDetails: WindowsNotificationDetails(
        actions: <WindowsAction>[
          for (final Map<String, String> action in actions)
            WindowsAction(
              content: action['label']!,
              arguments: jsonEncode(<String, dynamic>{'id': id, 'a': action['id'], 'p': payload}),
            ),
        ],
        progressBars: <WindowsProgressBar>[
          if (live) WindowsProgressBar(id: _kProgressBar, status: '{gl_status}', value: null),
        ],
        bindings: bindings,
        audio: silent ? WindowsNotificationAudio.silent() : null,
      ),
    );
    if (live) {
      _windowsLive.add(id);
    } else {
      _windowsLive.remove(id);
    }
    return true;
  }

  Map<String, String> _windowsBindings(String title, String body, List<int>? progress, bool indeterminate) {
    String value = 'indeterminate';
    String status = '';
    if (progress != null && progress[1] > 0) {
      final double fraction = (progress[0] / progress[1]).clamp(0.0, 1.0).toDouble();
      value = fraction.toStringAsFixed(3);
      status = '${progress[0]} / ${progress[1]}';
    }
    return <String, String>{
      'gl_title': title,
      'gl_body': body,
      'gl_status': status,
      '$_kProgressBar-progressValue': value,
    };
  }

  Map<String, String> _windowsFinalBindings() => <String, String>{
        'gl_status': '',
        '$_kProgressBar-progressValue': '1',
      };

  void _onWindowsResponse(NotificationResponse response) {
    // Launch and action arguments are the JSON written in _showWindows.
    final String raw = response.payload ?? response.actionId ?? '';
    Map<String, dynamic> decoded = <String, dynamic>{};
    try {
      final dynamic value = jsonDecode(raw);
      if (value is Map) decoded = _stringMap(value);
    } catch (_) {}
    handlePlatformNotification(<String, dynamic>{
      'notification_id': decoded['id'],
      'action_id': decoded['a'],
      'payload': decoded['p'],
      'launched_app': false,
    });
  }

  // ------------------------------------------------------------------ Linux

  Future<void> _showLinux({
    required int id,
    required String title,
    required String body,
    required String? payload,
    required List<int>? progress,
    required bool ongoing,
    required bool silent,
    required List<Map<String, String>> actions,
  }) async {
    final LinuxFlutterLocalNotificationsPlugin? plugin = _linux;
    if (plugin == null) return;
    final List<LinuxNotificationCustomHint> hints = <LinuxNotificationCustomHint>[];
    if (progress != null && progress[1] > 0) {
      final int percent = ((progress[0] * 100) ~/ progress[1]).clamp(0, 100).toInt();
      hints.add(LinuxNotificationCustomHint(name: 'value', value: LinuxHintInt32Value(percent)));
    }
    await plugin.show(
      id: id,
      title: title,
      body: body,
      payload: payload,
      notificationDetails: LinuxNotificationDetails(
        actions: <LinuxNotificationAction>[
          for (final Map<String, String> action in actions)
            LinuxNotificationAction(key: action['id']!, label: action['label']!),
        ],
        suppressSound: silent,
        resident: ongoing,
        urgency: ongoing ? LinuxNotificationUrgency.low : LinuxNotificationUrgency.normal,
        category: ongoing ? LinuxNotificationCategory.transfer : null,
        customHints: hints.isEmpty ? null : hints,
      ),
    );
  }

  void _onLinuxResponse(NotificationResponse response) {
    handlePlatformNotification(<String, dynamic>{
      'notification_id': response.id,
      'action_id': response.notificationResponseType == NotificationResponseType.selectedNotificationAction
          ? response.actionId
          : null,
      'payload': response.payload,
      'launched_app': false,
    });
  }

  // ---------------------------------------------------------------- helpers

  /// Facts for get_platform_info.
  Map<String, dynamic> info() => <String, dynamic>{
        'notifications_enabled': _enabled,
        'notifications_initialized': _initialized,
        'notifications_backend': _isWindows
            ? 'windows_toast'
            : _isMacOS
                ? 'user_notifications'
                : 'freedesktop',
        'job_service_running': _jobRunning,
        if (_lastError != null) 'notifications_error': _lastError,
      };

  void _note(String error) {
    _lastError = error;
    debugPrint('GlossarionNative (desktop): $error');
  }

  static int? _int(dynamic value) {
    if (value is num) return value.toInt();
    return int.tryParse('${value ?? ''}');
  }

  static List<int>? _progress(dynamic value) {
    if (value is List && value.length == 2) {
      final int? done = _int(value[0]);
      final int? total = _int(value[1]);
      if (done != null && total != null && total > 0) return <int>[done, total];
    }
    return null;
  }

  static List<Map<String, String>> _actions(dynamic value, {required String idKey, required String labelKey}) {
    final List<Map<String, String>> out = <Map<String, String>>[];
    if (value is List) {
      for (final dynamic item in value) {
        if (item is Map) {
          final String id = (item[idKey] ?? '').toString();
          final String label = (item[labelKey] ?? '').toString();
          if (id.isNotEmpty && label.isNotEmpty) out.add(<String, String>{'id': id, 'label': label});
        }
      }
    }
    return out;
  }

  static Map<String, dynamic> _stringMap(Map<dynamic, dynamic> source) {
    final Map<String, dynamic> out = <String, dynamic>{};
    source.forEach((dynamic key, dynamic value) {
      out[key.toString()] = _normalize(value);
    });
    return out;
  }

  static dynamic _normalize(dynamic value) {
    if (value is Map) return _stringMap(value);
    if (value is List) return value.map<dynamic>(_normalize).toList();
    return value;
  }
}
