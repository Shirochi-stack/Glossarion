import 'dart:async';

import 'package:flet/flet.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_foreground_task/flutter_foreground_task.dart';
import 'package:image_picker/image_picker.dart' as picker;

import 'desktop_notifications.dart';
import 'task_handler.dart';

const String kGlossarionNativeVersion = '0.1.0';

/// Channel to GlossarionNativePlugin.kt / GlossarionNativePlugin.swift.
const MethodChannel _platformChannel =
    MethodChannel('glossarion_native/platform');

/// Must match JOB_SERVICE_NOTIFICATION_ID in the Python package.
const int _kJobServiceId = 41100;

/// Meta-data name declared in android/src/main/AndroidManifest.xml.
const String _kNotificationIconMetaData =
    'com.glossarion.native.notification_icon';

/// Document-destination methods (U10). They exist on Android
/// (DocumentDestinations.kt) and iOS (DocumentDestinations.swift) and answer a
/// result map `{ok, error, message, ...}`; see flet_glossarion_native/documents.py.
const Set<String> _kDocumentMethods = <String>{
  'pick_folder',
  'pick_save_location',
  'pick_document',
  'list_children',
  'create_file',
  'create_folder',
  'write_file',
  'rename_document',
  'stat',
  'delete',
  'query_root',
};

/// In-app browser pages (hotfix 3): hidden WebViews the platform side creates
/// and owns outside the Flutter widget tree (HiddenWebPages.kt /
/// HiddenWebPages.swift). They answer a result map `{ok, error, message, ...}`;
/// see flet_glossarion_native/web_pages.py. Their arguments and answers carry
/// scripts and page content: they are never printed.
const Set<String> _kWebMethods = <String>{
  'web_open',
  'web_load',
  'web_eval',
  'web_title',
  'web_close',
  'web_reset',
  'web_status',
};

/// The sign-in family (WebSignIn.kt / WebSignIn.swift; web_pages.SIGN_IN_METHODS): a visible
/// sign-in page and the shared cookie jar. Answers carry session cookies: never printed.
const Set<String> _kSignInMethods = <String>{
  'web_sign_in',
  'web_cookies',
  'web_clear_cookies',
};

/// Flet service behind the Python `GlossarionNative` control.
///
/// Python -> Dart: `control.addInvokeMethodListener` (method names below).
/// Dart -> Python: `control.triggerEvent` with `share`, `foreground`,
/// `background_task`, `notification`, `document` and `web` (payload keys =
/// Python dataclass fields in flet_glossarion_native/types.py).
class GlossarionNativeService extends FletService {
  GlossarionNativeService({required super.control});

  static GlossarionNativeService? _active;

  final Completer<void> _ready = Completer<void>();
  final List<Map<String, dynamic>> _shared = <Map<String, dynamic>>[];
  final Set<String> _sharedIds = <String>{};
  /// Picker answers whose call was gone (activity / process recreated while
  /// the system picker was open); Python collects them with take_document_results.
  final List<Map<String, dynamic>> _documentResults = <Map<String, dynamic>>[];
  Map<String, dynamic>? _launchNotification;
  bool _taskCallbackAdded = false;
  String? _lastError;
  int _sequence = 0;
  /// The primary focus at the last touch and when it came (hotfix 5
  /// `unfocus`): a tap outside a text field drops the focus of the field that
  /// held it then, never that of a field the same tap focused.
  FocusNode? _focusAtDown;
  DateTime? _downAt;

  bool get _isAndroid =>
      !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  bool get _isIOS => !kIsWeb && defaultTargetPlatform == TargetPlatform.iOS;

  bool get _isMobile => _isAndroid || _isIOS;

  /// Flet Mini (the desktop builds): notifications and the job notification only
  /// (desktop_notifications.dart); every other method answers its default.
  bool get _isDesktop =>
      !kIsWeb &&
      (defaultTargetPlatform == TargetPlatform.windows ||
          defaultTargetPlatform == TargetPlatform.macOS ||
          defaultTargetPlatform == TargetPlatform.linux);

  DesktopNotifications? _desktop;

  @override
  void init() {
    super.init();
    debugPrint("GlossarionNativeService(${control.id}).init");
    control.addInvokeMethodListener(_invokeMethod);
    GestureBinding.instance.pointerRouter.addGlobalRoute(_onPointer);

    if (_isDesktop) {
      final DesktopNotifications desktop = DesktopNotifications(
        channel: _platformChannel,
        onNotification: (Map<String, dynamic> event) =>
            control.triggerEvent('notification', event),
        onForeground: (Map<String, dynamic> event) =>
            control.triggerEvent('foreground', event),
      );
      _desktop = desktop;
      if (defaultTargetPlatform == TargetPlatform.macOS) {
        // GlossarionNativeMacPlugin.swift: UserNotifications, taps arrive as 'notification' calls.
        _active = this;
        _platformChannel.setMethodCallHandler(_onPlatformCall);
        unawaited(desktop.attach().whenComplete(() {
          if (!_ready.isCompleted) _ready.complete();
        }));
      } else {
        _ready.complete();
      }
      return;
    }

    if (!_isMobile) {
      _ready.complete();
      return;
    }

    _active = this;
    _platformChannel.setMethodCallHandler(_onPlatformCall);

    if (_isAndroid) {
      FlutterForegroundTask.addTaskDataCallback(_onTaskData);
      _taskCallbackAdded = true;
    }

    unawaited(_attach());
  }

  @override
  void update() {}

  @override
  void dispose() {
    debugPrint("GlossarionNativeService(${control.id}).dispose()");
    control.removeInvokeMethodListener(_invokeMethod);
    GestureBinding.instance.pointerRouter.removeGlobalRoute(_onPointer);
    _focusAtDown = null;
    _desktop?.dispose();
    _desktop = null;
    if (_taskCallbackAdded) {
      FlutterForegroundTask.removeTaskDataCallback(_onTaskData);
      _taskCallbackAdded = false;
    }
    if (identical(_active, this)) {
      _platformChannel.setMethodCallHandler(null);
      _active = null;
    }
    super.dispose();
  }

  // ---------------------------------------------------------------- startup

  /// Collects everything the platform received before Dart was listening:
  /// cold-start Open-with/Share items, the launch notification and taps that
  /// arrived while the engine was starting.
  Future<void> _attach() async {
    try {
      final dynamic result = await _platformChannel.invokeMethod<dynamic>('attach');
      if (result is Map) {
        final dynamic shared = result['shared'];
        if (shared is List) {
          _addShared(shared, emit: false);
        }
        final dynamic launch = result['launch_notification'];
        if (launch is Map) {
          _launchNotification = _stringMap(launch);
        }
        final dynamic notifications = result['notifications'];
        if (notifications is List) {
          for (final dynamic n in notifications) {
            if (n is Map) {
              control.triggerEvent('notification', _stringMap(n));
            }
          }
        }
        final dynamic documentResults = result['document_results'];
        if (documentResults is List) {
          for (final dynamic d in documentResults) {
            if (d is Map) {
              _documentResults.add(_stringMap(d));
            }
          }
        }
      }
    } catch (e) {
      _lastError = 'attach: $e';
      debugPrint("GlossarionNative: $_lastError");
    }

    if (!_ready.isCompleted) {
      _ready.complete();
    }
  }

  Future<void> _waitReady() async {
    if (_ready.isCompleted) return;
    await _ready.future.timeout(const Duration(seconds: 5), onTimeout: () {});
  }

  // ------------------------------------------------------- platform -> Dart

  Future<dynamic> _onPlatformCall(MethodCall call) async {
    final dynamic args = call.arguments;
    switch (call.method) {
      case 'share':
        if (args is Map && args['items'] is List) {
          _addShared(args['items'] as List, emit: true);
        }
        return null;
      case 'notification':
        if (args is Map) {
          final DesktopNotifications? desktop = _desktop;
          if (desktop != null) {
            // macOS: the job notification's taps and buttons become foreground events.
            desktop.handlePlatformNotification(_stringMap(args));
          } else {
            control.triggerEvent('notification', _stringMap(args));
          }
        }
        return null;
      case 'background_task':
        if (args is Map) {
          control.triggerEvent('background_task', _stringMap(args));
        }
        return null;
      case 'document':
        if (args is Map) {
          final Map<String, dynamic> event = _stringMap(args);
          if (event['type'] == 'pick_result') {
            _documentResults.add(event);
          }
          control.triggerEvent('document', event);
        }
        return null;
      case 'web':
        // In-app browser page events (started, finished, url, error, gone).
        if (args is Map) {
          control.triggerEvent('web', _stringMap(args));
        }
        return null;
      default:
        throw MissingPluginException(
            'GlossarionNative: unknown platform call ${call.method}');
    }
  }

  /// Data sent by GlossarionTaskHandler from the foreground-service isolate.
  void _onTaskData(Object data) {
    if (data is Map) {
      control.triggerEvent('foreground', _stringMap(data));
    }
  }

  void _addShared(List<dynamic> raw, {required bool emit}) {
    final List<Map<String, dynamic>> added = <Map<String, dynamic>>[];
    for (final dynamic item in raw) {
      if (item is! Map) continue;
      final Map<String, dynamic> map = _stringMap(item);
      String id = (map['id'] ?? '').toString();
      if (id.isEmpty) {
        id = _newId('item');
        map['id'] = id;
      }
      if (_sharedIds.contains(id)) continue;
      _sharedIds.add(id);
      _shared.add(map);
      added.add(map);
    }
    if (emit && added.isNotEmpty) {
      control.triggerEvent('share', <String, dynamic>{'items': added});
    }
  }

  // -------------------------------------------------------- Python -> Dart

  Future<dynamic> _invokeMethod(String name, dynamic args) async {
    try {
      switch (name) {
        case 'drive_authorize':
          return _isMobile ? await _platform(name, args) : {'error': 'unavailable'};
        case 'get_platform_info':
          return await _platformInfo();
        case 'get_initial_shared':
          await _waitReady();
          return List<Map<String, dynamic>>.from(_shared);
        case 'clear_shared':
          await _clearShared(args);
          return null;
        case 'get_launch_notification':
          await _waitReady();
          return _desktop?.launchNotification ?? _launchNotification;
        case 'init_notifications':
          if (_desktop != null) return await _desktop!.init(args);
          return _isMobile
              ? (await _platform('init_notifications', args)) == true
              : false;
        case 'show_notification':
          if (_desktop != null) return await _desktop!.show(args);
          return _isMobile
              ? (await _platform('show_notification', args)) == true
              : false;
        case 'cancel_notification':
          if (_desktop != null) {
            await _desktop!.cancel(args);
          } else if (_isMobile) {
            await _platform('cancel_notification', args);
          }
          return null;
        case 'start_job_service':
          return await _startJobService(args);
        case 'update_job_service':
          return await _updateJobService(args);
        case 'stop_job_service':
          return await _stopJobService();
        case 'is_job_service_running':
          if (_desktop != null) return _desktop!.jobRunning;
          return _isAndroid ? await FlutterForegroundTask.isRunningService : false;
        case 'move_task_to_back':
          // System back on the chat while a job runs: the task goes to the
          // background like Home instead of finishing the Activity (hotfix 4).
          return _isAndroid
              ? (await _platform('move_task_to_back', args)) == true
              : false;
        case 'bring_to_front':
          // A finished Grok sign-in: the app comes back over its Custom Tab
          // (closing it); iOS closes SFSafariViewController from Python.
          return _isAndroid
              ? (await _platform('bring_to_front', args)) == true
              : false;
        case 'unfocus':
          // A tap outside a text field closes the keyboard (hotfix 5); pure
          // Flutter, so every platform answers.
          return _unfocus();
        case 'take_photo':
          return await _takePhoto();
        case 'can_install_packages':
        case 'open_install_settings':
          // In-app updates (About › Updates): Android only; iOS apps cannot
          // replace themselves.
          return _isAndroid ? (await _platform(name, args)) == true : false;
        case 'install_package':
          if (!_isAndroid) return _defaultResult(name);
          final dynamic installed = await _platform('install_package', args);
          return installed is Map ? installed : _defaultResult(name);
        case 'begin_background_task':
          if (!_isIOS) return -1;
          final dynamic taskId = await _platform('begin_background_task', args);
          return taskId is num ? taskId.toInt() : -1;
        case 'end_background_task':
          if (_isIOS) await _platform('end_background_task', args);
          return null;
        case 'background_time_remaining':
          return _isIOS ? await _platform('background_time_remaining', args) : null;
        case 'start_continued_processing':
          return _isIOS
              ? (await _platform('start_continued_processing', args)) == true
              : false;
        case 'update_continued_processing':
          return _isIOS
              ? (await _platform('update_continued_processing', args)) == true
              : false;
        case 'finish_continued_processing':
          if (_isIOS) await _platform('finish_continued_processing', args);
          return null;
        case 'save_to_downloads':
          return _isAndroid ? await _platform('save_to_downloads', args) : null;
        case 'exclude_from_backup':
          return _isIOS
              ? (await _platform('exclude_from_backup', args)) == true
              : false;
        case 'pick_folder':
        case 'pick_save_location':
        case 'pick_document':
        case 'list_children':
        case 'create_file':
        case 'create_folder':
        case 'write_file':
        case 'rename_document':
        case 'stat':
        case 'delete':
        case 'query_root':
          if (!_isMobile) return _defaultResult(name);
          final dynamic answer = await _platform(name, args);
          return answer is Map ? answer : _defaultResult(name);
        case 'release':
        case 'cancel_document_op':
          return _isMobile ? (await _platform(name, args)) == true : false;
        case 'list_grants':
          if (!_isMobile) return <dynamic>[];
          final dynamic grants = await _platform('list_grants', args);
          return grants is List ? grants : <dynamic>[];
        case 'take_document_results':
          await _waitReady();
          final List<Map<String, dynamic>> taken =
              List<Map<String, dynamic>>.from(_documentResults);
          _documentResults.clear();
          return taken;
        case 'web_open':
        case 'web_load':
        case 'web_eval':
        case 'web_title':
        case 'web_close':
        case 'web_reset':
        case 'web_status':
          // No _waitReady(): the pages need no attach. No debugPrint of args or answers.
          if (!_isMobile) return _defaultResult(name);
          final dynamic webAnswer = await _platform(name, args);
          return webAnswer is Map ? webAnswer : _defaultResult(name);
        case 'web_sign_in':
        case 'web_cookies':
        case 'web_clear_cookies':
          // The sign-in family: no debugPrint of args or answers (web_cookies answers session cookies).
          if (!_isMobile) return _defaultResult(name);
          final dynamic signInAnswer = await _platform(name, args);
          return signInAnswer is Map ? signInAnswer : _defaultResult(name);
        default:
          throw Exception('Unknown GlossarionNative method: $name');
      }
    } on MissingPluginException catch (e) {
      // The platform side does not implement this method on this OS.
      _lastError = '$name: $e';
      debugPrint("GlossarionNative: $_lastError");
      return _defaultResult(name);
    } on PlatformException catch (e) {
      _lastError = '$name: ${e.code}: ${e.message}';
      debugPrint("GlossarionNative: $_lastError");
      throw Exception('GlossarionNative.$name failed: ${e.code}: ${e.message}');
    }
  }

  // --------------------------------------------------- camera (hotfix 5)

  /// ＋ › Camera: the phone's own camera app takes one photo (image_picker:
  /// ACTION_IMAGE_CAPTURE on Android, UIImagePickerController on iOS).
  /// `{path}` is the JPEG in the app's cache (null when the user backed out);
  /// `{error, message}` when there is no camera or access is off.
  Future<Map<String, dynamic>> _takePhoto() async {
    if (!_isMobile) {
      return <String, dynamic>{
        'path': null,
        'error': 'unavailable',
        'message': 'The camera is only available in the phone app',
      };
    }
    try {
      final picker.XFile? photo = await picker.ImagePicker()
          .pickImage(source: picker.ImageSource.camera);
      return <String, dynamic>{'path': photo?.path, 'error': null};
    } on PlatformException catch (e) {
      return <String, dynamic>{
        'path': null,
        'error': e.code,
        'message': e.message ?? e.code,
      };
    }
  }

  // ------------------------------------------------- keyboard (hotfix 5)

  void _onPointer(PointerEvent event) {
    if (event is PointerDownEvent) {
      _focusAtDown = FocusManager.instance.primaryFocus;
      _downAt = DateTime.now();
    }
  }

  /// Python's answer to a text field's `tap_outside` (Flutter unfocuses on a
  /// tap outside only for a mouse): the field focused at that touch loses the
  /// focus, and with it the keyboard. Nothing changes when the same tap moved
  /// the focus on (another field), or when the request comes late (a busy
  /// Python must not close a keyboard the user has opened again since).
  bool _unfocus() {
    final FocusNode? node = _focusAtDown;
    final DateTime? at = _downAt;
    _focusAtDown = null;
    if (node == null || at == null || !node.hasPrimaryFocus) {
      return false;
    }
    if (DateTime.now().difference(at) > const Duration(seconds: 2)) {
      return false;
    }
    node.unfocus();
    return true;
  }

  dynamic _defaultResult(String name) {
    if (_kDocumentMethods.contains(name)) {
      return <String, dynamic>{
        'ok': false,
        'error': 'unavailable',
        'message': 'Document destinations are not available on this platform',
        'scope': null,
        'retryable': false,
      };
    }
    if (_kWebMethods.contains(name)) {
      return <String, dynamic>{
        'ok': false,
        'error': 'unavailable',
        'message': 'In-app browser pages are not available on this platform',
      };
    }
    if (_kSignInMethods.contains(name)) {
      return <String, dynamic>{
        'ok': false,
        'error': 'unavailable',
        'message': 'The in-app sign-in is not available on this platform',
      };
    }
    switch (name) {
      case 'install_package':
        return <String, dynamic>{
          'ok': false,
          'error': 'unavailable',
          'message': 'Installing updates needs the Android app',
        };
      case 'can_install_packages':
      case 'open_install_settings':
      case 'exclude_from_backup':
      case 'release':
      case 'cancel_document_op':
        return false;
      case 'list_grants':
      case 'take_document_results':
        return <dynamic>[];
      case 'begin_background_task':
        return -1;
      case 'init_notifications':
      case 'show_notification':
      case 'start_job_service':
      case 'update_job_service':
      case 'stop_job_service':
      case 'is_job_service_running':
      case 'start_continued_processing':
      case 'update_continued_processing':
      case 'unfocus':
      case 'bring_to_front':
      case 'move_task_to_back':
        return false;
      default:
        return null;
    }
  }

  Future<dynamic> _platform(String method, dynamic args) async {
    final dynamic result = await _platformChannel.invokeMethod<dynamic>(
        method, args == null ? null : _normalize(args));
    return _normalize(result);
  }

  Future<Map<String, dynamic>> _platformInfo() async {
    final Map<String, dynamic> info = <String, dynamic>{
      'platform': _isAndroid
          ? 'android'
          : _isIOS
              ? 'ios'
              : defaultTargetPlatform.name.toLowerCase(),
      'extension_version': kGlossarionNativeVersion,
    };
    if (_desktop != null) {
      info.addAll(_desktop!.info());
    }
    if (_isMobile || (_isDesktop && defaultTargetPlatform == TargetPlatform.macOS)) {
      // macOS: GlossarionNativeMacPlugin answers the notification permission.
      try {
        final dynamic native = await _platform('get_platform_info', null);
        if (native is Map) {
          info.addAll(_stringMap(native));
        }
      } catch (e) {
        info['platform_error'] = e.toString();
      }
    }
    if (_isAndroid) {
      try {
        info['job_service_running'] = await FlutterForegroundTask.isRunningService;
      } catch (e) {
        info['job_service_error'] = e.toString();
      }
    }
    info['pending_shared'] = _shared.length;
    if (_lastError != null) {
      info['last_error'] = _lastError;
    }
    return info;
  }

  Future<void> _clearShared(dynamic args) async {
    final bool deleteFiles = args is Map && args['delete_files'] == true;
    _shared.clear();
    if (!_isMobile) return;
    try {
      await _platformChannel.invokeMethod<dynamic>(
          'clear_shared', <String, dynamic>{'delete_files': deleteFiles});
    } catch (e) {
      debugPrint("GlossarionNative: clear_shared: $e");
    }
  }

  // ------------------------------------------ Android foreground service

  Future<bool> _startJobService(dynamic args) async {
    if (_desktop != null) return _desktop!.startJob(args);
    if (!_isAndroid) return false;
    final Map<dynamic, dynamic> a =
        args is Map ? args : const <dynamic, dynamic>{};
    final String title = (a['title'] ?? 'Glossarion').toString();
    final String text = (a['text'] ?? '').toString();
    final String channelId = (a['channel_id'] ?? 'jobs.progress').toString();
    final String channelName = (a['channel_name'] ?? 'Job progress').toString();
    final dynamic rawServiceId = a['service_id'];
    final int serviceId = rawServiceId is num ? rawServiceId.toInt() : _kJobServiceId;

    final List<NotificationButton> buttons = <NotificationButton>[];
    final dynamic rawButtons = a['buttons'];
    if (rawButtons is List) {
      for (final dynamic b in rawButtons) {
        if (b is Map) {
          final String id = (b['id'] ?? '').toString();
          final String label = (b['text'] ?? '').toString();
          if (id.isNotEmpty && label.isNotEmpty) {
            buttons.add(NotificationButton(id: id, text: label));
          }
        }
      }
    }

    FlutterForegroundTask.init(
      androidNotificationOptions: AndroidNotificationOptions(
        channelId: channelId.isEmpty ? 'jobs.progress' : channelId,
        channelName: channelName.isEmpty ? 'Job progress' : channelName,
        channelDescription: 'Ongoing translation and tool jobs',
        channelImportance: NotificationChannelImportance.LOW,
        priority: NotificationPriority.LOW,
        onlyAlertOnce: true,
      ),
      iosNotificationOptions: const IOSNotificationOptions(
        showNotification: false,
        playSound: false,
      ),
      foregroundTaskOptions: ForegroundTaskOptions(
        eventAction: ForegroundTaskEventAction.nothing(),
        autoRunOnBoot: false,
        autoRunOnMyPackageReplaced: false,
        allowWakeLock: a['wake_lock'] != false,
        allowWifiLock: a['wifi_lock'] != false,
        // A restarted service would have no Python job behind it.
        allowAutoRestart: false,
        // stopWithTask stays unset (null): android:stopWithTask="true" in the
        // merged manifest already stops the service when the app is swiped
        // away. Setting it here makes flutter_foreground_task 11.x stop the
        // service as soon as no activity of the app is resumed
        // (TrackVisibilityUtils), i.e. when Home is pressed or the sign-in
        // Custom Tab opens - which left the OAuth loopback unprotected.
      ),
    );

    if (await FlutterForegroundTask.isRunningService) {
      final ServiceRequestResult updated = await FlutterForegroundTask.updateService(
        notificationTitle: title,
        notificationText: text,
        notificationButtons: buttons,
      );
      return _serviceOk(updated, 'start_job_service(update)');
    }

    final ServiceRequestResult result = await FlutterForegroundTask.startService(
      serviceId: serviceId,
      serviceTypes: const <ForegroundServiceTypes>[ForegroundServiceTypes.dataSync],
      notificationTitle: title,
      notificationText: text,
      notificationIcon: const NotificationIcon(metaDataName: _kNotificationIconMetaData),
      notificationButtons: buttons,
      callback: glossarionStartCallback,
    );
    return _serviceOk(result, 'start_job_service');
  }

  Future<bool> _updateJobService(dynamic args) async {
    if (_desktop != null) return _desktop!.updateJob(args);
    if (!_isAndroid) return false;
    if (!await FlutterForegroundTask.isRunningService) return false;
    final Map<dynamic, dynamic> a =
        args is Map ? args : const <dynamic, dynamic>{};
    final ServiceRequestResult result = await FlutterForegroundTask.updateService(
      notificationTitle: a['title']?.toString(),
      notificationText: a['text']?.toString(),
    );
    return _serviceOk(result, 'update_job_service');
  }

  Future<bool> _stopJobService() async {
    if (_desktop != null) return _desktop!.stopJob();
    if (!_isAndroid) return false;
    if (!await FlutterForegroundTask.isRunningService) return true;
    final ServiceRequestResult result = await FlutterForegroundTask.stopService();
    return _serviceOk(result, 'stop_job_service');
  }

  bool _serviceOk(ServiceRequestResult result, String what) {
    if (result is ServiceRequestFailure) {
      _lastError = '$what: ${result.error}';
      debugPrint("GlossarionNative: $_lastError");
      return false;
    }
    return true;
  }

  // ---------------------------------------------------------------- helpers

  String _newId(String prefix) {
    _sequence += 1;
    return '$prefix-${DateTime.now().microsecondsSinceEpoch}-$_sequence';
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
